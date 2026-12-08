"""Geometry optimisation of a brick-and-mortar RVE for maximum fracture energy.

Objective: integrated strain energy along the loading history,
    W = int sigma_ij d(eps_ij)   (area under the macroscopic stress-strain curve),
maximised with the material properties kept fixed.

Two-stage, multi-fidelity procedure (a single full-resolution run is very expensive):
  1. `optuna`   : global gradient-free search on a cheap proxy (coarse grid, few steps).
  2. `grad`     : gradient-based refinement (JAX implicit differentiation through the
                  staggered solver) on a medium-fidelity model, started from the best
                  Optuna designs.
  3. `validate` : one run of the final design at full fidelity with sharp geometry.

Geometry is parametrised on a FIXED RVE size and grid, so array shapes never change (no JIT
recompilation) and the geometry is a smooth function of the parameters (sigmoid of a signed
distance), which makes it differentiable:
    t_head  : width of the head joints (gaps between bricks in x)   -> L = Lx - t_head
    t_bed   : thickness of the bed joints (gaps between rows in y)  -> W = Ly/2 - t_bed
The brick rows have a fixed half-cell offset.

Usage examples
    python example_pfm_mortarbrick_opt.py --stage geometry --params t_head,t_bed
    python example_pfm_mortarbrick_opt.py --stage baseline
    python example_pfm_mortarbrick_opt.py --stage gradcheck --params t_bed
    python example_pfm_mortarbrick_opt.py --stage optuna --params t_head,t_bed --n-trials 200
    python example_pfm_mortarbrick_opt.py --stage grad --params t_head,t_bed --n-starts 2 --maxiter 8
    python example_pfm_mortarbrick_opt.py --stage validate
Parameters that are not selected stay fixed at their default (or at --fix name=value).
All stages are resumable: Optuna uses an SQLite study; the gradient stage logs every evaluation.
"""
import argparse
import json
import os
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from diffmat.commons.utilities import eng2lame
from diffmat.fracture.solve_one_step import MaterialParams, SolverConfig
from diffmat.fracture.solver_jit import solve_loading_history

from jaxmaterials.common import get_grid_spec

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", os.environ.get("JAX_PLATFORM", "gpu"))

# ---------------------------------------------------------------------------
# Fixed problem definition (units: MPa, um)
# ---------------------------------------------------------------------------
LX, LY = 3.0 + 0.08, 2.0 * (0.5 + 0.08)     # fixed RVE size (baseline L=3, W=0.5, t=0.08)
LC_PHYS = 0.024                               # phase-field length scale (3 voxels at 0.008)
LAM_M, MU_M = eng2lame(3.0e3, 0.35)           # mortar (fixed)
LAM_B, MU_B = eng2lame(370.0e3, 0.22)         # brick (fixed)
GC_B, GC_M = 40.0, 100.0
VOID = 1e-3
NOTCH_LENGTH, NOTCH_WIDTH = 0.3 * 0.5, 0.008  # notch is placed on a head joint of the bottom row

LOADING = dict(idx=0, emax=5e-2)              # uniaxial tension e_xx; use idx=3 for shear

# name: (low, high, default). Edit bounds here.
PARAMS = {
    "t_head": (0.05, 0.20, 0.08),
    "t_bed": (0.05, 0.20, 0.08),
}


@dataclass(frozen=True)
class Fidelity:
    vx: float
    nsteps: int
    tol_Elas: float
    tol_staggered: float
    maxiter_staggered: int


FIDELITIES = {
    "check": Fidelity(0.024, 10, 1e-2, 1e-2, 50),    # seconds-minutes: gradient checks / smoke tests
    "proxy": Fidelity(0.016, 40, 1e-2, 1e-2, 50),    # Optuna stage (target ~30 min)
    "medium": Fidelity(0.012, 60, 1e-3, 1e-2, 100),  # gradient stage
    "full": Fidelity(0.008, 100, 1e-3, 1e-2, 100),   # reference / validation
}

_CACHE = {}


def setup(fid_name):
    """Grid, solver config and strain history for one fidelity level (cached)."""
    if fid_name in _CACHE:
        return _CACHE[fid_name]
    f = FIDELITIES[fid_name]
    nx, ny = int(round(LX / f.vx)), int(round(LY / f.vx))
    grid = get_grid_spec(LX, LY, f.vx, nx=nx, ny=ny, nz=1)
    lam_all = [LAM_M, LAM_B, VOID]
    mu_all = [MU_M, MU_B, VOID]
    cfg = SolverConfig(
        grid=grid,
        lmbda0=float(0.5 * (max(lam_all) + min(lam_all))),
        mu0=float(0.5 * (max(mu_all) + min(mu_all))),
        k_stab=1e-6, maxiter_PF=1000, maxiter_Elas=3000,
        maxiter_staggered=f.maxiter_staggered,
        tol_PF=1e-5, tol_Elas=f.tol_Elas, tol_staggered=f.tol_staggered,
        AA_depth=4, verbose=0,
    )
    eps = np.zeros((f.nsteps, 6))
    eps[:, LOADING["idx"]] = np.linspace(0.0, LOADING["emax"], f.nsteps + 1)[1:]
    out = dict(f=f, nx=nx, ny=ny, cfg=cfg, strain=jnp.asarray(eps),
               lc=max(LC_PHYS, 2.0 * f.vx))
    _CACHE[fid_name] = out
    return out


# ---------------------------------------------------------------------------
# Differentiable geometry -> material fields
# ---------------------------------------------------------------------------
def _heaviside(s, width):
    """Smooth indicator of s <= 0 (width=0 gives the sharp voxel version)."""
    if width == 0.0:
        return (s <= 0).astype(s.dtype)
    return jax.nn.sigmoid(-s / width)


def geometry_fields(theta, S, sharp=False):
    t_head, t_bed = theta["t_head"], theta["t_bed"]
    nx, ny, vx = S["nx"], S["ny"], S["f"].vx
    width = 0.0 if sharp else vx
    L, W = LX - t_head, LY / 2.0 - t_bed

    X = ((jnp.arange(nx) + 0.5) * LX / nx)[:, None]
    Y = ((jnp.arange(ny) + 0.5) * LY / ny)[None, :]
    xc = LX / 2.0                                    # centre of the middle-row brick

    def wrap(a, c, period):                          # periodic signed distance
        d = a - c
        return d - period * jnp.round(d / period)

    def box(dx, dy, hx, hy):
        return jnp.maximum(jnp.abs(dx) - hx, jnp.abs(dy) - hy)

    mid = _heaviside(box(wrap(X, xc, LX), Y - LY / 2.0, L / 2.0, W / 2.0), width)
    edge = _heaviside(box(wrap(X, xc + LX / 2.0, LX), wrap(Y, 0.0, LY), L / 2.0, W / 2.0), width)
    phi = 1.0 - (1.0 - mid) * (1.0 - edge)           # brick indicator (bricks do not overlap)

    notch = (_heaviside(jnp.abs(wrap(X, xc, LX)) - NOTCH_WIDTH / 2.0, 0.5 * width)
             * _heaviside(Y - NOTCH_LENGTH, 0.5 * width))

    return phi, notch


def material_fields(theta, S, sharp=False):
    phi, notch = geometry_fields(theta, S, sharp=sharp)

    def blend(vm, vb, vv):
        return notch * vv + (1.0 - notch) * (phi * vb + (1.0 - phi) * vm)

    lmbda = blend(LAM_M, LAM_B, VOID)[..., None]
    mu = blend(MU_M, MU_B, VOID)[..., None]
    gc = blend(GC_M, GC_B, GC_M)[..., None]
    lc = jnp.full_like(lmbda, S["lc"])
    return MaterialParams(lmbda=lmbda, mu=mu, gc=gc, lc=lc), phi


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
def simulate(theta, fid_name, sharp=False, **solver_kwargs):
    S = setup(fid_name)
    mp, _ = material_fields(theta, S, sharp=sharp)
    eps_macro, sig_macro, _, _, damage = solve_loading_history(
        S["strain"], mp, S["cfg"], **solver_kwargs)
    return eps_macro, sig_macro, damage


def strain_energy(theta, fid_name, sharp=False):
    """Area under the macroscopic stress-strain curve (MPa = energy per unit volume)."""
    idx = LOADING["idx"]
    eps, sig, _ = simulate(theta, fid_name, sharp)
    e = jnp.concatenate([jnp.zeros(1), eps[:, idx]])
    s = jnp.concatenate([jnp.zeros(1), sig[:, idx]])
    return jnp.trapezoid(s, e)


def to_theta(u, names, fixed):
    """Normalised coordinates u in [0,1] of the selected parameters -> full parameter dict."""
    theta = dict(fixed)
    for ui, n in zip(u, names):
        lo, hi, _ = PARAMS[n]
        theta[n] = lo + (hi - lo) * ui
    return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in theta.items()}


def to_u(values, names):
    return np.array([(values[n] - PARAMS[n][0]) / (PARAMS[n][1] - PARAMS[n][0]) for n in names])


def make_loss(names, fixed, fid_name):
    def loss(u):
        return -strain_energy(to_theta(u, names, fixed), fid_name)
    return loss


# ---------------------------------------------------------------------------
# Stage 1: Optuna
# ---------------------------------------------------------------------------
def run_optuna(args, names, fixed):
    import optuna

    samplers = {
        "tpe": lambda: optuna.samplers.TPESampler(seed=args.seed, multivariate=True),
        "cmaes": lambda: optuna.samplers.CmaEsSampler(seed=args.seed),
        "gp": lambda: optuna.samplers.GPSampler(seed=args.seed),
        "random": lambda: optuna.samplers.RandomSampler(seed=args.seed),
    }
    study = optuna.create_study(
        study_name=args.study, storage=f"sqlite:///{args.out}/optuna.db",
        load_if_exists=True, direction="maximize", sampler=samplers[args.sampler]())
    if not study.trials:  # evaluate the baseline design first
        study.enqueue_trial({n: PARAMS[n][2] for n in names})

    def objective(trial):
        theta = dict(fixed)
        for n in names:
            lo, hi, _ = PARAMS[n]
            theta[n] = trial.suggest_float(n, lo, hi)
        t0 = time.time()
        W = float(strain_energy({k: jnp.asarray(v) for k, v in theta.items()}, args.opt_fidelity))
        print(f"trial {trial.number}: W = {W:.4f} ({time.time() - t0:.0f} s) {theta}", flush=True)
        if not np.isfinite(W):
            raise optuna.TrialPruned()
        return W

    remaining = args.n_trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, catch=(RuntimeError, FloatingPointError))
    done = [t for t in study.trials if t.value is not None]
    best = sorted(done, key=lambda t: -t.value)[:max(args.n_starts, 5)]
    with open(f"{args.out}/optuna_top.json", "w") as fh:
        json.dump([dict(value=t.value, params=t.params) for t in best], fh, indent=2)
    print("best Optuna designs:", [(round(t.value, 4), t.params) for t in best[:args.n_starts]])
    return best


# ---------------------------------------------------------------------------
# Stage 2: gradient-based refinement
# ---------------------------------------------------------------------------
def run_gradient(args, names, fixed, starts):
    from scipy.optimize import minimize

    results = []
    loss = make_loss(names, fixed, args.grad_fidelity)
    vg = jax.value_and_grad(loss)
    for k, start in enumerate(starts[:args.n_starts]):
        u0 = np.clip(to_u(start, names), 0.0, 1.0)
        log_path = f"{args.out}/grad_start{k}.jsonl"
        history = []

        def fun(u):
            t0 = time.time()
            val, g = vg(jnp.asarray(u))
            val, g = float(val), np.asarray(g)
            history.append(dict(u=list(map(float, u)), W=-val, grad=g.tolist()))
            with open(log_path, "a") as fh:
                fh.write(json.dumps(history[-1]) + "\n")
            print(f"[start {k}] W = {-val:.4f}  u = {np.round(u, 4)}  |g| = {np.linalg.norm(g):.3e}"
                  f"  ({time.time() - t0:.0f} s)", flush=True)
            return val / scale[0], g / scale[0]

        scale = [1.0]
        v0, _ = vg(jnp.asarray(u0))
        scale[0] = abs(float(v0)) or 1.0   # normalise the objective so step sizes are O(1)

        if args.optimizer == "lbfgsb":
            res = minimize(fun, u0, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * len(names),
                           options=dict(maxiter=args.maxiter, maxfun=2 * args.maxiter, ftol=1e-4))
            u_opt = res.x
        else:
            import optax
            opt = optax.adam(args.lr)
            u, state = jnp.asarray(u0), opt.init(jnp.asarray(u0))
            for _ in range(args.maxiter):
                _, g = fun(np.asarray(u))
                upd, state = opt.update(jnp.asarray(g), state)
                u = jnp.clip(u + upd, 0.0, 1.0)
            u_opt = np.asarray(u)

        best = max(history, key=lambda h: h["W"])
        theta = {n: float(PARAMS[n][0] + (PARAMS[n][1] - PARAMS[n][0]) * ui)
                 for n, ui in zip(names, best["u"])}
        results.append(dict(W=best["W"], params={**fixed, **theta}))
    results.sort(key=lambda r: -r["W"])
    with open(f"{args.out}/grad_result.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("gradient stage result:", results[0])
    return results


def gradient_check(args, names, fixed):
    """Compare the implicit-differentiation gradient with central finite differences."""
    u0 = np.clip(to_u({**{n: PARAMS[n][2] for n in PARAMS}, **fixed}, names), 0.05, 0.95)
    loss = make_loss(names, fixed, args.check_fidelity)
    _, g = jax.value_and_grad(loss)(jnp.asarray(u0))
    h = 1e-2
    for i, n in enumerate(names):
        e = np.zeros_like(u0)
        e[i] = h
        fd = (float(loss(jnp.asarray(u0 + e))) - float(loss(jnp.asarray(u0 - e)))) / (2 * h)
        print(f"{n:8s} autodiff = {float(g[i]): .5e}   finite diff = {fd: .5e}")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def plot_geometry_extremes(args, names, fixed):
    """Plot all selected parameter-bound combinations at every fidelity."""
    from itertools import product
    import matplotlib.pyplot as plt

    colors = np.array([[0.95, 0.90, 0.80], [0.85, 0.35, 0.08], [0.05, 0.05, 0.05]])
    for bounds in product((0, 1), repeat=len(names)):
        theta = dict(fixed)
        theta.update({name: PARAMS[name][bound] for name, bound in zip(names, bounds)})
        fig, axes = plt.subplots(len(FIDELITIES), 2, figsize=(12, 3 * len(FIDELITIES)),
                                 squeeze=False, layout="constrained")
        for row, fid_name in enumerate(FIDELITIES):
            S = setup(fid_name)
            for col, sharp in enumerate((False, True)):
                phi, notch = geometry_fields(theta, S, sharp=sharp)
                phi, notch = np.asarray(phi), np.asarray(notch)
                weights = np.stack(((1 - notch) * (1 - phi), (1 - notch) * phi, notch), axis=-1)
                rgb = weights @ colors
                ax = axes[row, col]
                ax.imshow(rgb.transpose(1, 0, 2), origin="lower",
                          extent=[0, LX, 0, LY], interpolation="nearest")
                notch_note = f", notch: {np.count_nonzero(notch)} voxels" if sharp else ""
                ax.set_title(f"{fid_name}: {'sharp' if sharp else 'smooth'}, "
                             f"{S['nx']} x {S['ny']}\n"
                             f"dx={LX / S['nx']:.4f}, dy={LY / S['ny']:.4f} µm"
                             f"{notch_note}", fontsize=9)
                ax.set_xlabel("x (µm)")
                ax.set_ylabel("y (µm)")
        fig.suptitle(", ".join(f"{name}={theta[name]:g}" for name in PARAMS)
                     + "\nMortar: light, brick: orange, notch: black")
        suffix = "_".join(f"{name}-{'high' if bound else 'low'}"
                          for name, bound in zip(names, bounds)) or "fixed"
        path = os.path.join(args.out, f"geometry_{suffix}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


def report(args, theta, fid_name, tag):
    import matplotlib.pyplot as plt

    theta = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in theta.items()}
    out_dir = f"{args.out}/{tag}"
    S = setup(fid_name)
    t0 = time.time()
    eps, sig, damage = simulate(theta, fid_name, sharp=True, out_dir=out_dir,
                                save_steps=np.linspace(0, S["f"].nsteps - 1, 10, dtype=int),
                                save_unconverged=True)
    idx = LOADING["idx"]
    e = np.concatenate([[0.0], np.asarray(eps[:, idx])])
    s = np.concatenate([[0.0], np.asarray(sig[:, idx])])
    W = float(np.trapezoid(s, e))
    print(f"{tag}: W = {W:.4f}, peak stress = {s.max():.1f} MPa, "
          f"strain at peak = {e[s.argmax()]:.4f} ({time.time() - t0:.0f} s)")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(e, s, lw=2)
    ax.set_xlabel("macroscopic strain"); ax.set_ylabel("macroscopic stress (MPa)")
    ax.set_title(f"{tag}: W = {W:.3f}"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{args.out}/{tag}_curve.png", dpi=150); plt.close(fig)
    _, phi = material_fields(theta, S, sharp=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(np.asarray(phi).T, origin="lower", extent=[0, LX, 0, LY], cmap="Oranges")
    ax.set_title(f"{tag}: " + ", ".join(f"{k}={float(v):.3f}" for k, v in theta.items()))
    fig.tight_layout(); fig.savefig(f"{args.out}/{tag}_geometry.png", dpi=150); plt.close(fig)
    return W


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="both",
                   choices=["geometry", "baseline", "gradcheck", "optuna", "grad", "both", "validate", "validate-optuna"])
    p.add_argument("--params", default=",".join(PARAMS), help="comma-separated parameters to optimise")
    p.add_argument("--fix", nargs="*", default=[], metavar="NAME=VALUE", help="override fixed values")
    p.add_argument("--out", default="../results/fracture/mortarbrick_opt")
    p.add_argument("--study", default="mortarbrick_geometry")
    p.add_argument("--sampler", default="tpe", choices=["tpe", "cmaes", "gp", "random"])
    p.add_argument("--n-trials", type=int, default=200)
    p.add_argument("--n-starts", type=int, default=1, help="Optuna designs refined by the gradient stage")
    p.add_argument("--optimizer", default="lbfgsb", choices=["lbfgsb", "adam"])
    p.add_argument("--maxiter", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.05, help="Adam step in normalised coordinates")
    p.add_argument("--opt-fidelity", default="proxy", choices=list(FIDELITIES))
    p.add_argument("--grad-fidelity", default="medium", choices=list(FIDELITIES))
    p.add_argument("--check-fidelity", default="check", choices=list(FIDELITIES))
    p.add_argument("--final-fidelity", default="full", choices=list(FIDELITIES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", default=None, help="JSON file with starting params (skips Optuna)")
    args = p.parse_args()

    names = [n.strip() for n in args.params.split(",") if n.strip()]
    unknown = set(names) - set(PARAMS)
    if unknown:
        p.error(f"unknown parameters {unknown}; available: {list(PARAMS)}")
    os.makedirs(args.out, exist_ok=True)
    defaults = {n: PARAMS[n][2] for n in PARAMS}
    for item in args.fix:
        k, v = item.split("=")
        if k not in PARAMS:
            p.error(f"unknown fixed parameter {k}; available: {list(PARAMS)}")
        defaults[k] = float(v)
    fixed = {n: defaults[n] for n in PARAMS if n not in names}
    base = dict(defaults)

    if args.stage == "geometry":
        plot_geometry_extremes(args, names, fixed)
        return
    if args.stage == "baseline":
        report(args, base, args.final_fidelity, "baseline")
        return
    if args.stage == "gradcheck":
        gradient_check(args, names, fixed)
        return
    if args.stage == "validate":
        src = f"{args.out}/grad_result.json"
        best = json.load(open(src))[0]["params"] if os.path.exists(src) else base
        report(args, best, args.final_fidelity, "optimised")
        return
    if args.stage == "validate-optuna":
        src = f"{args.out}/optuna_top.json"
        best = json.load(open(src))[0]["params"] if os.path.exists(src) else base
        report(args, best, args.final_fidelity, "optuna_best")
        return

    starts = []
    if args.stage in ("optuna", "both"):
        top = run_optuna(args, names, fixed)
        starts = [{**fixed, **t.params} for t in top]
    if args.stage in ("grad", "both"):
        if args.start:
            starts = [json.load(open(args.start))]
        elif not starts:
            src = f"{args.out}/optuna_top.json"
            starts = ([{**fixed, **t["params"]} for t in json.load(open(src))]
                      if os.path.exists(src) else [base])
        run_gradient(args, names, fixed, starts)


if __name__ == "__main__":
    main()
