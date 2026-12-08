"""Density-based topology optimisation for a phase-field fracture RVE.

Maximise macroscopic external work per unit volume, integral sigma : d epsilon,
under a prescribed loading history and a fixed mean density. This work includes
remaining elastic energy; it is not necessarily the dissipated fracture energy.
The RVE is periodic, with plane strain and uniaxial tension in the y direction.

The current fracture solver stops gradients through parts of its history and
strain-energy update. Its AD sensitivities are therefore approximate. This
example uses them as search directions and checks every proposed update against
the actual forward objective. A failed line search is not proof of optimality.
Check the solver convergence, loading range, and directional finite differences
before interpreting an optimised design.

Run the script directly:
    python examples/topology/example_to_fracture.py

Configure the optimization by editing the parameters in the main() function.
Results (arrays and a summary plot) are saved in results/topology/fracture by
default. CPU or GPU selection is left to JAX; set JAX_PLATFORMS=cpu to force a
CPU run. Modify the verbose variable to inspect convergence of the staggered iterations.
The default grid is deliberately small; increase n and nsteps and check
resolution and loading-step convergence before drawing physical conclusions.
"""

import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from diffmat.fracture.solve_one_step import MaterialParams, SolverConfig
from diffmat.fracture.solver_jit import solve_loading_history
from diffmat.topology.filtering import apply_sensitivity_filter, build_filter_kernel
from diffmat.topology.solver import lame_coefficients
from jaxmaterials.common import get_grid_spec

jax.config.update("jax_enable_x64", True)


def external_work(eps_macro, sig_macro):
    """Trapezoidal integral of sigma : d epsilon, starting from zero load."""
    eps = jnp.concatenate((jnp.zeros_like(eps_macro[:1]), eps_macro), axis=0)
    sig = jnp.concatenate((jnp.zeros_like(sig_macro[:1]), sig_macro), axis=0)
    weights = jnp.array([1., 1., 1., 2., 2., 2.], dtype=eps.dtype)
    return jnp.sum(0.5 * (sig[1:] + sig[:-1]) * jnp.diff(eps, axis=0) * weights)


def make_problem(n, nsteps, max_strain, verbose=0):
    """Create a small periodic RVE, material interpolation and loading."""
    length = 1.0  # mm
    dx = length / n
    grid = get_grid_spec(length, length, dx, nx=n, ny=n, nz=1)
    mat = {"E0": 1.0e-3, "E1": 200.0, "nu": 0.3, "kk": 0.0, "penalty": 3.0}
    gc_void, gc_solid = 2.7e-3, 2.7e-3  # N/mm
    lc = max(0.01, 2.0 * dx)  # mm; resolved by at least two voxels

    lmbda_void, mu_void = lame_coefficients(jnp.asarray(0.0), mat)
    lmbda_solid, mu_solid = lame_coefficients(jnp.asarray(1.0), mat)
    cfg = SolverConfig(
        grid=grid,
        lmbda0=float(0.5 * (lmbda_void + lmbda_solid)),
        mu0=float(0.5 * (mu_void + mu_solid)),
        k_stab=1e-6,
        maxiter_PF=1000,
        maxiter_Elas=1000,
        maxiter_staggered=100,
        tol_PF=1e-6,
        tol_Elas=1e-3,
        tol_staggered=1e-3,
        AA_depth=4,
        verbose=verbose,
    )
    strains = jnp.zeros((nsteps, 6), dtype=jnp.float64)
    strains = strains.at[:, 1].set(jnp.linspace(max_strain / nsteps, max_strain, nsteps))

    def simulate(rho):
        lmbda, mu = lame_coefficients(rho, mat)
        gc = gc_void + (gc_solid - gc_void) * rho ** mat["penalty"]
        params = MaterialParams(lmbda=lmbda, mu=mu, gc=gc, lc=jnp.full_like(rho, lc))
        return solve_loading_history(strains, params, cfg)

    def objective(rho):
        eps, sig, _, _, _ = simulate(rho)
        return external_work(eps, sig)

    return simulate, objective


def project_density(candidate, rho, volume_fraction, move):
    """Project onto the density, move-limit and mean-volume constraints."""
    lower = np.maximum(0.0, rho - move)
    upper = np.minimum(1.0, rho + move)
    lo = np.min(candidate - upper)
    hi = np.max(candidate - lower)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        projected = np.clip(candidate - mid, lower, upper)
        if projected.mean() > volume_fraction:
            lo = mid
        else:
            hi = mid
    return np.clip(candidate - 0.5 * (lo + hi), lower, upper)


def initial_density(n, volume_fraction):
    """Use a small periodic perturbation to avoid a uniform symmetric design."""
    x = np.arange(n)[:, None, None]
    y = np.arange(n)[None, :, None]
    perturbation = np.cos(2 * np.pi * x / n) * np.cos(2 * np.pi * y / n)
    amplitude = 0.1 * min(volume_fraction, 1.0 - volume_fraction)
    return volume_fraction + amplitude * perturbation


def plot_iteration_results(rho, eps, sig, damage, iteration, out_dir):
    """Plot microstructure, damage field, and stress-strain curve for an iteration."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    
    # Microstructure (density)
    im1 = axes[0].imshow(rho[:, :, 0].T, origin="lower", vmin=0, vmax=1, cmap="gray")
    axes[0].set_title(f"Microstructure (Iteration {iteration})")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im1, ax=axes[0], label="Density")
    
    # Damage field (last time step, xy plane, z=0)
    damage_final = damage[-1, :, :, 0]
    im2 = axes[1].imshow(damage_final.T, origin="lower", vmin=0, vmax=1, cmap="hot")
    axes[1].set_title(f"Damage Field (Iteration {iteration})")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.colorbar(im2, ax=axes[1], label="Damage")
    
    # Stress-strain curve
    axes[2].plot(np.r_[0.0, eps[:, 1]], np.r_[0.0, sig[:, 1]], 'b-o', linewidth=2, markersize=4)
    axes[2].set_xlabel(r"$\epsilon_{yy}$")
    axes[2].set_ylabel(r"$\sigma_{yy}$ (MPa)")
    axes[2].set_title(f"Stress-Strain Response (Iteration {iteration})")
    axes[2].grid(alpha=0.3)
    
    fig.savefig(out_dir / f"iteration_{iteration:03d}.png", dpi=100, bbox_inches='tight')
    #plt.close(fig)
    plt.show()


def optimize(objective, rho, volume_fraction, max_iter, simulate, out_dir, move=0.1):
    """Projected gradient ascent with sensitivity filtering and backtracking."""
    value_and_grad = jax.jit(jax.value_and_grad(objective))
    forward = jax.jit(objective)
    kernel = build_filter_kernel((2, 2, 0))
    history = []

    # Plot initial state
    eps, sig, _, _, damage = simulate(jnp.asarray(rho))
    eps, sig, damage = jax.device_get((eps, sig, damage))
    plot_iteration_results(rho, eps, sig, damage, 0, out_dir)

    for iteration in range(max_iter):
        value, gradient = value_and_grad(jnp.asarray(rho))
        value, gradient = float(value), np.asarray(gradient)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError("Non-finite objective or gradient in fracture solve")
        if not history:
            history.append(value)
            print(f"initial | work {value:.6e} MPa | volume {rho.mean():.6f}")
        filtered, _ = apply_sensitivity_filter(
            1, rho, gradient, np.full_like(rho, 1.0 / rho.size), kernel
        )
        scale = np.max(np.abs(filtered))
        if not np.isfinite(scale):
            raise FloatingPointError("Non-finite filtered sensitivity")
        if scale == 0:
            print("Zero search direction; stopping.")
            break
        direction = filtered / scale

        accepted = False
        for backtrack in range(8):
            step = move * 0.5 ** backtrack
            trial = project_density(rho + step * direction, rho, volume_fraction, step)
            if np.max(np.abs(trial - rho)) < 1e-12:
                continue
            trial_value = float(forward(jnp.asarray(trial)))
            if not np.isfinite(trial_value):
                raise FloatingPointError("Non-finite objective in line search")
            if trial_value > value + 1e-8 * abs(value):
                accepted = True
                break
        if not accepted:
            print("No improving update found; stopped (not necessarily an optimum).")
            break
        change = np.max(np.abs(trial - rho))
        rho = trial
        history.append(trial_value)
        print(f"iter {iteration + 1:3d} | work {trial_value:.6e} MPa"
              f" | volume {rho.mean():.6f} | max density change {change:.3e}")
        
        # Plot current iteration results
        eps, sig, _, _, damage = simulate(jnp.asarray(rho))
        eps, sig, damage = jax.device_get((eps, sig, damage))
        plot_iteration_results(rho, eps, sig, damage, iteration + 1, out_dir)
        
        if change < 1e-3:
            break
    return rho, np.asarray(history)


def check_gradient(objective, rho):
    """Compare AD and central differences in a volume-preserving direction."""
    n = rho.shape[0]
    x = np.arange(n)[:, None, None]
    y = np.arange(n)[None, :, None]
    direction = np.cos(2 * np.pi * x / n) * np.cos(2 * np.pi * y / n)
    direction -= direction.mean()
    h = min(1e-4, 0.5 * rho.min(), 0.5 * (1.0 - rho.max()))
    gradient = jax.grad(objective)(jnp.asarray(rho))
    ad = float(jnp.sum(gradient * direction))
    plus = float(objective(jnp.asarray(rho + h * direction)))
    minus = float(objective(jnp.asarray(rho - h * direction)))
    fd = (plus - minus) / (2 * h)
    print(f"Directional derivative: AD={ad:.6e}, finite difference={fd:.6e}")
    print("AD is approximate; compare at several step sizes and loading states.")


def main():
    # Configuration parameters
    n = 20  # voxels per in-plane direction
    nsteps = 10  # number of loading steps
    max_strain = 0.02  # maximum strain
    volume_fraction = 0.5  # target volume fraction (between 0 and 1)
    max_iter = 10  # maximum optimization iterations
    out = Path("../results/topology/fracture")  # output directory
    enable_gradient_check = True  # whether to check gradient against finite differences
    verbose = 0  # whether to print solver convergence for every load step

    # Validation
    if n < 4 or nsteps < 1 or max_iter < 1 or max_strain <= 0:
        raise ValueError("n must be >= 4; nsteps, max-iter, and max-strain must be positive")
    if not 0.0 < volume_fraction < 1.0:
        raise ValueError("volume-fraction must lie strictly between 0 and 1")

    simulate, objective = make_problem(n, nsteps, max_strain, verbose=int(verbose))
    rho0 = initial_density(n, volume_fraction)
    print("Warning: solver history gradients are approximate; check finite differences "
          "and convergence before interpreting the result.")
    if enable_gradient_check:
        check_gradient(objective, rho0)
    
    out.mkdir(parents=True, exist_ok=True)
    rho, history = optimize(objective, rho0, volume_fraction, max_iter, simulate, out)
    eps, sig, _, _, damage = simulate(jnp.asarray(rho))
    eps, sig, damage = jax.device_get((eps, sig, damage))
    
    np.savez(out / "fracture_topology.npz", initial_density=rho0, density=rho,
             work_history=history, strain=eps, stress=sig, damage=damage)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, field, title in zip(axes[:2], (rho0, rho), ("Initial density", "Final density")):
        image = ax.imshow(field[:, :, 0].T, origin="lower", vmin=0, vmax=1, cmap="gray")
        ax.set_title(title)
        fig.colorbar(image, ax=ax)
    axes[2].plot(np.r_[0.0, eps[:, 1]], np.r_[0.0, sig[:, 1]])
    axes[2].set(xlabel=r"$\epsilon_{yy}$", ylabel=r"$\sigma_{yy}$ (MPa)",
                title="Final stress-strain response")
    axes[2].grid(alpha=0.3)
    fig.savefig(out / "fracture_topology.png", dpi=150)
    plt.close(fig)
    print(f"Final work: {history[-1]:.6e} MPa; results saved to {out}")
    print("Inspect damage and solver convergence (--verbose); work can include stored elastic energy.")


if __name__ == "__main__":
    main()
