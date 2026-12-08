"""Focused tests for the fracture topology optimisation example."""

import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/topology/example_to_fracture.py"
spec = importlib.util.spec_from_file_location("example_to_fracture", EXAMPLE)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def test_external_work_includes_first_step_and_tensor_shear():
    strain = jnp.array([[0.1, 0, 0, 0.2, 0, 0], [0.2, 0, 0, 0.4, 0, 0]])
    stress = jnp.array([[1., 0, 0, 2., 0, 0], [2., 0, 0, 4., 0, 0]])
    np.testing.assert_allclose(example.external_work(strain, stress), 1.8)


def test_projection_respects_bounds_volume_and_move():
    rho = np.array([0.0, 0.5, 1.0]).reshape(3, 1, 1)
    candidate = np.array([-10.0, 10.0, 3.0]).reshape(3, 1, 1)
    projected = example.project_density(candidate, rho, 0.5, 0.1)
    assert np.all((0 <= projected) & (projected <= 1))
    assert np.max(np.abs(projected - rho)) <= 0.1 + 1e-12
    np.testing.assert_allclose(projected.mean(), 0.5, atol=1e-12)


def test_small_fracture_optimization_improves_forward_work():
    simulate, objective = example.make_problem(n=8, nsteps=8, max_strain=0.015)
    rho0 = example.initial_density(8, 0.5)
    rho, history = example.optimize(objective, rho0, 0.5, max_iter=2)
    eps, sig, _, _, damage = simulate(jnp.asarray(rho))

    assert len(history) > 1
    assert np.all(np.diff(history) > 0)
    np.testing.assert_allclose(history[-1], example.external_work(eps, sig), rtol=1e-5)
    np.testing.assert_allclose(rho.mean(), 0.5, atol=1e-12)
    assert np.all((rho >= 0) & (rho <= 1))
    assert np.isfinite(damage).all()
    assert float(damage[-1].max()) > 0.5
    assert float(sig[-1, 1]) < float(sig[:, 1].max())
