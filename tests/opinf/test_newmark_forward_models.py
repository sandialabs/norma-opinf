import numpy as np
import pytest

from normaopinf.opinf.models import CubicOpInfRom, LinearOpInfRom, QuadraticOpInfRom


def manufactured_problem(order, n_steps=40, dt=0.01, r=3):
    """A trajectory that satisfies the Newmark scheme exactly, with its inputs.

    The displacements are prescribed. Velocities and accelerations follow from the
    Newmark formulas (beta = 1/4, gamma = 1/2), and the inputs from the equation of
    motion with B = I. The starting velocity and acceleration are not zero.
    """
    rng = np.random.default_rng(0)
    A = -np.diag([1.0, 4.0, 9.0]) - 0.1 * np.ones((r, r))
    H = 0.05 * rng.standard_normal((r, r**2)) if order >= 2 else np.zeros((r, r**2))
    G = 0.05 * rng.standard_normal((r, r**3)) if order >= 3 else np.zeros((r, r**3))
    t = dt * np.arange(n_steps + 1)
    x = np.array([np.sin(3 * t + 0.3), 0.5 * np.cos(5 * t), t * np.sin(7 * t) + 0.2])
    v, a = np.zeros_like(x), np.zeros_like(x)
    v[:, 0] = [3 * np.cos(0.3), 0.0, 0.0]
    a[:, 0] = [-9 * np.sin(0.3), -12.5, 14.0]
    for n in range(n_steps):
        a[:, n + 1] = 4 / dt**2 * (x[:, n + 1] - x[:, n] - dt * v[:, n]) - a[:, n]
        v[:, n + 1] = v[:, n] + dt / 2 * (a[:, n] + a[:, n + 1])
    inputs = np.array(
        [a[:, n] - A @ y - H @ np.kron(y, y) - G @ np.kron(y, np.kron(y, y)) for n, y in enumerate(x.T)]
    ).T
    B = np.eye(r)
    rom = {
        1: lambda: LinearOpInfRom(A, B),
        2: lambda: QuadraticOpInfRom(A, B, H, None),
        3: lambda: CubicOpInfRom(A, B, H, G, None),
    }[order]()
    return rom, x, v, a, inputs, dt, n_steps


@pytest.mark.parametrize("order", [1, 2, 3])
def test_forward_model_reproduces_its_own_trajectory(order):
    rom, x, v, a, inputs, dt, n_steps = manufactured_problem(order)
    result = rom.advance_n_steps_newmark(x[:, 0], v[:, 0], a[:, 0], dt, n_steps, lambda step: inputs[:, step])
    # The Newton solver of the nonlinear models stops at a relative residual of 1e-7
    assert np.linalg.norm(result - x) / np.linalg.norm(x) < 1e-5
