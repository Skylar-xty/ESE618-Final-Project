"""Discrete-time control-affine systems  x+ = f0(x) + g u  with a scalar input, and LQR synthesis.

Every system exposes
    n            state dimension
    g_vec        the (constant) input direction g, shape (n,)
    f0(X)        drift for a batch X (N, n) -> (N, n)
    step(X, U)   f0(X) + U g             -> (N, n)
    jac_f0(X)    d f0 / dx               -> (N, n, n)
    linearize()  (A, B) at the origin
    L_g          ||g||_2
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are


def dlqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Infinite-horizon discrete LQR.

    Returns the gain K (so that u = -K x) and the Riccati solution P. P satisfies
    (A - BK)^T P (A - BK) = P - Q - K^T R K, so P is a contraction metric for the
    linear closed loop with 1 - 2*lambda = ||P^{1/2} (A - BK) P^{-1/2}||_2^2.
    """
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


def closed_loop_jacobian(system, X: np.ndarray, grad_pi: np.ndarray) -> np.ndarray:
    """d/dx [f0(x) + g pi(x)] = jac_f0(x) + g grad_pi(x)^T for a batch; grad_pi has shape (N, n)."""
    return system.jac_f0(X) + system.g_vec[None, :, None] * grad_pi[:, None, :]


@dataclass
class LinearSystem:
    A: np.ndarray
    B: np.ndarray  # (n, 1)

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def g_vec(self) -> np.ndarray:
        return self.B[:, 0]

    @property
    def L_g(self) -> float:
        return float(np.linalg.norm(self.B, 2))

    def f0(self, X: np.ndarray) -> np.ndarray:
        return X @ self.A.T

    def step(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return self.f0(X) + U[:, None] * self.g_vec[None, :]

    def jac_f0(self, X: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.A, (X.shape[0], self.n, self.n))

    def linearize(self) -> tuple[np.ndarray, np.ndarray]:
        return self.A, self.B


def double_integrator(dt: float) -> LinearSystem:
    """x = (position, velocity), u = acceleration, exact zero-order-hold discretisation."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt**2], [dt]])
    return LinearSystem(A, B)


@dataclass
class Pendulum:
    """Euler-discretised pendulum about the upright equilibrium theta = 0.

        theta+ = theta + dt * omega
        omega+ = omega + dt * ((grav / l) sin(theta) - b * omega) + dt / (m l^2) * u

    x = (theta, omega), u = torque. Control affine with constant g = (0, dt / (m l^2)).
    """

    dt: float = 0.02
    m: float = 1.0
    l: float = 1.0
    grav: float = 9.81
    b: float = 0.1

    n: int = 2

    @property
    def g_vec(self) -> np.ndarray:
        return np.array([0.0, self.dt / (self.m * self.l**2)])

    @property
    def L_g(self) -> float:
        return float(np.linalg.norm(self.g_vec))

    def f0(self, X: np.ndarray) -> np.ndarray:
        th, om = X[:, 0], X[:, 1]
        return np.stack([th + self.dt * om,
                         om + self.dt * ((self.grav / self.l) * np.sin(th) - self.b * om)], axis=1)

    def step(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return self.f0(X) + U[:, None] * self.g_vec[None, :]

    def jac_f0(self, X: np.ndarray) -> np.ndarray:
        J = np.zeros((X.shape[0], 2, 2))
        J[:, 0, 0] = 1.0
        J[:, 0, 1] = self.dt
        J[:, 1, 0] = self.dt * (self.grav / self.l) * np.cos(X[:, 0])
        J[:, 1, 1] = 1.0 - self.dt * self.b
        return J

    def linearize(self) -> tuple[np.ndarray, np.ndarray]:
        return self.jac_f0(np.zeros((1, 2)))[0], self.g_vec[:, None]
