"""Certificates (contraction metric, barrier) and the constants that enter the update radius.

Notation follows the proposal:
    metric condition   J^T M J <= (1 - 2 lambda) M        ->  rho = sqrt(1 - 2 lambda), gamma = sqrt(m_hi / m_lo)
    barrier condition  h(x+) - (1 - alpha) h(x) >= tau_h   ->  G(x) := h(f(x)) - (1 - alpha) h(x), L_G = Lip(G)
    policy update      pi_1 = pi_0 + Delta, ||Delta||_inf <= r, closed loop x+ = f(x) + g Delta(x), ||g|| <= L_g

A barrier object exposes h(X), grad_h(X), cond(X, X_next) and the attribute alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scpi.systems import closed_loop_jacobian


def _sym_sqrt(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (P^{1/2}, P^{-1/2}) for symmetric positive definite P."""
    w, V = np.linalg.eigh(P)
    if w.min() <= 0:
        raise ValueError("metric must be positive definite")
    return (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T


@dataclass
class ContractionMetric:
    """Constant metric M(x) = P certifying contraction of x+ = f(x) with rate rho in the P-norm.

    For a linear closed loop rho is exact and global. For a nonlinear closed loop a constant
    P is certified on a region by gridding its Jacobians (`from_jacobians`), which is the
    covering-style verification the proposal wants to replace with a learned, local M_k.
    """

    P: np.ndarray
    rho: float

    def __post_init__(self) -> None:
        w = np.linalg.eigvalsh(self.P)
        self.m_lo, self.m_hi = float(w.min()), float(w.max())
        self.gamma = float(np.sqrt(self.m_hi / self.m_lo))
        self.lam = 0.5 * (1.0 - self.rho**2)
        self.P_half, self.P_half_inv = _sym_sqrt(self.P)

    @classmethod
    def from_linear(cls, A_cl: np.ndarray, P: np.ndarray) -> "ContractionMetric":
        """Largest lambda with A_cl^T P A_cl <= (1 - 2 lambda) P, i.e. rho = ||P^{1/2} A_cl P^{-1/2}||_2."""
        return cls.from_jacobians(P, A_cl[None, :, :])

    @classmethod
    def from_jacobians(cls, P: np.ndarray, J: np.ndarray) -> "ContractionMetric":
        """rho = max over the batch J (M, n, n) of the P-induced norm; raises if the loop is not contracting."""
        P_half, P_half_inv = _sym_sqrt(P)
        rho = float(np.linalg.norm(P_half @ J @ P_half_inv, ord=2, axis=(-2, -1)).max())
        if rho >= 1.0:
            raise ValueError(f"closed loop is not contracting in P on the region (rho = {rho:.4f})")
        return cls(P=P, rho=rho)

    def norm(self, E: np.ndarray) -> np.ndarray:
        """P-norm sqrt(e^T P e) of the last axis of E."""
        return np.sqrt(np.einsum("...i,ij,...j->...", E, self.P, E))

    def induced_rate(self, J: np.ndarray) -> np.ndarray:
        """Contraction rate ||P^{1/2} J P^{-1/2}||_2 of Jacobian(s) J with shape (..., n, n)."""
        return np.linalg.norm(self.P_half @ J @ self.P_half_inv, ord=2, axis=(-2, -1))

    def rate(self, J: np.ndarray, X: np.ndarray, X_next: np.ndarray) -> np.ndarray:
        """Same interface as a state-dependent metric: rate of the step x -> x_next with Jacobian J."""
        return self.induced_rate(J)

    def dual_norm(self, V: np.ndarray, X: np.ndarray) -> np.ndarray:
        """||P^{-1/2} v|| for covectors V (N, n): the Lipschitz constant of a function in the P-geometry."""
        return np.linalg.norm(V @ self.P_half_inv, axis=-1)

    def input_norm(self, g: np.ndarray, X: np.ndarray) -> np.ndarray:
        """||P^{1/2} g|| at each state (constant here)."""
        return np.full(X.shape[0], float(np.linalg.norm(self.P_half @ g)))


def optimize_constant_metric(system, K: np.ndarray, Xg: np.ndarray, P0: np.ndarray,
                             max_iter: int = 2000) -> ContractionMetric:
    """Best constant metric for the closed loop u = -K x on the grid Xg.

    Nelder-Mead over P = L L^T (L lower triangular) maximising (1 - rho) / gamma, the factor that
    both the update radius and the deviation bound scale with. This is what a learned *constant*
    M_k could achieve at best; the Riccati P is only a valid starting point, usually a poor one.
    """
    from scipy.optimize import minimize

    n = P0.shape[0]
    J = closed_loop_jacobian(system, Xg, -np.broadcast_to(K[0], Xg.shape))
    il = np.tril_indices(n)
    diag = il[0] == il[1]

    def unpack(z: np.ndarray) -> np.ndarray:
        L = np.zeros((n, n))
        L[il] = np.where(diag, np.exp(z), z)
        return L @ L.T

    def score(z: np.ndarray) -> float:
        try:
            m = ContractionMetric.from_jacobians(unpack(z), J)
        except ValueError:
            return 1.0
        return -(1.0 - m.rho) / m.gamma

    L0 = np.linalg.cholesky(P0)
    z0 = np.where(diag, np.log(L0[il]), L0[il])
    res = minimize(score, z0, method="Nelder-Mead", options=dict(maxiter=max_iter, xatol=1e-7, fatol=1e-12))
    return ContractionMetric.from_jacobians(unpack(res.x), J)


@dataclass
class HalfspaceBarrier:
    """h(x) = x_wall - c^T x. Unsafe set X_u = {h < 0}; certified condition h(x+) >= (1 - alpha) h(x)."""

    c: np.ndarray
    x_wall: float
    alpha: float

    def __post_init__(self) -> None:
        self.c = np.asarray(self.c, dtype=float)
        self.L_h = float(np.linalg.norm(self.c))  # Lipschitz constant of h itself

    def h(self, X: np.ndarray) -> np.ndarray:
        return self.x_wall - X @ self.c

    def grad_h(self, X: np.ndarray) -> np.ndarray:
        return np.broadcast_to(-self.c, X.shape)

    def cond(self, X: np.ndarray, X_next: np.ndarray) -> np.ndarray:
        """Barrier-condition left-hand side G along transitions (x, x+). Valid for any closed loop."""
        return self.h(X_next) - (1.0 - self.alpha) * self.h(X)

    def L_G_linear(self, A_cl: np.ndarray) -> float:
        """Lipschitz constant of G_0(x) = h(A_cl x) - (1 - alpha) h(x) = alpha x_wall - c^T (A_cl - (1-alpha) I) x."""
        n = A_cl.shape[0]
        return float(np.linalg.norm((A_cl - (1.0 - self.alpha) * np.eye(n)).T @ self.c))


def grad_G0(barrier, system, K: np.ndarray, X: np.ndarray) -> np.ndarray:
    """grad of G_0(x) = h(f(x)) - (1 - alpha) h(x) for the closed loop u = -K x:
    J(x)^T grad h(f(x)) - (1 - alpha) grad h(x),  J = jac_f0 - g K.  Shape (N, n)."""
    Xn = system.step(X, -(X @ K.T)[:, 0])
    J = closed_loop_jacobian(system, X, -np.broadcast_to(K[0], X.shape))
    return np.einsum("nij,ni->nj", J, barrier.grad_h(Xn)) - (1.0 - barrier.alpha) * barrier.grad_h(X)


def numeric_barrier_constants(barrier, system, K: np.ndarray, Xg: np.ndarray) -> tuple[float, float]:
    """(L_h, L_G) as suprema over the grid Xg for the closed loop u = -K x."""
    L_h = float(np.linalg.norm(barrier.grad_h(Xg), axis=1).max())
    L_G = float(np.linalg.norm(grad_G0(barrier, system, K, Xg), axis=1).max())
    return L_h, L_G


# ---------------------------------------------------------------- constant chain of T1 ----

def bisect_radius(fails, r_lo: float, r_hi: float, n_iter: int = 16) -> float:
    """Largest r in [r_lo, r_hi] with not fails(r), assuming failure is monotone in r; geometric bisection.
    Returns 0 if fails(r_lo) and r_hi if not fails(r_hi) (the search is capped)."""
    if fails(r_lo):
        return 0.0
    if not fails(r_hi):
        return float(r_hi)
    lo, hi = float(r_lo), float(r_hi)
    for _ in range(n_iter):
        mid = float(np.sqrt(lo * hi))
        if fails(mid):
            hi = mid
        else:
            lo = mid
    return lo


def deviation_bound(r: float, rho: float, gamma: float, L_g: float) -> float:
    """sup_t ||y_t - x_t|| <= gamma L_g r / (1 - rho) for trajectories of pi_0 + Delta vs pi_0 (same xi)."""
    return gamma * L_g * r / (1.0 - rho)


def radius_proposal(tau_h: float, rho: float, gamma: float, L_G: float, L_g: float) -> float:
    """r_k as written in the proposal (Goal T1), reading its L_h as Lip(G)."""
    return tau_h * (1.0 - rho) / (2.0 * L_G * gamma * L_g)


def radius_tight(tau_h: float, rho: float, gamma: float, L_h: float, L_G: float, L_g: float) -> float:
    """Radius from the full chain  G_1(y_t) >= tau_h - L_h L_g r - L_G * gamma L_g r / (1 - rho) >= 0.

    Term 1: changing the policy at a fixed state moves h(f(x) + g Delta) by at most L_h L_g r.
    Term 2: the perturbed trajectory drifts from the certified one by at most the deviation bound.
    The proposal's r splits tau_h in half and keeps only term 2; it is valid iff L_h (1 - rho) <= L_G gamma.
    """
    return tau_h / (L_g * (L_h + L_G * gamma / (1.0 - rho)))


def cond_lower_bound(tau_h: float, r: float, rho: float, gamma: float, L_h: float, L_G: float, L_g: float) -> float:
    """Predicted lower bound on min_t G_1(y_t) along any pi_0 + Delta trajectory with ||Delta||_inf <= r."""
    return tau_h - L_h * L_g * r - L_G * deviation_bound(r, rho, gamma, L_g)
