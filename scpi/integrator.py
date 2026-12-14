"""Planar single integrator (the navigation task of CBF-RL, Yang et al. 2025, arXiv 2510.14959): system, a velocity
field policy with learnable kernels, the analytic disc barrier, the exact discrete-time barrier filter, the CBF
penalty of CBF-RL, and the certificate of one round.

    q+ = q + dt u,          f0(q) = q,   g = dt I  (constant),   L_g = dt.

Policy (the input is the commanded velocity):

    u(q) = -A (q - goal) + s(q) sum_k w_k phi_k(q),       A = kp Rot(theta),
    phi_k(q) = exp(-||q - c_k||^2 / (2 l^2)),              s(q) = ||q - goal||^2 / (||q - goal||^2 + d0^2).

The first term is a fixed spiral attractor: a linear field whose trajectories curve around the obstacle on one side
(a conservative detour) and whose loop contracts uniformly, at the rate |1 - dt kp e^{i theta}|. The kernels are
learned. Nothing in the policy class knows about the obstacle, so the learned part can drive the robot into it: the
class is not safe by construction. (An avoidance field that splits the flow around the obstacle, such as the
modulated field of scpi.modulation, expands ahead of the obstacle and leaves a radius two orders of magnitude
smaller.) A change of the weights is an additive policy update, linear in the weights,

    Delta_dW(q) = s(q) sum_k dW_k phi_k(q).

Barrier: h(q) = ||q - c|| - R (signed distance, as in CBF-RL), |grad h| = 1. Filter: the input closest to the proposed
one with h(q + dt u) >= (1 - alpha) h(q). For a disc this constraint is the outside of a ball in u, and the projection
is radial, in closed form and exact; it is the discrete-time counterpart of CBF-RL's closed-form continuous-time
filter (the two agree to first order in dt, and h is convex, so the continuous-time filter implies this one).

Certificate of one round (certify_field): the barrier is given, so only its margin along the data is measured; the
contraction metric is the flow metric of scpi.modulation, M(q) = sum_j beta^{-2j} Phi_j(q)^T Phi_j(q), written here
for any state dimension. All suprema are sample maxima over the data and a tube of radius eta around them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_discrete_lyapunov


# ------------------------------------------------------------------------------ system ----

@dataclass
class SingleIntegrator:
    dt: float = 0.05
    n: int = 2
    m: int = 2

    @property
    def L_g(self) -> float:
        return self.dt

    def step(self, Q: np.ndarray, U: np.ndarray) -> np.ndarray:
        return Q + self.dt * U


# ------------------------------------------------------------------------------ barrier and filter ----

@dataclass
class DiscBarrier:
    """h(q) = ||q - center|| - radius. Unsafe set {h < 0}: the open disc. Same interface as a learned barrier."""
    center: np.ndarray
    radius: float
    alpha: float
    L_h: float = 1.0

    def h(self, Q: np.ndarray) -> np.ndarray:
        return np.linalg.norm(Q - self.center, axis=-1) - self.radius

    def grad_h(self, Q: np.ndarray) -> np.ndarray:
        d = Q - self.center
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)

    def cond(self, Q: np.ndarray, Q_next: np.ndarray) -> np.ndarray:
        return self.h(Q_next) - (1.0 - self.alpha) * self.h(Q)


def safe_input(barrier: DiscBarrier, dt: float, Q: np.ndarray, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact solution of  min ||u' - u||  s.t.  h(q + dt u') >= (1 - alpha) h(q).

    Returns (U_safe, G) with G = h(q + dt u) - (1 - alpha) h(q) at the PROPOSED input: the filter is silent exactly
    where G >= 0, and there U_safe is U bit for bit."""
    Qn = Q + dt * U
    d = Qn - barrier.center
    dist = np.linalg.norm(d, axis=-1)
    target = barrier.radius + (1.0 - barrier.alpha) * barrier.h(Q)        # required distance of q+ from the centre
    G = dist - target
    need = G < 0
    U_safe = U.copy()
    if need.any():
        dn, nn = d[need], dist[need]
        back = Q[need] - barrier.center                                    # direction used if q+ is the centre itself
        back /= np.maximum(np.linalg.norm(back, axis=-1, keepdims=True), 1e-12)
        unit = np.where(nn[:, None] > 1e-9, dn / np.maximum(nn, 1e-9)[:, None], back)
        U_safe[need] = (barrier.center + np.maximum(target[need], 0.0)[:, None] * unit - Q[need]) / dt
    return U_safe, G


def cbf_penalty(dt: float, U: np.ndarray, U_safe: np.ndarray, G: np.ndarray, sigma: float) -> np.ndarray:
    """Minus the barrier reward of CBF-RL, per step:  max(-G / dt, 0) + 1 - exp(-||u - u_safe||^2 / sigma^2).
    G / dt is the discrete-time counterpart of grad h . u + alpha h. Zero exactly where the filter is silent."""
    gap2 = ((U - U_safe) ** 2).sum(axis=-1)
    return np.maximum(-G / dt, 0.0) + 1.0 - np.exp(-gap2 / sigma**2)


# ------------------------------------------------------------------------------ policy ----

@dataclass
class FieldPolicy:
    goal: np.ndarray                 # (2,)
    kp: float                        # spiral attractor -kp Rot(theta) (q - goal)
    theta: float                     # its rotation angle (rad); 0 is the straight attractor
    centers: np.ndarray             # (K, 2) kernel centres
    width: float                     # kernel length scale
    W: np.ndarray                    # (K, 2) kernel weights: the learned parameters
    d0: float = 0.5                  # the kernels are switched off within about d0 of the goal

    def with_weights(self, W: np.ndarray) -> "FieldPolicy":
        return replace(self, W=np.asarray(W, float).copy())

    def _kernels(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """phi_k(q) (N, K), s(q) (N,), and ||q - goal||^2 (N,)."""
        C = self.centers
        d2 = (Q * Q).sum(axis=1)[:, None] - 2.0 * (Q @ C.T) + (C * C).sum(axis=1)[None, :]
        e = Q - self.goal
        e2 = (e * e).sum(axis=1)
        return np.exp(-d2 / (2.0 * self.width**2)), e2 / (e2 + self.d0**2), e2

    def features(self, Q: np.ndarray) -> np.ndarray:
        """s(q) phi_k(q), shape (N, K)."""
        phi, s, _ = self._kernels(Q)
        return phi * s[:, None]

    @property
    def A(self) -> np.ndarray:
        c, s = np.cos(self.theta), np.sin(self.theta)
        return self.kp * np.array([[c, -s], [s, c]])

    def base(self, Q: np.ndarray) -> np.ndarray:
        """The fixed spiral attractor -A (q - goal)."""
        return -(Q - self.goal) @ self.A.T

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        return self.base(Q) + self.features(Q) @ self.W

    def delta(self, Q: np.ndarray, dW: np.ndarray) -> np.ndarray:
        """The policy change caused by the weight change dW, at the points Q: (N, 2). Linear in dW."""
        return self.features(Q) @ dW

    def value_and_jac(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """u(q) (N, 2) and Du/Dq (N, 2, 2), in closed form:
        grad (s phi_k) = phi_k grad s - s phi_k (q - c_k) / l^2,   grad s = 2 d0^2 (q - goal) / (||q - goal||^2 + d0^2)^2."""
        phi, s, e2 = self._kernels(Q)
        F = phi * s[:, None]                                               # (N, K)
        FW = F @ self.W                                                    # (N, 2): sum_k F_k w_k
        u = self.base(Q) + FW
        grad_s = (2.0 * self.d0**2 / (e2 + self.d0**2) ** 2)[:, None] * (Q - self.goal)       # (N, 2)
        # sum_k w_k (grad F_k)^T  =  (phi W) grad_s^T  -  [ FW q^T - (F (W_k c_k^T)) ] / l^2
        WC = (self.W[:, :, None] * self.centers[:, None, :]).reshape(len(self.W), 4)
        outer_c = (F @ WC).reshape(-1, 2, 2)                                                    # sum_k F_k w_k c_k^T
        Du = ((phi @ self.W)[:, :, None] * grad_s[:, None, :]
              - (FW[:, :, None] * Q[:, None, :] - outer_c) / self.width**2)
        return u, Du - self.A[None]

    def jac(self, Q: np.ndarray) -> np.ndarray:
        """Du/Dq, shape (N, 2, 2)."""
        return self.value_and_jac(Q)[1]

    def jac_fd(self, Q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Du/Dq by central differences (a check of `jac`)."""
        out = np.empty((Q.shape[0], 2, 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = eps
            out[:, :, j] = (self(Q + e) - self(Q - e)) / (2.0 * eps)
        return out


class WeightBatch:
    """Several weight matrices deployed at once: the state batch is P blocks of N states, block i under Ws[i]."""

    def __init__(self, pol: FieldPolicy, Ws: np.ndarray) -> None:
        self.pol, self.Ws = pol, Ws                                        # Ws (P, K, 2)

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        F = self.pol.features(Q).reshape(len(self.Ws), -1, self.Ws.shape[1])
        return self.pol.base(Q) + (F @ self.Ws).reshape(-1, 2)


def sup_delta(pol: FieldPolicy, dW: np.ndarray, Q_grid: np.ndarray) -> float:
    """sup over the grid of ||Delta_dW||."""
    return float(np.linalg.norm(pol.delta(Q_grid, dW), axis=1).max())


# ------------------------------------------------------------------------------ rollouts ----

def rollout(system: SingleIntegrator, policy, Q0: np.ndarray, T: int, barrier: DiscBarrier | None = None,
            shield: bool = False) -> dict:
    """Y (T+1, N, 2); U the applied inputs (T, N, 2); with a barrier also Up (proposed inputs), G (T, N) the barrier
    condition of the proposed input, and Us (the filter's output). shield=True applies the filter's output."""
    N = Q0.shape[0]
    Y, U = np.empty((T + 1, N, 2)), np.empty((T, N, 2))
    out = dict(Y=Y, U=U)
    if barrier is not None:
        out.update(Up=np.empty((T, N, 2)), Us=np.empty((T, N, 2)), G=np.empty((T, N)))
    Y[0] = Q0
    for t in range(T):
        u = policy(Y[t])
        if barrier is not None:
            us, G = safe_input(barrier, system.dt, Y[t], u)
            out["Up"][t], out["Us"][t], out["G"][t] = u, us, G
            if shield:
                u = us
        U[t] = u
        Y[t + 1] = system.step(Y[t], u)
    return out


def rollout_jac(system: SingleIntegrator, policy: FieldPolicy, Q0: np.ndarray, H: int):
    """X (H+1, N, 2) and the closed-loop Jacobians J (H, N, 2, 2) = I + dt Du/Dq of the unfiltered loop."""
    N = Q0.shape[0]
    X, J = np.empty((H + 1, N, 2)), np.empty((H, N, 2, 2))
    X[0] = Q0
    I2 = np.eye(2)
    for t in range(H):
        u, Du = policy.value_and_jac(X[t])
        J[t] = I2[None] + system.dt * Du
        X[t + 1] = system.step(X[t], u)
    return X, J


# ------------------------------------------------------------------------------ flow metric ----

def flow_metric(J: np.ndarray, M_ends: np.ndarray, betas: np.ndarray, keep: int | None = None) -> np.ndarray:
    """Backward recursion M_t = I + beta^{-2} J_t^T M_{t+1} J_t along rollouts, M_H = M_end, for a ladder of rates
    at once; any state dimension. J (H, N, n, n), M_ends (B, n, n), betas (B,); returns M at the times 0 .. keep-1
    (all H times if None), shape (B, keep, N, n, n).
    The result satisfies J^T M(F(x)) J = beta^2 (M(x) - I), hence contraction at beta sqrt(1 - 1/lam_max M), M >= I."""
    H, N, n = J.shape[:3]
    B = len(betas)
    keep = H if keep is None else min(keep, H)
    out = np.empty((B, keep, N, n, n))
    M = np.broadcast_to(np.asarray(M_ends)[:, None], (B, N, n, n)).copy()
    if n == 2:                               # written out: batched 2 x 2 products are slow through matmul
        ib2 = (1.0 / np.asarray(betas, float) ** 2)[:, None]
        a, b, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 1]                 # symmetric M = [[a, b], [b, d]], (B, N)
        for t in range(H - 1, -1, -1):
            j11, j12, j21, j22 = J[t, :, 0, 0], J[t, :, 0, 1], J[t, :, 1, 0], J[t, :, 1, 1]
            p1, p2 = a * j11 + b * j21, b * j11 + d * j21                  # first column of M J
            q1, q2 = a * j12 + b * j22, b * j12 + d * j22                  # second column of M J
            a, b, d = (1.0 + (j11 * p1 + j21 * p2) * ib2, (j11 * q1 + j21 * q2) * ib2,
                       1.0 + (j12 * q1 + j22 * q2) * ib2)
            if t < keep:
                out[:, t, :, 0, 0], out[:, t, :, 0, 1], out[:, t, :, 1, 0], out[:, t, :, 1, 1] = a, b, b, d
        return out
    In, ib2 = np.eye(n), (1.0 / np.asarray(betas, float) ** 2)[:, None, None, None]
    for t in range(H - 1, -1, -1):
        Jt = J[t][None]
        M = In + (np.swapaxes(Jt, -1, -2) @ M @ Jt) * ib2
        if t < keep:
            out[:, t] = M
    return out


# ------------------------------------------------------------------------------ certificate ----

@dataclass
class FieldCert:
    """Certificate of the loop q+ = q + dt u(q) on its data: barrier margin, flow metric constants, radius."""
    policy: FieldPolicy
    barrier: DiscBarrier
    beta: float
    eta: float                  # Euclidean radius of the tube around the data on which the suprema are sampled
    rho: float
    m_hi: float                 # sup lam_max(M); the metric satisfies M >= I
    tau: float                  # min of G over the nominal data
    L_h: float
    L_G_M: float
    g_M: float
    r_dual: float
    r_tube: float
    r_k: float
    end_dist: float             # largest distance to the goal at the end of the rollouts (closure of the metric)
    time: float
    binding: str = ""

    @property
    def tube(self) -> float:
        """Euclidean deviation bound per unit of ||Delta||: g_M / (1 - rho)  (M >= I)."""
        return self.g_M / (1.0 - self.rho)


def _tube_starts(rng: np.random.Generator, X_nom: np.ndarray, eta: float, n: int) -> np.ndarray:
    """n states within eta of the data: a data state (uniform over time and trajectory) plus a vector of norm eta
    (half of them) or uniform in the disc of radius eta (the other half)."""
    T1, N = X_nom.shape[:2]
    base = X_nom[rng.integers(0, T1, size=n), rng.integers(0, N, size=n)]
    v = rng.normal(size=(n, 2))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rad = np.where(np.arange(n) % 2 == 0, 1.0, np.sqrt(rng.uniform(size=n)))
    return base + eta * rad[:, None] * v


def certify_field(system: SingleIntegrator, policy: FieldPolicy, barrier: DiscBarrier, X_nom: np.ndarray,
                  J_nom: np.ndarray, etas, rng: np.random.Generator, n_tube: int = 800, tube_keep: int = 6,
                  n_beta: int = 5) -> tuple[FieldCert | None, str]:
    """X_nom (T+1, N, 2), J_nom (T, N, 2, 2): unfiltered rollouts of the policy from the start region.

    Radius (Theorem 1, deterministic form, state-dependent metric with M >= I):
        r_dual = tau / (L_h L_g + L_G^M g_M / (1 - rho)),     r_tube = eta (1 - rho) / g_M,     r_k = min,
    L_h = 1 (signed distance), L_G^M = sup ||M^{-1/2} grad G||, g_M = dt sup sqrt(lam_max M),
    rho = beta sqrt(1 - 1 / sup lam_max M). The best pair (eta, beta) of the two ladders is returned.
    """
    t0 = time.perf_counter()
    T, dt, alpha = X_nom.shape[0] - 1, system.dt, barrier.alpha
    if barrier.h(X_nom).min() <= 0:
        return None, "nominal trajectories enter the obstacle"
    tau = float(barrier.cond(X_nom[:-1], X_nom[1:]).min())
    if tau <= 0:
        return None, f"barrier margin along the nominal trajectories {tau:.3g} <= 0"
    A_g = np.eye(2) + dt * policy.jac(policy.goal[None])[0]
    spec = float(np.abs(np.linalg.eigvals(A_g)).max())
    if spec >= 1.0:
        return None, "the linearisation at the goal is not stable"
    betas = spec + np.linspace(0.15, 0.9, n_beta) * (1.0 - spec)
    M_ends = np.array([solve_discrete_lyapunov((A_g / b).T, np.eye(2)) for b in betas])

    def grad_G(X: np.ndarray, Xnext: np.ndarray, J: np.ndarray) -> np.ndarray:
        return np.einsum("nj,nji->ni", barrier.grad_h(Xnext), J) - (1.0 - alpha) * barrier.grad_h(X)

    gG_d = grad_G(X_nom[:-1].reshape(-1, 2), X_nom[1:].reshape(-1, 2), J_nom.reshape(-1, 2, 2))
    M_data = flow_metric(J_nom, M_ends, betas).reshape(len(betas), -1, 2, 2)

    best, why = None, "no flow metric is finite"
    for eta in np.atleast_1d(etas):
        X_tb, J_tb = rollout_jac(system, policy, _tube_starts(rng, X_nom, float(eta), n_tube), T)
        if not np.isfinite(X_tb).all():
            why = f"divergence in the tube of radius {eta:g}"
            continue
        end_dist = float(max(np.linalg.norm(X_nom[-1] - policy.goal, axis=1).max(),
                             np.linalg.norm(X_tb[-1] - policy.goal, axis=1).max()))
        gG = np.vstack([gG_d, grad_G(X_tb[:tube_keep].reshape(-1, 2), X_tb[1:tube_keep + 1].reshape(-1, 2),
                                     J_tb[:tube_keep].reshape(-1, 2, 2))])
        M_tube = flow_metric(J_tb, M_ends, betas, keep=tube_keep).reshape(len(betas), -1, 2, 2)
        for beta, Md, Mt in zip(betas, M_data, M_tube):
            Ms = np.vstack([Md, Mt])
            if not np.isfinite(Ms).all():
                continue
            a, b, d = Ms[:, 0, 0], Ms[:, 0, 1], Ms[:, 1, 1]                # 2 x 2 symmetric: closed forms
            m_hi = float((0.5 * (a + d) + np.sqrt(0.25 * (a - d) ** 2 + b * b)).max())
            if not m_hi < 1e12:                                            # the flow expands without bound somewhere
                continue
            rho = float(beta * np.sqrt(1.0 - 1.0 / m_hi))
            g_M = dt * float(np.sqrt(m_hi))
            quad = (d * gG[:, 0] ** 2 - 2.0 * b * gG[:, 0] * gG[:, 1] + a * gG[:, 1] ** 2) / (a * d - b * b)
            L_G_M = float(np.sqrt(quad.max()))                             # sup of grad G^T M^{-1} grad G
            r_dual = tau / (barrier.L_h * system.L_g + L_G_M * g_M / (1.0 - rho))
            r_tube = float(eta) * (1.0 - rho) / g_M
            r_k = min(r_dual, r_tube)
            if best is None or r_k > best.r_k:
                best = FieldCert(policy=policy, barrier=barrier, beta=float(beta), eta=float(eta), rho=rho, m_hi=m_hi,
                                 tau=tau, L_h=barrier.L_h, L_G_M=L_G_M, g_M=g_M, r_dual=r_dual, r_tube=r_tube,
                                 r_k=r_k, end_dist=end_dist, time=0.0,
                                 binding="margin" if r_dual <= r_tube else "tube")
    if best is None:
        return None, why
    best.time = time.perf_counter() - t0
    return best, "ok"
