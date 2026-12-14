"""Planar vehicle (double integrator in the plane) with a two-dimensional input: system, policies, rollouts,
constant contraction metrics, the barrier filter for a vector input, and the certificate of one round.

State x = (p_x, p_y, v_x, v_y), input u = (a_x, a_y), exact zero-order-hold discretisation

    p+ = p + dt v + dt^2/2 u,      v+ = v + dt u,          i.e.  x+ = A x + B u,   g = B constant (4 x 2).

The rest of the toolkit assumes a scalar input (scpi.systems, scpi.rollout, scpi.shield); what is dimension-free
there is reused as is: PolyFeatures / learn_barrier_lp, Box, ContractionMetric.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from scpi.barrier_learning import PolyFeatures, learn_barrier_lp
from scpi.certificates import ContractionMetric
from scpi.regions import Box


# ------------------------------------------------------------------------------ system ----

@dataclass
class PlanarVehicle:
    dt: float = 0.05
    n: int = 4
    m: int = 2
    A: np.ndarray = field(init=False)
    B: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        I2, Z2 = np.eye(2), np.zeros((2, 2))
        self.A = np.block([[I2, self.dt * I2], [Z2, I2]])
        self.B = np.vstack([0.5 * self.dt**2 * I2, self.dt * I2])

    @property
    def L_g(self) -> float:
        return float(np.linalg.norm(self.B, 2))

    def step(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        """X (N, 4), U (N, 2) -> (N, 4)."""
        return X @ self.A.T + U @ self.B.T


def pd_gain(kp: float, kd: float) -> np.ndarray:
    """K (2, 4) of the isotropic law u = -kp (p - p_goal) - kd v."""
    return np.hstack([kp * np.eye(2), kd * np.eye(2)])


def gain_policy(K: np.ndarray, goal: np.ndarray):
    """u = -K (x - goal), goal = (p_goal, 0)."""
    def pi(X: np.ndarray) -> np.ndarray:
        return -(X - goal) @ K.T
    return pi


def clipped(pi, u_max: float):
    def pic(X: np.ndarray) -> np.ndarray:
        return np.clip(pi(X), -u_max, u_max)
    return pic


def rollout_vec(system: PlanarVehicle, policy, X0: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    """X (T+1, N, n) and U (T, N, m) of x+ = A x + B policy(x)."""
    N = X0.shape[0]
    X = np.empty((T + 1, N, system.n))
    U = np.empty((T, N, system.m))
    X[0] = X0
    for t in range(T):
        U[t] = policy(X[t])
        X[t + 1] = system.step(X[t], U[t])
    return X, U


# ------------------------------------------------------------------------------ obstacle ----

@dataclass
class Disc:
    """Unsafe set {x : ||p - center|| < radius}, any velocity."""
    center: np.ndarray
    radius: float

    def clearance(self, X: np.ndarray) -> np.ndarray:
        """Signed distance of the position to the disc (negative inside); any leading shape."""
        return np.linalg.norm(X[..., :2] - self.center, axis=-1) - self.radius

    def random_states(self, rng: np.random.Generator, vel_lo: np.ndarray, vel_hi: np.ndarray, n: int) -> np.ndarray:
        """n states with the position uniform in the disc and the velocity uniform in [vel_lo, vel_hi]."""
        r, a = self.radius * np.sqrt(rng.uniform(size=n)), rng.uniform(0.0, 2.0 * np.pi, size=n)
        pos = self.center + np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
        return np.hstack([pos, rng.uniform(vel_lo, vel_hi, size=(n, 2))])

    def samples(self, vel_lo: np.ndarray, vel_hi: np.ndarray, n_r: int = 6, n_ang: int = 24, n_vel: int = 13) -> np.ndarray:
        """States with the position in the closed disc and the velocity on a grid of [vel_lo, vel_hi]."""
        rs = np.linspace(0.0, 1.0, n_r) * self.radius
        ang = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
        pos = np.array([[0.0, 0.0]] + [[r * np.cos(a), r * np.sin(a)] for r in rs[1:] for a in ang]) + self.center
        vx, vy = np.linspace(vel_lo[0], vel_hi[0], n_vel), np.linspace(vel_lo[1], vel_hi[1], n_vel)
        vel = np.stack(np.meshgrid(vx, vy, indexing="ij"), axis=-1).reshape(-1, 2)
        return np.hstack([np.repeat(pos, len(vel), axis=0), np.tile(vel, (len(pos), 1))])


# ------------------------------------------------------------------------------ metric ----

def lyapunov_metric(A_cl: np.ndarray, beta: float) -> np.ndarray:
    """P with A_cl^T P A_cl = beta^2 (P - I) <= beta^2 P; needs spectral radius(A_cl) < beta."""
    return solve_discrete_lyapunov((A_cl / beta).T, np.eye(A_cl.shape[0]))


def candidate_metrics(A_cl: np.ndarray, n_beta: int = 24) -> list[ContractionMetric]:
    """Constant metrics for a linear loop: Lyapunov solutions over a ladder of target rates beta."""
    spec = float(np.abs(np.linalg.eigvals(A_cl)).max())
    if spec >= 1.0:
        return []
    out = []
    for frac in np.linspace(0.02, 0.9, n_beta):                      # beta between the spectral radius and 1
        beta = spec + frac * (1.0 - spec)
        try:
            out.append(ContractionMetric.from_linear(A_cl, lyapunov_metric(A_cl, beta)))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return out


# ------------------------------------------------------------------------------ filter ----

class VectorBarrierFilter:
    """Barrier filter for a vector input: the input closest to the nominal one that keeps
    h(f(x, u)) >= (1 - alpha) h(x), with the constraint linearised at the (box-clipped) nominal input.

    The nominal input is tested against the exact constraint first and kept when it passes, so the filter is
    silent exactly when G^+(x) >= 0 and the nominal input lies in the box. Otherwise the linearised constraint
    a^T (u - u_nom) >= -val is a half-space and the projection is u_nom + a (-val) / ||a||^2, clipped to the box.
    """

    def __init__(self, policy, barrier, system: PlanarVehicle, u_max: float) -> None:
        self.policy, self.barrier, self.system, self.u_max = policy, barrier, system, float(u_max)
        self.n_steps = self.n_active = self.n_active_G = self.n_infeasible = 0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        u_nom = self.policy(X)
        u_box = np.clip(u_nom, -self.u_max, self.u_max)
        Xn = self.system.step(X, u_box)
        val = self.barrier.h(Xn) - (1.0 - self.barrier.alpha) * self.barrier.h(X)
        need = val < 0
        u = u_box.copy()
        infeasible = np.zeros(X.shape[0], dtype=bool)
        if need.any():
            a = self.barrier.grad_h(Xn[need]) @ self.system.B          # (M, 2): d h(f(x, u)) / du at u_box
            a2 = np.einsum("ij,ij->i", a, a)
            ok = a2 > 1e-14
            step = np.zeros_like(a)
            step[ok] = a[ok] * (-val[need][ok] / a2[ok])[:, None]
            u_fix = np.clip(u_box[need] + step, -self.u_max, self.u_max)
            lin = val[need] + np.einsum("ij,ij->i", a, u_fix - u_box[need])
            infeasible[need] = (~ok) | (lin < -1e-9)
            u[need] = u_fix
        self.n_steps += X.shape[0]
        self.n_active += int(np.any(u != u_nom, axis=1).sum())
        self.n_active_G += int(need.sum())                              # activity not explained by the input box
        self.n_infeasible += int(infeasible.sum())
        return u

    @property
    def active_rate(self) -> float:
        return self.n_active / max(self.n_steps, 1)

    @property
    def active_G_rate(self) -> float:
        return self.n_active_G / max(self.n_steps, 1)

    @property
    def infeasible_rate(self) -> float:
        return self.n_infeasible / max(self.n_steps, 1)


# ------------------------------------------------------------------------------ certificate ----

@dataclass
class VehicleCert:
    """Certificate of the linear loop u = -K (x - goal) on its data: barrier, constant metric, region, radius."""
    K: np.ndarray
    barrier: object
    metric: ContractionMetric
    X: Box                      # verification region: padded bounding box of the data
    tau: float                  # barrier margin along the nominal data trajectories
    tau_lp: float               # common margin of the LP (transitions, unsafe samples, initial states)
    L_h: float
    L_G_M: float
    g_M: float
    clear_P: float
    r_dual: float
    r_tube: float
    r_k: float
    h_unsafe_max: float         # max of h over a dense sample of the unsafe set inside X (must be < 0)
    lp_time: float


def certify_linear(system: PlanarVehicle, K: np.ndarray, goal: np.ndarray, X_nom: np.ndarray, obstacle: Disc,
                   alpha: float, degree: int, pad, grad_bound: float, n_grid_lp: int = 6, n_grid: int = 9,
                   stride: int = 2) -> tuple[VehicleCert | None, str]:
    """Learn the barrier by the margin LP on the nominal trajectories X_nom (T+1, N, 4) of u = -K (x - goal),
    pick the constant Lyapunov metric that maximises the radius, and return the certificate; (None, why) on failure.

    Radius (constant metric, P-norm geometry, deterministic form of Theorem 1):
        r_dual = tau / (L_h L_g + L_G^M g_M / (1 - rho)),   r_tube = clear_P (1 - rho) / g_M,   r_k = min of the two,
    with L_h = sup ||grad h||, L_G^M = sup ||P^{-1/2} grad G||, g_M = ||P^{1/2} B||, the suprema over a grid of X and
    the data, and clear_P the P-distance from the data box to the boundary of X.
    """
    import time

    T = X_nom.shape[0] - 1
    A_cl = system.A - system.B @ K
    offset = system.B @ K @ goal                                       # F(x) = A_cl x + offset
    if obstacle.clearance(X_nom).min() <= 0:
        return None, "nominal trajectories enter the obstacle"
    Xbox = Box.bounding(X_nom).pad(pad)
    feats = PolyFeatures(degree, center=Xbox.center, scale=Xbox.half)
    X_u = obstacle.samples(Xbox.lo[2:], Xbox.hi[2:])
    Xt, Xn = X_nom[0:T:stride].reshape(-1, 4), X_nom[1:T + 1:stride].reshape(-1, 4)
    t0 = time.perf_counter()
    try:
        barrier, info = learn_barrier_lp(feats, alpha, Xt, Xn, X_u, X_nom[0], Xbox.grid(n_grid_lp), grad_bound)
    except RuntimeError as e:
        return None, f"barrier LP failed ({e})"
    lp_time = time.perf_counter() - t0
    if info["tau"] <= 0:
        return None, f"barrier LP margin {info['tau']:.3g} <= 0"
    tau = float(barrier.cond(X_nom[:-1], X_nom[1:]).min())
    if tau <= 0:
        return None, f"margin along the nominal trajectories {tau:.3g} <= 0"
    # h < 0 on the unsafe set is imposed on a grid of it; verify on an independent random sample of the set in X
    X_check = obstacle.random_states(np.random.default_rng(12345), Xbox.lo[2:], Xbox.hi[2:], 40000)
    h_unsafe_max = float(barrier.h(X_check).max())
    if h_unsafe_max >= 0:
        return None, f"barrier is not negative on the unsafe set inside X (max h = {h_unsafe_max:+.3g})"

    Xs = np.vstack([Xbox.grid(n_grid), X_nom[::4].reshape(-1, 4)])    # where the suprema are taken
    gh = barrier.grad_h(Xs)
    gradG = barrier.grad_h(Xs @ A_cl.T + offset) @ A_cl - (1.0 - alpha) * gh
    L_h = float(np.linalg.norm(gh, axis=1).max())
    pad = np.broadcast_to(np.asarray(pad, float), (4,))

    best = None
    for metric in candidate_metrics(A_cl):
        L_G_M = float(metric.dual_norm(gradG, Xs).max())
        g_M = float(np.linalg.norm(metric.P_half @ system.B, 2))
        clear_P = float((pad / np.sqrt(np.diag(np.linalg.inv(metric.P)))).min())
        r_dual = tau / (L_h * system.L_g + L_G_M * g_M / (1.0 - metric.rho))
        r_tube = clear_P * (1.0 - metric.rho) / g_M
        r_k = min(r_dual, r_tube)
        if best is None or r_k > best.r_k:
            best = VehicleCert(K=K, barrier=barrier, metric=metric, X=Xbox, tau=tau, tau_lp=info["tau"], L_h=L_h,
                               L_G_M=L_G_M, g_M=g_M, clear_P=clear_P, r_dual=r_dual, r_tube=r_tube, r_k=r_k,
                               h_unsafe_max=h_unsafe_max, lp_time=lp_time)
    if best is None:
        return None, "the loop is not contracting (spectral radius >= 1)"
    return best, "ok"
