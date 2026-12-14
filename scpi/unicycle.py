"""Unicycle lane keeping, the task of Yun, Li, Azizan 2026, "Provably Safe, Yet Scalable Reinforcement Learning"
(arXiv 2606.14536, code github.com/azizanlab/PS2-RL, ps2rl/envs/unicycle_env.py and the deployed configs.json):
task, tracking policy with a learned feedforward, a learned phase-dependent barrier, its filter, and the
certificate of one round.

State x = (y, v, psi): lateral position, speed, heading. Input u = (a, r): acceleration and yaw rate. Forward Euler
at 20 Hz, exactly as in the released environment:

    y+ = y + dt v sin(psi),     v+ = clip(v + dt a, 0, 12),     psi+ = wrap(psi + dt r),     |a| <= 5, |r| <= 1,

so x+ = f0(x) + B u with B = dt [[0, 0], [1, 0], [0, 1]] constant. Safe set |y| <= 1.8, |psi| <= pi/3. The reference
is y_ref(t) = 2.5 sin(2 pi t / 10), v_ref = 5, psi_ref = asin(y_ref' / v_ref): its amplitude exceeds the lane, so the
best safe behaviour rides the boundary. Episodes last 400 steps (two periods).

The loop is time-varying through the phase of the reference. Lemmas 2 and 3 and Corollary 4 of the report are
trajectory-wise and their proofs go through unchanged with a time-indexed map F_t, metric M_t and barrier h_t; this
time-indexed reading is used here and is not what the report states.

Policy: u(x, t) = -K (x - xref0(t)) + (0, rff0(t) + sum_k w_k phi_k(theta_t)). The first part is a fixed LQR tracker of
a conservative reference of amplitude amp0 < 1.8; the learned part is a Fourier feedforward on the yaw-rate channel.
An update changes only that channel, Delta(t) = phi(theta_t) . dW, so the input matrix of the update is g = dt e_psi,
and the closed-loop Jacobian J = Df0(x) - B K does not depend on the weights.

Option (n_harm_a >= 0): a second Fourier feedforward on the acceleration channel, so that the policy may change its
speed with the phase of the reference. An update then has two channels; see delta_sup and certify_lane.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_discrete_are

from scpi.barrier_learning import LearnedBarrier, PolyFeatures
from scpi.integrator import flow_metric


# ------------------------------------------------------------------------------ task ----

@dataclass
class LaneTask:
    dt: float = 0.05
    T: int = 400
    y_max: float = 1.8
    psi_max: float = np.pi / 3.0
    a_max: float = 5.0
    r_max: float = 1.0
    v_min: float = 0.0
    v_max: float = 12.0
    v_des: float = 5.0
    amp: float = 2.5                 # amplitude of the lateral reference (outside the lane)
    period: float = 10.0
    init_y: float = 0.5              # initial state uniform in [-init_y, init_y] x [v_des -+ init_v] x [-+ init_psi]
    init_v: float = 1.5
    init_psi: float = 0.2
    w_v: float = 20.0                # weights of the normalised reward of the released configuration
    w_y: float = 50.0
    w_psi: float = 10.0
    w_u: float = 0.05
    v_scale: float = 5.0

    def __post_init__(self) -> None:
        dt = self.dt
        self.B = dt * np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        self.g_psi = dt * np.array([0.0, 0.0, 1.0])                  # input matrix of the yaw-rate channel
        self.u_lo = np.array([-self.a_max, -self.r_max])
        self.u_hi = np.array([self.a_max, self.r_max])
        self.init_lo = np.array([-self.init_y, self.v_des - self.init_v, -self.init_psi])
        self.init_hi = np.array([self.init_y, self.v_des + self.init_v, self.init_psi])

    def theta(self, t_idx) -> np.ndarray:
        return 2.0 * np.pi * self.dt * np.asarray(t_idx, float) / self.period

    def reference(self, t_idx, amp: float | None = None) -> np.ndarray:
        """Reference state (y_ref, v_ref, psi_ref) at the step(s) t_idx, shape t_idx.shape + (3,)."""
        amp = self.amp if amp is None else amp
        th = self.theta(t_idx)
        om = 2.0 * np.pi / self.period
        y = amp * np.sin(th)
        psi = np.arcsin(np.clip(amp * om * np.cos(th) / self.v_des, -1.0, 1.0))
        return np.stack([y, np.full_like(y, self.v_des), psi], axis=-1)

    def clip(self, U: np.ndarray) -> np.ndarray:
        return np.clip(U, self.u_lo, self.u_hi)

    def step(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        """X (N, 3), U (N, 2) already inside the input box."""
        Xn = np.empty_like(X)
        Xn[:, 0] = X[:, 0] + self.dt * X[:, 1] * np.sin(X[:, 2])
        Xn[:, 1] = np.clip(X[:, 1] + self.dt * U[:, 0], self.v_min, self.v_max)
        Xn[:, 2] = (X[:, 2] + self.dt * U[:, 1] + np.pi) % (2.0 * np.pi) - np.pi
        return Xn

    def f_jac(self, X: np.ndarray) -> np.ndarray:
        """D f0 (N, 3, 3) of f0(x) = (y + dt v sin psi, v, psi)."""
        J = np.broadcast_to(np.eye(3), (X.shape[0], 3, 3)).copy()
        J[:, 0, 1] = self.dt * np.sin(X[:, 2])
        J[:, 0, 2] = self.dt * X[:, 1] * np.cos(X[:, 2])
        return J

    def violation(self, X: np.ndarray) -> np.ndarray:
        """Largest constraint violation, max(|y| - y_max, |psi| - psi_max); the state is safe iff <= 0."""
        return np.maximum(np.abs(X[..., 0]) - self.y_max, np.abs(X[..., 2]) - self.psi_max)

    def errors(self, X: np.ndarray) -> np.ndarray:
        """Tracking errors (e_y, e_v, e_psi) of a trajectory X (T+1, N, 3) at the steps 1 .. T: (T, N, 3)."""
        ref = self.reference(np.arange(1, X.shape[0]))[:, None, :]
        E = X[1:] - ref
        E[..., 2] = (E[..., 2] + np.pi) % (2.0 * np.pi) - np.pi
        return E

    def stage_cost(self, E: np.ndarray, U: np.ndarray) -> np.ndarray:
        """Minus the normalised reward of the released configuration, per step: (T, N)."""
        return (self.w_v * (E[..., 1] / self.v_scale) ** 2 + self.w_y * (E[..., 0] / self.y_max) ** 2
                + self.w_psi * (E[..., 2] / self.psi_max) ** 2
                + self.w_u * ((U[..., 0] / self.a_max) ** 2 + (U[..., 1] / self.r_max) ** 2))


def lane_lqr(task: LaneTask, q=(1.0, 1.0, 1.0), r=(0.01, 0.5)) -> np.ndarray:
    """Discrete LQR gain K (2, 3) about the cruise equilibrium (0, v_des, 0): the base controller of PS2-RL."""
    A = np.eye(3)
    A[0, 2] = task.dt * task.v_des
    Q, R = np.diag(q), np.diag(r)
    P = solve_discrete_are(A, task.B, Q, R)
    return np.linalg.solve(R + task.B.T @ P @ task.B, task.B.T @ P @ A)


# ------------------------------------------------------------------------------ policy ----

@dataclass
class TrackingPolicy:
    task: LaneTask
    K: np.ndarray                    # (2, 3) feedback gain
    amp0: float                      # amplitude of the internal conservative reference
    n_harm: int                      # Fourier feedforward: 1, sin(k theta), cos(k theta), k = 1 .. n_harm
    W: np.ndarray                    # the learned parameters: (2 n_harm + 1,) for the yaw rate, then, if
    n_harm_a: int = -1               #   n_harm_a >= 0, (2 n_harm_a + 1,) for a feedforward on the acceleration
    d_a: float = 1.0                 # unit of the acceleration channel in the size of an update (see delta_sup)

    def __post_init__(self) -> None:
        t = np.arange(self.task.T + 2)
        self.xref0 = self.task.reference(t, self.amp0)                               # (T+2, 3)
        self.rff0 = np.gradient(self.xref0[:, 2], self.task.dt)                      # yaw rate of the internal ref
        th = self.task.theta(t)
        cols = [np.ones_like(th)]
        for k in range(1, max(self.n_harm, self.n_harm_a) + 1):
            cols += [np.sin(k * th), np.cos(k * th)]
        self.F_r = 2 * self.n_harm + 1
        self.Phi = np.stack(cols[:self.F_r], axis=1)                                 # (T+2, F_r)
        self.Phi_a = np.stack(cols[:2 * self.n_harm_a + 1], axis=1) if self.n_harm_a >= 0 else None
        # directions of an update of unit size in the state, per unit of dt: x+ changes by dt upd_dirs delta
        self.upd_dirs = (np.array([[0.0], [0.0], [1.0]]) if self.Phi_a is None
                         else np.array([[0.0, 0.0], [self.d_a, 0.0], [0.0, 1.0]]))

    def with_weights(self, W: np.ndarray) -> "TrackingPolicy":
        return replace(self, W=np.asarray(W, float).copy())

    def raw(self, X: np.ndarray, t_idx, W: np.ndarray | None = None) -> np.ndarray:
        """Unclipped input. t_idx: a step, or one step per state (N,). W: (F,), or (P, F) for P blocks of states."""
        W = self.W if W is None else W
        t_idx = np.asarray(t_idx)
        U = -(X - self.xref0[t_idx]) @ self.K.T

        def ff(Phi: np.ndarray, Wc: np.ndarray) -> np.ndarray:
            if Wc.ndim == 2:                                          # P blocks, a common step
                return np.repeat(Phi[t_idx] @ Wc.T, X.shape[0] // Wc.shape[0])
            return Phi[t_idx] @ Wc

        U[:, 1] += self.rff0[t_idx] + ff(self.Phi, W[..., :self.F_r])
        if self.Phi_a is not None:
            U[:, 0] += ff(self.Phi_a, W[..., self.F_r:])
        return U

    def delta_sup(self, dW: np.ndarray) -> float:
        """Size of the update dW: sup over the phases of |Delta_dW| (the episode visits period / dt distinct phases).
        With an acceleration feedforward, Delta = (Delta_a, Delta_r) and the size is sup |(Delta_a / d_a, Delta_r)|_2."""
        n = int(round(self.task.period / self.task.dt))
        dr = self.Phi[:n] @ dW[:self.F_r]
        if self.Phi_a is None:
            return float(np.abs(dr).max())
        return float(np.hypot(self.Phi_a[:n] @ dW[self.F_r:] / self.d_a, dr).max())

    def closed_jac(self, X: np.ndarray) -> np.ndarray:
        """J = D f0(x) - B K, (N, 3, 3); valid where the input and the speed are not clipped."""
        return self.task.f_jac(X) - (self.task.B @ self.K)[None]


def rollout(task: LaneTask, policy: TrackingPolicy, X0: np.ndarray, t0: int = 0, steps: int | None = None,
            W: np.ndarray | None = None, filt=None) -> dict:
    """X (steps+1, N, 3), U applied (steps, N, 2), Uraw the policy's unclipped input. With a filter the applied input
    is the filter's output; without, the clipped policy input."""
    steps = task.T - t0 if steps is None else steps
    N = X0.shape[0]
    X, U, Uraw = np.empty((steps + 1, N, 3)), np.empty((steps, N, 2)), np.empty((steps, N, 2))
    X[0] = X0
    for k in range(steps):
        Uraw[k] = policy.raw(X[k], t0 + k, W)
        U[k] = task.clip(Uraw[k]) if filt is None else filt(X[k], t0 + k, Uraw[k])
        X[k + 1] = task.step(X[k], U[k])
    return dict(X=X, U=U, Uraw=Uraw)


# ------------------------------------------------------------------------------ barrier and filter ----

class PhaseBarrier:
    """h_t(x) = w^T phi(y, v, psi, cos theta_t, sin theta_t): a learned barrier that may move with the reference."""

    def __init__(self, lb: LearnedBarrier, task: LaneTask) -> None:
        self.lb, self.task, self.alpha = lb, task, lb.alpha

    def z(self, X: np.ndarray, t_idx) -> np.ndarray:
        th = np.broadcast_to(self.task.theta(t_idx), X.shape[:-1])
        return np.concatenate([X, np.cos(th)[..., None], np.sin(th)[..., None]], axis=-1)

    def h(self, X: np.ndarray, t_idx) -> np.ndarray:
        return self.lb.h(self.z(X, t_idx))

    def grad_h(self, X: np.ndarray, t_idx) -> np.ndarray:
        """Gradient with respect to the physical state, (..., 3)."""
        return self.lb.grad_h(self.z(X, t_idx))[..., :3]

    def cond(self, X: np.ndarray, t_idx, X_next: np.ndarray) -> np.ndarray:
        """G_t = h_{t+1}(x+) - (1 - alpha) h_t(x) along transitions that start at the step(s) t_idx."""
        return self.h(X_next, np.asarray(t_idx) + 1) - (1.0 - self.alpha) * self.h(X, t_idx)


class LaneFilter:
    """Barrier filter of h_k: the input closest to the policy's that keeps h_{t+1}(f(x, u)) >= (1 - alpha) h_t(x),
    the constraint linearised at the box-clipped policy input. The policy input is tested against the exact
    constraint first and kept when it passes, so the filter is silent exactly when G+ >= 0 and the input is in the box."""

    def __init__(self, barrier: PhaseBarrier, task: LaneTask) -> None:
        self.barrier, self.task = barrier, task
        self.n_steps = self.n_active = self.n_active_G = 0

    def __call__(self, X: np.ndarray, t: int, U_raw: np.ndarray) -> np.ndarray:
        task, bar = self.task, self.barrier
        U = task.clip(U_raw)
        Xn = task.step(X, U)
        val = bar.h(Xn, t + 1) - (1.0 - bar.alpha) * bar.h(X, t)
        need = val < 0
        out = U.copy()
        if need.any():
            a = bar.grad_h(Xn[need], t + 1) @ task.B                       # d h(f(x, u)) / du at the clipped input
            a2 = np.einsum("ij,ij->i", a, a)
            stp = np.where(a2[:, None] > 1e-14, a * (-val[need] / np.maximum(a2, 1e-14))[:, None], 0.0)
            out[need] = task.clip(U[need] + stp)
        self.n_steps += X.shape[0]
        self.n_active += int(np.any(out != U_raw, axis=1).sum())
        self.n_active_G += int(need.sum())
        return out

    @property
    def active_rate(self) -> float:
        return self.n_active / max(self.n_steps, 1)

    @property
    def active_G_rate(self) -> float:
        return self.n_active_G / max(self.n_steps, 1)


# ------------------------------------------------------------------------------ certificate ----

@dataclass
class LaneCert:
    barrier: PhaseBarrier
    beta: float
    eta: float
    rho: float
    m_hi: float
    tau: float                  # min of G over the nominal data
    tau_lp: float
    L_h: float
    L_hg: float                 # sup |g^T grad h|: the direct term of Lemma 3
    L_G_M: float
    g_M: float
    r_dual: float
    r_tube: float
    r_k: float
    h_unsafe_max: float         # max of h over a random sample of the unsafe set in the region (must be < 0)
    u_frac: float               # largest |u| / limit on the data and the tube
    lp_time: float
    time: float
    binding: str = ""

    @property
    def tube(self) -> float:
        """Euclidean deviation bound per unit of |Delta|: g_M / (1 - rho)  (M >= I)."""
        return self.g_M / (1.0 - self.rho)


def _region(task: LaneTask, X_nom: np.ndarray, pad_y: float, pad_v: float, pad_psi: float):
    """Verification region in (y, v, psi): the lane and the heading range plus a pad, the speed range of the data."""
    v_lo, v_hi = X_nom[..., 1].min() - pad_v, X_nom[..., 1].max() + pad_v
    lo = np.array([-(task.y_max + pad_y), v_lo, -(task.psi_max + pad_psi)])
    hi = np.array([task.y_max + pad_y, v_hi, task.psi_max + pad_psi])
    return lo, hi


def _barrier_lp(feats: PolyFeatures, alpha: float, Z_t: np.ndarray, Z_next: np.ndarray, Z_unsafe: np.ndarray,
                Z_init: np.ndarray, Z_grid: np.ndarray, grad_bound: float, kappa: float):
    """The margin LP of scpi.barrier_learning with a fixed extra depth on the unsafe samples:
        max tau   s.t.  w^T [phi(z+) - (1 - alpha) phi(z)] >= tau,   w^T phi(z_u) <= -tau - kappa,
                        w^T phi(z_0) >= tau,   |dh/dz_j| <= grad_bound on the grid."""
    from scipy.optimize import linprog

    p = feats.dim
    dPhi = feats(Z_next) - (1.0 - alpha) * feats(Z_t)
    Phi_u, Phi_0 = feats(Z_unsafe), feats(Z_init)
    dG = feats.grad(Z_grid)
    grad_rows = np.concatenate([dG[:, :, j] for j in range(dG.shape[2])], axis=0)
    one, zero = (lambda m: np.ones((m, 1))), (lambda m: np.zeros((m, 1)))
    A_ub = np.vstack([np.hstack([-dPhi, one(len(dPhi))]), np.hstack([Phi_u, one(len(Phi_u))]),
                      np.hstack([-Phi_0, one(len(Phi_0))]), np.hstack([grad_rows, zero(len(grad_rows))]),
                      np.hstack([-grad_rows, zero(len(grad_rows))])])
    b_ub = np.concatenate([np.zeros(len(dPhi)), np.full(len(Phi_u), -kappa), np.zeros(len(Phi_0)),
                           np.full(2 * len(grad_rows), grad_bound)])
    c = np.zeros(p + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (p + 1), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return LearnedBarrier(feats, res.x[:p], alpha), dict(tau=float(res.x[-1]), n_rows=A_ub.shape[0])


def _with_phase(P: np.ndarray, th: np.ndarray) -> np.ndarray:
    """All pairs of physical points P (n, 3) and phases th (m,): (n m, 5) rows (y, v, psi, cos, sin)."""
    Pm = np.repeat(P, len(th), axis=0)
    tm = np.tile(th, len(P))
    return np.column_stack([Pm, np.cos(tm), np.sin(tm)])


def certify_lane(task: LaneTask, policy: TrackingPolicy, X_nom: np.ndarray, U_raw: np.ndarray, alpha: float,
                 degree: int, etas, rng: np.random.Generator, scale=(1.0, 1.0, 1.0), grad_bound: float = 1.0,
                 n_tube: int = 480, n_starts: int = 8, tube_keep: int = 6, n_beta: int = 4, stride: int = 4,
                 pads=(0.4, 0.5, 0.3), unsafe_kappa: float = 5e-3,
                 unsafe_buffer: float = 1e-3) -> tuple[LaneCert | None, str]:
    """X_nom (T+1, N, 3), U_raw (T, N, 2): unfiltered rollouts of the policy from fresh initial states.

    Barrier: margin LP over polynomials of (y, v, psi, cos theta, sin theta), with h <= -tau - unsafe_kappa on the
    unsafe samples (the fixed part keeps h negative between the samples when the margin tau is small); then, if it
    is still above -unsafe_buffer somewhere on a dense random sample of the unsafe set, shifted down by a constant.

    Metric: the flow metric in the scaled coordinates z = S x, S = diag(scale), along the rollouts and with M_T = S^2
    at the end of the episode: M_t = S^2 + beta^-2 J_t^T M_{t+1} J_t, so J_t^T M_{t+1} J_t = beta^2 (M_t - S^2) for
    t < T, M >= S^2, and the rate is rho = beta sqrt(1 - 1 / sup lam_max(S^-1 M S^-1)). The scaling only fixes the
    units in which the tube is a ball: eta is a radius in z, and the tube samples are drawn in z.

    Radius (Theorem 1, deterministic form; only the yaw-rate channel is updated, g = dt e_psi):
        r_dual = tau / (L_hg + L_G^M g_M / (1 - rho)),      r_tube = eta (1 - rho) / g_M,
    L_hg = sup |g^T grad h| = dt sup |dh/dpsi| (the direct term of Lemma 3 before Cauchy-Schwarz; L_hg <= L_h L_g),
    L_G^M = sup ||M^-1/2 grad G||, g_M = sup ||M^1/2 g|| = dt sup sqrt(M_psipsi).

    With an acceleration feedforward (policy.n_harm_a >= 0) the update has two channels, Delta = (d_a delta_a,
    delta_r), its size is sup |delta|_2 and g = dt [d_a e_v, e_psi] is 3 x 2:
        L_hg = dt sup |(d_a dh/dv, dh/dpsi)|_2,      g_M = sup sqrt(lam_max(g^T M g)).
    The closed-loop Jacobian still does not depend on the weights.
    """
    t_start = time.perf_counter()
    T, N = X_nom.shape[0] - 1, X_nom.shape[1]
    S = np.asarray(scale, float)
    if task.violation(X_nom).max() >= 0:
        return None, "nominal trajectories leave the safe set"
    u_frac = float((np.abs(U_raw) / task.u_hi).max())
    if u_frac >= 1.0:
        return None, f"input limit reached on the data (|u| / limit = {u_frac:.2f})"
    if X_nom[..., 1].min() <= task.v_min or X_nom[..., 1].max() >= task.v_max:
        return None, "speed limit reached on the data"

    lo, hi = _region(task, X_nom, *pads)
    feats = PolyFeatures(degree, center=np.r_[0.5 * (lo + hi), 0.0, 0.0], scale=np.r_[0.5 * (hi - lo), 1.0, 1.0])
    tt = np.arange(T + 1)
    Z = np.concatenate([X_nom, np.broadcast_to(np.cos(task.theta(tt))[:, None, None], (T + 1, N, 1)),
                        np.broadcast_to(np.sin(task.theta(tt))[:, None, None], (T + 1, N, 1))], axis=-1)
    th_grid = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    ys, vs, ps = np.linspace(lo[0], hi[0], 15), np.linspace(lo[1], hi[1], 4), np.linspace(lo[2], hi[2], 15)
    P = np.stack(np.meshgrid(ys, vs, ps, indexing="ij"), axis=-1).reshape(-1, 3)
    # h is largest on the boundary of the safe set, which belongs to the unsafe samples: the four faces, sampled
    # densely in the remaining coordinates and in the phase
    yf, vf, pf = np.linspace(lo[0], hi[0], 31), np.linspace(lo[1], hi[1], 6), np.linspace(lo[2], hi[2], 31)
    th_face = np.linspace(0.0, 2.0 * np.pi, 30, endpoint=False)
    faces = [np.stack(np.meshgrid([s * task.y_max], vf, pf, indexing="ij"), -1).reshape(-1, 3) for s in (-1, 1)]
    faces += [np.stack(np.meshgrid(yf, vf, [s * task.psi_max], indexing="ij"), -1).reshape(-1, 3) for s in (-1, 1)]
    Z_u = np.vstack([_with_phase(P[task.violation(P) >= 0], th_grid), _with_phase(np.vstack(faces), th_face)])
    gs = [np.linspace(lo[j], hi[j], 5) for j in range(3)]
    P_g = np.stack(np.meshgrid(*gs, indexing="ij"), axis=-1).reshape(-1, 3)
    t0 = time.perf_counter()
    try:
        lb, info = _barrier_lp(feats, alpha, Z[0:T:stride].reshape(-1, 5), Z[1:T + 1:stride].reshape(-1, 5),
                               Z_u, Z[0], _with_phase(P_g, th_grid), grad_bound, unsafe_kappa)
    except RuntimeError as e:
        return None, f"barrier LP failed ({e})"
    lp_time = time.perf_counter() - t0
    if info["tau"] <= 0:
        return None, f"barrier LP margin {info['tau']:.3g} <= 0"
    # h < 0 on the unsafe set is imposed on a grid; check it on an independent random sample of the unsafe part of
    # the region and of its four faces, and shift h down by a constant if needed (a shift by c lowers G by alpha c)
    rc = np.random.default_rng(12345)
    Pc = rc.uniform(lo, hi, size=(60000, 3))
    Pc = Pc[task.violation(Pc) >= 0]
    Pf = rc.uniform(lo, hi, size=(60000, 3))
    side = rc.integers(0, 4, size=len(Pf))
    Pf[side < 2, 0] = np.where(side[side < 2] == 0, -task.y_max, task.y_max)
    Pf[side >= 2, 2] = np.where(side[side >= 2] == 2, -task.psi_max, task.psi_max)
    Pc = np.vstack([Pc, Pf])
    thc = rc.uniform(0.0, 2.0 * np.pi, size=len(Pc))
    Zc = np.column_stack([Pc, np.cos(thc), np.sin(thc)])
    shift = max(float(lb.h(Zc).max()) + unsafe_buffer, 0.0)
    if shift > 0:
        w = lb.w.copy()
        w[int(np.flatnonzero(feats.E.sum(axis=1) == 0)[0])] -= shift
        lb = LearnedBarrier(feats, w, alpha)
    h_unsafe_max = float(lb.h(Zc).max())
    barrier = PhaseBarrier(lb, task)
    tau = float(barrier.cond(X_nom[:-1], tt[:-1, None], X_nom[1:]).min())
    if tau <= 0:
        return None, f"margin along the nominal trajectories {tau:.3g} <= 0 (barrier shifted by {shift:.3g})"
    h_init = float(lb.h(Z[0]).min())
    if h_init <= 0:
        return None, f"an initial state of the data is outside the barrier's safe set (h = {h_init:+.3g})"

    def grad_G(X: np.ndarray, t_idx, Xn: np.ndarray, J: np.ndarray) -> np.ndarray:
        return (np.einsum("nj,nji->ni", barrier.grad_h(Xn, np.asarray(t_idx) + 1), J)
                - (1.0 - alpha) * barrier.grad_h(X, t_idx))

    Gu = policy.upd_dirs                                                  # (3, m): g = dt Gu
    yaw_only = Gu.shape[1] == 1

    def g_quad(M: np.ndarray) -> np.ndarray:
        """sup lam_max(Gu^T M Gu) per rate: M_psipsi for the yaw-rate channel alone."""
        if yaw_only:
            return M[:, :, 2, 2].max(axis=1)
        return np.linalg.eigvalsh(np.einsum("ia,bnij,jc->bnac", Gu, M, Gu))[..., -1].max(axis=1)

    def dh_sup(gh: np.ndarray) -> float:
        """sup |Gu^T grad h|: |dh/dpsi| for the yaw-rate channel alone. gh (n, 3)."""
        return float(np.abs(gh[:, 2]).max()) if yaw_only else float(np.linalg.norm(gh @ Gu, axis=1).max())

    def constants(M: np.ndarray, gG: np.ndarray) -> np.ndarray:
        """Per rate: sup lam_max(S^-1 M S^-1), sup |M^1/2 Gu|^2, sup grad G^T M^-1 grad G. M (B, n, 3, 3), gG (n, 3)."""
        lam = np.linalg.eigvalsh(M / (S[:, None] * S[None, :]))[..., -1].max(axis=1)
        rhs = np.broadcast_to(gG, M.shape[:2] + (3,))[..., None]
        quad = np.einsum("ni,bni->bn", gG, np.linalg.solve(M, rhs)[..., 0])
        return np.stack([lam, g_quad(M), quad.max(axis=1)], axis=1)

    # nominal data: Jacobians, metric for the ladder of rates, gradients, suprema
    Xd = X_nom[:-1].reshape(-1, 3)
    td = np.repeat(tt[:-1], N)
    J_nom = policy.closed_jac(Xd).reshape(T, N, 3, 3)
    A_ref = np.eye(3) - task.B @ policy.K
    A_ref[0, 2] = task.dt * task.v_des
    spec = float(np.abs(np.linalg.eigvals(A_ref)).max())
    if spec >= 1.0:
        return None, "the linearisation about the cruise equilibrium is not stable"
    betas = spec + np.linspace(0.2, 0.9, n_beta) * (1.0 - spec)
    M_T = np.broadcast_to(np.diag(S**2), (n_beta, 3, 3))
    c_data = constants(_flow_metric_q(J_nom, M_T, betas, S).reshape(n_beta, -1, 3, 3),
                       grad_G(Xd, td, X_nom[1:].reshape(-1, 3), J_nom.reshape(-1, 3, 3)))
    g_grid = lb.grad_h(_with_phase(P_g, th_grid))[:, :3]
    dh_psi = max(dh_sup(barrier.grad_h(Xd, td)), dh_sup(g_grid))
    L_h = float(np.linalg.norm(g_grid, axis=1).max())

    best, why = None, "no usable tube"
    starts = rng.integers(0, T - tube_keep, size=n_starts)
    per = n_tube // n_starts
    for eta in np.atleast_1d(etas):
        c_all, dh_t, ok = c_data.copy(), dh_psi, True
        for t0_ in starts:                                                # tube samples: data states perturbed in
            v = rng.normal(size=(per, 3))                                 # the scaled coordinates, rolled out to
            v /= np.linalg.norm(v, axis=1, keepdims=True)                 # the end of the episode
            rad = np.where(np.arange(per) % 2 == 0, 1.0, rng.uniform(size=per) ** (1.0 / 3.0))
            Xs = X_nom[t0_, rng.integers(0, N, size=per)] + float(eta) * rad[:, None] * v / S
            ro = rollout(task, policy, Xs, t0=int(t0_))
            Xt = ro["X"]
            H = Xt.shape[0] - 1
            uf = float((np.abs(ro["Uraw"]) / task.u_hi).max())
            if not np.isfinite(Xt).all() or uf >= 1.0 or Xt[..., 1].min() <= task.v_min or Xt[..., 1].max() >= task.v_max:
                ok, why = False, f"input or speed limit reached in the tube of radius {eta:g} (|u| / limit = {uf:.2f})"
                break
            u_frac = max(u_frac, uf)
            Jt = policy.closed_jac(Xt[:-1].reshape(-1, 3)).reshape(H, per, 3, 3)
            keep = min(tube_keep, H)
            tk = np.repeat(np.arange(int(t0_), int(t0_) + keep), per)
            Xk = Xt[:keep].reshape(-1, 3)
            c_all = np.maximum(c_all, constants(
                _flow_metric_q(Jt, M_T, betas, S, keep=keep).reshape(n_beta, -1, 3, 3),
                grad_G(Xk, tk, Xt[1:keep + 1].reshape(-1, 3), Jt[:keep].reshape(-1, 3, 3))))
            dh_t = max(dh_t, dh_sup(barrier.grad_h(Xk, tk)))
        if not ok:
            continue
        for (lam, mpp, quad), beta in zip(c_all, betas):
            if not (np.isfinite(lam) and lam < 1e12):
                continue
            rho = float(beta * np.sqrt(1.0 - 1.0 / lam))
            g_M, L_G_M, L_hg = task.dt * float(np.sqrt(mpp)), float(np.sqrt(quad)), task.dt * dh_t
            r_dual = tau / (L_hg + L_G_M * g_M / (1.0 - rho))
            r_tube = float(eta) * (1.0 - rho) / g_M
            r_k = min(r_dual, r_tube)
            if best is None or r_k > best.r_k:
                best = LaneCert(barrier=barrier, beta=float(beta), eta=float(eta), rho=rho, m_hi=float(lam), tau=tau,
                                tau_lp=info["tau"], L_h=L_h, L_hg=L_hg, L_G_M=L_G_M, g_M=g_M, r_dual=r_dual,
                                r_tube=r_tube, r_k=r_k, h_unsafe_max=h_unsafe_max, u_frac=u_frac, lp_time=lp_time,
                                time=0.0, binding="margin" if r_dual <= r_tube else "tube")
    if best is None:
        return None, why
    best.time = time.perf_counter() - t_start
    return best, "ok"


def _flow_metric_q(J: np.ndarray, M_ends: np.ndarray, betas: np.ndarray, S: np.ndarray,
                   keep: int | None = None) -> np.ndarray:
    """Backward recursion M_t = S^2 + beta^-2 J_t^T M_{t+1} J_t: the flow metric of scpi.integrator in the scaled
    coordinates z = S x, expressed in x. J (H, N, n, n); returns (B, keep, N, n, n)."""
    if np.allclose(S, 1.0):
        return flow_metric(J, M_ends, betas, keep=keep)
    H, N, n = J.shape[:3]
    B = len(betas)
    keep = H if keep is None else min(keep, H)
    out = np.empty((B, keep, N, n, n))
    M = np.broadcast_to(np.asarray(M_ends)[:, None], (B, N, n, n)).copy()
    Q, ib2 = np.diag(S**2), (1.0 / np.asarray(betas, float) ** 2)[:, None, None, None]
    for t in range(H - 1, -1, -1):
        Jt = J[t][None]
        M = Q + (np.swapaxes(Jt, -1, -2) @ M @ Jt) * ib2
        if t < keep:
            out[:, t] = M
    return out
