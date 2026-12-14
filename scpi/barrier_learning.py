"""Learning a barrier h_k from trajectory data by margin-feasibility.

h(x) = w^T phi(x) with a fixed feature map phi, so every constraint is linear in w and the
largest-margin certificate is a linear program (HiGHS via scipy):

    maximise  tau
    s.t.      w^T [phi(x_{t+1}) - (1 - alpha) phi(x_t)] >= tau     every data transition      (barrier condition)
              w^T phi(x_u)                               <= -tau    sampled unsafe states      (h < 0 on X_u)
              w^T phi(xi)                                >= tau     data initial conditions    (D inside {h >= 0})
              |d h / d x_j (x_g)|                        <= 1       grid points of R, each j   (Lipschitz control)

The gradient constraints fix the scale of h (the radius r_k is invariant to scaling h) and
make tau directly comparable with the Lipschitz constants that enter r_k.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linprog


class PolyFeatures:
    """Monomials of total degree <= degree in the normalised coordinates z = (x - center) / scale."""

    def __init__(self, degree: int, center, scale) -> None:
        self.degree = degree
        self.center, self.scale = np.asarray(center, float), np.asarray(scale, float)
        n = self.center.shape[0]
        self.E = np.array([e for e in product(range(degree + 1), repeat=n) if sum(e) <= degree])  # (p, n)
        self.dim = self.E.shape[0]

    def _powers(self, X: np.ndarray) -> list[np.ndarray]:
        Z = (X - self.center) / self.scale
        return [Z[:, [k]] ** np.arange(self.degree + 1)[None, :] for k in range(Z.shape[1])]  # each (N, degree+1)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Zp = self._powers(X)
        Phi = np.ones((X.shape[0], self.dim))
        for k, zp in enumerate(Zp):
            Phi *= zp[:, self.E[:, k]]
        return Phi

    def grad(self, X: np.ndarray) -> np.ndarray:
        """d phi_i / d x_j, shape (N, p, n)."""
        Zp = self._powers(X)
        N, n = X.shape
        G = np.empty((N, self.dim, n))
        for j in range(n):
            e = self.E[:, j]
            col = e[None, :] * Zp[j][:, np.maximum(e - 1, 0)] / self.scale[j]
            for k, zp in enumerate(Zp):
                if k != j:
                    col = col * zp[:, self.E[:, k]]
            G[:, :, j] = col
        return G


@dataclass
class LearnedBarrier:
    features: PolyFeatures
    w: np.ndarray
    alpha: float

    def h(self, X: np.ndarray) -> np.ndarray:
        """Works for any leading shape (..., n)."""
        lead, n = X.shape[:-1], X.shape[-1]
        return (self.features(X.reshape(-1, n)) @ self.w).reshape(lead)

    def grad_h(self, X: np.ndarray) -> np.ndarray:
        lead, n = X.shape[:-1], X.shape[-1]
        return np.einsum("npj,p->nj", self.features.grad(X.reshape(-1, n)), self.w).reshape(*lead, n)

    def cond(self, X: np.ndarray, X_next: np.ndarray) -> np.ndarray:
        return self.h(X_next) - (1.0 - self.alpha) * self.h(X)


def gradG_linear_map(features: PolyFeatures, system, K: np.ndarray, alpha: float, X: np.ndarray) -> np.ndarray:
    """Rows of the linear map w -> dG_0/dx_j(x) for the closed loop u = -K x, stacked over j, shape (n M, p):
    dG_0/dx_j = sum_i w_i [ sum_l J_lj(x) dphi_i/dx_l(f(x)) - (1 - alpha) dphi_i/dx_j(x) ]."""
    from scpi.systems import closed_loop_jacobian

    Xn = system.step(X, -(X @ K.T)[:, 0])
    J = closed_loop_jacobian(system, X, -np.broadcast_to(K[0], X.shape))     # J[m, l, j] = df_l / dx_j
    rows = np.einsum("mlj,mil->mij", J, features.grad(Xn)) - (1.0 - alpha) * features.grad(X)   # (M, p, n)
    return np.concatenate([rows[:, :, j] for j in range(rows.shape[2])], axis=0)


def learn_barrier_lp(features: PolyFeatures, alpha: float, X_t: np.ndarray, X_next: np.ndarray,
                     X_unsafe: np.ndarray, X_init: np.ndarray, X_grid: np.ndarray,
                     grad_bound: float = 1.0, gradG_rows: np.ndarray | None = None,
                     gradG_bound: float | None = None) -> tuple[LearnedBarrier, dict]:
    """Largest-margin barrier in the span of `features`. Returns the barrier and solver info.

    gradG_rows / gradG_bound add |dG_0/dx_j(x_g)| <= gradG_bound on grid points (rows from gradG_linear_map):
    this bounds L_G, the constant that multiplies the trajectory deviation in the update radius."""
    p = features.dim
    dPhi = features(X_next) - (1.0 - alpha) * features(X_t)
    Phi_u, Phi_0 = features(X_unsafe), features(X_init)
    dPhi_g = features.grad(X_grid)                                     # (M, p, n)
    n = dPhi_g.shape[2]
    grad_rows = np.concatenate([dPhi_g[:, :, j] for j in range(n)], axis=0)  # (n M, p)

    one = lambda m: np.ones((m, 1))
    zero = lambda m: np.zeros((m, 1))
    blocks = [
        np.hstack([-dPhi, one(dPhi.shape[0])]),        # -dPhi w + tau <= 0
        np.hstack([Phi_u, one(Phi_u.shape[0])]),       #  Phi_u w + tau <= 0
        np.hstack([-Phi_0, one(Phi_0.shape[0])]),      # -Phi_0 w + tau <= 0
        np.hstack([grad_rows, zero(grad_rows.shape[0])]),
        np.hstack([-grad_rows, zero(grad_rows.shape[0])]),
    ]
    bounds_rhs = [np.zeros(dPhi.shape[0] + Phi_u.shape[0] + Phi_0.shape[0]), np.full(2 * grad_rows.shape[0], grad_bound)]
    if gradG_rows is not None and gradG_bound is not None:
        blocks += [np.hstack([gradG_rows, zero(gradG_rows.shape[0])]), np.hstack([-gradG_rows, zero(gradG_rows.shape[0])])]
        bounds_rhs.append(np.full(2 * gradG_rows.shape[0], gradG_bound))
    A_ub = np.vstack(blocks)
    b_ub = np.concatenate(bounds_rhs)
    c = np.zeros(p + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (p + 1), method="highs")
    if not res.success:
        raise RuntimeError(f"barrier LP failed: {res.message}")
    w, tau = res.x[:p], float(res.x[-1])
    info = dict(tau=tau, status=res.message, n_transitions=dPhi.shape[0], n_unsafe=Phi_u.shape[0],
                n_init=Phi_0.shape[0], n_grad=grad_rows.shape[0], n_features=p)
    return LearnedBarrier(features, w, alpha), info


def learn_barrier_radius(features: PolyFeatures, alpha: float, X_t: np.ndarray, X_next: np.ndarray,
                         X_unsafe: np.ndarray, X_init: np.ndarray, X_grid: np.ndarray, X_h: np.ndarray,
                         X_g: np.ndarray, X_g_next: np.ndarray, J_g: np.ndarray, M_g: np.ndarray, L_g: float,
                         tube_gain: float, grad_bound: float = 1.0, solver: str = "CLARABEL", n_work: int = 200,
                         n_add: int = 50, tol: float = 1e-6, max_iter: int = 40) -> tuple[LearnedBarrier, dict]:
    """Barrier of the largest margin radius r_dual = tau / (L_g L_h + tube_gain L_G^M) in the span of `features`,
    for a given metric (M_g at the states X_g) and tube_gain = g_M / (1 - rho):

        maximise  tau
        s.t.      the three margin constraints of learn_barrier_lp (transitions, unsafe states, initial states)
                  ||grad h(x)||             <= a     x in X_h
                  ||M(x)^{-1/2} grad G(x)|| <= b     x in X_g,  grad G = J^T grad h(F(x)) - (1 - alpha) grad h(x)
                  L_g a + tube_gain b       <= 1 .

    r_dual is invariant to scaling h, so with its denominator normalised to 1 the optimal tau is the largest r_dual
    over all w that meet the margin constraints, with the suprema L_h, L_G^M taken over X_h, X_g (a second-order
    cone program). learn_barrier_lp maximises the same tau under |dh/dx_j| <= grad_bound on X_grid instead; its
    solution, rescaled, is feasible here. The result is rescaled to max |dh/dx_j| = grad_bound on X_grid, so its
    margin is in the units of learn_barrier_lp.

    Solved by constraint generation: the program with a working set of the constraints (about n_work points per
    family at first) is a relaxation; the n_add most violated constraints of the margin family and of each cone
    family are added until none is violated by more than the relative tolerance tol. The last iterate is then
    optimal for the relaxation and feasible for the full program, hence optimal for the full program up to tol.

    J_g[m, l, j] = dF_l/dx_j at X_g[m], X_g_next = F(X_g)."""
    import cvxpy as cp

    p, n = features.dim, X_h.shape[1]
    dPhi = features(X_next) - (1.0 - alpha) * features(X_t)
    Phi_u, Phi_0 = features(X_unsafe), features(X_init)
    A_h = np.swapaxes(features.grad(X_h), 1, 2)                                        # grad h(x_m) = A_h[m] w
    A_g = (np.einsum("mlj,mpl->mjp", J_g, features.grad(X_g_next))
           - (1.0 - alpha) * np.swapaxes(features.grad(X_g), 1, 2))                    # grad G(x_m) = A_g[m] w
    A_g = np.linalg.solve(np.linalg.cholesky(M_g), A_g)                                # M = L L^T: ||L^{-1} v|| = ||M^{-1/2} v||

    blocks = (dPhi, -Phi_u, Phi_0)
    A_l = np.vstack(blocks)                                                            # margin constraints: A_l w >= tau
    first = np.cumsum([0] + [B.shape[0] for B in blocks[:-1]])
    every = lambda m: np.arange(0, m, max(1, m // n_work))
    work = [np.concatenate([s + every(B.shape[0]) for s, B in zip(first, blocks)]), every(A_h.shape[0]),
            every(A_g.shape[0])]

    w, tau, a, b = cp.Variable(p), cp.Variable(), cp.Variable(), cp.Variable()
    cone = lambda t, A: cp.SOC(t * np.ones(A.shape[0]), cp.reshape(A.reshape(-1, p) @ w, (A.shape[0], n), order="C"),
                               axis=1)
    for it in range(max_iter):
        prob = cp.Problem(cp.Maximize(tau), [A_l[work[0]] @ w >= tau, cone(a, A_h[work[1]]), cone(b, A_g[work[2]]),
                                             L_g * a + tube_gain * b <= 1.0])
        prob.solve(solver=solver)
        if prob.status != "optimal":
            raise RuntimeError(f"barrier SOCP failed: {prob.status}")
        wv, tv, av, bv = w.value, float(tau.value), float(a.value), float(b.value)
        excess = ((tv - A_l @ wv, abs(tv)), (np.linalg.norm(A_h @ wv, axis=1) - av, av),
                  (np.linalg.norm(A_g @ wv, axis=1) - bv, bv))                         # (violation, its scale)
        done = True
        for k, (v, size) in enumerate(excess):
            worst = np.argsort(-v)[:n_add]
            worst = worst[v[worst] > tol * size]
            if worst.size:
                work[k], done = np.union1d(work[k], worst), False
        if done:
            break
    else:
        raise RuntimeError(f"barrier SOCP: constraint generation did not finish in {max_iter} iterations")
    scale = grad_bound / float(np.abs(np.einsum("mpj,p->mj", features.grad(X_grid), wv)).max())
    info = dict(tau=tv * scale, r_dual=tv, status=prob.status, iterations=it + 1, n_transitions=dPhi.shape[0],
                n_h=A_h.shape[0], n_g=A_g.shape[0], n_work=tuple(len(q) for q in work), n_features=p)
    return LearnedBarrier(features, wv * scale, alpha), info
