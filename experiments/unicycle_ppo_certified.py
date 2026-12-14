"""Unicycle lane keeping: the certified loop with a policy-gradient learner of the PPO family in place of the random
search.

Taken from PPO: exploration by noise on the action at every step, a critic fitted on the batch, the score-function
gradient with the advantage. Not taken: the probability-ratio clip and the several epochs on one batch. The trust
region is the certified radius r_k, in the action space:

  exploration   16 noisy rollouts from each of 72 starts (64 fresh, the 8 corners), yaw-rate noise truncated at
                |eps_t| <= r_k (sigma = r_k / 3): a perturbation of the certified loop of size at most r_k at every
                step, which is what the proofs of the deviation tube and of the margin transfer use;
  gradients     of the mean task cost: score function, baseline = a critic fitted on the batch (per step, a
                quadratic function of the tracking error). Of the two quantities the certified learner keeps in
                reserve, the smallest barrier margin G and the largest |u| / limit: score function of their soft
                minimum / maximum over the batch, credit limited to the WINDOW steps before each value, baseline =
                the mean over the other rollouts from the same start;
  step          the direction d that minimises the first-order change of the task cost over the certified ball
                sup |Delta_d| <= 1, subject to the first-order predictions  min G + r_k dG.d >= m  in every block of
                BIN steps of the episode and  max |u| + r_k dU.d <= u_head  (a linear program in the 13 weights; if
                it is infeasible, the step that repairs the violated quantities fastest). The update is r_k d, so
                sup |Delta| <= r_k.

The certificate, the filter in the loop, the re-certification every round and the number of rollouts per round
(1 152) are those of experiments/unicycle_ps2_compare.py. Differences from its random-search learner besides the
estimator: the reserve enters as a linearised constraint of the step instead of a penalty on the worst probe, and the
step is the steepest one of the sup-norm ball instead of the normalised gradient.

  --mode check   no training: accuracy of the three gradients against central differences, and one step from the
                 initial and from the final certified policy of the recorded run, for each learner
  --mode run     certified training with this learner; comparison with the recorded run (8 random pairs) and with
                 the full-basis run of experiments/unicycle_gradient_swap.py

Run from the repository root:   python experiments/unicycle_ppo_certified.py --mode run --rounds 80
Outputs: results/v10_lane_ppo_s<seed>.csv, results/v10_lane_ppo_s<seed>_W.npy
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import unicycle_ps2_compare as up  # noqa: E402
from scpi.unicycle import LaneFilter, rollout  # noqa: E402
from unicycle_gradient_swap import basis_iteration, first_below  # noqa: E402

N_START, N_REP, WINDOW, BIN = 72, 16, 150, 20
SCALE_G, SCALE_U = 0.25, 0.02          # width of the soft minimum of G (times the reserve level) and of the soft maximum of |u|
RES = ROOT / "results"


def critic(pol, X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Per step, least squares of the cost-to-go on a quadratic function of the tracking error of the internal
    reference, fitted on the batch. X (T+1, N, 3), C (T, N); returns the fitted values (T, N)."""
    T, N = C.shape
    b = np.empty_like(C)
    for t in range(T):
        e = X[t] - pol.xref0[t]
        f = np.column_stack([np.ones(N), e, e[:, 0] ** 2, e[:, 1] ** 2, e[:, 2] ** 2, e[:, 0] * e[:, 2], e[:, 0] * e[:, 1],
                             e[:, 1] * e[:, 2]])
        b[t] = f @ np.linalg.lstsq(f, C[t], rcond=None)[0]
    return b


def score_grad(pol, eps: np.ndarray, A: np.ndarray, sigma: float) -> np.ndarray:
    """sum_t Phi_t E[eps_t A_t] / sigma^2: the score-function gradient with the advantages A (T, N)."""
    T, N = eps.shape
    return np.einsum("tf,tn->f", pol.Phi[:T], eps * A) / (sigma ** 2 * N)


def soft_weights(V: np.ndarray, scale: float, lowest: bool) -> np.ndarray:
    """Weights of the soft minimum (lowest) or soft maximum of V over all its entries; they sum to one."""
    z = -(V - V.min()) / scale if lowest else (V - V.max()) / scale
    w = np.exp(z)
    return w / w.sum()


def extreme_grad(pol, eps: np.ndarray, sigma: float, V: np.ndarray, scale: float, lowest: bool) -> np.ndarray:
    """Score-function gradient of the soft minimum -s log sum exp(-V / s) or soft maximum s log sum exp(V / s) of
    V (T, N) over the batch, whose exact gradient is the weighted mean of the gradients of the entries with the
    weights of `soft_weights`. The sum of exponentials is a sum over rollouts, so its gradient is a score-function
    gradient of the stream exp(-+V / s); dividing by the sum gives the stream -+ s N w below. Rollouts are ordered
    replicate by replicate (N = N_REP x number of starts); the baseline of a rollout is the mean over the other
    rollouts from its start; a value at step t is credited to the noise of the WINDOW steps up to t."""
    T, N = V.shape
    y = (-scale if lowest else scale) * N * soft_weights(V, scale, lowest)
    cs = np.vstack([np.zeros((1, N)), np.cumsum(y, axis=0)])
    Y = cs[np.minimum(np.arange(T) + WINDOW, T)] - cs[:T]                          # windowed sum from each step on
    Z = Y.reshape(T, N_REP, N // N_REP)
    base = ((Z.sum(axis=1, keepdims=True) - Z) / (N_REP - 1)).reshape(T, N)
    return score_grad(pol, eps, Y - base, sigma)


def lp_step(pol, g: np.ndarray, cons: list) -> tuple[np.ndarray, str]:
    """min g.d  s.t.  |Phi(theta) d| <= 1 at the phases of the episode and a.d <= b for (a, b) in cons. If that is
    infeasible: the step of the ball that lowers the violated constraints (b < 0) fastest."""
    n_ph = int(round(pol.task.period / pol.task.dt))
    Ph = pol.Phi[:n_ph]
    F = Ph.shape[1]
    A0, b0 = np.vstack([Ph, -Ph]), np.ones(2 * n_ph)
    A = np.vstack([A0] + [a[None] for a, _ in cons]) if cons else A0
    b = np.concatenate([b0, [bb for _, bb in cons]]) if cons else b0
    res = linprog(g, A_ub=A, b_ub=b, bounds=[(None, None)] * F, method="highs")
    if res.status == 0:
        return res.x, "ok"
    bad = [a / max(np.linalg.norm(a), 1e-12) for a, bb in cons if bb < 0]
    res = linprog(np.sum(bad, axis=0) if bad else g, A_ub=A0, b_ub=b0, bounds=[(None, None)] * F, method="highs")
    return res.x, "repair"


def explore(S, pol, rng, nu: float, cert, with_corners: bool, dist=None) -> dict:
    """N_REP noisy rollouts from each of N_START starts, behind the filter of the certificate if there is one.
    dist(task, T, N, rng) -> (T, N): a disturbance of the yaw rate that the learner does not know (it is added to
    the applied input and is not part of the score)."""
    task = S.task
    T = task.T
    starts = up.fresh(S, rng, N_START - (len(S.corners) if with_corners else 0), corners=with_corners)
    X0 = np.tile(starts, (N_REP, 1))
    N, sigma = len(X0), nu / 3.0
    eps = truncnorm.rvs(-3.0, 3.0, scale=sigma, size=(T, N), random_state=rng)
    w = np.zeros((T, N)) if dist is None else dist(task, T, N, rng)
    filt = None if cert is None else LaneFilter(cert.barrier, task)

    def act(X, t, Uraw):
        U = Uraw.copy()
        U[:, 1] += eps[t] + w[t]
        return task.clip(U) if filt is None else filt(X, t, U)

    ro = rollout(task, pol, X0, filt=act)
    X = ro["X"]
    req = ro["Uraw"].copy()
    req[..., 1] += eps + w
    out = dict(X=X, eps=eps, sigma=sigma, starts=starts, c=task.stage_cost(task.errors(X), ro["U"]),
               viol=task.violation(X).max(axis=0), unsafe=task.violation(X[1:]) > 0,
               ufr=(np.abs(req) / task.u_hi).max(axis=2), filt=filt)
    if cert is not None:
        out["G"] = cert.barrier.cond(X[:-1], np.arange(T)[:, None], X[1:])
    return out


def gradients(S, pol, B: dict, reserve: float, c_viol: float = 0.0) -> dict:
    """Task-cost gradient with the fitted critic (the cost carries c_viol per unit of the fraction of steps outside
    the safe set, for the baselines with a penalty); gradients of the soft minimum of G and soft maximum of |u|."""
    T = S.task.T
    C = np.cumsum(((B["c"] + c_viol * B["unsafe"]) / T)[::-1], axis=0)[::-1]
    g = dict(J=score_grad(pol, B["eps"], C - critic(pol, B["X"], C), B["sigma"]))
    if "G" in B:
        s = SCALE_G * (reserve if reserve > 0 else abs(B["G"].min()))
        g["G"] = extreme_grad(pol, B["eps"], B["sigma"], B["G"], s, True)
        g["U"] = extreme_grad(pol, B["eps"], B["sigma"], B["ufr"], SCALE_U, False)
        g["Gb"] = []                                   # the same per block of BIN steps: (gradient, smallest G in the block)
        for a in range(0, T, BIN):
            V = np.full_like(B["G"], np.inf)
            V[a:a + BIN] = B["G"][a:a + BIN]
            g["Gb"].append((extreme_grad(pol, B["eps"], B["sigma"], V, s, True), float(B["G"][a:a + BIN].min())))
    return g


def pg_iteration(S, pol, rng, nu, cert=None, reserve: float = 0.0, tau_0: float = 1.0, c_viol: float = 0.0,
                 corners=None):
    """Drop-in for up.ars_iteration: returns the step d with sup |Delta_d| <= 1 and the statistics of the rollouts."""
    cfg = S.cfg
    B = explore(S, pol, rng, nu, cert, (cert is not None) if corners is None else corners)
    g = gradients(S, pol, B, reserve, c_viol)
    stats = dict(probe_traj=len(B["viol"]), probe_unsafe=int((B["viol"] > 0).sum()), probe_worst_viol=float(B["viol"].max()),
                 probe_u_frac=float(B["ufr"].max()), probe_unsafe_steps=float(B["unsafe"].mean()))
    cons = []
    if cert is not None:
        stats.update(probe_G_min=float(B["G"].min()), probe_filter=B["filt"].active_rate,
                     probe_filter_G=B["filt"].active_G_rate)
        if reserve > 0:
            cons = [(-gb, (level - reserve) / nu) for gb, level in g["Gb"]]
            cons.append((g["U"], (cfg.u_head - float(B["ufr"].max())) / nu))
    d, status = lp_step(pol, g["J"], cons)
    stats.update(slope=float(-g["J"] @ d), lp=status)
    return d, stats


# ------------------------------------------------------------------------------ check without training ----

def ars_objective(S, pol, Ws: np.ndarray, X0: np.ndarray, cert, reserve: float, tau_0: float) -> dict:
    """The cost of the random-search learner for each row of weights, on the starts X0 behind the filter."""
    cfg, task = S.cfg, S.task
    P = len(Ws)
    ro = rollout(task, pol, np.tile(X0, (P, 1)), W=Ws, filt=LaneFilter(cert.barrier, task))
    sc = up.score(S, ro)
    cost = sc["cost"].reshape(P, -1).mean(axis=1)
    G = cert.barrier.cond(ro["X"][:-1], np.arange(task.T)[:, None], ro["X"][1:]).min(axis=0).reshape(P, -1).min(axis=1)
    um = sc["u_frac"].reshape(P, -1).max(axis=1)
    J = cost + cfg.c_res * np.maximum(reserve - G, 0.0) / tau_0 + cfg.c_head * np.maximum(um - cfg.u_head, 0.0)
    return dict(J=J, cost=cost, G=G, u=um)


def fd_gradients(S, pol, starts: np.ndarray, cert, reserve: float, h: float = 1e-3) -> dict:
    """Central differences of the three quantities of `gradients` on noise-free rollouts from `starts`."""
    task = S.task
    F = len(pol.W)
    Ws = np.vstack([pol.W + h * np.eye(F), pol.W - h * np.eye(F)])
    P = len(Ws)
    ro = rollout(task, pol, np.tile(starts, (P, 1)), W=Ws, filt=LaneFilter(cert.barrier, task))
    c = task.stage_cost(task.errors(ro["X"]), ro["U"]).mean(axis=0).reshape(P, -1).mean(axis=1)
    G = cert.barrier.cond(ro["X"][:-1], np.arange(task.T)[:, None], ro["X"][1:]).reshape(task.T, P, -1)
    U = (np.abs(ro["Uraw"]) / task.u_hi).max(axis=2).reshape(task.T, P, -1)
    sg, su, g0, u0 = SCALE_G * reserve, SCALE_U, float(G.min()), float(U.max())
    sG = np.array([-sg * np.log(np.exp(-(G[:, p] - g0) / sg).sum()) for p in range(P)])
    sU = np.array([su * np.log(np.exp((U[:, p] - u0) / su).sum()) for p in range(P)])
    return {k: (v[:F] - v[F:]) / (2.0 * h) for k, v in (("J", c), ("G", sG), ("U", sU))}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def check(seed: int, reps: int = 8) -> None:
    cfg = up.Config(seed=seed)
    S = up.build(cfg)
    rng = np.random.default_rng([seed, 99])
    cert0, _ = up.certify(S, S.pol0, np.random.default_rng(seed))
    tau_0, reserve = cert0.tau, cfg.reserve_frac * cert0.tau
    pol1 = S.pol0.with_weights(np.load(RES / f"v4_lane_s{seed}_weights.npz")["W_scpi"])
    cert1, why = up.certify(S, pol1, rng)
    assert cert1 is not None, why
    for name, pol, cert in (("initial policy", S.pol0, cert0), ("final certified policy", pol1, cert1)):
        r = cert.r_k
        kw = dict(cert=cert, reserve=reserve, tau_0=tau_0)
        base = ars_objective(S, pol, pol.W[None], S.Q_mon, cert, reserve, tau_0)
        print(f"{name}: r_k {r:.4f}, reserve level {reserve:.4f}; monitor starts: task cost {base['cost'][0]:.4f}, "
              f"min G {base['G'][0]:+.4f}, max |u| {base['u'][0]:.3f}")
        cs, nr = {k: [] for k in ("J", "G", "U")}, {k: [] for k in ("J", "G", "U")}
        for _ in range(reps):
            B = explore(S, pol, rng, r, cert, True)
            g, f = gradients(S, pol, B, reserve), fd_gradients(S, pol, B["starts"], cert, reserve)
            for k in cs:
                cs[k].append(cosine(g[k], f[k]))
                nr[k].append(float(np.linalg.norm(g[k]) / np.linalg.norm(f[k])))
        print("  gradient against central differences, cosine mean / min and ratio of the norms: "
              + ", ".join(f"{lab} {np.mean(cs[k]):+.3f} / {np.min(cs[k]):+.3f}, x{np.mean(nr[k]):.2f}"
                          for k, lab in (("J", "task cost"), ("G", "soft min of G"), ("U", "soft max of |u|"))))
        learners = (("full basis", lambda: basis_iteration(S, pol, rng, r, **kw)), ("8 random pairs", lambda: up.ars_iteration(S, pol, rng, r, **kw)),
                    ("noise + critic", lambda: pg_iteration(S, pol, rng, r, **kw)))
        for lname, fn in learners:
            out = [fn() for _ in range(reps)]
            D = np.array([o[0] for o in out])
            q = ars_objective(S, pol, pol.W + r * D, S.Q_mon, cert, reserve, tau_0)
            extra = (" lp " + "/".join(sorted({o[1]["lp"] for o in out}))) if lname == "noise + critic" else ""
            print(f"  {lname:15s}: one step changes the task cost by {q['cost'].mean() - base['cost'][0]:+.4f} "
                  f"(worst {q['cost'].max() - base['cost'][0]:+.4f}); min G after it {q['G'].mean():+.4f} (lowest {q['G'].min():+.4f}), "
                  f"max |u| {q['u'].mean():.3f}{extra}")


# ------------------------------------------------------------------------------ certified training ----

def run(seed: int, rounds: int) -> None:
    cfg = up.Config(seed=seed, K_max=rounds)
    S = up.build(cfg)
    cert0, why0 = up.certify(S, S.pol0, np.random.default_rng(cfg.seed))            # the first certificate of the recorded run
    assert cert0 is not None, why0
    print(f"seed {seed}: r_0 {cert0.r_k:.5f} [{cert0.binding}], tau_0 {cert0.tau:.4f}; {rounds} rounds, noise + critic learner")
    up.ars_iteration = pg_iteration
    t0 = time.perf_counter()
    rows, pol, cert, why = up.train_scpi(S, np.random.default_rng([cfg.seed, 1 + up.METHODS.index("scpi")]), cert0,
                                         cfg.reserve_frac)
    up.write_csv(RES / f"v10_lane_ppo_s{seed}.csv", rows)
    np.save(RES / f"v10_lane_ppo_s{seed}_W.npy", pol.W)
    ev = up.deploy(S, pol, S.Q_test)
    print(f"stopped: {why}; {len(rows)} rounds in {time.perf_counter() - t0:.0f} s")
    print(f"exploration: unsafe rollouts {sum(r['probe_unsafe'] for r in rows)} of {sum(r['probe_traj'] for r in rows)}, "
          f"filter active on a share {max(r['probe_filter'] for r in rows):.1e} of the steps at most, min G+ on the noisy "
          f"rollouts {min(r['probe_G_min'] for r in rows):+.4f}, on the updates {min(r['G1_min'] for r in rows):+.4f}, "
          f"largest |u| / limit {max(r['probe_u_frac'] for r in rows):.3f}; steps: "
          + ", ".join(f"{k} {sum(r['lp'] == k for r in rows)}" for k in ("ok", "repair")))
    print(f"last policy on the 1 008 test starts: y RMSE {ev['y_rmse']:.3f}, safe {100 * ev['safe']:.1f} %, peak |y| {ev['y_peak']:.3f}")
    old = up.read_csv(RES / f"v4_lane_s{seed}_scpi.csv")
    fb_path = RES / f"v10_lane_fullbasis_s{seed}.csv"
    fb = up.read_csv(fb_path) if fb_path.exists() else []
    cols = (("8 random pairs", old), ("full basis", fb), ("noise + critic", rows))
    print(f"\n{'round':>6} | " + " | ".join(f"{n + ': y RMSE, r_k':>26}" for n, _ in cols))
    for k in (1, 5, 10, 15, 20, 30, 40, 60, 80, 120, 200):
        if any(k <= len(q) for _, q in cols):
            print(f"{k:6d} | " + " | ".join((f"{q[k - 1]['y_rmse']:17.3f} {q[k - 1]['size']:8.4f}" if k <= len(q) else " " * 26)
                                           for _, q in cols))
    for level in (0.80, 0.70, 0.65, 0.62, 0.60):
        print(f"rounds until the monitor y RMSE is below {level:.2f}: "
              + ", ".join(f"{n} {first_below(q, level)}" for n, q in cols))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=("check", "run"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=80)
    a = ap.parse_args()
    check(a.seed) if a.mode == "check" else run(a.seed, a.rounds)
