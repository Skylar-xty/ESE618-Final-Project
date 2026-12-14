"""Unicycle lane keeping: a tanh network in place of the 13 Fourier weights of the feed-forward.

Policy: u(x, t) = -K (x - xref0(t)) + (0, rff0(t) + N_w(cos theta_t, sin theta_t)), N a tanh network 2-16-16-1 with
337 parameters, its output layer zero at the start, so that the initial policy is that of
experiments/unicycle_ps2_compare.py. The network sees the phase of the reference only: an update is a function of
time, Delta(t) = N_w'(theta_t) - N_w(theta_t), the closed-loop Jacobian does not depend on the parameters
(Corollary "feed-forward updates" of the report), and the certificate of scpi.unicycle is used unchanged.

Size of an update: the episode visits period / dt = 200 phases, so sup_t |Delta(t)| is a maximum over 200 numbers
and is computed exactly. No bound on the network is needed.

Learner: that of experiments/unicycle_ppo_certified.py (16 noisy rollouts from each of 72 starts, yaw-rate noise
truncated at the size of the step, score-function gradient with a critic fitted on the batch), with dN/dw at the
current parameters in place of the Fourier features. The step:

  1. the linear program of that learner, min g.d over sup_t |J_t d| <= 1 with the first-order reserve constraints,
     J = dN/dw (200 x 337), restricted to the leading right singular vectors of J: the largest of the subspaces
     s_i >= tol s_1, tol in SV_TOLS, on which the network follows its linearisation over the step to within LIN_TOL
     of the size of the step;
  2. the step is shortened until the exact sup_t |N_{w + size d}(theta_t) - N_w(theta_t)| <= size.

Arms (same learner, same network, 1 152 exploration rollouts per iteration):
  cert   certified radius: size = r_k, re-certified every round, reserve constraints, filter of h_k in the loop
  mrg    margin rule: size = r_0 m_k / m_0 (measured margin on 108 fresh rollouts); no certificate, no filter
  fix    fixed step: size = r_0; no certificate, no filter
The runs with the 13 Fourier weights are those of experiments/unicycle_ppo_family.py (results/v11_ppofam_*).

  --mode check   the Jacobian of the network against central differences; the task-cost gradient against central
                 differences along random directions, at a policy a few certified rounds from the start
  --mode run     the arms of --arms for one seed
  --mode agg     table over the seeds found in results/, next to the Fourier runs

Run from the repository root:   python experiments/unicycle_nn_feedforward.py --seed 0
Outputs: results/v17_lanenn_s<seed>_<arm>.csv, results/v17_lanenn_s<seed>_<arm>_W.npy,
         results/v17_lanenn_s<seed>_summary.json, results/v17_lanenn_table.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import unicycle_ps2_compare as up  # noqa: E402
import unicycle_ppo_certified as pc  # noqa: E402
from scpi.unicycle import LaneTask, rollout  # noqa: E402
from unicycle_nocert_controls import margin  # noqa: E402

STEM, RES = "v17_lanenn", ROOT / "results"
HIDDEN = 16
SV_TOLS = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3)
LIN_TOL = 0.1
ARMS = ("cert", "mrg", "fix")
LABEL = dict(cert="Certified radius (ours)", mrg="Margin rule", fix="Fixed step r_0")
FOURIER = dict(cert="cert", mrg="mrg", fix="fix")          # the arm of v11_ppofam with the same step rule


# ------------------------------------------------------------------------------ network ----

def n_params(H: int) -> int:
    return 2 * H + H + H * H + H + H + 1


def unpack(W: np.ndarray, H: int):
    W1, b1, W2, b2, w3, b3 = np.split(W, np.cumsum([2 * H, H, H * H, H, H]))
    return W1.reshape(H, 2), b1, W2.reshape(H, H), b2, w3, b3[0]


def net(W: np.ndarray, Z: np.ndarray, H: int, jac: bool = False):
    """N(z) = w3 . tanh(W2 tanh(W1 z + b1) + b2) + b3 at the rows of Z (n, 2); with jac also dN/dW (n, P)."""
    W1, b1, W2, b2, w3, b3 = unpack(W, H)
    h1 = np.tanh(Z @ W1.T + b1)
    h2 = np.tanh(h1 @ W2.T + b2)
    out = h2 @ w3 + b3
    if not jac:
        return out
    n = len(Z)
    d2 = w3 * (1.0 - h2 ** 2)
    d1 = (d2 @ W2) * (1.0 - h1 ** 2)
    J = np.concatenate([(d1[:, :, None] * Z[:, None, :]).reshape(n, -1), d1, (d2[:, :, None] * h1[:, None, :]).reshape(n, -1),
                        d2, h2, np.ones((n, 1))], axis=1)
    return out, J


def init_params(H: int, rng: np.random.Generator) -> np.ndarray:
    """Hidden layers at random (the scales of experiments/integrator_nn_policy.py), output layer zero."""
    return np.concatenate([1.5 * rng.normal(size=2 * H), rng.uniform(-1.5, 1.5, size=H), rng.normal(size=H * H) / np.sqrt(H),
                           0.3 * rng.normal(size=H), np.zeros(H + 1)])


@dataclass
class NetPolicy:
    """The interface of scpi.unicycle.TrackingPolicy that rollouts, certificates and the learner use. Phi is dN/dW at
    the current parameters: the first-order sensitivity of the yaw-rate feed-forward, step by step."""
    task: LaneTask
    K: np.ndarray
    amp0: float
    W: np.ndarray
    hidden: int = HIDDEN

    def __post_init__(self) -> None:
        task = self.task
        t = np.arange(task.T + 2)
        self.xref0 = task.reference(t, self.amp0)
        self.rff0 = np.gradient(self.xref0[:, 2], task.dt)
        th = task.theta(t)
        self.Z = np.column_stack([np.cos(th), np.sin(th)])
        self.n_ph = int(round(task.period / task.dt))
        self.ff, self.Phi = net(self.W, self.Z, self.hidden, jac=True)
        self.upd_dirs = np.array([[0.0], [0.0], [1.0]])

    def with_weights(self, W: np.ndarray) -> "NetPolicy":
        return replace(self, W=np.asarray(W, float).copy())

    def raw(self, X: np.ndarray, t_idx, W: np.ndarray | None = None) -> np.ndarray:
        """Unclipped input. t_idx: a step, or one step per state. W: (P,), or (B, P) for B blocks of states at a common step."""
        t_idx = np.asarray(t_idx)
        U = -(X - self.xref0[t_idx]) @ self.K.T
        if W is None:
            f = self.ff[t_idx]
        elif W.ndim == 1:
            f = net(W, np.atleast_2d(self.Z[t_idx]), self.hidden)
        else:
            f = np.repeat([net(w, self.Z[t_idx][None], self.hidden)[0] for w in W], X.shape[0] // len(W))
        U[:, 1] += self.rff0[t_idx] + f
        return U

    def change(self, W_new: np.ndarray) -> float:
        """sup_t |N_new(theta_t) - N(theta_t)|, exact: the maximum over the n_ph phases of the episode."""
        return float(np.abs(net(W_new, self.Z[:self.n_ph], self.hidden) - self.ff[:self.n_ph]).max())

    def closed_jac(self, X: np.ndarray) -> np.ndarray:
        return self.task.f_jac(X) - (self.task.B @ self.K)[None]


def initial_policy(S, seed: int) -> NetPolicy:
    return NetPolicy(S.task, S.pol0.K, S.pol0.amp0, init_params(HIDDEN, np.random.default_rng([seed, 777])))


# ------------------------------------------------------------------------------ step ----

def tangent_step(pol: NetPolicy, g: np.ndarray, cons: list, size: float):
    """Step 1 of the docstring. Returns d (P,) with sup_t |J_t d| <= 1, the status of the linear program, the number
    of singular directions used and the linearisation error of the step size d, relative to size."""
    Ph = pol.Phi[:pol.n_ph]
    U, s, Vt = np.linalg.svd(Ph, full_matrices=False)
    d = status = k = err = None
    for k in sorted({int((s >= tol * s[0]).sum()) for tol in SV_TOLS}, reverse=True):
        Uk, Tk = U[:, :k], Vt[:k].T / s[:k]                       # d = Tk z,  J d = Uk z
        A0, b0 = np.vstack([Uk, -Uk]), np.ones(2 * len(Uk))
        rows = [(a @ Tk, b) for a, b in cons]
        A = np.vstack([A0] + [a[None] for a, _ in rows]) if rows else A0
        b = np.concatenate([b0, [bb for _, bb in rows]]) if rows else b0
        res = linprog(g @ Tk, A_ub=A, b_ub=b, bounds=[(None, None)] * k, method="highs")
        status = "ok"
        if res.status != 0:                                       # the step that repairs the violated quantities fastest
            bad = [a / max(np.linalg.norm(a), 1e-12) for a, bb in rows if bb < 0]
            res = linprog(np.sum(bad, axis=0) if bad else g @ Tk, A_ub=A0, b_ub=b0, bounds=[(None, None)] * k, method="highs")
            status = "repair"
        d = Tk @ res.x
        exact = net(pol.W + size * d, pol.Z[:pol.n_ph], pol.hidden) - pol.ff[:pol.n_ph]
        err = float(np.abs(exact - size * (Ph @ d)).max() / size)
        if err <= LIN_TOL:
            break
    return d, status, k, err


def nn_iteration(S, pol: NetPolicy, rng, nu: float, cert=None, reserve: float = 0.0, c_viol: float = 0.0, corners=None):
    """The iteration of pc.pg_iteration for the network: returns d such that the update nu d has an exact size
    sup_t |Delta(t)| <= nu, and the statistics of the exploration rollouts."""
    cfg = S.cfg
    B = pc.explore(S, pol, rng, nu, cert, (cert is not None) if corners is None else corners)
    g = pc.gradients(S, pol, B, reserve, c_viol)
    stats = dict(probe_traj=len(B["viol"]), probe_unsafe=int((B["viol"] > 0).sum()), probe_worst_viol=float(B["viol"].max()),
                 probe_u_frac=float(B["ufr"].max()), probe_unsafe_steps=float(B["unsafe"].mean()))
    cons = []
    if cert is not None:
        stats.update(probe_G_min=float(B["G"].min()), probe_filter=B["filt"].active_rate, probe_filter_G=B["filt"].active_G_rate)
        if reserve > 0:
            cons = [(-gb, (level - reserve) / nu) for gb, level in g["Gb"]]
            cons.append((g["U"], (cfg.u_head - float(B["ufr"].max())) / nu))
    d, status, k, err = tangent_step(pol, g["J"], cons, nu)
    scale, sup = 1.0, pol.change(pol.W + nu * d)
    for _ in range(50):
        if sup <= nu:
            break
        scale *= 0.999 * nu / sup
        sup = pol.change(pol.W + scale * nu * d)
    assert sup <= nu, (sup, nu)
    stats.update(slope=float(-g["J"] @ d), lp=status, rank=k, lin_err=err, scale=scale, upd_sup=sup)
    return scale * d, stats


# ------------------------------------------------------------------------------ training ----

def train_cert(S, pol0: NetPolicy, seed: int):
    """up.train_scpi with the iteration above; the same random streams as the Fourier runs."""
    cfg = S.cfg
    cert, why0 = up.certify(S, pol0, np.random.default_rng(seed))
    assert cert is not None, why0
    r_0, tau_0 = cert.r_k, cert.tau
    rng = np.random.default_rng([seed, 1 + up.METHODS.index("scpi")])
    pol, rows, why = pol0, [], "K_max reached"
    X_old = up.deploy(S, pol, S.Q_mon, keep=True)["X"]
    for k in range(cfg.K_max):
        stop = up.stop_reason(cfg, rows, cert.r_k)
        if stop is not None:
            why = stop
            break
        t0 = time.perf_counter()
        r = cert.r_k
        d, probe = nn_iteration(S, pol, rng, r, cert=cert, reserve=cfg.reserve_frac * tau_0)
        new = pol.with_weights(pol.W + r * d)
        mon = up.deploy(S, new, S.Q_mon, barrier=cert.barrier, keep=True)        # pi_{k+1} behind the filter of h_k
        X = mon.pop("X")
        dev = float(np.linalg.norm((X - X_old) * S.scale, axis=-1).max())
        G1 = float(cert.barrier.cond(X[:-1], np.arange(S.task.T)[:, None], X[1:]).min())
        rows.append(dict(it=k, size=r, **probe, **{k_: mon[k_] for k_ in up.MON_KEYS}, w_sup=float(np.abs(new.ff[:new.n_ph]).max()),
                         mon_filter=mon["filter_active"], mon_filter_G=mon["filter_active_G"], G1_min=G1,
                         r_dual=cert.r_dual, r_tube=cert.r_tube, binding=cert.binding, tau=cert.tau, rho=cert.rho,
                         dev=dev, dev_bound=cert.tube * r, cert_time=cert.time, time=0.0))
        new_cert, why_c = up.certify(S, new, rng)
        q = rows[-1]
        q["time"] = time.perf_counter() - t0
        if k % 10 == 0 or new_cert is None:
            print(f"  round {k:3d}: r_k {q['size']:.4f} [{q['binding']}] tau {q['tau']:.4f} y_rmse {q['y_rmse']:.3f} peak "
                  f"{q['y_peak']:.3f} probe unsafe {q['probe_unsafe']} G {q['probe_G_min']:+.4f} filter {q['probe_filter']:.1e} "
                  f"lp {q['lp']} rank {q['rank']} lin {q['lin_err']:.3f} scale {q['scale']:.3f} ({q['time']:.1f}s)", flush=True)
        if new_cert is None:
            why, pol = f"no certificate for round {k + 1}: {why_c}", new
            break
        pol, cert, X_old = new, new_cert, X
    return rows, pol, why, r_0


def train_free(S, pol0: NetPolicy, rng: np.random.Generator, arm: str, r_0: float):
    """mrg, fix: no certificate and no filter (experiments/unicycle_ppo_family.py, train_free)."""
    cfg, task = S.cfg, S.task
    pol, rows, why, m_0 = pol0, [], "K_max reached", None
    for it in range(cfg.K_max):
        size, extra = r_0, {}
        if arm == "mrg":
            X = rollout(task, pol, up.fresh(S, rng, cfg.n_traj, corners=True))["X"]
            m = margin(task, X)
            m_0 = m if m_0 is None else m_0
            extra = dict(margin=m, meas_traj=X.shape[1], meas_unsafe=int((task.violation(X).max(axis=0) > 0).sum()))
            if m <= 0:
                why = f"measured margin {m:+.4f} <= 0 at iteration {it}"
                break
            size = r_0 * m / m_0
        d, probe = nn_iteration(S, pol, rng, size, corners=True)
        pol = pol.with_weights(pol.W + size * d)
        mon = up.deploy(S, pol, S.Q_mon)
        rows.append(dict(it=it, size=size, **probe, **{k: mon[k] for k in up.MON_KEYS},
                         w_sup=float(np.abs(pol.ff[:pol.n_ph]).max()), margin=extra.get("margin", float("nan")),
                         meas_traj=extra.get("meas_traj", 0), meas_unsafe=extra.get("meas_unsafe", 0)))
    return rows, pol, why


def first_it(rows, pred):
    return next((int(r["it"]) for r in rows if pred(r)), None)


def run(seed: int, rounds: int, arms) -> None:
    cfg = up.Config(seed=seed, K_max=rounds)
    S = up.build(cfg)
    pol0 = initial_policy(S, seed)
    same = np.abs(rollout(S.task, pol0, S.Q_mon)["X"] - rollout(S.task, S.pol0, S.Q_mon)["X"]).max()
    assert same == 0.0, same                                   # the network starts as the zero function
    path = RES / f"{STEM}_s{seed}_summary.json"
    summ = json.loads(path.read_text()) if path.exists() else dict(seed=seed, rounds=rounds, hidden=HIDDEN,
                                                                  n_params=n_params(HIDDEN), runs={})
    with open(RES / f"v4_lane_s{seed}_summary.json") as f:
        r_0 = json.load(f)["r_0"]
    for arm in arms:
        t0 = time.perf_counter()
        if arm == "cert":
            rows, pol, why, r_c = train_cert(S, pol0, seed)
            assert abs(r_c - r_0) < 1e-12, (r_c, r_0)
        else:
            rows, pol, why = train_free(S, pol0, np.random.default_rng([seed, 20 + ARMS.index(arm)]), arm, r_0)
        up.write_csv(RES / f"{STEM}_s{seed}_{arm}.csv", rows)
        np.save(RES / f"{STEM}_s{seed}_{arm}_W.npy", pol.W)
        ev = up.deploy(S, pol, S.Q_test)
        n_traj, n_bad = sum(r["probe_traj"] for r in rows), sum(r["probe_unsafe"] for r in rows)
        s = dict(iters=len(rows), stop=why, time=time.perf_counter() - t0, probe_traj=n_traj, train_unsafe=n_bad,
                 train_first_unsafe=first_it(rows, lambda r: r["probe_unsafe"] > 0),
                 train_worst_viol=max(r["probe_worst_viol"] for r in rows),
                 iterates_unsafe=float(np.mean([r["safe"] < 1.0 for r in rows])),
                 meas_traj=sum(r.get("meas_traj", 0) for r in rows), meas_unsafe=sum(r.get("meas_unsafe", 0) for r in rows),
                 final_y_rmse=ev["y_rmse"], final_safe=ev["safe"], final_y_peak=ev["y_peak"], final_worst_viol=ev["worst_viol"],
                 to_070=pc.first_below(rows, 0.70), to_062=pc.first_below(rows, 0.62), to_058=pc.first_below(rows, 0.58),
                 size_last=rows[-1]["size"], rank_mean=float(np.mean([r["rank"] for r in rows])),
                 scale_min=min(r["scale"] for r in rows), upd_over_size=max(r["upd_sup"] / r["size"] for r in rows),
                 lin_err_max=max(r["lin_err"] for r in rows), ff_sup=rows[-1]["w_sup"])
        if arm == "cert":
            s.update(filter_max=max(r["probe_filter"] for r in rows), G_probe_min=min(r["probe_G_min"] for r in rows),
                     G_update_min=min(r["G1_min"] for r in rows), lp_repair=sum(r["lp"] == "repair" for r in rows))
        summ["runs"][arm] = s
        print(f"seed {seed} {LABEL[arm]:24s}: {s['iters']} iterations, unsafe exploration rollouts {n_bad} of {n_traj} "
              f"(first at {s['train_first_unsafe']}), unsafe iterates {100 * s['iterates_unsafe']:.1f} %; final y RMSE "
              f"{s['final_y_rmse']:.3f}, safe episodes {100 * s['final_safe']:.1f} %, peak |y| {s['final_y_peak']:.3f}; "
              f"largest update / size {s['upd_over_size']:.4f}  [{why}] ({s['time']:.0f} s)", flush=True)
        path.write_text(json.dumps(summ, indent=2))


def aggregate() -> None:
    files = sorted(RES.glob(f"{STEM}_s*_summary.json"), key=lambda p: int(re.search(r"_s(\d+)_", p.name).group(1)))
    summs = [json.loads(p.read_text()) for p in files]
    four = [json.loads((RES / f"v11_ppofam_s{s['seed']}_summary.json").read_text()) for s in summs]
    print(f"{len(summs)} seeds: {[s['seed'] for s in summs]}")
    print("| step rule | policy | `y` RMSE (m) | safe episodes | peak `|y|` (m) | unsafe exploration rollouts | first unsafe "
          "iteration, per seed | iterations to 0.62, per seed | time per run (s) |")
    print("|---|---|---:|---:|---:|---:|---|---|---:|")
    rows = []
    for arm in ARMS:
        for name, q in (("13 Fourier weights", [s["runs"][FOURIER[arm]] for s in four if FOURIER[arm] in s["runs"]]),
                        (f"network, {n_params(HIDDEN)} parameters", [s["runs"][arm] for s in summs if arm in s["runs"]])):
            if not q:
                continue
            y = np.array([r["final_y_rmse"] for r in q])
            bad, n = sum(r["train_unsafe"] for r in q), sum(r["probe_traj"] for r in q)
            row = dict(rule=LABEL[arm], policy=name, seeds=len(q), y_mean=float(y.mean()), y_std=float(y.std()),
                       safe_pct=100 * float(np.mean([r["final_safe"] for r in q])),
                       y_peak=float(np.mean([r["final_y_peak"] for r in q])), train_unsafe=bad, probe_traj=n,
                       first_unsafe=str([r["train_first_unsafe"] for r in q]), to_062=str([r["to_062"] for r in q]),
                       iters=float(np.mean([r["iters"] for r in q])), time=float(np.mean([r["time"] for r in q])))
            rows.append(row)
            print(f"| {row['rule']} | {name} | {row['y_mean']:.3f} ± {row['y_std']:.3f} | {row['safe_pct']:.2f} % | "
                  f"{row['y_peak']:.3f} | {bad} of {n} ({100.0 * bad / n:.2f} %) | {row['first_unsafe']} | {row['to_062']} | "
                  f"{row['time']:.0f} |")
    up.write_csv(RES / f"{STEM}_table.csv", rows)
    cert = [s["runs"]["cert"] for s in summs if "cert" in s["runs"]]
    if cert:
        print(f"certified network runs: filter active on a share {max(r['filter_max'] for r in cert):.1e} of the exploration "
              f"steps at most, min G+ on the noisy rollouts {min(r['G_probe_min'] for r in cert):+.4f}, on the updates "
              f"{min(r['G_update_min'] for r in cert):+.4f}, repair steps {sum(r['lp_repair'] for r in cert)}, largest exact "
              f"update / r_k {max(r['upd_over_size'] for r in cert):.4f}, mean number of singular directions "
              f"{np.mean([r['rank_mean'] for r in cert]):.1f}, r_k at the end {np.mean([r['size_last'] for r in cert]):.4f}")


# ------------------------------------------------------------------------------ check ----

def check(seed: int, rounds: int = 3) -> None:
    rng = np.random.default_rng([seed, 5])
    W = init_params(HIDDEN, rng)
    W[-HIDDEN - 1:] = 0.3 * rng.normal(size=HIDDEN + 1)
    th = rng.uniform(0.0, 2.0 * np.pi, size=7)
    Z = np.column_stack([np.cos(th), np.sin(th)])
    _, J = net(W, Z, HIDDEN, jac=True)
    h = 1e-6
    Jfd = np.stack([(net(W + h * e, Z, HIDDEN) - net(W - h * e, Z, HIDDEN)) / (2 * h) for e in np.eye(len(W))], axis=1)
    print(f"Jacobian of the network against central differences: largest difference {np.abs(J - Jfd).max():.2e} "
          f"(largest entry {np.abs(J).max():.2f})")

    cfg = up.Config(seed=seed, K_max=rounds)
    S = up.build(cfg)
    rows, pol, why, r_0 = train_cert(S, initial_policy(S, seed), seed)
    cert, why_c = up.certify(S, pol, rng)
    assert cert is not None, why_c
    s = np.linalg.svd(pol.Phi[:pol.n_ph], compute_uv=False)
    print(f"after {len(rows)} certified rounds: r_k {cert.r_k:.4f}; singular values of dN/dw / the largest: "
          + ", ".join(f"{v:.1e}" for v in (s / s[0])[[0, 4, 9, 14, 19, 29, 49]]))
    cs = []
    for _ in range(4):
        B = pc.explore(S, pol, rng, cert.r_k, cert, True)
        g = pc.gradients(S, pol, B, cfg.reserve_frac * rows[0]["tau"])["J"]
        E = np.linalg.lstsq(pol.Phi[:pol.n_ph], rng.normal(size=(pol.n_ph, 12)), rcond=1e-2)[0].T       # 12 directions
        E /= np.abs(pol.Phi[:pol.n_ph] @ E.T).max(axis=0)[:, None]
        hh = 0.2 * cert.r_k
        Ws = np.vstack([pol.W + hh * E, pol.W - hh * E])
        ro = rollout(S.task, pol, np.tile(B["starts"], (len(Ws), 1)), W=Ws)
        c = S.task.stage_cost(S.task.errors(ro["X"]), ro["U"]).mean(axis=0).reshape(len(Ws), -1).mean(axis=1)
        fd = (c[:len(E)] - c[len(E):]) / (2 * hh)
        cs.append(pc.cosine(E @ g, fd))
    print(f"task-cost gradient along 12 random directions against central differences: cosine {np.mean(cs):+.3f} "
          f"(lowest {np.min(cs):+.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=("check", "run", "agg"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    if a.mode == "check":
        check(a.seed)
    elif a.mode == "agg":
        aggregate()
    else:
        run(a.seed, a.rounds, [s for s in a.arms.split(",") if s])
