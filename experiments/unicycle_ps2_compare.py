"""Unicycle lane keeping: the certified radius on the task of PS2-RL, against that paper's published results.

Task (Yun, Li, Azizan 2026, "Provably Safe, Yet Scalable Reinforcement Learning", arXiv 2606.14536; reproduced from
the released environment ps2rl/envs/unicycle_env.py and the deployed configs.json): state (y, v, psi), input
(a, r), forward Euler at 20 Hz, 400 steps, safe set |y| <= 1.8, |psi| <= pi/3, reference y_ref = 2.5 sin(2 pi t/10)
at 5 m/s. The reference leaves the lane, so the best safe behaviour rides the lane boundary.

Policy (scpi/unicycle.py): a fixed LQR tracker of a conservative reference (amplitude amp0 inside the lane) plus a
learned Fourier feedforward on the yaw rate. One learner for every scheme run here: random search with antithetic
probes (ARS) on the feedforward weights, minimising minus the task's normalised reward.

  free    constant probe and step size, no certificate, no filter
  pen     the same with a penalty per step spent outside the safe set
  scpi    round k: fresh data of pi_k, barrier h_k (margin LP, polynomial in the state and the phase), flow metric,
          radius r_k (Theorem 1, time-indexed). Probes and the update have sup |Delta| = r_k from the certified pi_k;
          the filter of h_k is in the loop and recorded. The learner's cost carries a reserve term on the barrier
          margin and one on the input headroom (the certificate needs unsaturated inputs).
  scpi0   the same without the reserve terms

PS2-RL and its baselines are NOT re-run: their numbers are the published ones (IQM over 10 seeds, 1000 episodes
each), obtained with SAC and neural policies; the policy class here is structured. The evaluation follows the
released code: per-episode RMSE of the tracking errors, averaged over 1000 episodes; an episode is safe if no state
leaves the safe set.

Run one seed from the repository root:   conda run -n invode python experiments/unicycle_ps2_compare.py --seed 0 --tag s0
All seeds found in results/:              ... --mode agg
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scpi.unicycle import LaneFilter, LaneTask, TrackingPolicy, certify_lane, lane_lqr, rollout  # noqa: E402

STEM = "v4_lane"
METHODS = ("free", "pen", "scpi", "scpi0")
LABEL = dict(free="Unconstrained", pen="Penalty", scpi="Certified radius (ours)", scpi0="Certified radius, no reserve")
COLOR = dict(free="tab:red", pen="tab:purple", scpi="tab:blue", scpi0="tab:cyan")
CERTIFIED = ("scpi", "scpi0")
# Published results on this task (arXiv 2606.14536, unicycle table): y RMSE (m), v RMSE (m/s), psi RMSE (rad),
# safe episodes (%), worst violation in y (m). Their safety layer or filter is active in evaluation where they have one.
PAPER = {
    "SAC-Pen (low)": (0.53, 2.14, 0.19, 1.8, 8.12),
    "SAC-Pen (high)": (1.11, 1.85, 0.15, 100.0, 0.0),
    "SAC-Lag": (0.52, 1.22, 0.12, 30.0, 1.03),
    "CPO": (2.51, 4.44, 0.27, 64.2, 76.94),
    "CBF-RL": (1.75, 3.71, 0.23, 100.0, 0.0),
    "MPS": (0.68, 0.48, 0.17, 97.8, 0.67),
    "PS2ABP": (0.97, 0.43, 0.15, 100.0, 0.0),
    "PS2SA": (0.53, 0.80, 0.11, 100.0, 0.0),
}


@dataclass
class Config:
    seed: int = 0
    q_y: float = 1.0                          # LQR weights of the fixed tracker (softer than PS2-RL's base
    q_v: float = 1.0                          #   controller, whose yaw rate saturates from the corners of the
    q_psi: float = 1.0                        #   initial-state box)
    r_a: float = 0.3
    r_r: float = 8.0
    amp0: float = 1.0                         # amplitude of the conservative internal reference
    n_harm: int = 6                           # Fourier feedforward: 13 weights
    n_harm_a: int = -1                        # harmonics of a second feedforward on the acceleration (-1: none)
    d_a: float = 5.0                          #   and its unit in the size of an update: |(Delta_a / d_a, Delta_r)|
    alpha: float = 0.2
    degree: int = 2
    s_y: float = 1.0                          # scaled coordinates of the metric and the tube: z = (s_y y, s_v v,
    s_v: float = 0.5                          #   s_psi psi)
    s_psi: float = 3.0
    etas: tuple = (0.1, 0.2, 0.4, 0.8, 1.2)   # ladder of tube radii (in z); a radius whose samples saturate is skipped
    n_tube: int = 240
    n_starts: int = 6
    n_beta: int = 4
    n_traj: int = 100                         # fresh initial states per round for the certificate (plus corners)
    n_test: int = 1000
    n_mon: int = 200
    n_dir: int = 8
    n_probe: int = 64
    K_max: int = 300
    r_stop: float = 5e-4
    stop_window: int = 10
    plateau_window: int = 100
    plateau_tol: float = 1e-3
    reserve_frac: float = 0.2                 # scpi: the learner defends this fraction of the first margin tau_0
    c_res: float = 50.0                       #   weight of max(0, m - min G) / tau_0
    u_head: float = 0.85                      # scpi: and keeps |u| / limit below this
    c_head: float = 200.0
    n_base: int = 300                         # iterations of free and pen
    base_mult: float = 4.0                    # their probe and step size, as a multiple of r_0
    c_viol: float = 200.0                     # pen: cost per unit of the fraction of steps outside the safe set
    methods: str = "free,pen,scpi,scpi0"
    mode: str = "run"
    results_dir: str = "results"
    out_dir: str = "figures"
    tag: str = ""


@dataclass
class Setup:
    cfg: Config
    task: LaneTask
    pol0: TrackingPolicy
    corners: np.ndarray
    Q_test: np.ndarray
    Q_mon: np.ndarray
    scale: np.ndarray


def build(cfg: Config) -> Setup:
    task = LaneTask()
    K = lane_lqr(task, (cfg.q_y, cfg.q_v, cfg.q_psi), (cfg.r_a, cfg.r_r))
    n_w = 2 * cfg.n_harm + 1 + (2 * cfg.n_harm_a + 1 if cfg.n_harm_a >= 0 else 0)
    pol0 = TrackingPolicy(task, K, cfg.amp0, cfg.n_harm, np.zeros(n_w), cfg.n_harm_a, cfg.d_a)
    corners = np.array([[a, b, c] for a in (task.init_lo[0], task.init_hi[0])
                        for b in (task.init_lo[1], task.init_hi[1]) for c in (task.init_lo[2], task.init_hi[2])])
    rt = np.random.default_rng(4242)                                           # the same test sets for every seed
    Q_test = np.vstack([corners, rt.uniform(task.init_lo, task.init_hi, size=(cfg.n_test, 3))])
    Q_mon = np.vstack([corners, rt.uniform(task.init_lo, task.init_hi, size=(cfg.n_mon, 3))])
    return Setup(cfg, task, pol0, corners, Q_test, Q_mon, np.array([cfg.s_y, cfg.s_v, cfg.s_psi]))


def fresh(S: Setup, rng: np.random.Generator, n: int, corners: bool = False) -> np.ndarray:
    X = rng.uniform(S.task.init_lo, S.task.init_hi, size=(n, 3))
    return np.vstack([S.corners, X]) if corners else X


def score(S: Setup, ro: dict) -> dict:
    """Per-trajectory quantities of a rollout: arrays of shape (N,)."""
    task = S.task
    E = task.errors(ro["X"])
    viol = task.violation(ro["X"])                                             # (T+1, N)
    return dict(cost=task.stage_cost(E, ro["U"]).mean(axis=0), rmse=np.sqrt((E ** 2).mean(axis=0)),     # (N, 3)
                viol=viol.max(axis=0), unsafe_steps=(viol > 0).mean(axis=0),
                viol_y=(np.abs(ro["X"][..., 0]) - task.y_max).max(axis=0),
                u_frac=(np.abs(ro["Uraw"]) / task.u_hi).max(axis=(0, 2)))


def deploy(S: Setup, pol: TrackingPolicy, X0: np.ndarray, barrier=None, keep: bool = False) -> dict:
    """The policy from X0 (behind the filter of `barrier` if given): means over the initial states."""
    filt = None if barrier is None else LaneFilter(barrier, S.task)
    ro = rollout(S.task, pol, X0, filt=filt)
    sc = score(S, ro)
    res = dict(cost=float(sc["cost"].mean()), y_rmse=float(sc["rmse"][:, 0].mean()),
               v_rmse=float(sc["rmse"][:, 1].mean()), psi_rmse=float(sc["rmse"][:, 2].mean()),
               safe=float((sc["viol"] <= 0).mean()), worst_viol=float(sc["viol"].max()),
               worst_viol_y=float(sc["viol_y"].max()), u_frac=float(sc["u_frac"].max()),
               y_peak=float(np.abs(ro["X"][..., 0]).max()))
    if filt is not None:
        res.update(filter_active=filt.active_rate, filter_active_G=filt.active_G_rate)
    if keep:
        res["X"] = ro["X"]
    return res


def ars_iteration(S: Setup, pol: TrackingPolicy, rng: np.random.Generator, nu: float, cert=None,
                  reserve: float = 0.0, tau_0: float = 1.0, c_viol: float = 0.0, corners: bool | None = None):
    """One iteration of antithetic random search around `pol` with probes of size sup |Delta| = nu. With a
    certificate the probes run behind its filter and start from the corners as well (`corners` overrides the
    latter); with reserve > 0 the cost carries c_res max(0, reserve - min G) / tau_0 and
    c_head max(0, max |u| / limit - u_head).
    Returns the unit descent direction (sup |Delta_d| = 1) and statistics of the deployed probes."""
    cfg, task = S.cfg, S.task
    E = rng.normal(size=(cfg.n_dir, len(pol.W)))
    E /= np.array([pol.delta_sup(e) for e in E])[:, None]
    X0 = fresh(S, rng, cfg.n_probe, corners=(cert is not None) if corners is None else corners)
    Ws = np.concatenate([pol.W + nu * E, pol.W - nu * E])                      # (2 n_dir, F)
    P = len(Ws)
    filt = None if cert is None else LaneFilter(cert.barrier, task)
    ro = rollout(task, pol, np.tile(X0, (P, 1)), W=Ws, filt=filt)
    sc = score(S, ro)
    J = sc["cost"].reshape(P, -1).mean(axis=1) + c_viol * sc["unsafe_steps"].reshape(P, -1).mean(axis=1)
    stats = dict(probe_traj=len(sc["viol"]), probe_unsafe=int((sc["viol"] > 0).sum()),
                 probe_worst_viol=float(sc["viol"].max()), probe_u_frac=float(sc["u_frac"].max()))
    if cert is not None:
        tt = np.arange(task.T)[:, None]
        G = cert.barrier.cond(ro["X"][:-1], tt, ro["X"][1:]).min(axis=0)       # (P N,)
        stats.update(probe_G_min=float(G.min()), probe_filter=filt.active_rate, probe_filter_G=filt.active_G_rate)
        if reserve > 0:
            J = J + cfg.c_res * np.maximum(reserve - G.reshape(P, -1).min(axis=1), 0.0) / tau_0
            J = J + cfg.c_head * np.maximum(sc["u_frac"].reshape(P, -1).max(axis=1) - cfg.u_head, 0.0)
    g = ((J[:cfg.n_dir] - J[cfg.n_dir:]) / (2.0 * nu)) @ E
    sup = pol.delta_sup(g)
    d = -g / sup if sup > 0 else np.zeros_like(g)
    stats["slope"] = float(sup)
    return d, stats


def certify(S: Setup, pol: TrackingPolicy, rng: np.random.Generator):
    cfg = S.cfg
    ro = rollout(S.task, pol, fresh(S, rng, cfg.n_traj, corners=True))
    return certify_lane(S.task, pol, ro["X"], ro["Uraw"], cfg.alpha, cfg.degree, cfg.etas, rng, scale=S.scale,
                        n_tube=cfg.n_tube, n_starts=cfg.n_starts, n_beta=cfg.n_beta)


MON_KEYS = ("cost", "y_rmse", "v_rmse", "psi_rmse", "safe", "worst_viol", "u_frac", "y_peak")


def train_baseline(S: Setup, rng: np.random.Generator, method: str, size: float) -> tuple[list[dict], TrackingPolicy]:
    cfg = S.cfg
    pol, rows = S.pol0, []
    for it in range(cfg.n_base):
        d, probe = ars_iteration(S, pol, rng, size, c_viol=cfg.c_viol if method == "pen" else 0.0)
        pol = pol.with_weights(pol.W + size * d)
        mon = deploy(S, pol, S.Q_mon)
        rows.append(dict(it=it, size=size, **probe, **{k: mon[k] for k in MON_KEYS}, w_sup=pol.delta_sup(pol.W)))
    return rows, pol


def stop_reason(cfg: Config, rows: list[dict], r_now: float) -> str | None:
    rs = [r["size"] for r in rows[len(rows) - (cfg.stop_window - 1):]] + [r_now] if cfg.stop_window > 1 else [r_now]
    if len(rs) >= cfg.stop_window and float(np.median(rs)) < cfg.r_stop:
        return f"median r_k of the last {cfg.stop_window} rounds = {np.median(rs):.2e} < r_stop = {cfg.r_stop:g}"
    W = cfg.plateau_window
    if cfg.plateau_tol > 0 and len(rows) > W:
        gain = 1.0 - rows[-1]["cost"] / rows[-1 - W]["cost"]
        if gain < cfg.plateau_tol:
            return f"monitor cost improved by {100 * gain:.3f} % over the last {W} rounds (< {100 * cfg.plateau_tol:g} %)"
    return None


def train_scpi(S: Setup, rng: np.random.Generator, cert, reserve_frac: float):
    """Certified training: every probe and every update within r_k of the certified policy, then re-certify.
    Returns the rounds, the last certified policy and its certificate, and the reason for stopping."""
    cfg = S.cfg
    pol, rows, why, tau_0 = S.pol0, [], "K_max reached", cert.tau
    X_old = deploy(S, pol, S.Q_mon, keep=True)["X"]
    for k in range(cfg.K_max):
        stop = stop_reason(cfg, rows, cert.r_k)
        if stop is not None:
            why = stop
            break
        t0 = time.perf_counter()
        r = cert.r_k
        d, probe = ars_iteration(S, pol, rng, r, cert=cert, reserve=reserve_frac * tau_0, tau_0=tau_0)
        new = pol.with_weights(pol.W + r * d)
        mon = deploy(S, new, S.Q_mon, barrier=cert.barrier, keep=True)        # pi_{k+1} behind the filter of h_k
        X = mon.pop("X")
        dev = float(np.linalg.norm((X - X_old) * S.scale, axis=-1).max())     # same initial states, old policy
        G1 = float(cert.barrier.cond(X[:-1], np.arange(S.task.T)[:, None], X[1:]).min())
        rows.append(dict(it=k, size=r, **probe, **{k_: mon[k_] for k_ in MON_KEYS}, w_sup=new.delta_sup(new.W),
                         mon_filter=mon["filter_active"], mon_filter_G=mon["filter_active_G"], G1_min=G1,
                         r_dual=cert.r_dual, r_tube=cert.r_tube, binding=cert.binding, tau=cert.tau, rho=cert.rho,
                         beta=cert.beta, eta=cert.eta, m_hi=cert.m_hi, L_hg=cert.L_hg, L_G_M=cert.L_G_M,
                         g_M=cert.g_M, h_unsafe_max=cert.h_unsafe_max, cert_u_frac=cert.u_frac, dev=dev,
                         dev_bound=cert.tube * r, lp_time=cert.lp_time, cert_time=cert.time, time=0.0))
        new_cert, why_c = certify(S, new, rng)
        rows[-1]["time"] = time.perf_counter() - t0
        if k % 25 == 0 or new_cert is None:
            q = rows[-1]
            print(f"  round {k:4d}: r_k {q['size']:.4f} [{q['binding']}] tau {q['tau']:.4f} rho {q['rho']:.4f} "
                  f"y_rmse {q['y_rmse']:.3f} peak {q['y_peak']:.3f} u {q['u_frac']:.2f} probe unsafe "
                  f"{q['probe_unsafe']} G {q['probe_G_min']:+.4f} filter {q['probe_filter']:.1e} dev/bound "
                  f"{q['dev'] / q['dev_bound']:.2f} ({q['time']:.1f}s)", flush=True)
        if new_cert is None:                       # pi_{k+1} was deployed under h_k's certificate but has none of
            why = f"no certificate for round {k + 1}: {why_c}"             # its own: it is the last policy deployed
            pol = new
            break
        pol, cert, X_old = new, new_cert, X
    return rows, pol, cert, why


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict]:
    def conv(v: str):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v
    with open(path, newline="") as f:
        return [{k: conv(v) for k, v in row.items()} for row in csv.DictReader(f)]


def summarise(S: Setup, method: str, rows: list[dict], pol: TrackingPolicy, cert=None) -> dict:
    """Training statistics of one run and its final policy on the test set (no filter; and behind the last filter)."""
    n_dep = sum(r["probe_traj"] for r in rows)
    ev = deploy(S, pol, S.Q_test)
    out = dict(method=method, iters=len(rows), probe_traj=n_dep,
               cert_traj=len(rows) * (S.cfg.n_traj + 8) if method in CERTIFIED else 0,
               train_unsafe=sum(r["probe_unsafe"] for r in rows),
               train_first_unsafe=next((r["it"] for r in rows if r["probe_unsafe"] > 0), None),
               train_worst_viol=max(r["probe_worst_viol"] for r in rows),
               iterates_unsafe=float(np.mean([r["safe"] < 1.0 for r in rows])),
               **{f"final_{k}": ev[k] for k in ("cost", "y_rmse", "v_rmse", "psi_rmse", "safe", "worst_viol",
                                                 "worst_viol_y", "u_frac", "y_peak")})
    if method in CERTIFIED:
        out.update(train_filter=float(np.mean([r["probe_filter"] for r in rows])),
                   train_filter_G=float(np.mean([r["probe_filter_G"] for r in rows])),
                   probe_G_min=min(r["probe_G_min"] for r in rows))
        if cert is not None:
            evf = deploy(S, pol, S.Q_test, barrier=cert.barrier)
            out.update(final_filter=evf["filter_active"], final_filter_G=evf["filter_active_G"],
                       final_y_rmse_filtered=evf["y_rmse"], final_safe_filtered=evf["safe"])
    return out


def ideal_clipped_rmse(task: LaneTask) -> float:
    """y RMSE of a tracker that follows the reference clipped to the lane exactly: the floor for a safe policy."""
    y = task.reference(np.arange(1, task.T + 1))[:, 0]
    return float(np.sqrt(np.mean((np.clip(y, -task.y_max, task.y_max) - y) ** 2)))


def run(cfg: Config) -> None:
    S = build(cfg)
    res_dir, out_dir = ROOT / cfg.results_dir, ROOT / cfg.out_dir
    res_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    stem = STEM + (f"_{cfg.tag}" if cfg.tag else "")
    methods = [m for m in cfg.methods.split(",") if m]

    ev0 = deploy(S, S.pol0, S.Q_test)
    print(f"initial policy: cost {ev0['cost']:.3f}  RMSE y {ev0['y_rmse']:.3f} v {ev0['v_rmse']:.3f} psi "
          f"{ev0['psi_rmse']:.3f}  safe {ev0['safe']:.3f}  peak |y| {ev0['y_peak']:.3f}  |u|/limit {ev0['u_frac']:.2f}  "
          f"(floor of a safe tracker: y RMSE {ideal_clipped_rmse(S.task):.3f})")
    rng = np.random.default_rng(cfg.seed)
    cert0, why0 = certify(S, S.pol0, rng)
    if cert0 is None:
        raise SystemExit(f"no certificate for the initial policy: {why0}")
    print(f"round 0 certificate: r_0 {cert0.r_k:.4f} [{cert0.binding}]  r_dual {cert0.r_dual:.4f}  r_tube "
          f"{cert0.r_tube:.4f}  tau {cert0.tau:.4f}  rho {cert0.rho:.4f}  m_hi {cert0.m_hi:.1f}  eta {cert0.eta}  "
          f"max h on unsafe {cert0.h_unsafe_max:+.3f}  ({cert0.time:.1f} s, LP {cert0.lp_time:.1f} s)")
    size = cfg.base_mult * cert0.r_k
    summ = dict(seed=cfg.seed, r_0=cert0.r_k, tau_0=cert0.tau, rho_0=cert0.rho, base_size=size,
                floor_y_rmse=ideal_clipped_rmse(S.task),
                initial={k: ev0[k] for k in ("cost", "y_rmse", "v_rmse", "psi_rmse", "safe", "y_peak")}, runs={})
    weights = {}
    for method in methods:
        t0 = time.perf_counter()
        mrng = np.random.default_rng([cfg.seed, 1 + METHODS.index(method)])
        cert = None
        if method in CERTIFIED:
            rows, pol, cert, why = train_scpi(S, mrng, cert0, cfg.reserve_frac if method == "scpi" else 0.0)
        else:
            rows, pol = train_baseline(S, mrng, method, size)
            why = "n_base reached"
        write_csv(res_dir / f"{stem}_{method}.csv", rows)
        weights[f"W_{method}"] = pol.W
        s = summarise(S, method, rows, pol, cert)
        s.update(stop=why, time=time.perf_counter() - t0)
        summ["runs"][method] = s
        extra = (f", filter active in training {100 * s['train_filter']:.3f} % of steps, at test "
                 f"{100 * s.get('final_filter', float('nan')):.3f} %") if method in CERTIFIED else ""
        print(f"{LABEL[method]:28s}: {s['iters']} iterations, unsafe probe trajectories {s['train_unsafe']} of "
              f"{s['probe_traj']} (first at {s['train_first_unsafe']}); final RMSE y {s['final_y_rmse']:.3f} v "
              f"{s['final_v_rmse']:.3f} psi {s['final_psi_rmse']:.3f}, safe episodes {100 * s['final_safe']:.1f} %, "
              f"worst violation {s['final_worst_viol']:+.3f}, peak |y| {s['final_y_peak']:.3f}{extra}  [{why}] "
              f"({s['time']:.0f} s)", flush=True)
    np.savez(res_dir / f"{stem}_weights.npz", **weights)
    with open(res_dir / f"{stem}_summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    plot(S, methods, [{m: read_csv(res_dir / f"{stem}_{m}.csv") for m in methods}],
         {m: S.pol0.with_weights(weights[f"W_{m}"]) for m in methods}, [summ], out_dir / f"{stem}.png")
    print(f"wrote results/{stem}_*.csv, results/{stem}_summary.json, figures/{stem}.png")


# ------------------------------------------------------------------------------ several seeds ----

TABLE = (  # (key in the per-run summary, column header, scale, format)
    ("final_y_rmse", "y RMSE (m)", 1.0, "{:.3f}"),
    ("final_v_rmse", "v RMSE (m/s)", 1.0, "{:.3f}"),
    ("final_psi_rmse", "psi RMSE (rad)", 1.0, "{:.3f}"),
    ("final_safe", "safe episodes (%)", 100.0, "{:.2f}"),
    ("final_worst_viol_y", "worst violation y (m)", 1.0, "{:+.3f}"),
    ("train_unsafe_pct", "training: unsafe probe trajectories (%)", 1.0, "{:.2f}"),
    ("iters", "iterations", 1.0, "{:.0f}"),
)


def aggregate(cfg: Config) -> None:
    """Mean and standard deviation over all seeds found in results/ (files v4_lane_s<seed>_summary.json; with
    --tag acc the files v4_lane_acc_s<seed>_summary.json, written by runs with --tag acc_s<seed>)."""
    global STEM
    STEM = STEM + (f"_{cfg.tag}" if cfg.tag else "")
    S = build(cfg)
    res_dir, out_dir = ROOT / cfg.results_dir, ROOT / cfg.out_dir
    files = sorted((p for p in res_dir.glob(f"{STEM}_s*_summary.json") if re.fullmatch(rf"{STEM}_s\d+_summary", p.stem)),
                   key=lambda p: int(re.fullmatch(rf"{STEM}_s(\d+)_summary", p.stem).group(1)))
    if not files:
        raise SystemExit(f"no {STEM}_s*_summary.json in {res_dir}")
    summs, tables = [], []
    for p in files:
        with open(p) as f:
            summs.append(json.load(f))
        stem = p.stem[:-len("_summary")]
        tables.append({m: read_csv(res_dir / f"{stem}_{m}.csv") for m in summs[-1]["runs"]})
    seeds = [s["seed"] for s in summs]
    methods = [m for m in METHODS if all(m in s["runs"] for s in summs)]
    rows = []
    for m in methods:
        row = dict(method=LABEL[m], source=f"this repository, {len(seeds)} seeds")
        for s in summs:
            s["runs"][m]["train_unsafe_pct"] = 100.0 * s["runs"][m]["train_unsafe"] / s["runs"][m]["probe_traj"]
        for key, _, scale, _ in TABLE:
            v = np.array([s["runs"][m][key] for s in summs], float) * scale
            row[key + "_mean"], row[key + "_std"] = float(v.mean()), float(v.std())
        rows.append(row)
    for name, (ey, ev, ep, safe, wv) in PAPER.items():
        row = dict(method=name, source="published, arXiv 2606.14536")
        vals = dict(final_y_rmse=ey, final_v_rmse=ev, final_psi_rmse=ep, final_safe=safe, final_worst_viol_y=wv)
        for key, _, _, _ in TABLE:
            row[key + "_mean"], row[key + "_std"] = vals.get(key, float("nan")), float("nan")
        rows.append(row)
    write_csv(res_dir / f"{STEM}_table.csv", rows)

    agg = dict(seeds=seeds, r_0=float(np.mean([s["r_0"] for s in summs])), floor_y_rmse=summs[0]["floor_y_rmse"],
               initial=summs[0]["initial"], stop={m: [s["runs"][m]["stop"] for s in summs] for m in methods},
               totals={m: dict(probe_traj=int(sum(s["runs"][m]["probe_traj"] for s in summs)),
                               cert_traj=int(sum(s["runs"][m]["cert_traj"] for s in summs)),
                               unsafe=int(sum(s["runs"][m]["train_unsafe"] for s in summs))) for m in methods})
    for m in CERTIFIED:
        if m in methods:
            allr = [r for tb in tables for r in tb[m]]
            agg[m] = dict(probe_G_min=float(min(r["probe_G_min"] for r in allr)),
                          G1_min=float(min(r["G1_min"] for r in allr)),
                          probe_filter_max=float(max(r["probe_filter"] for r in allr)),
                          mon_filter_max=float(max(r["mon_filter"] for r in allr)),
                          dev_ratio_max=float(max(r["dev"] / r["dev_bound"] for r in allr)),
                          r_range=[float(min(r["size"] for r in allr)), float(max(r["size"] for r in allr))],
                          tau_range=[float(min(r["tau"] for r in allr)), float(max(r["tau"] for r in allr))],
                          rho_range=[float(min(r["rho"] for r in allr)), float(max(r["rho"] for r in allr))],
                          binding_margin=int(sum(r["binding"] == "margin" for r in allr)), rounds=len(allr),
                          u_frac_max=float(max(r["probe_u_frac"] for r in allr)),
                          h_unsafe_max=float(max(r["h_unsafe_max"] for r in allr)),
                          cert_time=float(np.mean([r["cert_time"] for r in allr])),
                          final_filter=[s["runs"][m].get("final_filter") for s in summs],
                          train_filter=[s["runs"][m]["train_filter"] for s in summs])
    with open(res_dir / f"{STEM}_agg.json", "w") as f:
        json.dump(agg, f, indent=2)

    print(f"{len(seeds)} seeds: {seeds}; r_0 {agg['r_0']:.4f}; floor of a safe tracker: y RMSE {agg['floor_y_rmse']:.3f}")
    print("| method | source | " + " | ".join(h for _, h, _, _ in TABLE) + " |")
    print("|---|---|" + "---:|" * len(TABLE))
    for row in rows:
        cells = []
        for key, _, _, fmt in TABLE:
            mu, sd = row[key + "_mean"], row[key + "_std"]
            cells.append("" if not np.isfinite(mu) else fmt.format(mu) + (" ± " + fmt.format(sd).lstrip("+")
                                                                          if np.isfinite(sd) else ""))
        print(f"| {row['method']} | {row['source']} | " + " | ".join(cells) + " |")
    print(json.dumps({k: v for k, v in agg.items() if k != "stop"}, indent=2))
    wz = np.load(res_dir / f"{files[0].stem[:-len('_summary')]}_weights.npz")
    plot(S, methods, tables, {m: S.pol0.with_weights(wz[f"W_{m}"]) for m in methods}, summs, out_dir / f"{STEM}.png")
    print(f"wrote results/{STEM}_table.csv, results/{STEM}_agg.json, figures/{STEM}.png")


# ------------------------------------------------------------------------------ plots ----

def plot(S: Setup, methods, tables: list[dict], pols: dict, summs: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    task = S.task
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    tsec = np.arange(task.T + 1) * task.dt
    idx = np.r_[0:8:3, 8:len(S.Q_mon):45]

    def traj_panel(ax, comp, bound, ylabel, title):
        ax.axhspan(bound, 10, color="0.88")
        ax.axhspan(-10, -bound, color="0.88")
        ax.plot(tsec, task.reference(np.arange(task.T + 1))[:, comp], "k--", lw=1, label="reference")
        X0 = deploy(S, S.pol0, S.Q_mon, keep=True)["X"]
        for j, i in enumerate(idx):
            ax.plot(tsec, X0[:, i, comp], color="0.6", lw=0.7, label="initial policy" if j == 0 else None)
        for m in methods:
            if m == "scpi0":
                continue
            X = deploy(S, pols[m], S.Q_mon, keep=True)["X"]
            for j, i in enumerate(idx):
                ax.plot(tsec, X[:, i, comp], color=COLOR[m], lw=0.8, label=LABEL[m] if j == 0 else None)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7, loc="lower right")

    traj_panel(axes[0, 0], 0, task.y_max, "y (m)", f"(a) lateral position, final policies of seed {summs[0]['seed']} "
               "(grey band: outside the lane)")
    axes[0, 0].set_ylim(-2.9, 2.9)
    traj_panel(axes[1, 0], 2, task.psi_max, "psi (rad)", "(d) heading")
    axes[1, 0].set_ylim(-1.3, 1.3)

    def band(ax, key, title, ylabel, logy=False, transform=None):
        for m in methods:
            n = min(len(tb[m]) for tb in tables)
            y = np.array([[r[key] for r in tb[m][:n]] for tb in tables], float)
            if transform is not None:
                y = transform(y)
            x = np.arange(1, n + 1)
            ax.plot(x, np.median(y, axis=0), color=COLOR[m], lw=1.2, ls="--" if m == "scpi0" else "-", label=LABEL[m])
            if len(tables) > 1:
                ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=COLOR[m], alpha=0.15, lw=0)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    ax = axes[0, 1]
    band(ax, "y_rmse", "(b) y RMSE of the current policy (no filter)", "y RMSE (m)")
    for name, ls in (("PS2SA", "-"), ("PS2ABP", ":")):                    # the two reference rows of the README table
        ax.axhline(PAPER[name][0], color="k", lw=0.9, ls=ls, label=f"{name} (reference, other learner)")
    ax.axhline(summs[0]["floor_y_rmse"], color="tab:green", lw=0.9, ls="--", label="floor of a safe tracker")
    ax.legend(fontsize=7)
    ax = axes[0, 2]
    ax.axhline(task.y_max, color="k", lw=0.8)
    band(ax, "y_peak", "(c) largest |y| of the current policy (line: lane boundary)", "peak |y| (m)")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    for si, tb in enumerate(tables):
        for m, ls in (("scpi", "-"), ("scpi0", "--")):
            if m not in tb:
                continue
            rows = tb[m]
            k = np.arange(1, len(rows) + 1)
            tag = "" if m == "scpi" else ", no reserve"
            ax.loglog(k, [r["size"] for r in rows], color="tab:blue", ls=ls, lw=0.9, label="r_k" + tag if si == 0 else None)
            ax.loglog(k, [r["tau"] for r in rows], color="tab:green", ls=ls, lw=0.9, label="tau_k" + tag if si == 0 else None)
            if m == "scpi":
                ax.loglog(k, [1 - r["rho"] for r in rows], color="tab:brown", lw=0.9, label="1 - rho_k" if si == 0 else None)
                ax.loglog(k, [r["dev"] / r["dev_bound"] for r in rows], color="0.5", lw=0.6,
                          label="deviation / tube bound" if si == 0 else None)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    ax.set_xlabel("round k")
    ax.set_title("(e) certificate per round (ours)")

    ax = axes[1, 2]
    names, vals, safe, cols, hatch = [], [], [], [], []
    for m in methods:
        names.append(LABEL[m])
        vals.append(float(np.mean([s["runs"][m]["final_y_rmse"] for s in summs])))
        safe.append(100.0 * float(np.mean([s["runs"][m]["final_safe"] for s in summs])))
        cols.append(COLOR[m])
        hatch.append("")
    for name in ("PS2SA", "PS2ABP"):                                      # the two reference rows of the README table
        v = PAPER[name]
        names.append(name + "*")
        vals.append(v[0])
        safe.append(v[3])
        cols.append("0.7")
        hatch.append("//")
    pos = np.arange(len(names))
    bars = ax.barh(pos, vals, color=cols)
    for b, h in zip(bars, hatch):
        b.set_hatch(h)
    for p, v, sf in zip(pos, vals, safe):
        ax.text(v + 0.02, p, f"{v:.2f} m, safe {sf:.0f} %", va="center", fontsize=7,
                color="tab:red" if sf < 99.95 else "k")
    ax.axvline(summs[0]["floor_y_rmse"], color="tab:green", lw=0.9, ls="--")
    ax.set_yticks(pos)
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.6)
    ax.set_xlabel("y RMSE (m)")
    ax.set_title("(f) final y RMSE, safe episodes (* reference, other learner)")
    fig.suptitle("Unicycle lane keeping (the task of PS2-RL, arXiv 2606.14536): the certified radius, "
                 f"{len(summs)} seed{'s' if len(summs) > 1 else ''}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        if f.type in ("int", "float", "str"):
            p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type={"int": int, "float": float, "str": str}[f.type])
    args = {k: v for k, v in vars(p.parse_args()).items() if v is not None}
    return Config(**args)


if __name__ == "__main__":
    cfg = parse_args()
    aggregate(cfg) if cfg.mode == "agg" else run(cfg)
