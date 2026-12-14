"""Unicycle lane keeping: the certified loop of experiments/unicycle_ps2_compare.py with a better descent direction.

The recorded certified runs take their direction from 8 random antithetic pairs of weight perturbations (ARS). The
probe experiments/ppo_exploration_probe.py finds that this direction has a cosine of about 0.64 with the gradient,
while a full basis of perturbations at the same number of rollouts, or a score-function estimate with a critic, is
at 0.998 or above. Here the certified loop is rerun with the full basis and nothing else changed: same seed and
first certificate, same cost with its reserve terms, same filter in the loop, every probe and every update of size
r_k, re-certified every round; 26 probes x 44 starts = 1 144 rollouts per round against 16 x 72 = 1 152.

Run from the repository root:   python experiments/unicycle_gradient_swap.py --rounds 80
Outputs: results/v10_lane_fullbasis_s<seed>.csv and a comparison with results/v4_lane_s<seed>_scpi.csv on the screen
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import unicycle_ps2_compare as up  # noqa: E402
from scpi.unicycle import LaneFilter, rollout  # noqa: E402

N_ROLL = 1152


def basis_iteration(S, pol, rng, nu, cert=None, reserve: float = 0.0, tau_0: float = 1.0, c_viol: float = 0.0,
                    corners=None):
    """up.ars_iteration with the perturbation directions replaced by the full coordinate basis of the weights (each
    of size sup |Delta| = 1): a central-difference gradient. The cost, the filter and the statistics are unchanged."""
    cfg, task = S.cfg, S.task
    F = len(pol.W)
    E = np.eye(F)
    E /= np.array([pol.delta_sup(e) for e in E])[:, None]
    with_corners = (cert is not None) if corners is None else corners
    n_fresh = N_ROLL // (2 * F) - (len(S.corners) if with_corners else 0)
    X0 = up.fresh(S, rng, n_fresh, corners=with_corners)
    Ws = np.concatenate([pol.W + nu * E, pol.W - nu * E])
    P = len(Ws)
    filt = None if cert is None else LaneFilter(cert.barrier, task)
    ro = rollout(task, pol, np.tile(X0, (P, 1)), W=Ws, filt=filt)
    sc = up.score(S, ro)
    J = sc["cost"].reshape(P, -1).mean(axis=1) + c_viol * sc["unsafe_steps"].reshape(P, -1).mean(axis=1)
    stats = dict(probe_traj=len(sc["viol"]), probe_unsafe=int((sc["viol"] > 0).sum()),
                 probe_worst_viol=float(sc["viol"].max()), probe_u_frac=float(sc["u_frac"].max()))
    if cert is not None:
        tt = np.arange(task.T)[:, None]
        G = cert.barrier.cond(ro["X"][:-1], tt, ro["X"][1:]).min(axis=0)
        stats.update(probe_G_min=float(G.min()), probe_filter=filt.active_rate, probe_filter_G=filt.active_G_rate)
        if reserve > 0:
            J = J + cfg.c_res * np.maximum(reserve - G.reshape(P, -1).min(axis=1), 0.0) / tau_0
            J = J + cfg.c_head * np.maximum(sc["u_frac"].reshape(P, -1).max(axis=1) - cfg.u_head, 0.0)
    g = np.linalg.solve(E @ E.T, (J[:F] - J[F:]) / (2.0 * nu)) @ E
    sup = pol.delta_sup(g)
    d = -g / sup if sup > 0 else np.zeros_like(g)
    stats["slope"] = float(sup)
    return d, stats


def first_below(rows, level: float):
    return next((int(r["it"]) + 1 for r in rows if float(r["y_rmse"]) <= level), None)


def main(seed: int, rounds: int) -> None:
    cfg = up.Config(seed=seed, K_max=rounds)
    S = up.build(cfg)
    rng = np.random.default_rng(cfg.seed)
    cert0, why0 = up.certify(S, S.pol0, rng)                       # the first certificate of the recorded run
    assert cert0 is not None, why0
    print(f"seed {seed}: r_0 {cert0.r_k:.5f} [{cert0.binding}], tau_0 {cert0.tau:.4f}; {rounds} rounds with the full basis")
    up.ars_iteration = basis_iteration
    t0 = time.perf_counter()
    rows, pol, cert, why = up.train_scpi(S, np.random.default_rng([cfg.seed, 1 + up.METHODS.index("scpi")]), cert0,
                                         cfg.reserve_frac)
    up.write_csv(ROOT / "results" / f"v10_lane_fullbasis_s{seed}.csv", rows)
    ev = up.deploy(S, pol, S.Q_test)
    print(f"stopped: {why}; {len(rows)} rounds in {time.perf_counter() - t0:.0f} s")
    print(f"training: unsafe probe trajectories {sum(r['probe_unsafe'] for r in rows)} of {sum(r['probe_traj'] for r in rows)}, "
          f"filter active on a share {max(r['probe_filter'] for r in rows):.1e} of the probe steps at most, "
          f"min G+ on the probes {min(r['probe_G_min'] for r in rows):+.4f}, on the updates {min(r['G1_min'] for r in rows):+.4f}")
    print(f"last policy on the 1 008 test starts: y RMSE {ev['y_rmse']:.3f}, safe {100 * ev['safe']:.1f} %, peak |y| {ev['y_peak']:.3f}")
    old = up.read_csv(ROOT / "results" / f"v4_lane_s{seed}_scpi.csv")
    print(f"\n{'round':>6} | {'y RMSE, 8 random pairs':>24} {'r_k':>8} | {'y RMSE, full basis':>20} {'r_k':>8}")
    for k in (1, 5, 10, 15, 20, 30, 40, 60, 80, 120, 200):
        if k <= len(rows) or k <= len(old):
            a = f"{old[k - 1]['y_rmse']:24.3f} {old[k - 1]['size']:8.4f}" if k <= len(old) else " " * 33
            b = f"{rows[k - 1]['y_rmse']:20.3f} {rows[k - 1]['size']:8.4f}" if k <= len(rows) else ""
            print(f"{k:6d} | {a} | {b}")
    for level in (0.80, 0.70, 0.65, 0.62, 0.60):
        print(f"rounds until the monitor y RMSE is below {level:.2f}: 8 random pairs {first_below(old, level)}, "
              f"full basis {first_below(rows, level)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=80)
    a = ap.parse_args()
    main(a.seed, a.rounds)
