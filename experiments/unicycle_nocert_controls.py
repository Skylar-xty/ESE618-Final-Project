"""Unicycle lane keeping: controls without a certificate, with step sizes of the order of the certified radius.

Question: is the certified scheme of experiments/unicycle_ps2_compare.py safe in training because of its
certificates, or only because its steps are small? The existing baselines (free, pen) use a step of 4 r_0, so they
do not separate the two. The controls here use the same task, policy class, learner and number of probes, start from
the same policy, learn no barrier and no metric and run no filter:

  fix     constant probe and step size r_0 (the first certified radius of the seed); the learner's cost is the
          task cost
  fixpen  the same with the penalty of `pen` (c_viol per unit of the fraction of steps outside the safe set)
  clr     probe and step size r_0 * m_k / m_0, where m_k is the measured margin of the current policy on fresh
          rollouts (as many as a certificate uses): the smallest of (y_max - |y|) / y_max and
          (psi_max - |psi|) / psi_max along them. Task cost only. The run ends when m_k <= 0.
  clr4, clr16   the same with 4 and 16 times that step: how much the rule depends on its constant

r_0 is the only number taken from the certified run (results/v4_lane_s<seed>_summary.json). The probes start from
fresh initial states and from the 8 corners of the initial box, as those of the certified scheme do.

Run from the repository root:   python experiments/unicycle_nocert_controls.py --seed 0
Table over the seeds, with the recorded runs of unicycle_ps2_compare.py:   ... --mode agg
Outputs: results/v4_lanectl_s<seed>_<method>.csv, results/v4_lanectl_s<seed>_summary.json,
results/v4_lanectl_table.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import unicycle_ps2_compare as up  # noqa: E402
from scpi.unicycle import rollout  # noqa: E402

STEM = "v4_lanectl"
METHODS = ("fix", "fixpen", "clr", "clr4", "clr16")
LABEL = dict(fix="Fixed step r_0", fixpen="Fixed step r_0, penalty", clr="Step r_0 m_k / m_0 (measured margin)",
             clr4="Step 4 r_0 m_k / m_0", clr16="Step 16 r_0 m_k / m_0",
             free="Unconstrained, step 4 r_0", pen="Penalty, step 4 r_0", scpi="Certified radius (ours)",
             scpi0="Certified radius, no reserve")


def margin(task, X: np.ndarray) -> float:
    """Smallest normalised distance to the faces of the safe set along the trajectories X (T+1, N, 3)."""
    return float(np.minimum((task.y_max - np.abs(X[..., 0])) / task.y_max,
                            (task.psi_max - np.abs(X[..., 2])) / task.psi_max).min())


def train(S: up.Setup, rng: np.random.Generator, method: str, r_0: float):
    cfg = S.cfg
    pol, rows, why, m_0 = S.pol0, [], "n_base reached", None
    mult = float(method[3:] or 1.0) if method.startswith("clr") else 1.0
    for it in range(cfg.n_base):
        size, extra = r_0, {}
        if method.startswith("clr"):
            X = rollout(S.task, pol, up.fresh(S, rng, cfg.n_traj, corners=True))["X"]
            m = margin(S.task, X)
            m_0 = m if m_0 is None else m_0
            extra = dict(margin=m, meas_traj=X.shape[1], meas_unsafe=int((S.task.violation(X).max(axis=0) > 0).sum()))
            if m <= 0:
                why = f"measured margin {m:+.4f} <= 0 at iteration {it}"
                break
            size = mult * r_0 * m / m_0
        d, probe = up.ars_iteration(S, pol, rng, size, c_viol=cfg.c_viol if method == "fixpen" else 0.0, corners=True)
        pol = pol.with_weights(pol.W + size * d)
        mon = up.deploy(S, pol, S.Q_mon)
        rows.append(dict(it=it, size=size, **probe, **{k: mon[k] for k in up.MON_KEYS}, w_sup=pol.delta_sup(pol.W),
                         **extra))
        if it % 50 == 0:
            q = rows[-1]
            print(f"  {method:6s} it {it:3d}: size {size:.4f}  y_rmse {q['y_rmse']:.3f}  peak {q['y_peak']:.3f}  "
                  f"probe unsafe {q['probe_unsafe']}  monitor safe {q['safe']:.3f}", flush=True)
    return rows, pol, why


def first_below(rows: list[dict], level: float):
    return next((r["it"] + 1 for r in rows if r["y_rmse"] <= level), None)


def run(seed: int) -> None:
    cfg = up.Config(seed=seed)
    S = up.build(cfg)
    res = ROOT / cfg.results_dir
    with open(res / f"v4_lane_s{seed}_summary.json") as f:
        r_0 = json.load(f)["r_0"]
    print(f"seed {seed}: r_0 = {r_0:.5f} from the certified run")
    summ = dict(seed=seed, r_0=r_0, runs={})
    weights = {}
    for j, method in enumerate(METHODS):
        t0 = time.perf_counter()
        rows, pol, why = train(S, np.random.default_rng([seed, 11 + j]), method, r_0)
        up.write_csv(res / f"{STEM}_s{seed}_{method}.csv", rows)
        weights[f"W_{method}"] = pol.W
        s = up.summarise(S, method, rows, pol)
        s.update(stop=why, time=time.perf_counter() - t0, size_last=rows[-1]["size"],
                 meas_traj=sum(r.get("meas_traj", 0) for r in rows),
                 meas_unsafe=sum(r.get("meas_unsafe", 0) for r in rows))
        summ["runs"][method] = s
        print(f"{LABEL[method]:42s}: {s['iters']} iterations, unsafe probe trajectories {s['train_unsafe']} of "
              f"{s['probe_traj']} (first at {s['train_first_unsafe']}), unsafe iterates {100 * s['iterates_unsafe']:.1f} %; "
              f"final y RMSE {s['final_y_rmse']:.3f}, safe episodes {100 * s['final_safe']:.1f} %, worst violation "
              f"{s['final_worst_viol']:+.3f}, peak |y| {s['final_y_peak']:.3f}  [{why}] ({s['time']:.0f} s)", flush=True)
    np.savez(res / f"{STEM}_s{seed}_weights.npz", **weights)
    with open(res / f"{STEM}_s{seed}_summary.json", "w") as f:
        json.dump(summ, f, indent=2)


def aggregate() -> None:
    res = ROOT / "results"
    seeds = sorted(int(p.stem.split("_s")[1].split("_")[0]) for p in res.glob(f"{STEM}_s*_summary.json"))
    runs: dict[str, list] = {}
    for seed in seeds:
        with open(res / f"{STEM}_s{seed}_summary.json") as f:
            ctl = json.load(f)["runs"]
        with open(res / f"v4_lane_s{seed}_summary.json") as f:
            old = json.load(f)["runs"]
        for m, s in list(ctl.items()) + list(old.items()):
            stem = STEM if m in METHODS else "v4_lane"
            rows = up.read_csv(res / f"{stem}_s{seed}_{m}.csv")
            s = dict(s, to_070=first_below(rows, 0.70), to_062=first_below(rows, 0.62),
                     worst_train=max(r["probe_worst_viol"] for r in rows))
            runs.setdefault(m, []).append(s)
    order = [m for m in ("scpi", "scpi0", "fix", "fixpen", "clr", "clr4", "clr16", "pen", "free") if m in runs]
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    table = []
    print(f"seeds {seeds}")
    print("| scheme | y RMSE (m) | safe episodes (%) | peak abs y (m) | training: unsafe probe trajectories | "
          "first unsafe iteration per seed | unsafe iterates (%) | worst violation in training | iterations to "
          "0.70 / 0.62 per seed | iterations |")
    print("|---|---:|---:|---:|---:|---|---:|---:|---|---:|")
    for m in order:
        R = runs[m]
        un, tot = sum(s["train_unsafe"] for s in R), sum(s["probe_traj"] for s in R)
        row = dict(method=LABEL[m], y_rmse_mean=float(np.mean([s["final_y_rmse"] for s in R])),
                   y_rmse_std=float(np.std([s["final_y_rmse"] for s in R])),
                   safe_pct=float(100 * np.mean([s["final_safe"] for s in R])),
                   y_peak=float(np.mean([s["final_y_peak"] for s in R])), train_unsafe=un, probe_traj=tot,
                   train_unsafe_pct=100.0 * un / tot, first_unsafe=str([s["train_first_unsafe"] for s in R]),
                   iterates_unsafe_pct=float(100 * np.mean([s["iterates_unsafe"] for s in R])),
                   worst_train=float(max(s["worst_train"] for s in R)),
                   to_070=str([s["to_070"] for s in R]), to_062=str([s["to_062"] for s in R]),
                   iters=float(np.mean([s["iters"] for s in R])))
        table.append(row)
        print(f"| {row['method']} | {ms([s['final_y_rmse'] for s in R])} | {row['safe_pct']:.2f} | {row['y_peak']:.3f} | "
              f"{un} of {tot} ({row['train_unsafe_pct']:.2f} %) | {row['first_unsafe']} | "
              f"{row['iterates_unsafe_pct']:.1f} | {row['worst_train']:+.3f} | {row['to_070']} / {row['to_062']} | "
              f"{row['iters']:.0f} |")
    up.write_csv(res / f"{STEM}_table.csv", table)
    print(f"wrote results/{STEM}_table.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="run", choices=("run", "agg"))
    a = ap.parse_args()
    aggregate() if a.mode == "agg" else run(a.seed)
