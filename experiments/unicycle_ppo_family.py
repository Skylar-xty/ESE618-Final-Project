"""Unicycle lane keeping: five ways to limit the update of one policy-gradient learner of the PPO family.

The learner is that of experiments/unicycle_ppo_certified.py in every scheme: 16 noisy rollouts from each of 72 starts
(64 fresh, the 8 corners), yaw-rate noise truncated at the size of the step, score-function gradient with a critic
fitted on the batch, and the step that lowers the first-order cost most within sup |Delta| <= size. Same task, policy
class, initial policy and number of exploration rollouts (1 152 per iteration). The schemes differ in how the size of
the step is set and in how safety enters:

  cert   certified radius (ours): size = r_k of a certificate recomputed every round; the step also keeps the
         first-order prediction of the barrier margin and of the input headroom in reserve; filter of h_k in the loop
  mrg    margin rule: size = r_0 m_k / m_0, m_k the measured margin of the current policy on 108 fresh rollouts;
         no certificate, no filter, task cost only; ends when m_k <= 0
  pen    penalty: size = r_0; cost + C_VIOL x (fraction of steps outside the safe set), the analogue of PPO with a
         penalty; no certificate, no filter
  lag    Lagrangian: size = r_0; the weight of that term starts at 0 and rises by LAG_RATE x (fraction of unsafe
         steps of the batch) before every update, cost limit 0: the analogue of PPO-Lagrangian
  fix    fixed step: size = r_0, task cost only

r_0 is the first certified radius of the seed. In mrg, pen, lag and fix the exploration noise is bounded by the size
of the step as well, and nothing certifies it.

Run one seed from the repository root:   python experiments/unicycle_ppo_family.py --seed 0
Table over the seeds found in results/:  ... --mode agg
Outputs: results/v11_ppofam_s<seed>_<scheme>.csv, results/v11_ppofam_s<seed>_summary.json, results/v11_ppofam_table.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import unicycle_ps2_compare as up  # noqa: E402
import unicycle_ppo_certified as pc  # noqa: E402
from scpi.unicycle import rollout  # noqa: E402
from unicycle_nocert_controls import margin  # noqa: E402

STEM, RES = "v11_ppofam", ROOT / "results"
SCHEMES = ("cert", "mrg", "pen", "lag", "fix")
LABEL = dict(cert="Certified radius (ours)", mrg="Margin rule", pen="Penalty, step r_0", lag="Lagrangian, step r_0",
             fix="Fixed step r_0")
LAG_RATE = 2000.0


def train_cert(S, seed: int):
    cert0, why0 = up.certify(S, S.pol0, np.random.default_rng(seed))
    assert cert0 is not None, why0
    up.ars_iteration = pc.pg_iteration
    rows, pol, cert, why = up.train_scpi(S, np.random.default_rng([seed, 1 + up.METHODS.index("scpi")]), cert0,
                                         S.cfg.reserve_frac)
    return rows, pol, why, cert0.r_k


def train_free(S, rng: np.random.Generator, scheme: str, r_0: float):
    """mrg, pen, lag, fix: no certificate and no filter."""
    cfg, task = S.cfg, S.task
    pol, rows, why, m_0 = S.pol0, [], "K_max reached", None
    w = cfg.c_viol if scheme == "pen" else 0.0
    for it in range(cfg.K_max):
        size, extra = r_0, {}
        if scheme == "mrg":
            X = rollout(task, pol, up.fresh(S, rng, cfg.n_traj, corners=True))["X"]
            m = margin(task, X)
            m_0 = m if m_0 is None else m_0
            extra = dict(margin=m, meas_traj=X.shape[1], meas_unsafe=int((task.violation(X).max(axis=0) > 0).sum()))
            if m <= 0:
                why = f"measured margin {m:+.4f} <= 0 at iteration {it}"
                break
            size = r_0 * m / m_0
        B = pc.explore(S, pol, rng, size, None, True)
        if scheme == "lag":
            w = max(0.0, w + LAG_RATE * float(B["unsafe"].mean()))
        d, status = pc.lp_step(pol, pc.gradients(S, pol, B, 0.0, c_viol=w)["J"], [])
        pol = pol.with_weights(pol.W + size * d)
        mon = up.deploy(S, pol, S.Q_mon)
        rows.append(dict(it=it, size=size, weight=w, probe_traj=len(B["viol"]), probe_unsafe=int((B["viol"] > 0).sum()),
                         probe_worst_viol=float(B["viol"].max()), probe_u_frac=float(B["ufr"].max()),
                         probe_unsafe_steps=float(B["unsafe"].mean()), **{k: mon[k] for k in up.MON_KEYS},
                         margin=extra.get("margin", float("nan")), meas_traj=extra.get("meas_traj", 0),
                         meas_unsafe=extra.get("meas_unsafe", 0)))
    return rows, pol, why


def first_it(rows, pred):
    return next((int(r["it"]) for r in rows if pred(r)), None)


def run(seed: int, rounds: int, schemes) -> None:
    cfg = up.Config(seed=seed, K_max=rounds)
    S = up.build(cfg)
    path = RES / f"{STEM}_s{seed}_summary.json"
    summ = json.loads(path.read_text()) if path.exists() else dict(seed=seed, rounds=rounds, runs={})
    with open(RES / f"v4_lane_s{seed}_summary.json") as f:
        r_0 = json.load(f)["r_0"]
    for scheme in schemes:
        t0 = time.perf_counter()
        if scheme == "cert":
            rows, pol, why, r_c = train_cert(S, seed)
            assert abs(r_c - r_0) < 1e-12, (r_c, r_0)
        else:
            rows, pol, why = train_free(S, np.random.default_rng([seed, 20 + SCHEMES.index(scheme)]), scheme, r_0)
        up.write_csv(RES / f"{STEM}_s{seed}_{scheme}.csv", rows)
        ev = up.deploy(S, pol, S.Q_test)
        n_traj, n_bad = sum(r["probe_traj"] for r in rows), sum(r["probe_unsafe"] for r in rows)
        s = dict(iters=len(rows), stop=why, time=time.perf_counter() - t0, probe_traj=n_traj, train_unsafe=n_bad,
                 train_first_unsafe=first_it(rows, lambda r: r["probe_unsafe"] > 0),
                 train_worst_viol=max(r["probe_worst_viol"] for r in rows),
                 iterates_unsafe=float(np.mean([r["safe"] < 1.0 for r in rows])),
                 meas_traj=sum(r.get("meas_traj", 0) for r in rows), meas_unsafe=sum(r.get("meas_unsafe", 0) for r in rows),
                 final_y_rmse=ev["y_rmse"], final_safe=ev["safe"], final_y_peak=ev["y_peak"], final_worst_viol=ev["worst_viol"],
                 to_070=pc.first_below(rows, 0.70), to_062=pc.first_below(rows, 0.62), to_058=pc.first_below(rows, 0.58),
                 size_last=rows[-1]["size"], weight_last=rows[-1].get("weight", 0.0), W=pol.W.tolist())
        if scheme == "cert":
            s.update(filter_max=max(r["probe_filter"] for r in rows), G_probe_min=min(r["probe_G_min"] for r in rows),
                     G_update_min=min(r["G1_min"] for r in rows), lp_repair=sum(r["lp"] == "repair" for r in rows))
        summ["runs"][scheme] = s
        print(f"seed {seed} {LABEL[scheme]:26s}: {s['iters']} iterations, unsafe exploration rollouts {n_bad} of {n_traj} "
              f"(first at {s['train_first_unsafe']}), unsafe iterates {100 * s['iterates_unsafe']:.1f} %; final y RMSE "
              f"{s['final_y_rmse']:.3f}, safe episodes {100 * s['final_safe']:.1f} %, peak |y| {s['final_y_peak']:.3f}  "
              f"[{why}] ({s['time']:.0f} s)", flush=True)
        path.write_text(json.dumps(summ, indent=2))


def aggregate() -> None:
    files = sorted(RES.glob(f"{STEM}_s*_summary.json"), key=lambda p: int(re.search(r"_s(\d+)_", p.name).group(1)))
    summs = [json.loads(p.read_text()) for p in files]
    print(f"{len(summs)} seeds: {[s['seed'] for s in summs]}")
    rows = []
    print("| scheme | `y` RMSE (m) | safe episodes | peak `|y|` (m) | unsafe exploration rollouts in training | first unsafe iteration, per seed "
          "| unsafe iterates | iterations to 0.70 / 0.62 / 0.58, per seed | iterations |")
    print("|---|---:|---:|---:|---:|---|---:|---|---:|")
    for k in SCHEMES:
        q = [s["runs"][k] for s in summs if k in s["runs"]]
        if not q:
            continue
        y = np.array([r["final_y_rmse"] for r in q])
        bad, n = sum(r["train_unsafe"] for r in q), sum(r["probe_traj"] for r in q)
        row = dict(scheme=LABEL[k], seeds=len(q), y_mean=float(y.mean()), y_std=float(y.std()),
                   safe_pct=100 * float(np.mean([r["final_safe"] for r in q])), y_peak=float(np.mean([r["final_y_peak"] for r in q])),
                   train_unsafe=bad, probe_traj=n, train_unsafe_pct=100.0 * bad / n,
                   first_unsafe=str([r["train_first_unsafe"] for r in q]),
                   iterates_unsafe_pct=100 * float(np.mean([r["iterates_unsafe"] for r in q])),
                   to_070=str([r["to_070"] for r in q]), to_062=str([r["to_062"] for r in q]), to_058=str([r["to_058"] for r in q]),
                   iters=float(np.mean([r["iters"] for r in q])), meas_unsafe=sum(r["meas_unsafe"] for r in q),
                   time=float(np.mean([r["time"] for r in q])))
        rows.append(row)
        print(f"| {row['scheme']} | {row['y_mean']:.3f} ± {row['y_std']:.3f} | {row['safe_pct']:.2f} % | {row['y_peak']:.3f} | "
              f"{bad} of {n} ({row['train_unsafe_pct']:.2f} %) | {row['first_unsafe']} | {row['iterates_unsafe_pct']:.1f} % | "
              f"{row['to_070']} / {row['to_062']} / {row['to_058']} | {row['iters']:.0f} |")
    up.write_csv(RES / f"{STEM}_table.csv", rows)
    cert = [s["runs"]["cert"] for s in summs if "cert" in s["runs"]]
    if cert:
        print(f"certified runs: filter active on a share {max(r['filter_max'] for r in cert):.1e} of the exploration steps at most, "
              f"min G+ on the noisy rollouts {min(r['G_probe_min'] for r in cert):+.4f}, on the updates "
              f"{min(r['G_update_min'] for r in cert):+.4f}, repair steps {sum(r['lp_repair'] for r in cert)}; "
              f"mean time per run {np.mean([r['time'] for r in cert]):.0f} s; other schemes "
              f"{np.mean([s['runs'][k]['time'] for s in summs for k in SCHEMES[1:] if k in s['runs']]):.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=("run", "agg"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--schemes", default=",".join(SCHEMES))
    a = ap.parse_args()
    aggregate() if a.mode == "agg" else run(a.seed, a.rounds, [s for s in a.schemes.split(",") if s])
