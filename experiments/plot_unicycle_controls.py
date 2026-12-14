"""Figure for the controls without a certificate on the unicycle lane task (experiments/unicycle_nocert_controls.py)
against the certified run (experiments/unicycle_ps2_compare.py, scheme scpi), from the stored per-seed tables.

Three panels:
  (a) the largest |y| on the monitoring rollouts after each update, per scheme (median and range over the seeds);
  (b) the distance left to the lane edge, y_max - max |y|, on a logarithmic axis: where each safe scheme ends;
  (c) the share of training (probe) trajectories that leave the safe set, per scheme.

Run from the repository root:   python experiments/plot_unicycle_controls.py
Output: figures/v4_lanectl.png
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures" / "v4_lanectl.png"
SEEDS = range(5)
FILES = dict(scpi="v4_lane_s{}_scpi.csv", clr="v4_lanectl_s{}_clr.csv", clr4="v4_lanectl_s{}_clr4.csv",
             clr16="v4_lanectl_s{}_clr16.csv", fix="v4_lanectl_s{}_fix.csv", fixpen="v4_lanectl_s{}_fixpen.csv")
NAME = dict(scpi="certified radius (ours)", clr="margin rule, constant x 1", clr4="margin rule, constant x 4",
            clr16="margin rule, constant x 16", fix="fixed step $r_0$", fixpen="fixed step $r_0$, penalty")
Y_MAX, FLOOR = 1.8, 1e-9


def load() -> dict:
    """runs[scheme] = list over the seeds of dicts of float arrays (it, y_peak, probe_traj, probe_unsafe)."""
    runs = {}
    for key, pat in FILES.items():
        runs[key] = []
        for s in SEEDS:
            path = RES / pat.format(s)
            if not path.exists():
                continue
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            runs[key].append({c: np.array([float(r[c]) for r in rows]) for c in ("it", "y_peak", "probe_traj", "probe_unsafe")})
    return runs


def stack(seq: list[np.ndarray]) -> np.ndarray:
    """Arrays of different lengths as rows of one array, padded with nan."""
    A = np.full((len(seq), max(len(a) for a in seq)), np.nan)
    for i, a in enumerate(seq):
        A[i, :len(a)] = a
    return A


def summary(A: np.ndarray, min_n: int = 3):
    """Median, smallest and largest over the rows, where at least min_n rows have a value."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                    # columns past the end of every run
        n = np.isfinite(A).sum(axis=0)
        med, lo, hi = np.nanmedian(A, axis=0), np.nanmin(A, axis=0), np.nanmax(A, axis=0)
    for v in (med, lo, hi):
        v[n < min_n] = np.nan
    return med, lo, hi


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, second, muted, grid = "#0b0b0b", "#52514e", "#898781", "#e4e3df"
    blue, orange, red, wash = "#2a78d6", "#eb6834", "#d03b3b", "#f6e3e3"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": second, "axes.labelcolor": ink, "xtick.color": second,
                         "ytick.color": second, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6, "legend.frameon": False})
    style = dict(scpi=dict(color=blue, ls="-"), clr=dict(color=orange, ls="-"), clr4=dict(color=orange, ls="--"),
                 clr16=dict(color=orange, ls=":"), fix=dict(color=muted, ls="-"), fixpen=dict(color=muted, ls="--"))
    runs = load()
    n_seed = len(runs["scpi"])
    peak = {k: stack([r["y_peak"] for r in v]) for k, v in runs.items()}
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.7), gridspec_kw=dict(width_ratios=[1.0, 1.0, 0.95]))

    # (a) largest |y| after each update
    ax = axs[0]
    ax.axhspan(Y_MAX, 3.0, color=wash, lw=0, zorder=0)
    ax.axhline(Y_MAX, color=red, lw=1.2, zorder=1)
    ax.text(318, Y_MAX + 0.03, "outside the lane", color=second, fontsize=8, ha="right", va="bottom")
    handles = {}
    for k in ("fix", "clr4", "clr", "scpi"):
        med, lo, hi = summary(peak[k])
        x = np.arange(len(med))
        ax.fill_between(x, lo, hi, color=style[k]["color"], alpha=0.15, lw=0)
        handles[k], = ax.plot(x, med, lw=2.0, label=NAME[k], **style[k])
    for r in runs["clr16"]:                                                # a few iterations per seed: points
        handles["clr16"], = ax.plot(r["it"], r["y_peak"], ls=":", lw=1.2, marker="o", ms=5, color=orange, mec="white",
                                    mew=0.8, label=NAME["clr16"], zorder=4)
    first16 = np.array([r["y_peak"][0] for r in runs["clr16"]])
    probe16 = sum(int(r["probe_unsafe"][0] > 0) for r in runs["clr16"])
    ax.annotate(f"x 16: probe trajectories leave the lane\nat the first iteration in {probe16} of {len(first16)} seeds",
                xy=(1.5, float(first16.max())), xytext=(40, 2.30), fontsize=8, color=ink,
                arrowprops=dict(arrowstyle="-", color=second, lw=0.7))
    med_fix = summary(peak["fix"])[0]
    cross = [int(np.argmax(r["y_peak"] > Y_MAX)) for r in runs["fix"]]
    ax.text(300, float(np.nanmax(med_fix)) + 0.04, f"fixed step: outside from iteration {min(cross)}-{max(cross)}",
            fontsize=8, color=ink, ha="right", va="bottom")
    med_c = summary(peak["scpi"])[0]
    last_c = int(np.flatnonzero(np.isfinite(med_c))[-1])
    ax.text(last_c + 5, med_c[last_c] - 0.02, f"certified: stays near {med_c[last_c]:.2f}", fontsize=8, color=ink, va="top")
    ax.set_xlim(-4, 320)
    ax.set_ylim(1.05, 2.85)
    ax.set_xlabel("iteration")
    ax.set_ylabel("largest $|y|$ on the monitoring rollouts (m)")
    ax.set_title("(a) How close to the lane edge each scheme goes", loc="left", fontsize=10, color=ink)
    ax.legend(handles=[handles[k] for k in ("scpi", "clr", "clr4", "clr16", "fix")], loc="lower right", fontsize=8,
              title=f"median and range over {n_seed} seeds", title_fontsize=8)

    # (b) distance left to the edge
    ax = axs[1]
    ends = {}
    for k in ("fix", "clr4", "clr", "scpi"):
        D = Y_MAX - peak[k]
        for row in D:                                  # a run is drawn while it is more than FLOOR inside the lane
            out = np.flatnonzero(~(row > FLOOR))
            if len(out):
                row[out[0]:] = np.nan
        for row in D:
            ax.plot(np.arange(len(row)), row, lw=0.7, alpha=0.35, **style[k])
        med = summary(D)[0]
        ax.plot(np.arange(len(med)), med, lw=2.0, label=NAME[k], **style[k])
        j = int(np.flatnonzero(np.isfinite(med))[-1])
        ends[k] = (j, float(med[j]))
        if k in ("fix", "clr4"):                                           # the line ends inside the plot: mark it
            ax.plot([j], [med[j]], marker="o", ms=6, color=style[k]["color"], mec="white", mew=1.0, zorder=5)

    def sci(v: float) -> str:
        e = int(np.floor(np.log10(v)))
        return f"${v / 10 ** e:.0f}\\times10^{{{e}}}$"

    j, v = ends["scpi"]
    ax.text(j + 6, v, f"certified: {v:.2f} m left", fontsize=8, color=ink, va="center")
    j, v = ends["clr"]
    ax.text(j - 4, v * 2.5, f"x 1: {sci(v)} m left", fontsize=8, color=ink, ha="right", va="bottom")
    j, v = ends["clr4"]
    n4 = [len(r["it"]) for r in runs["clr4"]]
    ax.text(j + 8, v * 1.5, f"x 4: closer than $10^{{-9}}$ m by iteration {j + 1};\nthe runs end on the edge "
            f"(iteration {min(n4)}-{max(n4)})", fontsize=8, color=ink, va="center")
    j, v = ends["fix"]
    ax.text(j + 8, v, "fixed step: crosses the edge", fontsize=8, color=ink, va="center")
    ax.text(0.98, 0.97, "thin lines: the 5 seeds; thick: their median\ncolours and dashes as in (a)", transform=ax.transAxes,
            fontsize=7.5, color=second, ha="right", va="top")
    ax.set_yscale("log")
    ax.set_xlim(-4, 320)
    ax.set_ylim(FLOOR * 0.3, 3.0)
    ax.set_xlabel("iteration")
    ax.set_ylabel("distance left to the lane edge, $1.8 - \\max |y|$ (m)")
    ax.set_title("(b) The margin rule ends on the edge", loc="left", fontsize=10, color=ink)

    # (c) training trajectories outside the safe set
    ax = axs[2]
    order = ("fix", "fixpen", "clr16", "clr4", "clr", "scpi")
    tot = {k: (sum(r["probe_unsafe"].sum() for r in runs[k]), sum(r["probe_traj"].sum() for r in runs[k])) for k in order}
    share = np.array([100.0 * tot[k][0] / tot[k][1] for k in order])
    ypos = np.arange(len(order))[::-1]
    ax.set_axisbelow(True)
    ax.barh(ypos, share, height=0.42, color=[style[k]["color"] for k in order], lw=0)
    for y, k, s in zip(ypos, order, share):
        bad, n = tot[k]
        txt = f"{s:.1f} %" if s >= 0.1 else (f"{int(bad)} of {int(n):,}".replace(",", " ") if bad else f"0 of {int(n):,}".replace(",", " "))
        ax.text(s + 1.5, y, txt, va="center", fontsize=8, color=ink)
    ax.set_yticks(ypos)
    ax.set_yticklabels([NAME[k] for k in order], color=ink)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("training trajectories that leave the safe set (%)")
    ax.set_title("(c) Violations during training", loc="left", fontsize=10, color=ink)
    it16 = [len(r["it"]) for r in runs["clr16"]]
    ax.text(0.98, 0.02, f"x 16 runs end after {min(it16)}-{max(it16)} iterations (measured margin <= 0)",
            transform=ax.transAxes, fontsize=7.5, color=second, ha="right", va="bottom")

    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")
    for k in order:
        print(f"  {NAME[k]:32s} unsafe {int(tot[k][0]):>8d} of {int(tot[k][1]):>8d}  final median peak "
              f"{summary(peak[k], 1)[0][np.isfinite(summary(peak[k], 1)[0])][-1]:.10f}")


def trajectories(seed: int = 0) -> None:
    """Final policies of one seed, rolled out: one start over the whole episode, and 49 starts (the centre of the
    initial box, its 8 corners, 40 of the monitoring starts) around the closest approach to the lane edge."""
    import sys

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import unicycle_ps2_compare as up
    from scpi.unicycle import rollout

    S = up.build(up.Config())
    task = S.task
    Wc = np.load(RES / f"v4_lanectl_s{seed}_weights.npz")
    W = dict(scpi=np.load(RES / f"v4_lane_s{seed}_weights.npz")["W_scpi"], clr=Wc["W_clr"], clr16=Wc["W_clr16"],
             fix=Wc["W_fix"])
    X0 = np.vstack([[0.0, task.v_des, 0.0], S.Q_mon[:48]])
    Y = {k: rollout(task, S.pol0.with_weights(w), X0)["X"][..., 0] for k, w in W.items()}       # (T+1, 49)
    t = np.arange(task.T + 1) * task.dt
    ref = task.reference(np.arange(task.T + 1))[:, 0]
    print(f"seed {seed}: peak |y| from the centre start / over the 49 starts")
    for k, y in Y.items():
        print(f"  {NAME[k]:28s} {np.abs(y[:, 0]).max():.6f} / {np.abs(y).max():.6f}")

    ink, second, muted, grid = "#0b0b0b", "#52514e", "#898781", "#e4e3df"
    blue, orange, red, wash = "#2a78d6", "#eb6834", "#d03b3b", "#f6e3e3"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": second, "axes.labelcolor": ink, "xtick.color": second,
                         "ytick.color": second, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6, "legend.frameon": False})
    style = dict(scpi=dict(color=blue, ls="-"), clr=dict(color=orange, ls="-"), clr16=dict(color=orange, ls=":"),
                 fix=dict(color=muted, ls="-"))
    fig, (ax, az) = plt.subplots(1, 2, figsize=(15.0, 4.9), gridspec_kw=dict(width_ratios=[1.75, 1.0]))

    for s in (-1, 1):
        ax.axhspan(s * Y_MAX, s * 3.2, color=wash, lw=0, zorder=0)
        ax.axhline(s * Y_MAX, color=red, lw=1.0, zorder=1)
    ax.plot(t, ref, color=second, lw=1.1, ls=(0, (2, 2)), label="reference", zorder=2)
    for k in ("fix", "clr16", "clr", "scpi"):
        ax.plot(t, Y[k][:, 0], lw=2.0, label=NAME[k], zorder=3, **style[k])
    ax.set(xlim=(0, 20), ylim=(-3.2, 3.2), xlabel="time (s)", ylabel="lateral position $y$ (m)")
    ax.set_xticks(np.arange(0, 21, 2.5))
    ax.set_title(f"(a) One episode from the centre of the initial box, final policies of seed {seed}; shaded: outside the lane",
                 loc="left", fontsize=10, color=ink)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(x) for x in ("reference", NAME["scpi"], NAME["clr"], NAME["clr16"], NAME["fix"])]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper left", bbox_to_anchor=(0.045, 1.0), ncol=5,
               fontsize=9, handlelength=2.6, columnspacing=2.2)

    # closest approach of the margin rule to an edge, drawn with that edge at the top
    i_t, i_n = np.unravel_index(int(np.argmax(np.abs(Y["clr"]))), Y["clr"].shape)
    sgn = float(np.sign(Y["clr"][i_t, i_n]))
    lo, hi = max(t[i_t] - 1.7, 0.0), min(t[i_t] + 1.7, t[-1])
    az.axhspan(Y_MAX, 2.2, color=wash, lw=0, zorder=0)
    az.axhline(Y_MAX, color=red, lw=1.0, zorder=1)
    az.text(lo + 0.05, Y_MAX + 0.008, "lane edge 1.8 m", color=second, fontsize=8, va="bottom")
    for k in ("fix", "clr16"):
        az.plot(t, sgn * Y[k][:, 0], lw=1.6, zorder=2, **style[k])
    win = (t >= lo) & (t <= hi)
    handles, labels = [], []
    for k in ("clr", "scpi"):
        az.plot(t, sgn * Y[k][:, 1:], lw=0.6, alpha=0.35, zorder=3, **style[k])
        h, = az.plot(t, sgn * Y[k][:, 0], lw=2.0, zorder=4, **style[k])
        handles.append(h)
        labels.append(f"{NAME[k].split(',')[0].split(' (')[0]}: highest of the 49 starts {(sgn * Y[k])[win].max():.3f} m")
    az.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=2.0,
              title="thin: 49 starts, thick: the centre start", title_fontsize=8)
    az.set(xlim=(lo, hi), ylim=(1.25, 2.02), xlabel="time (s)", ylabel=("$y$ (m)" if sgn > 0 else "$-y$ (m)"))
    az.set_title("(b) Closest approach to the lane edge", loc="left", fontsize=10, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = OUT.with_name("v4_lanectl_trajectories.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def compare(family: str = "ars") -> None:
    """One figure for the schemes that share the policy class, the learner and the initial policy: final tracking
    error and training violations per scheme (aligned rows), and the two quantities during training.
    family "ars": the six schemes with the random-search learner (figures/v4_lane_compare.png);
    family "ppo": the five schemes of experiments/unicycle_ppo_family.py (figures/v11_ppofam_compare.png)."""
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, second, muted, grid, axis, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    blue, orange, violet, violet2, crimson, crimson2 = "#2a78d6", "#eb6834", "#6250d6", "#aaa0ee", "#e34948", "#f2a3a2"
    red, wash = muted, "#efeeea"                          # neutral edge and shading of the regions outside the limits
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": axis, "axes.labelcolor": second, "xtick.color": muted,
                         "ytick.color": muted, "xtick.labelcolor": second, "ytick.labelcolor": second,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": surface,
                         "figure.facecolor": surface, "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6,
                         "legend.frameon": False})
    # scheme: (stem of its files, label, colour, line style); the order is the order of the rows, top to bottom.
    # One hue per kind of scheme; the lighter, dashed variant is the same kind with the small step r_0.
    M = dict(scpi=("v4_lane", "Certified radius (ours)", blue, "-"),
             clr=("v4_lanectl", "Margin rule: step $r_0\\, m_k / m_0$", orange, "-"),
             pen=("v4_lane", "Penalty, step $4 r_0$", violet, "-"),
             fixpen=("v4_lanectl", "Fixed step $r_0$, penalty", violet2, (0, (4, 2))),
             free=("v4_lane", "Unconstrained, step $4 r_0$", crimson, "-"),
             fix=("v4_lanectl", "Fixed step $r_0$", crimson2, (0, (4, 2))))
    annotate, x_max, out_name = (("free", 0.10), ("fix", -0.16)), 300, "v4_lane_compare.png"
    note = "same LQR tracker, same initial policy, same learner; lines: median over 5 seeds, bands: range"
    if family == "ppo":
        M = dict(cert=("v11_ppofam", "Certified radius (ours)", blue, "-"),
                 mrg=("v11_ppofam", "Margin rule: step $r_0\\, m_k / m_0$", orange, "-"),
                 pen=("v11_ppofam", "Penalty, step $r_0$", violet, "-"),
                 lag=("v11_ppofam", "Lagrangian, step $r_0$", violet2, (0, (4, 2))),
                 fix=("v11_ppofam", "Fixed step $r_0$", crimson, "-"))
        annotate, x_max, out_name = (("fix", 0.14), ("pen", -0.20)), 80, "v11_ppofam_compare.png"
        note = "same LQR tracker, same initial policy, same learner (action noise + critic); lines: median over 5 seeds, bands: range"
    with open(RES / "v4_lane_s0_summary.json") as f:
        js0 = json.load(f)
    summ, curve, init, floor = {k: [] for k in M}, {k: {} for k in M}, js0["initial"], js0["floor_y_rmse"]
    for k, (stem, *_rest) in M.items():
        rows = []
        for s in SEEDS:
            with open(RES / f"{stem}_s{s}_summary.json") as f:
                js = json.load(f)
            summ[k].append(js["runs"][k])
            with open(RES / f"{stem}_s{s}_{k}.csv", newline="") as f:
                rows.append(list(csv.DictReader(f)))
        for c in ("y_peak", "y_rmse"):
            curve[k][c] = stack([np.array([float(r[c]) for r in rr]) for rr in rows])
    order = list(M)
    ypos = np.arange(len(order))[::-1]
    fig = plt.figure(figsize=(13.5, 8.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[0.8, 1.0], hspace=0.36, wspace=0.16,
                          left=0.19, right=0.985, top=0.90, bottom=0.07)
    a0 = fig.add_subplot(gs[0, 0])
    a1 = fig.add_subplot(gs[0, 1], sharey=a0)
    a2, a3 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # (a) final tracking error
    a0.axvspan(0.0, floor, color=wash, lw=0, zorder=0)
    a0.axvline(floor, color=red, lw=1.0, zorder=1)
    a0.axvline(init["y_rmse"], color=muted, lw=1.0, zorder=1)
    a0.text(floor - 0.012, len(order) - 0.42, "below the best\nsafe tracker", fontsize=8, color=second, ha="right", va="top")
    a0.text(init["y_rmse"] - 0.012, len(order) - 0.42, "initial\npolicy", fontsize=8, color=second, ha="right", va="top")
    for y, k in zip(ypos, order):
        v = np.array([s["final_y_rmse"] for s in summ[k]])
        a0.plot(v, np.full(len(v), y), ls="none", marker="o", ms=4, color=M[k][2], alpha=0.45, mew=0, zorder=3)
        a0.plot([v.mean()], [y], ls="none", marker="o", ms=9, color=M[k][2], mec="white", mew=1.2, zorder=4)
        a0.text(v.max() + 0.03, y, f"{v.mean():.3f}", va="center", fontsize=8.5, color=ink)
    a0.set_yticks(ypos)
    a0.set_yticklabels([M[k][1] for k in order], color=ink, fontsize=9)
    a0.tick_params(axis="y", length=0)
    a0.set_ylim(-0.6, len(order) - 0.3)
    a0.set_xlim(0.0, 1.15)
    a0.grid(axis="y", visible=False)
    a0.set_xlabel("$y$ RMSE of the final policy (m); small dots: the 5 seeds")
    a0.set_title("(a) Final tracking error", loc="left", fontsize=10.5, color=ink, fontweight="bold")

    # (b) training trajectories outside the safe set
    a1.set_axisbelow(True)
    for y, k in zip(ypos, order):
        bad, n = sum(s["train_unsafe"] for s in summ[k]), sum(s["probe_traj"] for s in summ[k])
        share = 100.0 * bad / n
        a1.barh(y, share, height=0.42, color=M[k][2], lw=0)
        a1.text(share + 1.5, y, f"{share:.1f} %" if bad else f"0 of {n:,}".replace(",", " "), va="center", fontsize=8.5, color=ink)
    a1.tick_params(axis="y", length=0, labelleft=False)
    a1.grid(axis="y", visible=False)
    a1.set_xlim(0, 118)
    a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_xlabel("share of the training trajectories (%)")
    a1.set_title("(b) Training trajectories that leave the lane", loc="left", fontsize=10.5, color=ink, fontweight="bold")

    # (c), (d) during training
    handles = {}
    for ax, col in ((a2, "y_peak"), (a3, "y_rmse")):
        for k in order[::-1]:
            med, lo, hi = summary(curve[k][col])
            x = np.arange(1, len(med) + 1)
            ax.fill_between(x, lo, hi, color=M[k][2], alpha=0.13, lw=0)
            handles[k], = ax.plot(x, med, lw=2.2 if k in order[:2] else 1.8, color=M[k][2], ls=M[k][3], label=M[k][1],
                                  zorder=4 if k in order[:2] else 3)
        ax.set_xscale("log")
        ax.set_xlim(1, x_max)
        ax.set_xlabel("iteration (logarithmic)")
    a2.axhspan(Y_MAX, 3.0, color=wash, lw=0, zorder=0)
    a2.axhline(Y_MAX, color=red, lw=1.0, zorder=1)
    a2.text(1.08, Y_MAX + 0.03, "outside the lane", fontsize=8, color=second, va="bottom")
    for k, dy in annotate:
        cross = [int(np.argmax(row > Y_MAX)) + 1 for row in curve[k]["y_peak"]]
        xm = float(np.median(cross))
        span = f"{min(cross)}" if min(cross) == max(cross) else f"{min(cross)}-{max(cross)}"
        a2.annotate(f"{M[k][1].split(',')[0]}: outside from iteration {span}", xy=(xm, Y_MAX), xytext=(xm * 1.25, Y_MAX + 0.42 + dy),
                    fontsize=8, color=ink, arrowprops=dict(arrowstyle="-", color=second, lw=0.7))
    a2.set_ylim(1.05, 2.85)
    a2.set_ylabel("largest $|y|$ on the monitoring rollouts (m)")
    a2.set_title("(c) During training: how far out the current policy goes", loc="left", fontsize=10.5, color=ink,
                 fontweight="bold")
    a3.axhspan(0.0, floor, color=wash, lw=0, zorder=0)
    a3.axhline(floor, color=red, lw=1.0, zorder=1)
    a3.text(1.08, floor - 0.02, "below the best safe tracker", fontsize=8, color=second, va="top")
    a3.set_ylim(0.0, 1.12)
    a3.set_ylabel("$y$ RMSE on the monitoring rollouts (m)")
    a3.set_title("(d) During training: tracking error of the current policy", loc="left", fontsize=10.5, color=ink,
                 fontweight="bold")
    fig.legend([handles[k] for k in order], [M[k][1] for k in order], loc="upper left", bbox_to_anchor=(0.02, 0.995), ncol=6,
               fontsize=9, handlelength=2.6, columnspacing=1.5, labelcolor=second)
    fig.text(0.985, 0.955, note, fontsize=8, color=second, ha="right", va="top")
    out = OUT.with_name(out_name)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    for k in order:
        v = np.array([s["final_y_rmse"] for s in summ[k]])
        bad, n = sum(s["train_unsafe"] for s in summ[k]), sum(s["probe_traj"] for s in summ[k])
        print(f"  {k:7s} y RMSE {v.mean():.3f} +- {v.std():.3f}   unsafe {bad} of {n} ({100.0 * bad / n:.2f} %)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=("summary", "traj", "compare", "compare_ppo", "all"))
    ap.add_argument("--seed", type=int, default=0, help="seed of the trajectory figure")
    a = ap.parse_args()
    if a.mode in ("summary", "all"):
        main()
    if a.mode in ("traj", "all"):
        trajectories(a.seed)
    if a.mode in ("compare", "all"):
        compare()
    if a.mode == "compare_ppo":
        compare("ppo")
