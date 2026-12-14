"""Figures of the experiments section and of Appendices D-E of the final report (paper/final_report.tex), drawn at
the size they have in the report (text width 6 in, Times). Stored tables only, except the lane panel of the main
figure and the vehicle paths (a few sets of rollouts, seconds).

    python experiments/plot_report_exp.py [main] [training] [vehicle] [stale] [rules] [pend] [quad]   (no name: all)

  main      figures/report_exp.pdf            Figure of Section 4: (a) lane task, (b) certified radius against the
                                              largest safe radius, (c) Theorem 2 on the vehicle, (d) the certificate
                                              of round 0 on later policies
  training  figures/report_lane_training.pdf  Appendix D: error of the certified runs, largest |y| of the step rules
                                              of the PPO-style learner
  vehicle   figures/report_vehicle.pdf        Appendix E: paths and gain parameter of the gain-tuning run
  stale     figures/report_stale.pdf          Appendix E: runs of pi_0 and of the first policy that leaves the lane,
                                              and h_0 along them
  rules     figures/report_rules.pdf          Appendix E: largest |y| per round, step rules under random search
  pend      figures/report_pend.pdf           Appendix E: torque-limited pendulum
  quad      figures/report_quad.pdf           Appendix E: quadrotor

Every function prints the numbers that the text of the report quotes and asserts them against the stored summaries.
Colours: blue for the certified scheme, green for the margin rule, orange for a fixed step, grey shading for the
unsafe set or for what a theorem excludes.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, SKY, NAVY, ORANGE, GREEN, PURPLE, LILAC, PALE = ("#1f4e8c", "#6f9bd6", "#0b2545", "#d0782f", "#3a8f4a", "#6250d6",
                                                       "#a79df0", "#b3b7c4")
INK, EDGE, SHADE, RED = "#1b1b2b", "#4a5068", "#e9ecf2", "#c0392b"
SEEDS = range(5)
SMALL = 6.5                                             # size of notes inside the axes


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 7.5, "pdf.fonttype": 42, "axes.edgecolor": "#3b3b3b",
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                         "hatch.linewidth": 0.4})
    return plt


LEGEND = dict(fontsize=7.0, handlelength=1.8, handletextpad=0.45, borderaxespad=0.0, labelspacing=0.2)


def columns(path: Path, keys: tuple) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


def column(path: Path, key: str) -> np.ndarray:
    return columns(path, (key,))[key]


def log_rounds(ax):
    from matplotlib.ticker import FuncFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def finish(fig, name: str, **kw) -> None:
    fig.savefig(FIG / name, **kw)
    print(f"wrote figures/{name}")


# ------------------------------------------------------------------------------ Figure of Section 4 ----

def lane_panel(ax, seed: int = 0, n_starts: int = 8) -> None:
    """One episode of the lane task: the initial policy and the certified policy of the random search (seed 0) from 8
    starts, the final policy of the unconstrained learner from the centre of the initial box, the reference."""
    import unicycle_ps2_compare as up
    from scpi.unicycle import rollout

    S = up.build(up.Config())
    task = S.task
    Wz = np.load(RES / f"v4_lane_s{seed}_weights.npz")
    X0 = np.vstack([[0.0, task.v_des, 0.0], S.Q_mon[:n_starts - 1]])
    t = np.arange(task.T + 1) * task.dt
    for s in (-1, 1):
        ax.axhspan(s * task.y_max, s * 3.2, color=SHADE, lw=0, zorder=0)
        ax.axhline(s * task.y_max, color=EDGE, lw=0.6, zorder=1)
    for label, colour, pol, starts, lw, z in (("initial policy", PALE, S.pol0, X0, 0.55, 2),
                                              ("unconstrained", ORANGE, S.pol0.with_weights(Wz["W_free"]), X0[:1], 1.1, 3),
                                              ("certified", BLUE, S.pol0.with_weights(Wz["W_scpi"]), X0, 0.6, 4)):
        Y = rollout(task, pol, starts)["X"][..., 0]
        ax.plot(t, Y, color=colour, lw=lw, alpha=0.9, zorder=z)
        print(f"  (a) {label:16s} peak |y| over {len(starts)} starts {np.abs(Y).max():.4f} m")
    ax.plot(t, task.reference(np.arange(task.T + 1))[:, 0], color=INK, lw=0.8, ls=(0, (4, 2.5)), zorder=6)
    ax.text(7.5, 2.92, "outside\nthe lane", color=EDGE, ha="center", va="top", fontsize=SMALL, linespacing=1.1)
    ax.set(xlim=(0, 20), ylim=(-3.0, 3.0))
    ax.set_xticks(np.arange(0, 21, 5))
    ax.set_yticks([-1.8, 0, 1.8])


def radius_panel(ax) -> None:
    """Certified radius against the largest safe radius, 2000 random linear closed loops."""
    T = columns(RES / "v8_randlin.csv", ("n", "r_true", "r_cert"))
    with open(RES / "v8_randlin_summary.json") as f:
        summ = json.load(f)
    r_true, r_cert = T["r_true"], T["r_cert"]
    ratio = r_true / r_cert
    med = float(np.median(ratio))
    above = int((r_cert > r_true * (1 + 1e-9)).sum())
    assert len(ratio) == summ["n"] == 2000 and above == summ["cert_above_truth"] == 0
    by_n = {int(n): float(np.median(ratio[T["n"] == n])) for n in sorted(set(T["n"]))}
    p5, p95 = np.percentile(ratio, [5, 95])
    print(f"  (b) {len(ratio)} loops, certified above the largest safe radius on {above}; ratio median {med:.2f}, 5-95 % "
          f"{p5:.2f}-{p95:.2f}, by dimension {({k: round(v, 2) for k, v in by_n.items()})}, largest {ratio.max():.1f}, "
          f"smallest {ratio.min():.3f}; systems per dimension {({int(n): int((T['n'] == n).sum()) for n in sorted(set(T['n']))})}")
    x_lim, y_lim = (8e-3, 2e1), (2.5e-4, 2e1)
    d = np.array(x_lim)
    ax.fill_between(d, d, y_lim[1], color=SHADE, lw=0, zorder=0)
    ax.plot(d, d, color=EDGE, lw=0.6, zorder=2)
    ax.plot(d, d / med, color=INK, lw=0.6, ls=(0, (4, 2.5)), zorder=4)
    ax.scatter(r_true, r_cert, s=1.0, color=BLUE, alpha=0.35, lw=0, zorder=3, rasterized=True)
    ax.set(xscale="log", yscale="log", xlim=x_lim, ylim=y_lim)
    ax.set_xticks([1e-2, 1e-1, 1e0, 1e1])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1e0, 1e1])
    ax.text(1.0e-2, 1.2e1, "not safe:\n0 of 2000", color=EDGE, ha="left", va="top", fontsize=SMALL, linespacing=1.15)
    ax.text(1.7e1, 3.5e-4, f"median: {med:.1f}\ntimes smaller", color=INK, ha="right", va="bottom", fontsize=SMALL,
            linespacing=1.15)


def rate_panel(ax) -> dict:
    """Theorem 2 on the planar vehicle: rate of the new loop in the old metric, exact and bound."""
    with open(RES / "v1_vehicle_summary.json") as f:
        summ = json.load(f)
    R = columns(RES / "v1_vehicle_rounds.csv", ("k", "s", "rho_k", "rho_pred", "rho_act", "viol_unshielded", "viol_shielded",
                                                "shield_active", "tube_ratio", "r_k", "ds"))
    gap = R["rho_pred"] - R["rho_act"]
    assert len(R["k"]) == summ["n_rounds"] == 150 and (gap > 0).all() and summ["T2_violated"] == 0
    assert R["viol_unshielded"].max() == 0 and R["viol_shielded"].max() == 0 and R["shield_active"].max() == 0
    print(f"  (c) {len(R['k'])} rounds; bound - exact in [{gap.min():.1e}, {gap.max():.4f}], bound at most {R['rho_pred'].max():.4f}; "
          f"exact rate {R['rho_act'][0]:.4f} -> {R['rho_act'][-1]:.4f}; rate of the old loop {R['rho_k'][0]:.4f} -> "
          f"{R['rho_k'][-1]:.4f}; s {R['s'][0]:.4f} -> {R['s'][-1]:.4f} of {summ['s_true']:.4f}; r_k {R['r_k'][0]:.4f} -> "
          f"{R['r_k'][-1]:.4f}; tube used at most {R['tube_ratio'].max():.2f}")
    k = R["k"] + 1
    ax.axhspan(1.0, 1.01, color=SHADE, lw=0, zorder=0)
    ax.axhline(1.0, color=EDGE, lw=0.6, zorder=1)
    ax.plot(k, R["rho_pred"], color=BLUE, lw=1.0, ls=(0, (3, 1.3)), zorder=4, label=r"bound $\rho^{+}$")
    ax.plot(k, R["rho_act"], color=INK, lw=0.9, zorder=3, label="exact")
    ax.text(147, 1.0008, "no contraction", color=EDGE, ha="right", va="bottom", fontsize=SMALL)
    ax.set(xlim=(0, 152), ylim=(0.94, 1.008))
    ax.set_xticks([0, 50, 100, 150])
    ax.set_yticks([0.94, 0.96, 0.98, 1.0])
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.8), **LEGEND)
    return dict(R=R, summ=summ)


def stale_rows() -> tuple:
    import plot_lane_stale_slide as ls

    D = ls.read_tables()
    ls.report(D)
    return ls, D


def stale_panel(ax, D: dict, x_max: float = 16.0) -> None:
    """What is left of the margin of the barrier condition of h_0 on the policies of a learner without a certificate,
    against their distance from pi_0 in units of r_0; red where a run leaves the lane."""
    from matplotlib.lines import Line2D

    ax.axhspan(-2.0, 0.0, color=SHADE, lw=0, zorder=0)
    ax.axhline(0.0, color=EDGE, lw=0.6, zorder=1)
    ax.axvline(1.0, color=BLUE, lw=0.8, zorder=2)
    for name, colour, dash, lw in (("fix", ORANGE, "-", 0.8), ("free", PURPLE, (0, (3, 1.3)), 0.8)):
        for seed in D["summ"]["seeds"]:
            q = sorted((r for r in D["rows"] if r["learner"] == name and r["seed"] == seed), key=lambda r: r["update"])
            x, y = np.array([r["dist"] for r in q]), np.array([r["margin_left"] for r in q])
            out = np.array([r["unsafe"] > 0 for r in q])
            keep = x <= x_max * 1.3
            ax.plot(x[keep], y[keep], color=colour, ls=dash, lw=lw, alpha=0.9, zorder=3)
            ax.plot(x[keep & out], y[keep & out], ls="none", marker="o", ms=1.9, color=RED, mec="none", zorder=5)
            assert abs(y[0] - 1.0) < 0.35 and x[0] == 0.0
    ax.set(xlim=(0, x_max), ylim=(-1.15, 1.25))
    ax.set_xticks([0, 5, 10, 15])
    ax.set_yticks([-1, 0, 1])
    ax.text(1.35, -1.08, "$r_0$", color=BLUE, ha="left", va="bottom", fontsize=7.0)
    handles = [Line2D([], [], color=ORANGE, lw=0.9, label="step $r_0$"),
               Line2D([], [], color=PURPLE, lw=0.9, ls=(0, (3, 1.3)), label="step $4r_0$")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.02, 1.03), **LEGEND)


def main_figure() -> None:
    plt = style()
    fig, (a0, a1, a2, a3) = plt.subplots(1, 4, figsize=(6.0, 1.45))
    print("main figure")
    lane_panel(a0)
    a0.set_xlabel("(a)  time (s)", labelpad=1.5)
    a0.set_ylabel("lateral position $y$ (m)", labelpad=1.0)
    radius_panel(a1)
    a1.set_xlabel("(b)  largest safe radius", labelpad=1.5)
    a1.set_ylabel("certified radius", labelpad=0.5)
    rate_panel(a2)
    a2.set_xlabel("(c)  round", labelpad=1.5)
    a2.set_ylabel("contraction rate", labelpad=1.0)
    _, D = stale_rows()
    stale_panel(a3, D)
    a3.set_xlabel(r"(d)  $\|\pi-\pi_0\|_\infty/r_0$", labelpad=1.5)
    a3.set_ylabel("margin of $h_0$ left", labelpad=0.5)
    for ax in (a0, a1, a2, a3):
        ax.tick_params(pad=1.5, labelsize=7.0)
    fig.subplots_adjust(left=0.07, right=0.992, top=0.965, bottom=0.225, wspace=0.58)
    finish(fig, "report_exp.pdf", dpi=600)
    plt.close(fig)


# ------------------------------------------------------------------------------ Appendix D ----

CERTIFIED = (("v4_lane_s{}_scpi.csv", "random search", SKY, (0, (5, 1.6)), 1.1),
             ("v11_ppofam_s{}_cert.csv", "PPO-style", BLUE, "-", 1.4),
             ("v17_lanenn_s{}_cert.csv", "network policy", NAVY, (0, (1.2, 1.2)), 1.3))
PPO_RULES = (("cert", "certified (ours)", BLUE, "-", 1.5),
             ("mrg", "margin rule", GREEN, "-", 1.1),
             ("pen", "penalty", PURPLE, "-", 0.9),
             ("lag", "Lagrangian", LILAC, (0, (3.5, 1.5)), 0.9),
             ("fix", "fixed step", ORANGE, (0, (1.2, 1.2)), 1.1))


def training_figure(seed: int = 0) -> None:
    """Panels (b) and (c) of the figure of the first version of the section (experiments/plot_report_lane.py)."""
    import unicycle_ps2_compare as up
    from plot_unicycle_controls import stack, summary

    plt = style()
    print("training figure")
    S = up.build(up.Config())
    task = S.task
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.4, 1.45))
    with open(RES / f"v4_lane_s{seed}_summary.json") as f:
        floor = json.load(f)["floor_y_rmse"]
    y0 = up.deploy(S, S.pol0, S.Q_mon)["y_rmse"]
    a1.axhspan(0.0, floor, color=SHADE, lw=0, zorder=0)
    a1.axhline(floor, color=EDGE, lw=0.6, zorder=1)
    a1.text(280, floor - 0.015, f"no safe trajectory below {floor:.3f} m", color=EDGE, ha="right", va="top", fontsize=SMALL)
    a1.axhline(y0, color=EDGE, lw=0.5, ls=(0, (1, 2)), zorder=1)
    a1.text(1.12, y0 + 0.012, r"initial policy $\pi_0$", color=EDGE, ha="left", va="bottom", fontsize=SMALL)
    print(f"  (a) initial policy on the {len(S.Q_mon)} monitoring starts: y RMSE {y0:.3f} m; floor {floor:.3f} m")
    for pat, label, colour, ls, lw in CERTIFIED:
        A = stack([column(RES / pat.format(s), "y_rmse") for s in SEEDS])
        med, lo, hi = summary(A)
        x = np.arange(1, len(med) + 1)
        a1.fill_between(x, lo, hi, color=colour, alpha=0.2, lw=0, zorder=2)
        a1.plot(x, med, color=colour, ls=ls, lw=lw, zorder=4, label=label)
        ends = [a[np.isfinite(a)][-1] for a in A]
        print(f"  (a) {label:16s} rounds per seed {[int(np.isfinite(a).sum()) for a in A]}, last monitor y RMSE "
              f"{np.mean(ends):.3f} +- {np.std(ends):.3f}")
    log_rounds(a1)
    a1.set(xlim=(1, 300), ylim=(0.25, 1.2))
    a1.set_yticks([0.4, 0.6, 0.8, 1.0])
    a1.set_xlabel("(a)  rounds", labelpad=1.5)
    a1.set_ylabel("RMSE in $y$ (m)", labelpad=1.5)
    a1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), **LEGEND)

    a2.axhspan(task.y_max, 3.2, color=SHADE, lw=0, zorder=0)
    a2.axhline(task.y_max, color=EDGE, lw=0.6, zorder=1)
    a2.text(76, task.y_max + 0.08, "outside the lane", color=EDGE, ha="right", va="bottom", fontsize=SMALL)
    hs = {}
    for key, label, colour, ls, lw in PPO_RULES[::-1]:
        A = stack([column(RES / f"v11_ppofam_s{s}_{key}.csv", "y_peak") for s in SEEDS])
        med, lo, hi = summary(A)
        x = np.arange(1, len(med) + 1)
        a2.fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0, zorder=2)
        hs[key], = a2.plot(x, med, color=colour, ls=ls, lw=lw, zorder=dict(cert=6, mrg=5, lag=4).get(key, 3), label=label)
        first = [int(np.argmax(row > task.y_max)) + 1 if (row > task.y_max).any() else None for row in A]
        print(f"  (b) {label:18s} last median {med[np.isfinite(med)][-1]:.4f}, first round outside the lane per seed {first}")
    log_rounds(a2)
    a2.set(xlim=(1, 80), ylim=(1.1, 3.05))
    a2.set_xticks([1, 10, 80])
    a2.set_yticks([1.5, 1.8, 2.0, 2.5, 3.0])
    a2.set_xlabel("(b)  rounds", labelpad=1.5)
    a2.set_ylabel("largest $|y|$ (m)", labelpad=1.5)
    a2.legend(handles=[hs[k] for k, *_ in PPO_RULES], loc="upper left", bbox_to_anchor=(0.03, 0.995), **LEGEND)
    for ax in (a1, a2):
        ax.tick_params(pad=2)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.968, bottom=0.225, wspace=0.34)
    finish(fig, "report_lane_training.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------ Appendix E ----

def vehicle_figure() -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    import plot_vehicle_stale_slide as vs

    plt = style()
    print("vehicle figure")
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.0, 1.5), gridspec_kw=dict(width_ratios=[1.75, 1.0]))
    with open(RES / "v1_vehicle_summary.json") as f:
        summ = json.load(f)
    R = columns(RES / "v1_vehicle_rounds.csv", ("k", "s", "r_k", "ds"))
    S = vs.setup()
    Y = {key: vs.run(S, s) for key, s in (("old", 0.0), ("cert", summ["s_final"]), ("jump", 1.0))}
    clr = {k: S.obstacle.clearance(v) for k, v in Y.items()}
    hit = {k: float(np.mean((c <= 0).any(axis=0))) for k, c in clr.items()}
    n_runs = Y["old"].shape[1]
    print(f"  paths from {n_runs} starts: share entering the disc: K_0 {hit['old']:.0%}, last certified {hit['cert']:.0%}, K_1 "
          f"{hit['jump']:.0%}; smallest clearance {clr['old'].min():.3f}, {clr['cert'].min():.4f}, {clr['jump'].min():.3f}; "
          f"ratio (s_true - s_k) / ds_k: first {summ['ratio_first']:.1f}, median {summ['ratio_median']:.1f}; s_cert0 "
          f"{summ['s_cert0']:.4f}")
    assert hit["old"] == 0.0 and hit["cert"] == 0.0 and hit["jump"] == 1.0 == summ["one_jump_viol"]
    idx = np.linspace(16, n_runs - 1, 18).astype(int)                     # fresh starts, not the corners of the box
    c, r = S.obstacle.center, S.obstacle.radius
    a0.add_patch(Circle(c, r, fc=SHADE, ec="none", zorder=1))
    a0.add_patch(Circle(c, r, fc="none", ec=EDGE, lw=0.7, zorder=7))
    handles = []
    # the three sets share the approach; the first gain is drawn on top so that what lies beyond the goal shows
    for key, colour, lw, z, label in (("jump", ORANGE, 0.7, 3, "$K_1$ at once"), ("old", PALE, 0.55, 5, "$K_0$"),
                                      ("cert", BLUE, 0.7, 4, "certified, round 150")):
        a0.plot(Y[key][:, idx, 0], Y[key][:, idx, 1], color=colour, lw=lw, alpha=0.9, zorder=z)
        handles.append(Line2D([], [], color=colour, lw=1.2, label=label))
    a0.plot([0], [0], marker="*", ms=5.5, color="white", mec=INK, mew=0.6, zorder=8)
    a0.text(0.0, -0.1, "goal", color=INK, ha="center", va="top", fontsize=SMALL)
    a0.text(c[0], c[1] - r - 0.03, "obstacle", color=EDGE, ha="center", va="top", fontsize=SMALL)
    a0.set(xlim=(-3.1, 1.6), ylim=(-0.62, 0.86))
    a0.set_aspect("equal")
    a0.set_xticks([-3, -2, -1, 0, 1])
    a0.set_yticks([-0.5, 0.0, 0.5])
    a0.set_xlabel("(a)  position $p_1$", labelpad=1.5)
    a0.set_ylabel("position $p_2$", labelpad=1.5)
    a0.legend(handles=[handles[1], handles[2], handles[0]], loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=3,
              columnspacing=1.2, **LEGEND)

    k = R["k"] + 1
    a1.axhspan(summ["s_true"], 0.7, color=SHADE, lw=0, zorder=0)
    a1.axhline(summ["s_true"], color=EDGE, lw=0.6, zorder=1)
    a1.plot(k, R["s"], color=BLUE, lw=1.2, zorder=3)
    a1.text(147, summ["s_true"] + 0.012, "collision", color=EDGE, ha="right", va="bottom", fontsize=SMALL)
    a1.set(xlim=(0, 152), ylim=(0.0, 0.6))
    a1.set_xticks([0, 50, 100, 150])
    a1.set_yticks([0.0, 0.2, 0.4, 0.6])
    a1.set_xlabel("(b)  round", labelpad=1.5)
    a1.set_ylabel("gain parameter $s$", labelpad=1.5)
    for ax in (a0, a1):
        ax.tick_params(pad=2)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.965, bottom=0.225, wspace=0.2)
    finish(fig, "report_vehicle.pdf")
    plt.close(fig)


def stale_figure() -> None:
    plt = style()
    print("stale figure")
    ls, D = stale_rows()
    P = D["panel"]
    t, y_max = P["t"], float(P["y_max"])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.0, 1.45))
    for s in (-1, 1):
        a0.axhspan(s * y_max, s * 3.2, color=SHADE, lw=0, zorder=0)
        a0.axhline(s * y_max, color=EDGE, lw=0.6, zorder=1)
    a0.plot(t, P["ref"], color=INK, lw=0.8, ls=(0, (4, 2.5)), zorder=6)
    a0.plot(t, P["y_new"], color=ORANGE, lw=0.6, alpha=0.85, zorder=3)
    a0.plot(t, P["y_old"], color=PALE, lw=0.55, alpha=0.95, zorder=4)
    a0.text(7.55, 2.42, "outside the lane", color=EDGE, ha="center", va="bottom", fontsize=SMALL)
    a0.set(xlim=(0, t[-1]), ylim=(-3.0, 3.0))
    a0.set_xticks(np.arange(0, 21, 5))
    a0.set_yticks([-1.8, 0, 1.8])
    a0.set_xlabel("(a)  time (s)", labelpad=1.5)
    a0.set_ylabel("lateral position $y$ (m)", labelpad=1.5)

    out = P["out_share"] >= 0.5
    for a, b in ls.spans(out):
        a1.axvspan(t[a], t[b], color=SHADE, lw=0, zorder=0)
    a1.axhline(0.0, color=EDGE, lw=0.6, zorder=1)
    for q, colour, label in ((P["h_old"], PALE, r"$\pi_0$"), (P["h_new"], ORANGE, f"after {int(P['update'])} updates")):
        a1.fill_between(t, q[:, 0], q[:, 2], color=colour, alpha=0.3, lw=0, zorder=2)
        a1.plot(t, q[:, 1], color=colour, lw=1.1, zorder=3, label=label)
    a1.set(xlim=(0, t[-1]), ylim=(-0.2, 0.5))
    a1.set_xticks(np.arange(0, 21, 5))
    a1.set_yticks([-0.2, 0.0, 0.2, 0.4])
    a1.set_xlabel("(b)  time (s)", labelpad=1.5)
    a1.set_ylabel("$h_0$ along the trajectories", labelpad=1.5)
    a1.legend(loc="upper right", bbox_to_anchor=(1.0, 1.03), ncol=2, columnspacing=1.2, **LEGEND)
    print(f"  panel: seed {P['seed']}, after {int(P['update'])} updates; grey spans where at least half of the runs are outside: "
          f"{[(round(float(t[a]), 2), round(float(t[b]), 2)) for a, b in ls.spans(out)]}")
    for ax in (a0, a1):
        ax.tick_params(pad=2)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.965, bottom=0.225, wspace=0.24)
    finish(fig, "report_stale.pdf")
    plt.close(fig)


def rules_figure() -> None:
    import plot_unicycle_controls as pc

    plt = style()
    print("rules figure")
    y_max = 1.8
    runs = pc.load()
    peak = {k: pc.stack([r["y_peak"] for r in v]) for k, v in runs.items()}
    probe16 = sum(int(r["probe_unsafe"][0] > 0) for r in runs["clr16"])
    first16 = [float(r["y_peak"][0]) for r in runs["clr16"]]
    med_c = pc.summary(peak["scpi"])[0]
    med_1 = pc.summary(peak["clr"])[0]
    print(f"  x 16: unsafe probes in the first round in {probe16} of {len(first16)} seeds, peak of the updated policy "
          f"{min(first16):.3f}-{max(first16):.3f} m; certified ends at {med_c[np.isfinite(med_c)][-1]:.3f} m, x 1 at "
          f"{med_1[np.isfinite(med_1)][-1]:.6f} m; rounds x 4: {[len(r['it']) for r in runs['clr4']]}, x 16: "
          f"{[len(r['it']) for r in runs['clr16']]}, certified: {[len(r['it']) for r in runs['scpi']]}")
    assert probe16 == 4 and len(first16) == 5
    fig, ax = plt.subplots(figsize=(4.4, 1.5))
    ax.axhspan(y_max, 3.2, color=SHADE, lw=0, zorder=0)
    ax.axhline(y_max, color=EDGE, lw=0.6, zorder=1)
    h = {}
    for key, colour, dash, lw, label in (("fix", ORANGE, (0, (1.2, 1.2)), 1.1, "fixed step"),
                                         ("fixpen", PURPLE, "-", 0.9, "fixed step, penalty"),
                                         ("clr4", GREEN, (0, (3.5, 1.5)), 1.0, r"margin rule, $c=4$"),
                                         ("clr", GREEN, "-", 1.1, r"margin rule, $c=1$"),
                                         ("scpi", BLUE, "-", 1.5, "certified (ours)")):
        med, lo, hi = pc.summary(peak[key])
        x = np.arange(1, len(med) + 1)
        ax.fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0, zorder=2)
        h[key], = ax.plot(x, med, color=colour, ls=dash, lw=lw, zorder=dict(scpi=6, clr=5).get(key, 4), label=label)
    for r in runs["clr16"]:
        h["clr16"], = ax.plot(r["it"] + 1, r["y_peak"], ls=":", lw=0.6, marker="o", ms=2.0, color=GREEN, mec="none", zorder=7,
                              label=r"margin rule, $c=16$")
    ax.text(1.0, 2.72, "outside the lane", color=EDGE, ha="left", va="top", fontsize=SMALL)
    log_rounds(ax)
    ax.set(xlim=(0.9, 320), ylim=(1.05, 2.8))
    ax.set_xticks([1, 10, 100, 300])
    ax.set_yticks([1.5, 1.8, 2.0, 2.5])
    ax.set_xlabel("rounds", labelpad=1.5)
    ax.set_ylabel("largest $|y|$ (m)", labelpad=1.5)
    ax.tick_params(pad=2)
    ax.legend(handles=[h[k] for k in ("scpi", "clr", "clr4", "clr16", "fixpen", "fix")], loc="upper left",
              bbox_to_anchor=(1.03, 1.0), **LEGEND)
    fig.subplots_adjust(left=0.095, right=0.69, top=0.965, bottom=0.225)
    finish(fig, "report_rules.pdf")
    plt.close(fig)


def pend_figure() -> None:
    """Torque-limited pendulum: the lean each scheme commands per round, and the step it allows against the lean."""
    from matplotlib.lines import Line2D

    plt = style()
    print("pendulum figure")
    with open(RES / "v16_pend_summary.json") as f:
        summ = json.load(f)
    with open(RES / "v16_pend_cert.csv", newline="") as f:
        cert = list(csv.DictReader(f))
    with open(RES / "v16_pend_rules.csv", newline="") as f:
        rules = list(csv.DictReader(f))
    col = lambda rows, key: np.array([float(r[key]) for r in rows])                                   # noqa: E731
    rule = lambda kind, c: [r for r in rules if r["kind"] == kind and float(r["c"]) == c]             # noqa: E731
    th_star = summ["th_star"]
    ratio = col(cert, "r") / col(cert, "head")
    slack = col(cert, "true_step") / col(cert, "step")
    print(f"  th* {th_star:.5f}; certified: {len(cert)} rounds, last lean {col(cert, 'lean')[-1] + col(cert, 'step')[-1]:.5f} "
          f"({(col(cert, 'lean')[-1] + col(cert, 'step')[-1]) / th_star:.4%} of th*), fell {[r['fell'] for r in cert].count('True')}, "
          f"binding term {sorted(set(r['binding'] for r in cert))}, radius / torque headroom {ratio.min():.4f}-{ratio.max():.4f}, "
          f"largest safe step / certified step: first {slack[0]:.1f}, median {np.median(slack):.1f}, min G+ {col(cert, 'G_plus_min').min():.4f}")
    for kind, c in (("margin", 1.0), ("margin", 0.25), ("margin", 0.0625), ("fixed", 1.0), ("torque", 1.0)):
        rr = rule(kind, c)
        print(f"  {kind} c = {c:g}: {len(rr)} rounds, fell {rr[-1]['fell']}, last commanded lean "
              f"{float(rr[-1]['lean']) + float(rr[-1]['step']):.5f}, margin read in the last round {float(rr[-1]['margin']):.3f}")
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.0, 1.62))
    a0.axhspan(th_star, 0.5, color=SHADE, lw=0, zorder=0)
    a0.axhline(th_star, color=EDGE, lw=0.6, zorder=1)
    a0.text(1.1, 0.372, r"beyond $\theta^{*}$: cannot be held", color=EDGE, ha="left", va="bottom", fontsize=SMALL)
    schemes = ((None, None, BLUE, "-", 1.5, "certified (ours)"), ("margin", 1.0, GREEN, "-", 1.1, "margin rule, $c=1$"),
               ("margin", 0.25, GREEN, (0, (3.5, 1.5)), 1.0, "$c=1/4$"), ("margin", 0.0625, GREEN, (0, (1.2, 1.2)), 1.0, "$c=1/16$"),
               ("fixed", 1.0, ORANGE, "-", 1.0, "fixed step"), ("torque", 1.0, PURPLE, "-", 1.0, "torque rule"))
    handles = []
    for kind, c, colour, dash, lw, label in schemes:
        rr = cert if kind is None else rule(kind, c)
        y = col(rr, "lean") + col(rr, "step")
        x = np.arange(1, len(y) + 1)
        a0.plot(x, y, color=colour, ls=dash, lw=lw, zorder=5 if kind is None else 4)
        handles.append(Line2D([], [], color=colour, ls=dash, lw=lw, label=label))
        if rr[-1]["fell"] == "True":
            a0.plot([x[-1]], [y[-1]], marker="x", ms=3.6, mew=1.0, color=colour, zorder=6)
    handles.append(Line2D([], [], ls="none", marker="x", ms=3.6, mew=1.0, color=EDGE, label="falls"))
    log_rounds(a0)
    a0.set(xlim=(1, 250), ylim=(0, 0.42))
    a0.set_xticks([1, 10, 100])
    a0.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    a0.set_xlabel("(a)  round", labelpad=1.5)
    a0.set_ylabel(r"commanded angle $\theta_s$ (rad)", labelpad=1.5)

    x = col(cert, "lean")
    a1.axvline(th_star, color=EDGE, lw=0.6, zorder=1)
    a1.plot(x, col(cert, "true_step"), color=INK, lw=0.9, zorder=3)
    a1.plot(x, col(cert, "step"), color=BLUE, lw=1.5, zorder=5)
    rr = rule("margin", 1.0)
    a1.plot(col(rr, "lean"), col(rr, "step"), color=GREEN, lw=1.1, zorder=4)
    rr = rule("margin", 0.0625)
    a1.plot(col(rr, "lean"), col(rr, "step"), color=GREEN, lw=1.0, ls=(0, (1.2, 1.2)), zorder=4)
    rr = [r for r in rule("torque", 1.0) if float(r["step"]) > 0]
    a1.plot(col(rr, "lean"), col(rr, "step"), color=PURPLE, lw=1.0, zorder=4)
    a1.text(0.004, 0.42, "largest step without a fall", color=INK, ha="left", va="bottom", fontsize=SMALL)
    a1.text(th_star - 0.004, 2.5e-6, r"$\theta^{*}$", color=EDGE, ha="right", va="bottom", fontsize=7.0)
    a1.set_yscale("log")
    a1.set(xlim=(0, th_star + 0.012), ylim=(1e-6, 3.0))
    a1.set_xticks([0, 0.1, 0.2, 0.3])
    a1.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    a1.set_xlabel(r"(b)  commanded angle $\theta_s$ (rad)", labelpad=1.5)
    a1.set_ylabel("next step (rad)", labelpad=1.5)
    for ax in (a0, a1):
        ax.tick_params(pad=2)
    fig.legend(handles=handles, loc="upper center", ncol=7, columnspacing=1.1, bbox_to_anchor=(0.52, 1.005),
               **{**LEGEND, "borderaxespad": 0.2})
    fig.subplots_adjust(left=0.068, right=0.985, top=0.865, bottom=0.2, wspace=0.26)
    finish(fig, "report_pend.pdf")
    plt.close(fig)


def quad_figure() -> None:
    """Quadrotor: tracking error during training, and every policy of the two safe schemes flown from all corners."""
    import warnings

    import plot_quadrotor3d_compare as pq

    plt = style()
    print("quadrotor figure")
    runs = pq.load(pq.qc.RES)
    s0 = pq.a_summary(runs)
    sweeps = pq.corner_sweeps(pq.qc.RES)
    cc = pq.corner_check(pq.qc.RES)
    x_max = 1.0
    for m in ("scpi", "clr", "clr4", "clr16", "clr64", "fix", "free", "pen2000"):
        if m in cc:
            q = cc[m]
            print(f"  corners, {m:8s}: last policy beyond a wall from {q['final_corners_beyond']} corners, policies checked "
                  f"{q['policies_checked']}, with a corner beyond {q['policies_beyond']}, first {q['first_beyond']}, largest |x| "
                  f"{max(q['peak']):.4f}")
    print(f"  initial policy x RMSE {s0['initial']['x_rmse']:.3f} m, peak |x| {s0['initial']['x_peak']:.3f} m; floor "
          f"{s0['floor_x_rmse']:.3f} m")

    def band(ax, x, A, colour, lw, dash="-", z=3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ok = np.isfinite(A).any(axis=0)
            ax.fill_between(x[ok], np.nanmin(A, 0)[ok], np.nanmax(A, 0)[ok], color=colour, alpha=0.18, lw=0, zorder=2)
            return ax.plot(x[ok], np.nanmedian(A, 0)[ok], color=colour, lw=lw, ls=dash, zorder=z)[0]

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.0, 1.5))
    floor = s0["floor_x_rmse"]
    a0.axhspan(0.0, floor, color=SHADE, lw=0, zorder=0)
    a0.axhline(floor, color=EDGE, lw=0.6, zorder=1)
    a0.text(1.12, floor - 0.012, f"no safe trajectory below {floor:.3f} m", color=EDGE, ha="left", va="top", fontsize=SMALL)
    h = {}
    for key, label, colour, dash, lw in (("free", "fixed step", ORANGE, (0, (1.2, 1.2)), 1.1),
                                         ("clr", "margin rule", GREEN, "-", 1.1), ("scpi", "certified (ours)", BLUE, "-", 1.5)):
        x, A = pq.curves(runs, key, lambda r: r["x_rmse"])
        h[key] = band(a0, x, A, colour, lw, dash, z=5 if key == "scpi" else 4)
        h[key].set_label(label)
        print(f"  (a) {label:18s} x RMSE of the monitor runs in the last round: {np.nanmin(A[:, -1]):.3f}-{np.nanmax(A[:, -1]):.3f}")
    log_rounds(a0)
    a0.set(xlim=(1, 300), ylim=(0.0, 0.66))
    a0.set_xticks([1, 10, 100, 300])
    a0.set_yticks([0, 0.2, 0.4, 0.6])
    a0.set_xlabel("(a)  round", labelpad=1.5)
    a0.set_ylabel("RMSE in $p_1$ (m)", labelpad=1.5)
    a0.legend(handles=[h["scpi"], h["clr"], h["free"]], loc="center left", bbox_to_anchor=(0.03, 0.58), **LEGEND)

    a1.axhspan(x_max, 1.03, color=SHADE, lw=0, zorder=0)
    a1.axhline(x_max, color=EDGE, lw=0.6, zorder=1)
    for key, colour, lw in (("clr", GREEN, 1.1), ("scpi", BLUE, 1.5)):
        R = [sweeps[key][seed] for seed in sorted(sweeps[key])]
        A = np.full((len(R), max(len(q) for q in R)), np.nan)
        for i, q in enumerate(R):
            A[i, :len(q)] = q
        band(a1, np.arange(A.shape[1]), A, colour, lw, z=5 if key == "scpi" else 4)
        print(f"  (b) {key}: largest |x| from all corners over all policies and seeds {np.nanmax(A):.4f}, last policies "
              f"{np.round(A[:, -1], 4).tolist()}")
    a1.text(203, x_max + 0.003, "beyond a wall", color=EDGE, ha="left", va="bottom", fontsize=SMALL)
    a1.set(xlim=(200, 300), ylim=(0.9, 1.025))
    a1.set_xticks([200, 250, 300])
    a1.set_yticks([0.9, 0.95, 1.0])
    a1.set_xlabel("(b)  round", labelpad=1.5)
    a1.set_ylabel("largest $|p_1|$, all corners (m)", labelpad=1.5)
    for ax in (a0, a1):
        ax.tick_params(pad=2)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.965, bottom=0.225, wspace=0.26)
    finish(fig, "report_quad.pdf")
    plt.close(fig)


FIGURES = dict(main=main_figure, training=training_figure, vehicle=vehicle_figure, stale=stale_figure, rules=rules_figure,
               pend=pend_figure, quad=quad_figure)

if __name__ == "__main__":
    for name in ([a for a in sys.argv[1:] if not a.startswith("-")] or list(FIGURES)):
        FIGURES[name]()
