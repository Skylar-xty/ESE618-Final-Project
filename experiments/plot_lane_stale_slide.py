"""Slide figures: the certificate of round 0 on the policies that the learner produces next (unicycle lane keeping).

The certificate of round 0 (barrier h_0, flow metric, radius r_0) is learned on the data of the initial policy pi_0
exactly as in experiments/unicycle_ps2_compare.py (same seeds; r_0 is checked against the stored runs). It is then
held fixed while the learner of that experiment (antithetic random search on the 13 feed-forward weights, task cost
only, no certificate, no filter) updates the policy, replayed from two stored runs and checked against them:

  free   the unconstrained baseline of the main table, step 4 r_0       results/v4_lane_s<seed>_free.csv
  fix    the same learner with step r_0                                 results/v4_lanectl_s<seed>_fix.csv

After every update the old certificate is evaluated on 208 runs of the new policy (the 8 corners of the initial box
and 200 fixed starts): the smallest value of the condition of h_0, G = h_0(x+) - (1 - alpha) h_0(x), as a fraction of
its margin on the data of round 0; whether a run leaves the lane; how much of the tube of the certificate is used;
and what the filter of h_0 would do. No policy is hand-picked: every one is an iterate of the learner. The same
numbers are recorded for the last policy of the certified run of each seed (stored weights). About 4 min.

    python experiments/plot_lane_stale_slide.py            # compute, write the tables, draw
    python experiments/plot_lane_stale_slide.py --plot     # draw again from the stored tables

Outputs: figures/v4_lane_slide_stale.png           the three panels in one row
         figures/v4_lane_slide_stale_runs.png      lateral position along the runs of the old and of the learned policy
         figures/v4_lane_slide_stale_barrier.png   h_0 along these runs
         figures/v4_lane_slide_stale_updates.png   what is left of the margin of h_0 after each update, 5 seeds
         results/v4_lane_stale_summary.json, results/v4_lane_stale_updates.csv, results/v4_lane_stale_panel.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import unicycle_nocert_controls as un  # noqa: E402
import unicycle_ps2_compare as up  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
STEM = "v4_lane_stale"
SEEDS = (0, 1, 2, 3, 4)
PANEL = dict(seed=0, learner="free")             # the run shown in the first two panels
N_SHOWN = 20                                     # of its 208 runs: the 8 corners and 12 further starts
# learner: stream of its generator in the stored run, step in units of r_0 (None: Config.base_mult), probes from the
# corners of the initial box as well, updates replayed here, file of the stored run
LEARNERS = dict(free=dict(stream=1 + up.METHODS.index("free"), mult=None, corners=False, n=10, file="v4_lane_s{seed}_free.csv"),
                fix=dict(stream=11 + un.METHODS.index("fix"), mult=1.0, corners=True, n=30, file="v4_lanectl_s{seed}_fix.csv"))
BLUE, ORANGE, GREEN, PURPLE = "#1f4e8c", "#d0782f", "#2e9e6b", "#6250d6"
INK, EDGE, GREY = "#1b1b2b", "#4a5068", "#8a8fa3"
RED, RED_FILL = "#c0392b", "#f7dcd7"


# ------------------------------------------------------------------------------ numbers ----

def evaluate(S: up.Setup, cert, pol, X_old: np.ndarray):
    """The round-0 certificate on the runs of `pol` from the monitor starts: one row of the table, the runs and h_0
    along them."""
    task = S.task
    mon = up.deploy(S, pol, S.Q_mon, keep=True)
    X = mon["X"]
    steps = np.arange(task.T + 1)[:, None]
    G = cert.barrier.cond(X[:-1], steps[:-1], X[1:])
    h = cert.barrier.h(X, steps)
    behind = up.deploy(S, pol, S.Q_mon, barrier=cert.barrier)           # the same policy behind the filter of h_0
    row = dict(dist=pol.delta_sup(pol.W) / cert.r_k, margin_left=float(G.min() / cert.tau),
               cond_fail=float((G < 0).any(axis=0).mean()), h_min=float(h.min()), h_neg=float((h < 0).any(axis=0).mean()),
               y_peak=mon["y_peak"], psi_peak=float(np.abs(X[..., 2]).max()),
               lane_left=float((np.abs(X[..., 0]) > task.y_max).any(axis=0).mean()), unsafe=1.0 - mon["safe"],
               y_rmse=mon["y_rmse"], cost=mon["cost"],
               tube_used=float(np.linalg.norm((X - X_old) * S.scale, axis=-1).max() / cert.eta),
               filter_active=behind["filter_active"], filter_safe=behind["safe"], filter_y_rmse=behind["y_rmse"])
    return row, X, h


def first(rows: list[dict], test) -> dict | None:
    return next((r for r in rows if test(r)), None)


def collect() -> dict:
    rows, per_seed, panel = [], [], None
    for seed in SEEDS:
        cfg = up.Config(seed=seed)
        S = up.build(cfg)
        task = S.task
        with open(RES / f"v4_lane_s{seed}_summary.json") as f:
            stored = json.load(f)
        cert, why = up.certify(S, S.pol0, np.random.default_rng(cfg.seed))
        assert cert is not None, why
        assert np.isclose(cert.r_k, stored["r_0"], rtol=1e-9), "the certificate of round 0 is not the one of the stored run"
        X_old = up.deploy(S, S.pol0, S.Q_mon, keep=True)["X"]
        info = dict(seed=seed, r_0=cert.r_k, tau_0=cert.tau, eta=cert.eta, rho_0=cert.rho)
        for name, L in LEARNERS.items():
            ref = up.read_csv(RES / L["file"].format(seed=seed))
            rng = np.random.default_rng([seed, L["stream"]])
            size = cfg.base_mult * cert.r_k if L["mult"] is None else L["mult"] * stored["r_0"]
            pol, mine, kept = S.pol0, [], []
            for j in range(L["n"] + 1):
                row, X, h = evaluate(S, cert, pol, X_old)
                if j > 0:
                    assert np.isclose(row["y_peak"], ref[j - 1]["y_peak"], rtol=1e-9), \
                        f"seed {seed}, {name}: update {j} is not the one of the stored run"
                mine.append(dict(seed=seed, learner=name, update=j, step=size / cert.r_k, **row))
                if seed == PANEL["seed"] and name == PANEL["learner"]:
                    kept.append((X, h))
                if j < L["n"]:
                    d, probe = up.ars_iteration(S, pol, rng, size, corners=L["corners"])
                    assert probe["probe_unsafe"] == ref[j]["probe_unsafe"], f"seed {seed}, {name}: probes of iteration {j} differ"
                    pol = pol.with_weights(pol.W + size * d)
            rows += mine
            fail, out = first(mine, lambda r: r["margin_left"] < 0), first(mine, lambda r: r["unsafe"] > 0)
            tube = first(mine, lambda r: r["tube_used"] > 1)
            assert fail is not None and out is not None, f"seed {seed}, {name}: replay more updates"
            info[name] = dict(step_over_r_0=size / cert.r_k, update_cond_fail=fail["update"], dist_cond_fail=fail["dist"],
                              update_unsafe=out["update"], dist_unsafe=out["dist"], unsafe_share=out["unsafe"],
                              margin_left_after_one_update=mine[1]["margin_left"],
                              update_tube_left=None if tube is None else tube["update"],
                              tube_used_at_cond_fail=fail["tube_used"],
                              filter_active_at_unsafe=out["filter_active"], filter_safe_at_unsafe=out["filter_safe"])
            if kept:                                                    # the first learned policy that leaves the lane
                j = out["update"]
                (X0, h0), (X1, h1) = kept[0], kept[j]
                outside = np.abs(X1[..., 0]) > task.y_max               # (T+1, N)
                t_first = lambda mask: float(np.median(np.argmax(mask, axis=0)[mask.any(axis=0)]) * task.dt)  # noqa: E731
                quant = lambda a: np.stack([a.min(axis=1), np.median(a, axis=1), a.max(axis=1)], axis=1)      # noqa: E731
                panel = dict(t=np.arange(task.T + 1) * task.dt, ref=task.reference(np.arange(task.T + 1))[:, 0],
                             y_old=X0[:, :N_SHOWN, 0], y_new=X1[:, :N_SHOWN, 0], h_old=quant(h0), h_new=quant(h1),
                             out_share=outside.mean(axis=1), y_max=task.y_max, seed=seed, update=j, n_runs=X1.shape[1],
                             runs_leaving=int(outside.any(axis=0).sum()), y_peak_new=float(np.abs(X1[..., 0]).max()),
                             y_peak_old=float(np.abs(X0[..., 0]).max()), h_min_old=float(h0.min()), h_min_new=float(h1.min()),
                             t_h_negative=t_first(h1 < 0), t_lane_left=t_first(outside), dist=out["dist"],
                             y_rmse_old=mine[0]["y_rmse"], y_rmse_new=out["y_rmse"])
        # for comparison, the last policy of the certified run of this seed (stored weights): safe, with its own
        # certificate, about as far from pi_0 as the iterates above at which h_0 gives way
        W = np.load(RES / f"v4_lane_s{seed}_weights.npz")["W_scpi"]
        row, _, _ = evaluate(S, cert, S.pol0.with_weights(W), X_old)
        info["certified_final"] = {k: row[k] for k in ("dist", "margin_left", "cond_fail", "unsafe", "y_peak", "y_rmse")}
        per_seed.append(info)
        print(f"seed {seed}: r_0 {cert.r_k:.5f}, tau_0 {cert.tau:.4f} | " + " | ".join(
            f"{n}: condition of h_0 fails after {info[n]['update_cond_fail']} updates ({info[n]['dist_cond_fail']:.1f} r_0), "
            f"lane left after {info[n]['update_unsafe']} ({info[n]['dist_unsafe']:.1f} r_0)" for n in LEARNERS)
              + f" | last policy of the certified run ({row['dist']:.1f} r_0): margin left {row['margin_left']:+.2f}, "
                f"runs leaving the lane {row['unsafe']:.0%}", flush=True)
    rng_ = lambda n, key: [min(s[n][key] for s in per_seed), max(s[n][key] for s in per_seed)]                  # noqa: E731
    summ = dict(seeds=list(SEEDS), n_runs=int(panel["n_runs"]), per_seed=per_seed,
                ranges={n: {key: rng_(n, key) for key in (("update_cond_fail", "dist_cond_fail", "update_unsafe", "dist_unsafe",
                                                            "margin_left_after_one_update", "tube_used_at_cond_fail")
                                                           if n in LEARNERS else ("dist", "margin_left", "unsafe"))}
                        for n in (*LEARNERS, "certified_final")},
                panel={k: (v if isinstance(v, (int, str)) else float(v)) for k, v in panel.items() if np.ndim(v) == 0})
    return dict(rows=rows, panel=panel, summ=summ)


def write_tables(D: dict) -> None:
    up.write_csv(RES / f"{STEM}_updates.csv", D["rows"])
    np.savez(RES / f"{STEM}_panel.npz", **D["panel"])
    with open(RES / f"{STEM}_summary.json", "w") as f:
        json.dump(D["summ"], f, indent=2)
    print(f"wrote results/{STEM}_summary.json, results/{STEM}_updates.csv, results/{STEM}_panel.npz")


def read_tables() -> dict:
    with open(RES / f"{STEM}_summary.json") as f:
        summ = json.load(f)
    with np.load(RES / f"{STEM}_panel.npz") as z:
        panel = {k: (z[k] if z[k].ndim else z[k].item()) for k in z.files}
    return dict(rows=up.read_csv(RES / f"{STEM}_updates.csv"), panel=panel, summ=summ)


def report(D: dict) -> None:
    P, R = D["summ"]["panel"], D["summ"]["ranges"]
    for n, what in (("free", "step 4 r_0"), ("fix", "step r_0")):
        q = R[n]
        print(f"{n:4s} ({what}), {len(D['summ']['seeds'])} seeds: the condition of h_0 fails after {q['update_cond_fail'][0]} to "
              f"{q['update_cond_fail'][1]} updates ({q['dist_cond_fail'][0]:.1f} to {q['dist_cond_fail'][1]:.1f} r_0 from pi_0); "
              f"a run leaves the lane after {q['update_unsafe'][0]} to {q['update_unsafe'][1]} ({q['dist_unsafe'][0]:.1f} to "
              f"{q['dist_unsafe'][1]:.1f} r_0); margin left after one update {q['margin_left_after_one_update'][0]:.2f} to "
              f"{q['margin_left_after_one_update'][1]:.2f}; tube used when the condition fails "
              f"{q['tube_used_at_cond_fail'][0]:.2f} to {q['tube_used_at_cond_fail'][1]:.2f}")
    c = R["certified_final"]
    print(f"last policies of the certified runs ({c['dist'][0]:.1f} to {c['dist'][1]:.1f} r_0 from pi_0, runs leaving the lane "
          f"{c['unsafe'][1]:.0%}): margin of h_0 left {c['margin_left'][0]:+.2f} to {c['margin_left'][1]:+.2f}")
    print(f"panels: seed {P['seed']}, after {P['update']} updates ({P['dist']:.1f} r_0): {P['runs_leaving']} of {P['n_runs']} runs "
          f"leave the lane (peak |y| {P['y_peak_new']:.3f} m, old policy {P['y_peak_old']:.3f} m); h_0 along the runs: old "
          f"policy >= {P['h_min_old']:+.4f}, learned policy down to {P['h_min_new']:+.4f}, negative from {P['t_h_negative']:.2f} s, "
          f"lane left at {P['t_lane_left']:.2f} s; y RMSE {P['y_rmse_old']:.3f} -> {P['y_rmse_new']:.3f} m")


# ------------------------------------------------------------------------------ drawing ----

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#3b3b3b", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white",
                         "axes.facecolor": "white", "mathtext.fontset": "dejavusans"})
    return plt


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """First and last index of every run of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def runs(ax, D: dict, fs: float, lw: float = 1.0, t_end: float = 10.0) -> None:
    """Lateral position along the runs of the old policy and of the first learned policy that leaves the lane."""
    P = D["panel"]
    t, y_max, top = P["t"], float(P["y_max"]), 2.95
    for s in (-1, 1):
        ax.axhspan(s * y_max, s * (top + 1.0), color=RED_FILL, lw=0, zorder=0)
        ax.axhline(s * y_max, color=RED, lw=1.0 * lw, zorder=1)
    ax.plot(t, P["ref"], color=EDGE, lw=0.9 * lw, ls=(0, (4, 3)), zorder=2)
    ax.plot(t, P["y_new"], color=BLUE, lw=0.9 * lw, alpha=0.8, zorder=3)
    ax.plot(t, P["y_old"], color=INK, lw=0.6 * lw, alpha=0.9, zorder=4)
    for a, _ in spans(P["out_share"] >= 0.5):                            # where the learned policy crosses the boundary
        if t[a] <= t_end:
            ax.plot([t[a]], [np.sign(np.median(P["y_new"][a])) * y_max], marker="o", ms=4.6 * lw, color=RED, mec="white",
                    mew=0.7 * lw, zorder=6)
    ax.set(xlim=(0.0, t_end), ylim=(-top, top))
    ax.set_yticks([-y_max, 0.0, y_max])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("lateral position $y$ (m)")
    ax.text(0.2, -0.86, "old policy $\\pi_k$ (data):\nstays in the lane", fontsize=fs, color=INK, ha="left", va="top")
    ax.text(5.75, 1.62, f"after {int(P['update'])} updates of\nthe learner:\nleaves the lane", fontsize=fs, color=BLUE,
            ha="left", va="top")
    ax.text(3.45, 2.28, "reference", fontsize=fs, color=EDGE, ha="left", va="center")
    ax.text(0.2, -top + 0.1, "outside the lane", fontsize=fs, color=RED, ha="left", va="bottom")


def barrier(ax, D: dict, fs: float, lw: float = 1.0, t_end: float = 10.0, ylabel: str = "$h_k(x_t)$") -> None:
    """The barrier of round 0 along the runs of the old and of the learned policy: median and range over the runs."""
    P = D["panel"]
    t, y_lo, y_hi = P["t"], -0.2, 0.5
    for a, b in spans(P["out_share"] >= 0.5):
        if t[a] <= t_end:
            ax.axvspan(t[a], t[b], color=RED_FILL, lw=0, zorder=0)
            ax.text(0.5 * (t[a] + t[b]), y_lo + 0.012, "outside\nthe lane", fontsize=fs, color=RED, ha="center", va="bottom")
    ax.axhline(0.0, color=EDGE, lw=0.9 * lw, zorder=2)
    for q, colour in ((P["h_old"], INK), (P["h_new"], BLUE)):
        ax.fill_between(t, q[:, 0], q[:, 2], color=colour, alpha=0.2, lw=0, zorder=3)
        ax.plot(t, q[:, 1], color=colour, lw=1.9 * lw, zorder=4)
    ax.set(xlim=(0.0, t_end), ylim=(y_lo, y_hi))
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4])
    ax.set_xlabel("time (s)")
    ax.set_ylabel(ylabel)
    ax.text(2.3 if t_end <= 10.0 else 8.8, y_hi - 0.008, "old policy $\\pi_k$:\nstays positive", fontsize=fs, color=INK,
            ha="left", va="top")                                        # clear of the red spans in both windows
    ax.text(0.02 * t_end, y_lo + 0.012, f"after {int(P['update'])} updates:\nnegative from {P['t_h_negative']:.1f} s", fontsize=fs,
            color=BLUE, ha="left", va="bottom")


def updates(ax, D: dict, fs: float, lw: float = 1.0, n_max: int = 5) -> None:
    """What is left of the margin of the round-0 barrier condition (1 = round 0) after each update of the learner,
    every seed; red where the runs of that policy leave the lane (with this learner all 208 do, or none)."""
    rows = [r for r in D["rows"] if r["learner"] == PANEL["learner"] and r["update"] <= n_max]
    step = rows[0]["step"]
    y_lo, y_hi = -1.3, 1.3
    ax.axvspan(0.0, 1.0 / step, color=GREEN, alpha=0.3, lw=0, zorder=1)  # the first update is a straight step of
    ax.axvline(1.0 / step, color=GREEN, lw=1.0 * lw, zorder=1)           # `step` certified radii
    ax.axhline(0.0, color=EDGE, lw=0.9 * lw, zorder=2)
    for seed in D["summ"]["seeds"]:
        q = sorted((r for r in rows if r["seed"] == seed), key=lambda r: r["update"])
        x, y = np.array([r["update"] for r in q]), np.array([r["margin_left"] for r in q])
        left = np.array([r["unsafe"] > 0 for r in q])
        ax.plot(x, y, color=ORANGE, lw=1.2 * lw, alpha=0.85, zorder=4)
        ax.plot(x[~left], y[~left], ls="none", marker="o", ms=4.2 * lw, color=ORANGE, mec="white", mew=0.6 * lw, zorder=5)
        ax.plot(x[left], y[left], ls="none", marker="o", ms=4.2 * lw, color=RED, mec="white", mew=0.6 * lw, zorder=6)
    ax.set(xlim=(-0.2, n_max + 0.3), ylim=(y_lo, y_hi))
    ax.set_xticks(range(n_max + 1))
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_xlabel(f"updates of the learner after round $k$\n(each moves the policy by {step:.0f} $r_k$)")
    ax.set_ylabel("margin left (1 = round $k$)")
    ax.annotate("certified\nradius $r_k$", xy=(1.0 / step, -0.4), xytext=(0.7, -0.4), fontsize=fs, color=GREEN, va="center",
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8 * lw, shrinkA=1.5, shrinkB=0))
    ax.text(2.15, 0.95, "condition of the\nold barrier $h_k$", fontsize=fs, color=ORANGE, ha="left", va="center")
    ax.text(3.8, -0.98, "the runs leave\nthe lane", fontsize=fs, color=RED, ha="right", va="center")
    ax.text(n_max + 0.25, y_hi - 0.04, f"{len(D['summ']['seeds'])} seeds", fontsize=fs, color=GREY, ha="right", va="top")


def figures(D: dict) -> None:
    plt = style()
    # the three panels in one row, drawn at the size they have on a 10 in wide slide
    fs = 8.0
    with plt.rc_context({"font.size": fs, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlesize": fs + 0.5, "axes.titleweight": "bold"}):
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.85), gridspec_kw=dict(width_ratios=[1.2, 1.0, 1.0]))
        runs(axes[0], D, fs, lw=0.85)
        barrier(axes[1], D, fs, lw=0.85)
        updates(axes[2], D, fs, lw=0.85)
        for ax, title in zip(axes, ("Runs of the old and of the learned policy", "The old barrier $h_k$ along these runs",
                                    "Where the old certificate fails")):
            ax.set_title(title, loc="left", color=INK, pad=6)
            ax.tick_params(pad=2)
        fig.subplots_adjust(left=0.055, right=0.985, top=0.9, bottom=0.235, wspace=0.3)
        fig.savefig(FIG / "v4_lane_slide_stale.png", dpi=330)
        plt.close(fig)
    print("wrote figures/v4_lane_slide_stale.png")
    # one image each
    fs = 10.5
    for name, size, draw in (("runs", (7.6, 3.6), lambda ax: runs(ax, D, fs, t_end=20.0)),
                             ("barrier", (7.6, 3.2), lambda ax: barrier(ax, D, fs, t_end=20.0,
                                                                        ylabel="old barrier along the run, $h_k(x_t)$")),
                             ("updates", (5.4, 3.6), lambda ax: updates(ax, D, fs))):
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        fig.tight_layout()
        fig.savefig(FIG / f"v4_lane_slide_stale_{name}.png", dpi=220)
        plt.close(fig)
        print(f"wrote figures/v4_lane_slide_stale_{name}.png")


if __name__ == "__main__":
    if "--plot" in sys.argv:
        data = read_tables()
    else:
        data = collect()
        write_tables(data)
    report(data)
    figures(data)
