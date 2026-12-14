"""Slide figures: the certificate of round 0 applied to later policies on the planar vehicle (gain tuning).

The certificate (h_0, P_0, X_0) is learned on the data of the slow gain K_0 exactly as in
experiments/vehicle_gain_scpi.py (same seed; the radius and the two stored thresholds are checked against that run).
It is then held fixed while the policy moves along K(s) = K_0 + s (K_1 - K_0), and the script records where it stops
being valid: the first s at which a run leaves X_0, at which the condition of h_0 fails, at which a run enters the
obstacle, and at which the old metric P_0 no longer contracts. No filter is used anywhere. About 20 s.

    python experiments/plot_vehicle_stale_slide.py

Outputs: figures/v1_vehicle_slide_stale.png           the three panels in one row
         figures/v1_vehicle_slide_stale_paths.png     paths of the old and of the new policy in the plane, whole scene
         figures/v1_vehicle_slide_stale_barrier.png   h_0 along the runs of the old and of the new policy
         figures/v1_vehicle_slide_stale_sweep.png     what is left of the round-0 margins against the size of the update
         results/v1_vehicle_stale_summary.json, results/v1_vehicle_stale_sweep.csv

The size of an update is measured as in the certified loop: s / ds_0, with ds_0 = r_0 / sup_{X_0} ||(K_1 - K_0) x|| the
increment that the radius of round 0 allows, so 1 is the certified radius and s = 1 (the requested K_1) is 139.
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

import vehicle_gain_scpi as vg  # noqa: E402
from scpi.regions import Box  # noqa: E402
from scpi.vehicle import Disc, PlanarVehicle, candidate_metrics, clipped, gain_policy, pd_gain, rollout_vec  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, GREEN, PURPLE = "#1f4e8c", "#d0782f", "#2e9e6b", "#6250d6"
INK, EDGE, GREY = "#1b1b2b", "#4a5068", "#8a8fa3"
RED, RED_FILL = "#c0392b", "#f7dcd7"


# ------------------------------------------------------------------------------ numbers ----

def setup() -> vg.Setup:
    """The setting of vehicle_gain_scpi.main, with its fresh initial conditions."""
    cfg = vg.Config()
    D = Box(np.array(cfg.d_lo), np.array(cfg.d_hi))
    return vg.Setup(cfg=cfg, sysm=PlanarVehicle(dt=cfg.dt), goal=np.zeros(4), K0=pd_gain(cfg.kp0, cfg.kd0),
                    K1=pd_gain(cfg.kp1, cfg.kd1), D=D, obstacle=Disc(np.array(cfg.obs_center), cfg.obs_radius),
                    X0_test=np.vstack([D.corners(), D.sample(np.random.default_rng(4242), cfg.n_test)]))


def run(S: vg.Setup, s: float) -> np.ndarray:
    """K(s) from the fresh initial conditions, actuator-clipped, no filter: (T+1, N, 4)."""
    return rollout_vec(S.sysm, clipped(gain_policy(vg.gain(S, s), S.goal), S.cfg.u_max), S.X0_test, S.cfg.T)[0]


def score(S: vg.Setup, cert, s: float) -> dict:
    """The round-0 certificate on the runs of K(s)."""
    Y = run(S, s)
    G = cert.barrier.cond(Y[:-1], Y[1:])
    clr = S.obstacle.clearance(Y)
    A_cl = S.sysm.A - S.sysm.B @ vg.gain(S, s)
    return dict(s=s, G_min=float(G.min()), cond_fail=float(np.mean((G < 0).any(axis=0))),
                in_X=float(np.mean(cert.X.contains(Y).all(axis=0))), min_clear=float(clr.min()),
                collide=float(np.mean((clr <= 0).any(axis=0))), rate_old=float(cert.metric.induced_rate(A_cl)),
                spec=float(np.abs(np.linalg.eigvals(A_cl)).max()))


def collect() -> dict:
    S = setup()
    cfg = S.cfg
    with open(RES / "v1_vehicle_summary.json") as f:
        stored = json.load(f)
    cert, why = vg.certify(S, 0.0, np.random.default_rng(cfg.seed))
    assert cert is not None, why
    dsup = max(float(np.linalg.norm((S.K1 - S.K0) @ (c - S.goal))) for c in cert.X.corners())
    ds0 = cert.r_k / dsup
    assert np.isclose(cert.r_k, stored["r_0"], rtol=1e-9) and np.isclose(ds0, stored["ds_first"], rtol=1e-9), \
        "the certificate of round 0 is not the one of the stored run"

    sc = lambda v: score(S, cert, v)                                    # noqa: E731
    thr = dict(leave_X=vg.first_s(lambda v: sc(v)["in_X"] < 1.0, 0.0, 1.0, cfg.n_bisect),
               cond_fail=vg.first_s(lambda v: sc(v)["cond_fail"] > 0, 0.0, 1.0, cfg.n_bisect),
               collide=vg.first_s(lambda v: sc(v)["collide"] > 0, 0.0, 1.0, cfg.n_bisect),
               metric_fail=vg.first_s(lambda v: sc(v)["rate_old"] >= 1.0, 0.0, 1.0, 40))
    assert np.isclose(thr["cond_fail"], stored["s_cert0"], atol=1e-6) and np.isclose(thr["collide"], stored["s_true"], atol=1e-6), \
        "the thresholds of the stored run are not reproduced"
    sweep = [sc(float(v)) for v in np.linspace(0.0, 1.0, 201)]

    # the requested policy K_1 in one update, seen through the barrier of round 0
    Y0, Y1 = run(S, 0.0), run(S, 1.0)
    h = lambda Y: cert.barrier.h(Y.reshape(-1, 4)).reshape(Y.shape[:2])  # noqa: E731
    h0, h1 = h(Y0), h(Y1)
    clr1 = S.obstacle.clearance(Y1)
    G1 = cert.barrier.cond(Y1[:-1], Y1[1:])
    first = lambda mask: np.where(mask.any(axis=0), np.argmax(mask, axis=0), -1)     # noqa: E731
    t_cond, t_neg, t_hit = first(G1 < 0), first(h1 < 0), first(clr1 <= 0)
    inside = (clr1 <= 0).mean(axis=1) >= 0.5                            # steps at which most runs are in the disc
    own = min(m.rho for m in candidate_metrics(S.sysm.A - S.sysm.B @ S.K1))
    summ = dict(n_starts=int(Y1.shape[1]), r_0=cert.r_k, ds_0=ds0, tau_0=cert.tau, rho_0=cert.metric.rho,
                s={k: float(v) for k, v in thr.items()}, multiples_of_ds_0={k: float(v / ds0) for k, v in thr.items()},
                new_policy_multiple=1.0 / ds0,
                new_policy=dict(h0_at_start=[float(h1[0].min()), float(h1[0].max())],
                                collide=float(np.mean((clr1 <= 0).any(axis=0))), deepest=float(clr1.min()),
                                t_condition_fails_median=float(np.median(t_cond[t_cond >= 0]) * cfg.dt),
                                t_h0_negative_median=float(np.median(t_neg[t_neg >= 0]) * cfg.dt),
                                t_contact_median=float(np.median(t_hit[t_hit >= 0]) * cfg.dt),
                                h0_min=float(h1.min()), rate_in_old_metric=sweep[-1]["rate_old"],
                                spectral_radius=sweep[-1]["spec"], rate_in_own_metric=float(own)),
                old_policy=dict(h0_min=float(h0.min()), min_clear=float(S.obstacle.clearance(Y0).min())))
    return dict(S=S, cert=cert, ds0=ds0, thr=thr, sweep=sweep, Y0=Y0, Y1=Y1, h0=h0, h1=h1, inside=inside, summ=summ)


def write_tables(D: dict) -> None:
    with open(RES / "v1_vehicle_stale_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(D["sweep"][0].keys()))
        w.writeheader()
        w.writerows(D["sweep"])
    with open(RES / "v1_vehicle_stale_summary.json", "w") as f:
        json.dump(D["summ"], f, indent=2)
    m, n = D["summ"]["multiples_of_ds_0"], D["summ"]["new_policy"]
    print(f"round 0: r_0 = {D['summ']['r_0']:.4f}, certified increment ds_0 = {D['ds0']:.6f}")
    for key, what in (("leave_X", "a run leaves X_0"), ("cond_fail", "the condition of h_0 fails"),
                      ("collide", "a run enters the obstacle"), ("metric_fail", "P_0 no longer contracts")):
        print(f"  {what:28s} from s = {D['thr'][key]:.4f}  ({m[key]:5.1f} x ds_0)")
    print(f"K_1 in one update ({D['summ']['new_policy_multiple']:.0f} x ds_0): {n['collide']:.0%} of {D['summ']['n_starts']} runs "
          f"enter the obstacle (deepest {n['deepest']:+.3f}); h_0 at the start {n['h0_at_start'][0]:.2f} to "
          f"{n['h0_at_start'][1]:.2f}, negative after {n['t_h0_negative_median']:.2f} s, contact at "
          f"{n['t_contact_median']:.2f} s; rate in P_0 {n['rate_in_old_metric']:.3f}, in its own metric {n['rate_in_own_metric']:.3f}")
    print("wrote results/v1_vehicle_stale_summary.json, results/v1_vehicle_stale_sweep.csv")


# ------------------------------------------------------------------------------ drawing ----

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#3b3b3b", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white",
                         "axes.facecolor": "white", "mathtext.fontset": "dejavusans", "hatch.linewidth": 0.5})
    return plt


def paths(ax, D: dict, fs: float, whole: bool, lw: float = 1.0) -> None:
    """Paths in the plane. `whole` shows the start region as well, otherwise the window around goal and obstacle."""
    from matplotlib.patches import Circle, Rectangle

    S, Y0, Y1 = D["S"], D["Y0"], D["Y1"]
    idx = np.linspace(16, Y0.shape[1] - 1, 30).astype(int)              # fresh starts only, not the corners of D
    c, r = S.obstacle.center, S.obstacle.radius
    ax.add_patch(Circle(c, r, fc=RED_FILL, ec="#e3a79d", lw=0.0, hatch="////", zorder=1))
    ax.add_patch(Circle(c, r, fc="none", ec=RED, lw=1.1 * lw, zorder=5))
    ax.plot(Y1[:, idx, 0], Y1[:, idx, 1], color=BLUE, lw=0.9 * lw, alpha=0.8, zorder=3)
    ax.plot(Y0[:, idx, 0], Y0[:, idx, 1], color=INK, lw=0.6 * lw, alpha=0.9, zorder=4)
    ax.plot([0], [0], marker="*", ms=9 * lw, color="white", mec=INK, mew=0.9 * lw, zorder=7)
    n = D["summ"]["n_starts"]
    old, new = "old policy $\\pi_k$ (data):\nevery run stops at the goal", f"new policy $\\pi_{{k+1}}$:\n{n} of {n} runs enter the unsafe set"
    if whole:
        ax.add_patch(Rectangle(S.D.lo[:2], *(S.D.hi[:2] - S.D.lo[:2]), fill=False, ls=(0, (4, 3)), ec=EDGE, lw=0.9 * lw, zorder=2))
        ax.text(S.D.lo[0], S.D.hi[1] + 0.06, "start region", fontsize=fs, color=EDGE, ha="left", va="bottom")
        ax.set(xlim=(-4.85, 1.85), ylim=(-1.12, 1.12))
        ax.text(-2.75, 0.56, old, fontsize=fs, color=INK, ha="left", va="bottom")
        ax.text(-2.75, -0.56, new, fontsize=fs, color=BLUE, ha="left", va="top")
        ax.set_xlabel("position $p_x$")
    else:
        ax.set(xlim=(-2.0, 1.7), ylim=(-1.22, 1.23))
        ax.text(-1.93, 0.56, old, fontsize=fs, color=INK, ha="left", va="bottom")
        ax.text(-1.93, -0.56, new, fontsize=fs, color=BLUE, ha="left", va="top")
        ax.set_xlabel("position $p_x$ (the runs start near $p_x = -4$)")
        ax.set_xticks([-2, -1, 0, 1])
    ax.text(c[0], c[1] + r + 0.05, "unsafe set", fontsize=fs, color=RED, ha="center", va="bottom")
    ax.text(0.0, -0.13, "goal", fontsize=fs, color=INK, ha="center", va="top")
    ax.set_yticks([-1, 0, 1])
    ax.set_aspect("equal")
    ax.set_ylabel("position $p_y$")


def barrier(ax, D: dict, fs: float, lw: float = 1.0, ylabel: str = "$h_k(x_t)$") -> None:
    """The barrier of round 0 along the runs of the old and of the new policy: median and range over the runs."""
    cfg, h0, h1, n = D["S"].cfg, D["h0"], D["h1"], D["summ"]["new_policy"]
    t = np.arange(cfg.T + 1) * cfg.dt
    t_in = t[D["inside"]]
    ax.axvspan(t_in.min(), t_in.max(), color=RED_FILL, lw=0, zorder=0)
    ax.axhline(0.0, color=EDGE, lw=0.9 * lw, zorder=2)
    for h, colour in ((h0, INK), (h1, BLUE)):
        ax.fill_between(t, h.min(axis=1), h.max(axis=1), color=colour, alpha=0.2, lw=0, zorder=3)
        ax.plot(t, np.median(h, axis=1), color=colour, lw=1.9 * lw, zorder=4)
    ax.set(xlim=(0.0, 4.0), ylim=(-6.6, 5.6))
    ax.set_xlabel("time (s)")
    ax.set_ylabel(ylabel)
    ax.text(2.42, 2.55, "old policy $\\pi_k$:\nstays positive", fontsize=fs, color=INK, ha="left", va="bottom")
    ax.text(2.42, -2.0, f"new policy $\\pi_{{k+1}}$:\nnegative after\n{n['t_h0_negative_median']:.2f} s", fontsize=fs, color=BLUE,
            ha="left", va="top")
    ax.text(0.5 * (t_in.min() + t_in.max()), -6.3, "in the\nunsafe set", fontsize=fs, color=RED, ha="center", va="bottom")


def sweep(ax, D: dict, fs: float, lw: float = 1.0, compact: bool = False) -> None:
    """What is left of the two margins of the round-0 certificate (1 = before the update) against the size of the
    update, and the sizes at which runs enter the obstacle. `compact` shortens the labels for the narrow panel."""
    rows, ds0, m = D["sweep"], D["ds0"], D["summ"]["multiples_of_ds_0"]
    x = np.array([r["s"] for r in rows]) / ds0
    cond = np.array([r["G_min"] for r in rows]) / rows[0]["G_min"]
    contr = (1.0 - np.array([r["rate_old"] for r in rows])) / (1.0 - rows[0]["rate_old"])
    x_end, y_lo, y_hi = float(x[-1]), -1.0, 1.55
    ax.axvspan(m["collide"], x_end, color=RED_FILL, lw=0, zorder=0)
    ax.axvspan(0.0, 1.0, color=GREEN, lw=0, zorder=1)
    ax.axhline(0.0, color=EDGE, lw=0.9 * lw, zorder=2)
    for y, key, colour in ((cond, "cond_fail", ORANGE), (contr, "metric_fail", PURPLE)):
        ax.plot(x, y, color=colour, lw=1.9 * lw, zorder=4)
        ax.plot([m[key], m[key]], [y_lo, 0.0], color=colour, lw=0.8 * lw, ls=(0, (2, 2)), zorder=3)
        ax.plot([m[key]], [0.0], marker="o", ms=4.6 * lw, color=colour, mec="white", mew=0.7 * lw, zorder=5)
    ax.set(xlim=(0.0, x_end), ylim=(y_lo, y_hi))
    ax.set_xticks([1.0, m["cond_fail"], m["collide"], m["metric_fail"], x_end])
    ax.set_xticklabels(["1", f"{m['cond_fail']:.0f}", f"{m['collide']:.0f}", f"{m['metric_fail']:.0f}", f"{x_end:.0f}"])
    for tick, colour in zip(ax.get_xticklabels(), (GREEN, ORANGE, RED, PURPLE, BLUE)):
        tick.set_color(colour)
        tick.set_fontweight("bold")
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_xlabel(f"size of the update / certified radius $r_k$\n({x_end:.0f} = the new policy $\\pi_{{k+1}}$)")
    ax.set_ylabel("margin left (1 = before the update)")
    ax.annotate("certified\nradius", xy=(1.0, 0.5), xytext=(8.0, 0.5), fontsize=fs, color=GREEN, va="center",
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8 * lw, shrinkA=1.5, shrinkB=0))
    cond_label, contr_label, red_label = (("barrier $h_k$", "metric $M_k$", "runs enter\nthe unsafe set") if compact else
                                          ("barrier condition\nof $h_k$", "contraction\nin $M_k$", "runs enter the unsafe set"))
    ax.text(m["cond_fail"] - 3.0, -0.14, cond_label, fontsize=fs, color=ORANGE, ha="right", va="top")
    ax.text(m["metric_fail"] + 4.0, 0.1, contr_label, fontsize=fs, color=PURPLE, ha="left", va="bottom")
    ax.text(0.5 * (m["collide"] + x_end), y_hi - 0.06, red_label, fontsize=fs, color=RED, ha="center", va="top")


def figures(D: dict) -> None:
    plt = style()
    # the three panels in one row, drawn at the size they have on a 10 in wide slide
    fs = 8.0
    with plt.rc_context({"font.size": fs, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlesize": fs + 0.5, "axes.titleweight": "bold"}):
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.85), gridspec_kw=dict(width_ratios=[1.3, 1.0, 1.0]))
        paths(axes[0], D, fs, whole=False, lw=0.85)
        barrier(axes[1], D, fs, lw=0.85)
        sweep(axes[2], D, fs, lw=0.85, compact=True)
        for ax, title in zip(axes, ("Runs of the old and of the new policy", "The old barrier $h_k$ along these runs",
                                    "Where the old certificate fails")):
            ax.set_title(title, loc="left", color=INK, pad=6)
            ax.tick_params(pad=2)
        fig.subplots_adjust(left=0.05, right=0.975, top=0.9, bottom=0.235, wspace=0.27)
        fig.savefig(FIG / "v1_vehicle_slide_stale.png", dpi=330)
        plt.close(fig)
    print("wrote figures/v1_vehicle_slide_stale.png")
    # one image each
    fs = 10.5
    for name, size, draw in (("paths", (7.6, 3.0), lambda ax: paths(ax, D, fs, whole=True)),
                             ("barrier", (5.4, 3.6), lambda ax: barrier(ax, D, fs, ylabel="old barrier along the run, $h_k(x_t)$")),
                             ("sweep", (5.4, 3.6), lambda ax: sweep(ax, D, fs))):
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        fig.tight_layout()
        fig.savefig(FIG / f"v1_vehicle_slide_stale_{name}.png", dpi=220)
        plt.close(fig)
        print(f"wrote figures/v1_vehicle_slide_stale_{name}.png")


if __name__ == "__main__":
    data = collect()
    write_tables(data)
    figures(data)
