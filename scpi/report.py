"""Shared console table and the four-panel radius-sweep figure used by every T1/T2 experiment."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SWEEP_COLUMNS = ["s", "family", "dev_max", "dev_bound", "G1_min", "G1_lb", "certfail_rate", "viol_rate",
                 "viol_rate_shield", "shield_active", "shield_infeasible", "kappa", "rate_max", "rate_bound"]


def print_table(rows: list[dict], cols: list[str], fmt: dict[str, str] | None = None) -> None:
    fmt = dict(fmt or {})
    for c in cols:
        fmt.setdefault(c, "{:.4f}" if isinstance(rows[0][c], float) else "{}")
    widths = {c: max(len(c), max(len(fmt[c].format(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.rjust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(fmt[c].format(r[c]).rjust(widths[c]) for c in cols))


def summarize_families(rows: list[dict], fam_names: list[str], s_max: float) -> None:
    """The T1 bounds are only claimed while trajectories stay in the region R where the constants were
    computed, so rows with in_R < 1 (when that column exists) are excluded from the bound checks."""
    for f in fam_names:
        fam_rows = [r for r in rows if r["family"] == f]
        in_R = [r for r in fam_rows if r.get("in_R", 1.0) >= 1.0]
        left = [r["s"] for r in fam_rows if r.get("in_R", 1.0) < 1.0]
        bad = [r["s"] for r in fam_rows if r["certfail_rate"] > 0]
        dev_viol = [r["s"] for r in in_R if r["dev_max"] > r["dev_bound"]]
        g_viol = [r["s"] for r in in_R if r["G1_min"] < r["G1_lb"]]
        first_bad = f"s = {min(bad):g}" if bad else f"none up to s = {s_max:g}"
        print(f"[{f}] first certificate failure: {first_bad};  deviation bound violated at s in {dev_viol or 'none'};"
              f"  G_1 lower bound violated at s in {g_viol or 'none'}"
              + (f";  trajectories left R (bounds not claimed) at s in {left}" if left else ""))


def plot_sweep(rows: list[dict], s_values, consts: dict, fam_names: list[str], path: Path, title: str,
               shield_violation: bool = True) -> None:
    """Four-panel sweep figure. shield_violation=False drops the 'violation, with shield' curve from panel (c)
    (uninformative when the barrier is a known global one) and draws the filter-activity curve at full strength:
    the first s with activity is the first s with a certificate failure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = np.array(s_values, dtype=float)
    by_fam = {f: [r for r in rows if r["family"] == f] for f in fam_names}
    col = lambda fam, key: np.array([r[key] for r in by_fam[fam]])
    s_tight = consts["r_tight"] / consts["r_prop"]
    c = consts

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.suptitle(f"{title}  (rho={c['rho']:.3f}, gamma={c['gamma']:.2f}, tau_h={c['tau_h']:.4f}, "
                 f"r_prop={c['r_prop']:.3g})")

    ax = axes[0, 0]
    for f in fam_names:
        ax.plot(s, col(f, "dev_max"), "o-", label=f)
    ax.plot(s, col(fam_names[0], "dev_bound"), "k--", label=r"bound $\gamma L_g r/(1-\rho)$")
    ax.axvline(1, color="gray", ls=":", label=r"$s=1$ ($r_{prop}$)")
    ax.set(xscale="log", yscale="log", xlabel=r"$s = \|\Delta\|_\infty / r_{prop}$",
           ylabel=r"$\max_t \|y_t - x_t\|_2$", title="(a) trajectory deviation vs T1 bound")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for f in fam_names:
        ax.plot(s, col(f, "G1_min"), "o-", label=f)
    ax.plot(s, col(fam_names[0], "G1_lb"), "k--", label="predicted lower bound")
    ax.axhline(0, color="r", lw=1)
    ax.axhline(c["tau_h"], color="k", lw=0.8, ls=":", label=r"$\tau_h$")
    ax.axvline(1, color="gray", ls=":", label=r"$r_{prop}$")
    ax.axvline(s_tight, color="gray", ls="--", label=r"$r_{tight}$")
    if "s_true" in c:
        ax.axvline(c["s_true"], color="red", ls="-.", lw=1.0, label=r"$r_{true}$ (push, bisection)")
    ax.set(xscale="log", xlabel="s", ylabel=r"$\min_{\xi,t}\, G_1(y_t)$   (symlog)",
           title=r"(b) certificate margin on $\pi_0+\Delta$ trajectories")
    ax.set_yscale("symlog", linthresh=c["tau_h"])
    ax.set_ylim(top=1.4 * c["tau_h"])
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    from matplotlib.lines import Line2D
    if shield_violation:
        styles = [("certfail_rate", "o-", 1.0, "certificate failure"), ("viol_rate", "x--", 0.7, "violation, no shield"),
                  ("viol_rate_shield", "s:", 0.7, "violation, with shield"), ("shield_active", "^-.", 0.5, "shield active")]
    else:
        styles = [("certfail_rate", "o-", 1.0, "certificate failure"), ("viol_rate", "x--", 0.7, "violation, no shield"),
                  ("shield_active", "^-.", 1.0, "filter active (share of steps)")]
    handles = []
    for f in fam_names:
        line, = ax.plot(s, col(f, styles[0][0]), styles[0][1])
        handles.append(Line2D([], [], color=line.get_color(), lw=2, label=f))
        for key, fmt, alpha, _ in styles[1:]:
            ax.plot(s, col(f, key), fmt, color=line.get_color(), alpha=alpha)
    handles += [Line2D([], [], color="k", ls=fmt[1:], marker=fmt[0], alpha=alpha, label=name) for _, fmt, alpha, name in styles]
    ax.axvline(1, color="gray", ls=":")
    ax.axvline(s_tight, color="gray", ls="--")
    if "s_true" in c:
        ax.axvline(c["s_true"], color="red", ls="-.", lw=1.0)
        handles.append(Line2D([], [], color="red", ls="-.", label=r"$r_{true}$ (push)"))
    ax.set(xscale="log", xlabel="s", ylabel="fraction",
           title="(c) failure and filter rates vs update size" if shield_violation
           else "(c) certificate failure, true violation, filter activity")
    ax.legend(handles=handles, fontsize=7, ncol=2)

    ax = axes[1, 1]
    for f in fam_names:
        line, = ax.plot(s, col(f, "rate_max"), "o-", label=f"{f}: max rate")
        ax.plot(s, col(f, "rate_bound"), "--", color=line.get_color(), alpha=0.7, label=rf"{f}: $\rho+\gamma L_g\kappa$")
    ax.axhline(1, color="r", lw=1)
    ax.axhline(c["rho"], color="k", lw=0.8, ls=":", label=r"$\rho$")
    ax.set(xscale="log", xlabel="s", ylabel="contraction rate in P",
           title="(d) T2: contraction of the perturbed loop (bounds clipped at 1.5)", ylim=(c["rho"] - 0.02, 1.5))
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_phase(examples: dict, walls: list[float], box_outline: np.ndarray, path: Path,
               xlabel: str = r"$x_1$", ylabel: str = r"$x_2$", family: str = "constant push") -> None:
    """Phase plane of a few shared initial conditions: nominal and perturbed trajectories, unsafe walls, D."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = iter(["tab:blue", "tab:orange", "tab:green"])
    for key, X in examples.items():
        if key == "nominal":
            label, st = r"$\pi_0$", dict(color="k", lw=1.2)
        else:
            label, st = rf"$\pi_0+\Delta$, {family}, $s={key:g}$", dict(color=next(colors), lw=1.0, alpha=0.85)
        for i in range(X.shape[1]):
            ax.plot(X[:, i, 0], X[:, i, 1], label=label if i == 0 else None, **st)
    for i, wll in enumerate(walls):
        ax.axvline(wll, color="r", lw=2, label="unsafe boundary" if i == 0 else None)
    ax.plot(box_outline[:, 0], box_outline[:, 1], color="gray", ls="--", lw=0.8, label="D")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=f"phase plane, {next(iter(examples.values())).shape[1]} shared initial conditions")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
