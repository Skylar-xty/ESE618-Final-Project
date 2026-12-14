"""Planar vehicle: episodic gain tuning towards a faster controller, one jump against certified steps.

A planar double integrator (state (p, v) in R^4, input = acceleration in R^2) drives from a start region D to the
goal at the origin with the PD law u = -kp p - kd v. An obstacle disc sits just behind the goal. The nominal policy
pi_0 is over-damped and slow (K_0); the operator wants the faster, lightly damped K_1. Every episode starts from D
(reset), so every intermediate policy has to be safe from D: this is policy improvement across episodes.

The update is a GAIN change, Delta(x) = -ds (K_1 - K_0) x, so D Delta != 0 and Theorem 2 (contraction preservation)
is exercised, unlike the constant updates of steps 7-8. The policy family is K(s) = K_0 + s (K_1 - K_0), s in [0, 1].

Compared, all on the same fresh initial conditions from D and with the actuator limit applied:
  one jump         K(s) at once for a ladder of s, unshielded and behind the filter of h_0 (a stale certificate);
                   three thresholds by bisection: the first s at which h_0's condition fails, at which the filter of
                   h_0 no longer prevents a collision, and at which the unshielded policy enters the obstacle (truth);
  certified steps  round k: fresh data of K(s_k) from D, barrier h_k by the margin LP on the padded data box X_k,
                   constant Lyapunov metric P_k for the linear loop, radius r_k (deterministic Theorem 1, P-norm),
                   increment ds_k = r_k / sup_{X_k} ||(K_1 - K_0) x||, deployment of K(s_k + ds_k) behind the filter
                   of h_k (Theorem 1: silent, safe), then re-learning on the new policy's data.
Per round the script also checks, on the fresh initial conditions:
  Lemma 2    max_t ||y_t - x_t||_P against the tube bound g_M r / (1 - rho);
  Theorem 2  the predicted rate rho_k + g_P kappa_P of the new loop in the OLD metric against its exact value
             ||P_k^{1/2} (A - B K_{k+1}) P_k^{-1/2}||.

Run from the repository root:   conda run -n invode python experiments/vehicle_gain_scpi.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scpi.regions import Box  # noqa: E402
from scpi.report import print_table  # noqa: E402
from scpi.vehicle import (  # noqa: E402
    Disc, PlanarVehicle, VectorBarrierFilter, certify_linear, clipped, gain_policy, pd_gain, rollout_vec,
)


@dataclass
class Config:
    seed: int = 0
    dt: float = 0.05
    T: int = 200                              # 10 s per episode
    kp0: float = 1.0                          # nominal gains: damping ratio 1.1, slow
    kd0: float = 2.2
    kp1: float = 4.0                          # requested gains: damping ratio 0.4, fast, overshoots
    kd1: float = 1.6
    d_lo: tuple = (-4.5, -0.6, -0.3, -0.3)    # start region D (position box x velocity box)
    d_hi: tuple = (-3.5, 0.6, 0.3, 0.3)
    obs_center: tuple = (0.9, 0.2)            # obstacle disc just behind the goal
    obs_radius: float = 0.5
    u_max: float = 25.0
    alpha: float = 0.2
    degree: int = 2                           # polynomial degree of the barrier (15 monomials in R^4)
    grad_bound: float = 1.0
    pad: tuple = (0.3, 0.3, 0.5, 0.5)         # X_k = bounding box of the data, padded by this
    n_traj: int = 100                         # fresh initial conditions per round (plus the 16 corners of D)
    n_test: int = 500
    K_max: int = 150
    r_stop: float = 1e-3
    s_target: float = 1.0
    settle_tol: float = 0.1
    n_ladder: int = 21
    n_bisect: int = 18
    results_dir: str = "results"
    out_dir: str = "figures"
    tag: str = ""


@dataclass
class Setup:
    cfg: Config
    sysm: PlanarVehicle
    goal: np.ndarray
    K0: np.ndarray
    K1: np.ndarray
    D: Box
    obstacle: Disc
    X0_test: np.ndarray


def gain(S: Setup, s: float) -> np.ndarray:
    return S.K0 + s * (S.K1 - S.K0)


def settle_time(S: Setup, X: np.ndarray) -> np.ndarray:
    """Per trajectory: the time after which ||p - p_goal|| stays below the tolerance (T dt if it never does)."""
    far = np.linalg.norm(X[..., :2] - S.goal[:2], axis=-1) > S.cfg.settle_tol          # (T+1, N)
    T1 = far.shape[0]
    last = np.where(far.any(axis=0), T1 - np.argmax(far[::-1], axis=0), 0)
    return last * S.cfg.dt


def certify(S: Setup, s: float, rng: np.random.Generator):
    cfg = S.cfg
    X0 = np.vstack([S.D.corners(), S.D.sample(rng, cfg.n_traj)])
    K = gain(S, s)
    X_nom, U_nom = rollout_vec(S.sysm, gain_policy(K, S.goal), X0, cfg.T)
    if np.abs(U_nom).max() > cfg.u_max:
        return None, f"K(s = {s:.4f}) exceeds u_max on D (max |u| = {np.abs(U_nom).max():.1f}): actuator limit"
    return certify_linear(S.sysm, K, S.goal, X_nom, S.obstacle, cfg.alpha, cfg.degree, cfg.pad, cfg.grad_bound)


def deploy(S: Setup, s_new: float, cert=None, keep: bool = False) -> dict:
    """K(s_new) from the fresh initial conditions, actuator-clipped: unshielded (Y) and, with a certificate,
    behind its filter (Z), scored by that certificate."""
    cfg, sysm = S.cfg, S.sysm
    pi = gain_policy(gain(S, s_new), S.goal)
    Y, UY = rollout_vec(sysm, clipped(pi, cfg.u_max), S.X0_test, cfg.T)
    U_req = np.stack([pi(Y[t]) for t in range(cfg.T)])
    clr = S.obstacle.clearance(Y)
    out = dict(s=s_new, viol_unshielded=float(np.mean((clr <= 0).any(axis=0))), min_clear=float(clr.min()),
               settle=float(settle_time(S, Y).mean()), sat=float(np.mean(np.abs(U_req) > cfg.u_max)))
    if keep:
        out["Y"] = Y
    if cert is not None:
        filt = VectorBarrierFilter(pi, cert.barrier, sysm, cfg.u_max)
        Z, _ = rollout_vec(sysm, filt, S.X0_test, cfg.T)
        G1 = cert.barrier.cond(Y[:-1], Y[1:])
        clz = S.obstacle.clearance(Z)
        out.update(certfail=float(np.mean((G1 < 0).any(axis=0))), G1_min=float(G1.min()),
                   in_X=float(np.mean(cert.X.contains(Y).all(axis=0))), shield_active=filt.active_rate,
                   shield_active_G=filt.active_G_rate, shield_infeasible=filt.infeasible_rate,
                   zy_max=float(np.abs(Z - Y).max()), viol_shielded=float(np.mean((clz <= 0).any(axis=0))),
                   min_clear_shielded=float(clz.min()), settle_shielded=float(settle_time(S, Z).mean()))
    return out


def first_s(pred, lo: float, hi: float, n_iter: int) -> float:
    """Smallest s in [lo, hi] with pred true, by bisection (inf if pred(hi) is false)."""
    if pred(lo):
        return lo
    if not pred(hi):
        return float("inf")
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def main(cfg: Config) -> None:
    out_dir, res_dir = ROOT / cfg.out_dir, ROOT / cfg.results_dir
    out_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)
    sysm = PlanarVehicle(dt=cfg.dt)
    D = Box(np.array(cfg.d_lo), np.array(cfg.d_hi))
    S = Setup(cfg=cfg, sysm=sysm, goal=np.zeros(4), K0=pd_gain(cfg.kp0, cfg.kd0), K1=pd_gain(cfg.kp1, cfg.kd1), D=D,
              obstacle=Disc(np.array(cfg.obs_center), cfg.obs_radius),
              X0_test=np.vstack([D.corners(), D.sample(np.random.default_rng(4242), cfg.n_test)]))
    rng = np.random.default_rng(cfg.seed)
    dK = S.K1 - S.K0
    zeta = lambda kp, kd: kd / (2.0 * np.sqrt(kp))
    print("=" * 78)
    print("Planar vehicle: gain tuning from a slow to a fast controller, one jump vs certified steps")
    print("=" * 78)
    print(f"double integrator in the plane, dt = {cfg.dt}, T = {cfg.T} ({cfg.T * cfg.dt:g} s per episode), goal = origin, "
          f"obstacle disc centre {cfg.obs_center} radius {cfg.obs_radius} (clearance of the goal "
          f"{float(S.obstacle.clearance(S.goal[None, :])[0]):.3f})")
    print(f"K_0: kp = {cfg.kp0}, kd = {cfg.kd0} (damping ratio {zeta(cfg.kp0, cfg.kd0):.2f});  "
          f"K_1: kp = {cfg.kp1}, kd = {cfg.kd1} (damping ratio {zeta(cfg.kp1, cfg.kd1):.2f});  "
          f"K(s) = K_0 + s (K_1 - K_0);  D = {cfg.d_lo} .. {cfg.d_hi};  barrier degree {cfg.degree}, alpha = {cfg.alpha}")

    # --- certified steps ---------------------------------------------------------------------------------
    t0 = time.perf_counter()
    cert, why = certify(S, 0.0, rng)
    assert cert is not None, f"round 0 certificate failed: {why}"
    cert0 = cert
    rounds, s, stop_reason = [], 0.0, f"K_max = {cfg.K_max} rounds reached"
    for k in range(cfg.K_max):
        if s >= cfg.s_target - 1e-12:
            stop_reason = f"target reached after {k} rounds"
            break
        if cert.r_k < cfg.r_stop:
            stop_reason = f"round {k}: r_k = {cert.r_k:.2e} < r_stop"
            break
        dsup = max(float(np.linalg.norm(dK @ (c - S.goal))) for c in cert.X.corners())   # sup_X ||(K_1 - K_0) x||
        ds = min(cert.r_k / dsup, cfg.s_target - s)
        dep = deploy(S, s + ds, cert)
        # Lemma 2 on the fresh initial conditions: P-norm deviation against the tube bound g_M r / (1 - rho)
        X_ref, _ = rollout_vec(sysm, gain_policy(gain(S, s), S.goal), S.X0_test, cfg.T)
        Y_new, _ = rollout_vec(sysm, gain_policy(gain(S, s + ds), S.goal), S.X0_test, cfg.T)
        dev_P = float(cert.metric.norm(Y_new - X_ref).max())
        r_used = ds * dsup
        tube = cert.g_M * r_used / (1.0 - cert.metric.rho)
        # Theorem 2 (constant metric, constant input gain): rate of the new loop in the old metric
        kappa_P = float(np.linalg.norm(ds * dK @ cert.metric.P_half_inv, 2))
        rho_pred = cert.metric.rho + cert.g_M * kappa_P
        rho_act = float(cert.metric.induced_rate(sysm.A - sysm.B @ gain(S, s + ds)))
        rounds.append(dict(k=k, s_before=s, ds=ds, r_k=cert.r_k, dsup=dsup,
                           binding=("margin" if cert.r_dual <= cert.r_tube else "clearance"), tau_k=cert.tau,
                           rho_k=cert.metric.rho, L_h=cert.L_h, L_G_M=cert.L_G_M, g_M=cert.g_M, r_dual=cert.r_dual,
                           r_tube=cert.r_tube, h_unsafe_max=cert.h_unsafe_max, dev_P=dev_P, tube=tube,
                           tube_ratio=dev_P / tube, kappa_P=kappa_P, rho_pred=rho_pred, rho_act=rho_act, **dep))
        s += ds
        cert_next, why = certify(S, s, rng)
        if cert_next is None:
            stop_reason = f"round {k + 1}: {why}"
            break
        cert = cert_next
    loop_time = time.perf_counter() - t0
    s_final = s
    print("=" * 78)
    print(f"Certified steps: {len(rounds)} rounds, s reached {s_final:.4f}, {loop_time:.0f} s;  stopped: {stop_reason}")
    print("  (every 10th round and the last one; the full table is in the CSV)")
    print("=" * 78)
    cols = ["k", "s_before", "ds", "r_k", "binding", "tau_k", "rho_k", "s", "in_X", "G1_min", "certfail", "shield_active_G",
            "zy_max", "viol_shielded", "min_clear", "settle", "tube_ratio", "rho_pred", "rho_act"]
    print_table([r for r in rounds if r["k"] % 10 == 0 or r is rounds[-1]], cols,
                {"k": "{}", "s_before": "{:.4f}", "ds": "{:.5f}", "s": "{:.4f}", "G1_min": "{:+.4f}", "shield_active_G": "{:.1e}",
                 "zy_max": "{:.1e}", "tube_ratio": "{:.3f}", "rho_pred": "{:.5f}", "rho_act": "{:.5f}"})
    print()

    # --- one jump: ladder and thresholds -----------------------------------------------------------------
    t0 = time.perf_counter()
    s_true = first_s(lambda v: deploy(S, v)["viol_unshielded"] > 0, 0.0, 1.0, cfg.n_bisect)
    s_cert0 = first_s(lambda v: deploy(S, v, cert0)["certfail"] > 0, 0.0, 1.0, cfg.n_bisect)
    s_shield0 = first_s(lambda v: deploy(S, v, cert0)["viol_shielded"] > 0, 0.0, 1.0, cfg.n_bisect)
    ladder = sorted(set(np.round(np.linspace(0.0, 1.0, cfg.n_ladder), 4)) | {round(s_final, 4)})
    jumps = [deploy(S, v, cert0) for v in ladder]
    jump1 = deploy(S, 1.0, cert0, keep=True)
    print("=" * 78)
    print(f"One jump to K(s) from D ('shielded' = behind the filter of h_0);  {time.perf_counter() - t0:.0f} s")
    print("=" * 78)
    print_table(jumps, ["s", "min_clear", "viol_unshielded", "settle", "sat", "in_X", "G1_min", "certfail", "shield_active_G",
                        "shield_infeasible", "min_clear_shielded", "viol_shielded", "settle_shielded"],
                {"s": "{:.3f}", "G1_min": "{:+.4f}", "shield_active_G": "{:.1e}", "shield_infeasible": "{:.1e}", "sat": "{:.1e}"})
    print(f"\nthresholds in s: h_0's condition first fails at {s_cert0:.4f}; behind h_0's filter the first collision is at "
          f"{s_shield0:.4f}; unshielded the first collision (truth) is at {s_true:.4f}.  Certified loop: s = {s_final:.4f} "
          f"({s_final / s_true:.1%} of the truth) in {len(rounds)} rounds.")
    print(f"the requested K_1 (s = 1) in one jump: {jump1['viol_unshielded']:.0%} of the initial conditions collide, "
          f"{jump1['viol_shielded']:.0%} behind h_0's filter")
    ratios = [(s_true - r["s_before"]) / r["ds"] for r in rounds]
    print(f"conservatism (truth - s_k) / ds_k: first round {ratios[0]:.1f}, median {np.median(ratios):.1f}, last {ratios[-1]:.1f}")
    print()

    # --- outputs -------------------------------------------------------------------------------------------
    stem = "v1_vehicle" + (f"_{cfg.tag}" if cfg.tag else "")
    for name, rows in (("rounds", rounds), ("jumps", jumps)):
        with open(res_dir / f"{stem}_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    first, last = deploy(S, 0.0, keep=True), deploy(S, s_final, keep=True)
    summary = dict(s_final=s_final, n_rounds=len(rounds), stop_reason=stop_reason, s_true=s_true, s_cert0=s_cert0,
                   s_shield0=s_shield0, frac_of_truth=s_final / s_true, r_0=rounds[0]["r_k"], ds_first=rounds[0]["ds"],
                   ds_min=min(r["ds"] for r in rounds), ds_max=max(r["ds"] for r in rounds),
                   ratio_first=ratios[0], ratio_median=float(np.median(ratios)), ratio_last=ratios[-1],
                   settle_s0=first["settle"], settle_final=last["settle"], settle_at_truth=deploy(S, s_true * 0.999)["settle"],
                   min_clear_s0=first["min_clear"], min_clear_final=last["min_clear"],
                   one_jump_viol=jump1["viol_unshielded"], one_jump_viol_shielded_h0=jump1["viol_shielded"],
                   one_jump_shield_active_G=jump1["shield_active_G"], one_jump_settle_shielded=jump1["settle_shielded"],
                   one_jump_settle=jump1["settle"],
                   max_shield_active_G=max(r["shield_active_G"] for r in rounds),
                   viol_shielded_total=sum(r["viol_shielded"] for r in rounds),
                   certfail_total=sum(r["certfail"] for r in rounds), tube_ratio_max=max(r["tube_ratio"] for r in rounds),
                   rho_pred_max=max(r["rho_pred"] for r in rounds),
                   T2_gap_max=max(r["rho_pred"] - r["rho_act"] for r in rounds),
                   T2_violated=int(sum(r["rho_act"] > r["rho_pred"] + 1e-12 for r in rounds)),
                   rho_first=rounds[0]["rho_k"], rho_last=rounds[-1]["rho_k"], degree=cfg.degree, alpha=cfg.alpha,
                   loop_time=loop_time)
    with open(res_dir / f"{stem}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot_results(S, rounds, jumps, first["Y"], last["Y"], jump1["Y"], summary, out_dir / f"{stem}.png")
    print(f"wrote results/{stem}_{{rounds,jumps}}.csv, results/{stem}_summary.json, figures/{stem}.png")


def plot_results(S: Setup, rounds, jumps, Y0, Yf, Y1, summ: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    cfg = S.cfg
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(f"planar vehicle, gain tuning K(s) = K_0 + s (K_1 - K_0): one jump to K_1 collides for "
                 f"{summ['one_jump_viol']:.0%} of the initial conditions; the certified loop reaches s = {summ['s_final']:.3f} "
                 f"of the true limit {summ['s_true']:.3f} in {summ['n_rounds']} rounds", fontsize=10)

    ax = axes[0, 0]
    idx = np.linspace(0, Y0.shape[1] - 1, 40).astype(int)
    for Y, c, lab in ((Y1, "tab:red", r"one jump to $K_1$"), (Y0, "tab:blue", r"$\pi_0$ ($K_0$)"),
                      (Yf, "tab:green", "last certified policy")):
        ax.plot(Y[:, idx, 0], Y[:, idx, 1], color=c, lw=0.5, alpha=0.6)
        ax.plot([], [], color=c, lw=1.5, label=lab)
    ax.add_patch(Circle(S.obstacle.center, S.obstacle.radius, facecolor="0.25", edgecolor="k", zorder=3))
    ax.add_patch(Rectangle(S.D.lo[:2], *(S.D.hi[:2] - S.D.lo[:2]), fill=False, ls="--", ec="k", label="start region D"))
    ax.plot(0, 0, "k*", ms=10, zorder=4, label="goal")
    ax.set(xlabel=r"$p_x$", ylabel=r"$p_y$", title="(a) paths: slow, last certified, and the one jump", aspect="equal",
           xlim=(-4.8, 1.8), ylim=(-1.6, 1.6))
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[0, 1]
    ks = [r["k"] for r in rounds]
    ax.semilogy(ks, [r["ds"] for r in rounds], "o-", ms=3, label=r"increment $ds_k$")
    ax.semilogy(ks, [r["r_k"] for r in rounds], "s-", ms=3, label=r"certified radius $r_k$ [accel.]")
    ax.semilogy(ks, [r["tau_k"] for r in rounds], "^:", ms=3, label=r"margin $\tau_k$")
    ax.set(xlabel="round k", title="(b) radius, increment and margin per round")
    ax2 = ax.twinx()
    ax2.plot(ks, [r["s"] for r in rounds], "k-", lw=1.5)
    ax2.axhline(summ["s_true"], color="r", lw=1.0)
    ax2.set_ylabel(r"$s$ after the round (black); red: true limit")
    ax.legend(fontsize=8, loc="lower center")

    ax = axes[1, 0]
    sv = np.array([j["s"] for j in jumps])
    ax.plot(sv, [j["settle"] for j in jumps], "o-", color="tab:blue", label="mean settling time [s]")
    ax.set(xlabel=r"$s$ (one jump from D, no certificate)", ylabel="settling time [s]",
           title="(c) what the gain buys and what it costs")
    ax2 = ax.twinx()
    ax2.plot(sv, [j["min_clear"] for j in jumps], "s--", color="tab:orange", label="min clearance to the obstacle")
    ax2.axhline(0.0, color="r", lw=1.0)
    ax2.set_ylabel("min clearance (orange); red: collision")
    ax.axvline(summ["s_final"], color="tab:green", lw=1.5, label="certified loop")
    ax.axvline(summ["s_true"], color="r", ls="--", lw=1.0, label="true limit")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center")

    ax = axes[1, 1]
    ax.plot(ks, [r["rho_k"] for r in rounds], "k:", label=r"$\rho_k$ (old loop, old metric)")
    ax.plot(ks, [r["rho_act"] for r in rounds], "o-", ms=3, color="tab:blue", label="new loop in the old metric, exact")
    ax.plot(ks, [r["rho_pred"] for r in rounds], "s--", ms=3, color="tab:orange", label=r"Theorem 2: $\rho_k+g_P\kappa_P$")
    ax.axhline(1.0, color="r", lw=1.0)
    ax.set(xlabel="round k", ylabel="contraction rate", title="(d) Theorem 2 and Lemma 2 on every round")
    ax2 = ax.twinx()
    ax2.plot(ks, [r["tube_ratio"] for r in rounds], "^-", ms=3, color="tab:green", alpha=0.7)
    ax2.set_ylabel(r"deviation / tube bound (green), must be $\leq 1$")
    ax2.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="center right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        if f.type in ("int", "float", "str"):
            p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type={"int": int, "float": float, "str": str}[f.type])
    return Config(**{k: v for k, v in vars(p.parse_args()).items() if v is not None})


if __name__ == "__main__":
    main(parse_args())
