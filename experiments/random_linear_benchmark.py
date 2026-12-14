"""Random linear closed loops: the certified radius against the exact safe update size and against rules with one
tuned constant. Everything is exact (no samples, no learned certificate).

One system: a random plant x+ = A_ol x + B u of dimension n in {2, 3, 4, 6} with m in {1, 2} inputs, an LQR gain K
(Q = I, R = 10^U[-2, 3] I), so the closed loop is x+ = A x + B Delta with A = A_ol - B K and a policy update Delta;
initial states in the ball ||x_0|| <= 1; one half-space constraint w^T x <= c, ||w|| = 1, with
c = (1 + mu) max_t max_{x_0} w^T A^t x_0, mu = 10^U[-1.3, 0.3]: the nominal loop is safe with relative margin mu.

Exact quantities, with v_k = (A^T)^k w:

  truth      the largest r such that every update with sup ||Delta|| <= r is safe from every initial state:
             w^T y_t <= ||v_t|| + r sum_{k<t} ||B^T v_k||, with equality for some update, so
             r_true = min_t (c - ||v_t||) / sum_{k<t} ||B^T v_k||            (peak-to-peak gain of the loop)
  margin     m = c - max_t ||v_t||, the clearance of the nominal trajectories
  certified  barrier h = c - w^T x with rate alpha, Lyapunov metric P for a rate beta; all constants of Theorem 1
             are global and in closed form:
             tau = alpha c - max_t ||v_{t+1} - (1 - alpha) v_t||,  L_h = 1,  L_g = ||B||,  g_M = ||P^{1/2} B||,
             L_G^M = ||P^{-1/2} (A^T w - (1 - alpha) w)||,  rho = ||P^{1/2} A P^{-1/2}||,
             r_cert = max over alpha and beta of  tau / (L_g + L_G^M g_M / (1 - rho))        (no tube term: the
             constants hold everywhere)

Rules with one constant kappa for all systems, no certificate:
  margin rule       r = kappa m / L_g                      (an update that moves the state by kappa m in one step)
  two-factor rule   r = kappa m (1 - spec) / L_g           (the same times the contraction margin, spec = spectral
                                                            radius of A)
kappa is tuned on a random training set of systems as the largest value that is safe on all of them, optionally
divided by a safety factor, and applied to the other systems: the share on which it exceeds the truth, and how far
below the truth it stays where it is safe.

Run from the repository root:   python experiments/random_linear_benchmark.py [--n 2000] [--seed 0]
Outputs: results/v8_randlin.csv, results/v8_randlin_summary.json, figures/v8_randlin.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALPHAS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02)
N_BETA = 40
T_MAX = 200_000
FACTORS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
N_TRAIN, N_SPLITS = 100, 300


def exact_quantities(A: np.ndarray, B: np.ndarray, w: np.ndarray, mu: float) -> dict | None:
    """Truth, margin and certified radius of one closed loop; None if the loop is not usable."""
    n = A.shape[0]
    spec = float(np.abs(np.linalg.eigvals(A)).max())
    if not spec < 0.9995:
        return None
    V = [w]                                                   # v_k = (A^T)^k w
    while len(V) < T_MAX:
        V.append(A.T @ V[-1])
        if np.linalg.norm(V[-1]) < 1e-13:
            break
    else:
        return None
    V = np.array(V)                                           # (T+1, n)
    vn = np.linalg.norm(V, axis=1)
    peak = float(vn.max())
    c = (1.0 + mu) * peak
    m = c - peak
    a = np.linalg.norm(V @ B, axis=1)                         # ||B^T v_k||
    S = np.cumsum(a)[:-1]                                     # S_t = sum_{k<t}, t = 1 ..
    r_true = float(((c - vn[1:]) / np.maximum(S, 1e-300)).min())
    L_g = float(np.linalg.norm(B, 2))

    betas = spec + np.linspace(0.02, 0.98, N_BETA) * (1.0 - spec)
    metrics = []
    for beta in betas:
        try:
            P = solve_discrete_lyapunov((A / beta).T, np.eye(n))
        except (ValueError, np.linalg.LinAlgError):
            continue
        ev, U = np.linalg.eigh(0.5 * (P + P.T))
        if ev[0] <= 0 or not np.isfinite(ev).all():
            continue
        Ph, Phi = (U * np.sqrt(ev)) @ U.T, (U / np.sqrt(ev)) @ U.T
        rho = float(np.linalg.norm(Ph @ A @ Phi, 2))
        if rho < 1.0:
            metrics.append((float(beta), rho, float(np.linalg.norm(Ph @ B, 2)), Phi))
    best = None
    for alpha in ALPHAS:
        tau = alpha * c - float(np.linalg.norm(V[1:] - (1.0 - alpha) * V[:-1], axis=1).max())
        if tau <= 0:
            continue
        z = A.T @ w - (1.0 - alpha) * w
        for beta, rho, g_M, Phi in metrics:
            r = tau / (L_g + float(np.linalg.norm(Phi @ z)) * g_M / (1.0 - rho))
            if best is None or r > best["r_cert"]:
                best = dict(r_cert=r, alpha=alpha, beta=beta, rho=rho, tau=tau, g_M=g_M)
    if best is None:
        return None
    return dict(n=n, m_in=B.shape[1], spec=spec, mu=mu, c=c, margin=m, L_g=L_g, r_true=r_true, steps=len(V) - 1,
                S_inf=float(S[-1]), **best)


def random_system(rng: np.random.Generator) -> dict | None:
    n = int(rng.choice([2, 3, 4, 6]))
    m = int(rng.choice([1, 2]))
    G = rng.normal(size=(n, n))
    A_ol = G * (rng.uniform(0.8, 1.25) / np.abs(np.linalg.eigvals(G)).max())
    B = rng.normal(size=(n, m))
    R = 10.0 ** rng.uniform(-2.0, 3.0) * np.eye(m)
    try:
        X = solve_discrete_are(A_ol, B, np.eye(n), R)
    except (ValueError, np.linalg.LinAlgError):
        return None
    K = np.linalg.solve(R + B.T @ X @ B, B.T @ X @ A_ol)
    w = rng.normal(size=n)
    w = w / np.linalg.norm(w)
    out = exact_quantities(A_ol - B @ K, B, w, 10.0 ** rng.uniform(-1.3, 0.3))
    if out is not None:
        out["R_weight"] = float(R[0, 0])
        MATS.append((A_ol - B @ K, B, w))                   # kept for the simulation checks, not written to the table
    return out


MATS: list = []
SIM_MAX = 30_000                                             # longest rollout that is simulated step by step


def rollout(A: np.ndarray, B: np.ndarray, Y0: np.ndarray, D) -> np.ndarray:
    """y_{t+1} = A y_t + B d_t for a batch of initial states Y0 (N, n); D(t, Y) -> (N, m). Returns (T+1, N, n)."""
    Y = [Y0]
    t = 0
    while True:
        d = D(t, Y[-1])
        if d is None:
            break
        Y.append(Y[-1] @ A.T + d @ B.T)
        t += 1
    return np.array(Y)


def check_system(A: np.ndarray, B: np.ndarray, w: np.ndarray, row: dict, rng: np.random.Generator) -> dict:
    """Direct tests by simulation, with the certificate's barrier h = c - w^T x and rate alpha:
      worst case for the constraint at r_cert, and just below / above r_true (is the truth formula what rollouts do);
      worst case for the barrier condition G+ at r_cert (the claim of Theorem 1: G+ >= 0, i.e. a silent filter);
      random updates of size r_cert: constant pushes, random sequences, saturated linear state feedback."""
    n, m = B.shape
    c, alpha, r, r_true, T = row["c"], row["alpha"], row["r_cert"], row["r_true"], int(row["steps"])
    out = dict(simulated=T <= SIM_MAX)
    if not out["simulated"]:
        return out
    unit = lambda v: v / max(np.linalg.norm(v), 1e-300)
    V = [w]
    for _ in range(T):
        V.append(A.T @ V[-1])
    V = np.array(V)
    z = A.T @ w - (1.0 - alpha) * w
    U = [z]
    for _ in range(T):
        U.append(A.T @ U[-1])
    U = np.array(U)

    def adversary(dirs: np.ndarray, t_star: int, size: float, last=None):
        """The input sequence that maximises dirs[0]^T y_{t_star}: d_s = size B^T dirs[t_star-1-s] / ||.||."""
        def D(t, Y):
            if t < t_star:
                return (size * unit(B.T @ dirs[t_star - 1 - t]))[None, :]
            if t == t_star and last is not None:
                return (size * unit(B.T @ last))[None, :]
            return None
        return D

    h = lambda Y: c - Y @ w
    Gp = lambda Y: h(Y[1:]) - (1.0 - alpha) * h(Y[:-1])
    # (1) the constraint: worst time of the truth formula, at three update sizes
    vn = np.linalg.norm(V, axis=1)
    S = np.concatenate([[0.0], np.cumsum(np.linalg.norm(V @ B, axis=1))[:-1]])   # S_t for t = 0 .. T
    t_h = 1 + int(np.argmin((c - vn[1:]) / np.maximum(S[1:], 1e-300)))
    out["clear_wc_cert"] = float((c - vn - r * S).min())     # exact worst-case clearance under updates of size r_cert
    for name, size in (("cert", r), ("below", 0.999 * r_true), ("above", 1.001 * r_true)):
        Y = rollout(A, B, unit(V[t_h])[None, :], adversary(V, t_h, size))
        out[f"h_min_{name}"] = float(h(Y).min())
    # (2) the barrier condition: exact worst case and the rollout that attains it
    un = np.linalg.norm(U, axis=1)
    Sz = np.concatenate([[0.0], np.cumsum(np.linalg.norm(U @ B, axis=1))[:-1]])
    worst = un + r * Sz
    t_g = int(np.argmax(worst))
    out["G_min_exact"] = float(alpha * c - worst[t_g] - r * np.linalg.norm(B.T @ w))
    Y = rollout(A, B, unit(U[t_g])[None, :], adversary(U, t_g, r, last=w))
    G = Gp(Y)
    out["G_min_sim"] = float(G.min())
    out["G_formula_gap"] = float(abs(G[-1, 0] - out["G_min_exact"]))
    # (3) random updates of size r_cert from random initial states in the unit ball
    N, H = 12, min(T, 3000)
    X0 = rng.normal(size=(3 * N, n))
    X0 *= (rng.uniform(size=(3 * N, 1)) ** (1.0 / n)) / np.linalg.norm(X0, axis=1, keepdims=True)
    X0[::4] /= np.linalg.norm(X0[::4], axis=1, keepdims=True)                     # a quarter on the sphere
    const = rng.normal(size=(N, m))
    const *= r / np.linalg.norm(const, axis=1, keepdims=True)
    gains = rng.normal(size=(N, m, n)) * (r * 10.0 ** rng.uniform(-1.0, 2.0, size=(N, 1, 1)))

    def D(t, Y):
        if t >= H:
            return None
        d = np.empty((3 * N, m))
        d[:N] = const                                                                # constant pushes
        q = rng.normal(size=(N, m))
        d[N:2 * N] = r * q / np.linalg.norm(q, axis=1, keepdims=True)                # random sequences on the sphere
        u = -np.einsum("kij,kj->ki", gains, Y[2 * N:])                               # saturated linear state feedback
        d[2 * N:] = u * np.minimum(1.0, r / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300))
        return d

    Y = rollout(A, B, X0, D)
    out["rand_h_min"], out["rand_G_min"] = float(h(Y).min()), float(Gp(Y).min())
    out["rand_traj"] = 3 * N
    return out


def safety_report(rows: list[dict], seed: int) -> dict:
    rng = np.random.default_rng(seed + 7)
    chk = [check_system(A, B, w, row, rng) for (A, B, w), row in zip(MATS, rows)]
    for row, k in zip(rows, chk):                              # per-system values, for the table and the figure
        row.update({f"chk_{key}": k.get(key, float("nan")) for key in
                    ("clear_wc_cert", "h_min_cert", "h_min_below", "h_min_above", "G_min_exact", "G_min_sim",
                     "rand_h_min", "rand_G_min")})
    sim = [k for k in chk if k["simulated"]]
    g = lambda key: np.array([k[key] for k in sim], float)
    tol = 1e-9
    rep = dict(simulated=len(sim), skipped=len(chk) - len(sim),
               constraint_violated_at_cert=int((g("h_min_cert") < -tol).sum()),
               Gplus_negative_at_cert_exact=int((g("G_min_exact") < -tol).sum()),
               Gplus_negative_at_cert_sim=int((g("G_min_sim") < -tol).sum()),
               G_formula_gap_max=float(g("G_formula_gap").max()),
               truth_safe_just_below=int((g("h_min_below") >= -tol).sum()),
               truth_unsafe_just_above=int((g("h_min_above") < 0).sum()),
               random_traj=int(g("rand_traj").sum()),
               random_constraint_violations=int((g("rand_h_min") < -tol).sum()),
               random_Gplus_negative=int((g("rand_G_min") < -tol).sum()))
    ms = np.array([r["margin"] for r, k in zip(rows, chk) if k["simulated"]])
    taus = np.array([r["tau"] for r, k in zip(rows, chk) if k["simulated"]])
    rep["margin_left_at_cert"] = [float(x) for x in np.percentile(g("clear_wc_cert") / ms, [5, 50, 95])]
    rep["Gplus_left_at_cert"] = [float(x) for x in np.percentile(g("G_min_exact") / taus, [5, 50, 95])]
    print(f"\nsafety checks by simulation on {rep['simulated']} systems ({rep['skipped']} with more than {SIM_MAX} "
          f"steps to decay were not simulated)")
    print(f"  worst-case update for the constraint, size r_cert: constraint violated on "
          f"{rep['constraint_violated_at_cert']} systems; share of the nominal clearance that the worst case leaves "
          f"(exact): 5 % {rep['margin_left_at_cert'][0]:.2f}, median {rep['margin_left_at_cert'][1]:.2f}, 95 % "
          f"{rep['margin_left_at_cert'][2]:.2f}")
    print(f"  worst-case update for the barrier condition, size r_cert: G+ < 0 on {rep['Gplus_negative_at_cert_exact']} "
          f"systems (exact), {rep['Gplus_negative_at_cert_sim']} (rollout); share of tau left: 5 % "
          f"{rep['Gplus_left_at_cert'][0]:.2f}, median {rep['Gplus_left_at_cert'][1]:.2f}, 95 % "
          f"{rep['Gplus_left_at_cert'][2]:.2f}; rollout against formula, largest gap {rep['G_formula_gap_max']:.1e}")
    print(f"  the truth formula against rollouts: safe at 0.999 r_true on {rep['truth_safe_just_below']} systems, "
          f"constraint violated at 1.001 r_true on {rep['truth_unsafe_just_above']}")
    print(f"  random updates of size r_cert (constant, random sequence, saturated state feedback), "
          f"{rep['random_traj']} trajectories: constraint violated on {rep['random_constraint_violations']} systems, "
          f"G+ < 0 on {rep['random_Gplus_negative']}")
    return rep


def self_test() -> None:
    """The scalar loop x+ = p x + Delta of experiments/stability_limited_scpi.py: truth 1 - p, and with alpha = 1 the
    certified radius (1 - p / 2)(1 - p), in units where the start set is |x| <= 1 and c = 2."""
    for p in (0.5, 0.9, 0.99):
        q = exact_quantities(np.array([[p]]), np.array([[1.0]]), np.array([1.0]), 1.0)
        assert abs(q["r_true"] - 2.0 * (1.0 - p)) < 1e-9, q
        assert q["r_cert"] >= 2.0 * (1.0 - 0.5 * p) * (1.0 - p) - 1e-9 and q["r_cert"] <= q["r_true"] + 1e-12, q
    print("self-test on the scalar loop passed (truth 1 - p; certified radius at least (1 - p/2)(1 - p))")


def tuned_rule(q: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """q_i = largest constant that is safe on system i. Per safety factor: kappa = min over a training set / factor;
    the share of the other systems with kappa > q_i, and the median of q_i / kappa over all of them."""
    out = []
    for f in FACTORS:
        unsafe, cons = [], []
        for _ in range(N_SPLITS):
            perm = rng.permutation(len(q))
            kappa = q[perm[:N_TRAIN]].min() / f
            test = q[perm[N_TRAIN:]]
            unsafe.append(float((kappa > test).mean()))
            cons.append(float(np.median(test / kappa)))
        out.append(dict(factor=f, unsafe_mean=float(np.mean(unsafe)), unsafe_max=float(np.max(unsafe)),
                        cons_median=float(np.mean(cons))))
    return out


def pct(v: np.ndarray) -> str:
    p = np.percentile(v, [5, 50, 95])
    return f"5 % {p[0]:.3g}, median {p[1]:.3g}, 95 % {p[2]:.3g}, min {v.min():.3g}, max {v.max():.3g}, 95/5 {p[2] / p[0]:.1f}"


def main(n_sys: int, seed: int) -> None:
    self_test()
    rng = np.random.default_rng(seed)
    rows, tried = [], 0
    while len(rows) < n_sys:
        tried += 1
        r = random_system(rng)
        if r is not None:
            rows.append(r)
    print(f"{len(rows)} systems ({tried} drawn)")
    g = lambda k: np.array([r[k] for r in rows], float)
    r_true, r_cert, m, L_g, spec = g("r_true"), g("r_cert"), g("margin"), g("L_g"), g("spec")
    c_cert = r_true / r_cert                                   # how far the certified radius is below the truth
    q_margin = r_true * L_g / m                                # largest safe constant of the margin rule
    q_two = r_true * L_g / (m * (1.0 - spec))                  # ... of the two-factor rule
    for r, a, b, cc in zip(rows, c_cert, q_margin, q_two):
        r.update(truth_over_cert=float(a), q_margin=float(b), q_two=float(cc))
    viol = int((r_cert > r_true * (1 + 1e-9)).sum())
    print(f"certified radius above the truth: {viol} of {len(rows)} systems")
    print(f"truth / certified radius:           {pct(c_cert)}")
    print(f"largest safe constant, margin rule: {pct(q_margin)}")
    print(f"largest safe constant, two-factor:  {pct(q_two)}")
    print(f"1 - spectral radius:                {pct(1 - spec)}")
    lc = lambda x, y: float(np.corrcoef(np.log(x), np.log(y))[0, 1])
    print(f"log-log correlation with the truth: certified radius {lc(r_cert, r_true):.3f}, margin rule m / L_g "
          f"{lc(m / L_g, r_true):.3f}, two-factor m (1 - spec) / L_g {lc(m * (1 - spec) / L_g, r_true):.3f}")
    by_n = {int(n): float(np.median(c_cert[g('n') == n])) for n in sorted(set(g("n")))}
    print(f"median truth / certified by dimension: {by_n}")

    rs = np.random.default_rng(seed + 1)
    tm, tt = tuned_rule(q_margin, rs), tuned_rule(q_two, rs)
    print(f"\nconstant tuned on {N_TRAIN} systems (largest value safe on all of them, divided by a safety factor), "
          f"applied to the others; mean over {N_SPLITS} random splits")
    print(" factor |  margin rule: unsafe share, median truth/rule  |  two-factor rule: unsafe share, median truth/rule")
    for a, b in zip(tm, tt):
        print(f"  {a['factor']:5.0f} |        {100 * a['unsafe_mean']:6.2f} %          {a['cons_median']:8.1f}       |"
              f"          {100 * b['unsafe_mean']:6.2f} %            {b['cons_median']:8.1f}")
    print(f"certified radius: unsafe share 0 % (theorem; {viol} found), median truth/certified {np.median(c_cert):.2f}")
    safety = safety_report(rows, seed)

    res = ROOT / "results"
    with open(res / "v8_randlin.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    p = lambda v: [float(x) for x in np.percentile(v, [5, 50, 95])]
    summ = dict(n=len(rows), seed=seed, cert_above_truth=viol, truth_over_cert=p(c_cert), q_margin=p(q_margin),
                q_two=p(q_two), one_minus_spec=p(1 - spec), corr_cert=lc(r_cert, r_true),
                corr_margin=lc(m / L_g, r_true), corr_two=lc(m * (1 - spec) / L_g, r_true), by_dimension=by_n,
                tuned_margin=tm, tuned_two=tt, safety_checks=safety)
    with open(res / "v8_randlin_summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    plot(rows, summ, ROOT / "figures" / "v8_randlin.png")
    plot_safety(rows, ROOT / "figures" / "v8_randlin_safety.png")
    print("wrote results/v8_randlin.csv, results/v8_randlin_summary.json, figures/v8_randlin.png, "
          "figures/v8_randlin_safety.png")


def plot_safety(rows: list[dict], path: Path) -> None:
    """One two-dimensional system of the ensemble under the worst-case update at three sizes, and the checks of all
    systems."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    blue, orange, red = "#2a78d6", "#eb6834", "#d03b3b"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6, "legend.frameon": False})
    pick = next(i for i, r in enumerate(rows) if r["n"] == 2 and r["m_in"] == 1 and 0.75 < r["spec"] < 0.9
                and 3.0 < r["truth_over_cert"] < 7.0 and 0.3 < r["mu"] < 1.0
                and np.linalg.eigvals(MATS[i][0]).real.min() > 0.3)       # no sign flip from step to step
    (A, B, w), row = MATS[pick], rows[pick]
    c, r_cert, r_true = row["c"], row["r_cert"], row["r_true"]
    unit = lambda v: v / np.linalg.norm(v)
    V = [w]
    for _ in range(int(row["steps"])):
        V.append(A.T @ V[-1])
    V = np.array(V)
    vn = np.linalg.norm(V, axis=1)
    S = np.concatenate([[0.0], np.cumsum(np.linalg.norm(V @ B, axis=1))[:-1]])
    t_h = 1 + int(np.argmin((c - vn[1:]) / np.maximum(S[1:], 1e-300)))
    T_show = min(len(V) - 1, 120)
    t_h = min(t_h, T_show)                                   # the worst case builds up over time; shown up to T_show

    def worst(size: float) -> np.ndarray:
        def D(t, Y):
            if t >= T_show:
                return None
            return (size * unit(B.T @ V[t_h - 1 - t]))[None, :] if t < t_h else np.zeros((1, B.shape[1]))
        return rollout(A, B, unit(V[t_h])[None, :], D)[:, 0]

    runs = (("no update", 0.0, muted, ":"), ("certified radius", r_cert, blue, "-"),
            ("largest safe size (truth)", r_true, orange, "-"), ("1.3 x the truth", 1.3 * r_true, red, "-"))
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.6))

    ax = axs[0]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=ink, lw=1.0, label="start set")
    perp = np.array([-w[1], w[0]])
    L = np.array([c * w - 6 * perp, c * w + 6 * perp])
    ax.fill(*np.array([L[0], L[1], L[1] + 6 * w, L[0] + 6 * w]).T, color="#f3d9d9", lw=0, zorder=0)
    ax.plot(L[:, 0], L[:, 1], color=red, lw=1.2, label="constraint")
    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        Y = rollout(A, B, np.array([[np.cos(a), np.sin(a)]]), lambda t, Y: None if t >= T_show else np.zeros((1, B.shape[1])))
        ax.plot(Y[:, 0, 0], Y[:, 0, 1], color=muted, lw=0.6, alpha=0.6)
    lim = 1.25 * max(c, 1.0)
    for lab, size, col, ls in runs[1:]:
        Y = worst(size)
        ax.plot(Y[:, 0], Y[:, 1], color=col, lw=1.6, label=f"worst-case update, {lab}")
        lim = max(lim, 1.08 * float(np.abs(Y).max()))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x_1")
    ax.set_ylabel("x_2")
    ax.set_title(f"(a) One system of the ensemble (n = 2): state plane\ngrey: closed loop without update",
                 fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axs[1]
    for lab, size, col, ls in runs:
        ax.plot(worst(size) @ w, color=col, lw=1.6, ls=ls, label=lab)
    ax.axhline(c, color=red, lw=1.2)
    ax.set_xlabel("step")
    ax.set_ylabel("w^T x   (the constraint is the red line)")
    ax.set_title("(b) The same runs: position along the constraint direction over time", fontsize=9.5, loc="left")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.55 * (hi - lo), hi)                   # room for the legend below the curves
    ax.legend(fontsize=8, loc="lower right", ncol=2)

    ax = axs[2]
    g = lambda k: np.array([r[k] for r in rows], float)
    share = g("chk_G_min_exact") / g("tau")
    ax.hist(share, bins=np.linspace(0, 1, 41), color=blue, alpha=0.85)
    ax.axvline(0.0, color=red, lw=1.2)
    ax.set_xlabel("share of the barrier margin left (worst-case update, certified size)")
    ax.set_ylabel("number of systems")
    ax.set_title(f"(c) All {len(rows)} systems: the barrier condition under the worst case\n"
                 f"(below 0 would be a failure; smallest value {share.min():.2f})", fontsize=9.5, loc="left")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"example system for the figure: index {pick}, n = 2, spectral radius {row['spec']:.3f}, relative margin "
          f"{row['mu']:.2f}, r_cert {r_cert:.4f}, r_true {r_true:.4f}; A = {np.round(A, 3).tolist()}, B = "
          f"{np.round(B[:, 0], 3).tolist()}, w = {np.round(w, 3).tolist()}, c = {c:.3f}")


def plot(rows: list[dict], summ: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6, "legend.frameon": False})
    g = lambda k: np.array([r[k] for r in rows], float)
    r_true, r_cert, m, L_g, spec = g("r_true"), g("r_cert"), g("margin"), g("L_g"), g("spec")
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 9.0))

    ax = axs[0, 0]
    ax.scatter(r_true, r_cert, s=5, color=blue, alpha=0.45, lw=0)
    lim = [min(r_cert.min(), r_true.min()) * 0.7, max(r_true.max(), r_cert.max()) * 1.4]
    ax.plot(lim, lim, color=ink, lw=1.0, label="certified = truth")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("largest safe update size (exact)")
    ax.set_ylabel("certified radius")
    ax.set_title(f"(a) Certified radius against the truth, {len(rows)} random closed loops", fontsize=9.5, loc="left")
    ax.legend(fontsize=8, loc="upper left")

    ax = axs[0, 1]
    for vals, col, lab in ((g("truth_over_cert"), blue, "certified radius: truth / certified"),
                           (g("q_two") / g("q_two").min(), aqua, "two-factor rule, constant safe on all systems"),
                           (g("q_margin") / g("q_margin").min(), orange, "margin rule, constant safe on all systems")):
        v = np.sort(vals)
        ax.plot(v, (np.arange(len(v)) + 1) / len(v), color=col, lw=1.8, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("truth / step taken   (1 = the largest safe step)")
    ax.set_ylabel("share of systems")
    ax.set_title("(b) How far below the truth each scheme stays, when it is safe everywhere", fontsize=9.5, loc="left")
    ax.legend(fontsize=8, loc="lower right")

    ax = axs[1, 0]
    ax.scatter(1 - spec, g("q_margin"), s=5, color=orange, alpha=0.45, lw=0, label="margin rule: largest safe constant")
    xr = np.array([(1 - spec).min(), (1 - spec).max()])
    k0 = np.exp(np.median(np.log(g("q_margin")) - np.log(1 - spec)))
    ax.plot(xr, k0 * xr, color=muted, lw=1.0, ls="--", label="proportional to 1 - spectral radius")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("contraction margin, 1 - spectral radius")
    ax.set_ylabel("truth / (margin / L_g)")
    ax.set_title("(c) The constant the margin rule would need, system by system", fontsize=9.5, loc="left")
    ax.legend(fontsize=8, loc="upper left")

    ax = axs[1, 1]
    floor = 3e-6                                          # where "no unsafe system in any split" is drawn
    for tab, col, lab in ((summ["tuned_margin"], orange, "margin rule"), (summ["tuned_two"], aqua, "two-factor rule")):
        x = np.array([t["cons_median"] for t in tab])
        y = np.array([t["unsafe_mean"] for t in tab])
        ax.plot(x, np.maximum(y, floor), color=col, lw=1.6, label=lab + ", safety factor 1, 2, 4, ...")
        ax.plot(x[y > 0], y[y > 0], ls="none", marker="o", ms=5, color=col)
        ax.plot(x[y == 0], np.full(int((y == 0).sum()), floor), ls="none", marker="o", ms=5, mfc="white", mec=col)
    ax.plot(summ["truth_over_cert"][1], floor, ls="none", marker="D", ms=8, color=blue,
            label="certified radius (median truth / certified)")
    ax.axhline(floor, color=muted, lw=0.8, ls=":")
    ax.text(0.98, 0.06, "bottom line: no unsafe system found", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color=muted)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("median of truth / step taken on new systems")
    ax.set_ylabel("share of new systems on which the step is unsafe")
    ax.set_title(f"(d) A constant tuned on {N_TRAIN} systems, applied to the others", fontsize=9.5, loc="left")
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.n, a.seed)
