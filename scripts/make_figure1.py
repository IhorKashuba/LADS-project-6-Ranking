"""Figure 1 of interim report 2: our code against library routines.

(a) E2, accuracy against conditioning.  Two 16-team round robins joined by
    one bridge game of weight eps (its row of X is scaled by sqrt(eps), so the
    bridge adds eps to the Laplacian and lambda_2 ~ eps).  Noiseless margins
    y = X r_true, so every method should return r_true.  Error ||r - r_true||/||r_true||
    against kappa_2([X;1^T]) for: normal equations (our Cholesky of M + 11^T),
    our Householder QR (bridge row last, and bridge row first), np.linalg.lstsq,
    Colley with our Cholesky and with scipy cho_solve (planted b = C r_true).
(b) E3, runtime against n on random schedules with 12 games per team
    (m = 6n): our QR vs lstsq on [X;1^T], our Cholesky vs scipy cho_factor+cho_solve
    on C; best of 3 runs.

Also writes results/fig1_numbers.txt (slopes used in the report) and runs the
noisy-margin variant of (a) (sigma = 5), reported in the text only.

Usage:  python scripts/make_figure1.py          (about 1-2 minutes)
        python scripts/make_figure1.py --quick  (small runtime sweep, for testing)
        python scripts/make_figure1.py --replot (redraw from results/fig1_data.npz;
                                                 runtimes differ between machines and runs)
"""
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import scipy.linalg as sla  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranking import (augmented_system, cholesky, cholesky_solve, colley_system,  # noqa: E402
                     incidence_matrix, massey_normal_equations, qr_least_squares)
from ranking.data import random_schedule, two_conferences  # noqa: E402

SEED = 2026
U = np.finfo(float).eps / 2
COL = {"ne": "#f47230", "qr": "#257de0", "qr_first": "#00b894", "colley": "#008a17"}


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def slope(x, y, mask=None):
    x, y = np.log10(np.asarray(x)), np.log10(np.asarray(y))
    if mask is not None:
        x, y = x[mask], y[mask]
    return np.polyfit(x, y, 1)[0]


# ----------------------------------------------------------------------
# (a) accuracy against kappa
# ----------------------------------------------------------------------
def accuracy_sweep(rng, sigma=0.0, n_half=16):
    home, away, bridge = two_conferences(n_half)
    n, m = 2 * n_half, len(home)
    r_true = rng.normal(0, 10, n)
    r_true -= r_true.mean()
    r_col_true = rng.uniform(0, 1, n)
    y = incidence_matrix(home, away, n) @ r_true + sigma * rng.standard_normal(m)
    eps_grid = np.logspace(0, -16, 33)
    res = {k: [] for k in ["eps", "kappa", "ne", "qr", "qr_first", "lstsq",
                           "colley", "colley_lib", "kappaC", "qr_vs_lstsq"]}
    for eps in eps_grid:
        w = np.ones(m)
        w[bridge] = np.sqrt(eps)
        A, c = augmented_system(home, away, y, n, w)
        A1, c1 = augmented_system(home, away, y, n, w, constraint_first=True)
        # put the bridge row first as well (rows of large norm last -> first)
        order = np.r_[bridge + 1, np.delete(np.arange(m + 1), bridge + 1)]
        A1, c1 = A1[order], c1[order]
        r_qr = qr_least_squares(A, c)
        r_qr1 = qr_least_squares(A1, c1)
        r_ls = np.linalg.lstsq(A, c, rcond=None)[0]
        try:
            r_ne = massey_normal_equations(home, away, y, n, w)
            e_ne = rel(r_ne, r_true)
        except np.linalg.LinAlgError:
            e_ne = np.nan
        X = incidence_matrix(home, away, n, w)
        C = 2 * np.eye(n) + X.T @ X
        b = C @ r_col_true
        r_col = cholesky_solve(cholesky(C), b)
        r_col_lib = sla.cho_solve(sla.cho_factor(C, lower=True), b)
        res["eps"].append(eps)
        res["kappa"].append(np.linalg.cond(A))
        res["ne"].append(e_ne)
        res["qr"].append(rel(r_qr, r_true))
        res["qr_first"].append(rel(r_qr1, r_true))
        res["lstsq"].append(rel(r_ls, r_true))
        res["colley"].append(rel(r_col, r_col_true))
        res["colley_lib"].append(rel(r_col_lib, r_col_true))
        res["kappaC"].append(np.linalg.cond(C))
        res["qr_vs_lstsq"].append(rel(r_qr, r_ls))
    return {k: np.array(v) for k, v in res.items()}


# ----------------------------------------------------------------------
# (b) runtime against n
# ----------------------------------------------------------------------
def best_time(f, repeats):
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


def runtime_sweep(rng, sizes, repeats=3):
    res = {k: [] for k in ["n", "qr", "lstsq", "chol", "cho_solve"]}
    for n in sizes:
        home, away = random_schedule(n, 12, rng)
        y = rng.normal(0, 10, len(home))
        A, c = augmented_system(home, away, y, n)
        C, b = colley_system(home, away, y, n)
        res["n"].append(n)
        res["qr"].append(best_time(lambda: qr_least_squares(A, c), repeats))
        res["lstsq"].append(best_time(lambda: np.linalg.lstsq(A, c, rcond=None), repeats))
        res["chol"].append(best_time(lambda: cholesky_solve(cholesky(C), b), repeats))
        res["cho_solve"].append(best_time(
            lambda: sla.cho_solve(sla.cho_factor(C, lower=True), b), repeats))
        print(f"  n={n:5d}  ours QR {res['qr'][-1]:8.3f}s  lstsq {res['lstsq'][-1]:7.3f}s"
              f"  ours Cholesky {res['chol'][-1]:7.4f}s  cho_solve {res['cho_solve'][-1]:7.4f}s")
    return {k: np.array(v) for k, v in res.items()}


# ----------------------------------------------------------------------
def main(quick=False, replot=False):
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    cache = ROOT / "results" / "fig1_data.npz"
    if replot:                       # redraw from the saved measurements
        z = np.load(cache)
        a = {k[2:]: z[k] for k in z.files if k.startswith("a_")}
        a_noisy = {k[2:]: z[k] for k in z.files if k.startswith("N_")}
        b = {k[2:]: z[k] for k in z.files if k.startswith("b_")}
    else:
        rng = np.random.default_rng(SEED)
        print("(a) accuracy sweep")
        a = accuracy_sweep(rng)
        a_noisy = accuracy_sweep(np.random.default_rng(SEED + 1), sigma=5.0)
        print("(b) runtime sweep")
        sizes = [100, 200, 400] if quick else [100, 141, 200, 283, 400, 566, 800, 1000]
        b = runtime_sweep(np.random.default_rng(SEED + 2), sizes)
        np.savez(cache, **{f"a_{k}": v for k, v in a.items()},
                 **{f"N_{k}": v for k, v in a_noisy.items()},
                 **{f"b_{k}": v for k, v in b.items()})

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                         "legend.frameon": False, "legend.fontsize": 6.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.15))

    # ---- panel (a)
    k = a["kappa"]
    floor = 1e-17                                   # exact results drawn at the floor
    def fl(e):
        return np.maximum(e, floor)
    ax1.plot(k, U * k**2, ":", color="#9c9c9c", lw=1)
    ax1.plot(k, U * k, "--", color="#9c9c9c", lw=1)
    ax1.text(k[9] / 6, U * k[9]**2 * 8, r"$u\kappa^2$", color="#6b6b6b", fontsize=7)
    ax1.text(k[-1] / 3, U * k[-1] * 4, r"$u\kappa$", color="#6b6b6b", fontsize=7)
    ax1.plot(k, fl(a["ne"]), "-o", color=COL["ne"], ms=3, lw=1.5, label="normal eq. (ours)")
    ax1.plot(k, fl(a["lstsq"]), "-s", color=COL["qr"], ms=3.5, lw=1.5, mfc="white",
             label="lstsq")
    ax1.plot(k, fl(a["qr"]), "-o", color=COL["qr"], ms=3, lw=1.5, label="QR, bridge last (ours)")
    ax1.plot(k, fl(a["qr_first"]), "-^", color=COL["qr_first"], ms=3, lw=1.5,
             label="QR, bridge first (ours)")
    ax1.plot(k, fl(a["colley"]), "-o", color=COL["colley"], ms=3, lw=1.5, label="Colley (ours)")
    ax1.plot(k, fl(a["colley_lib"]), "s", color=COL["colley"], ms=4, mfc="white",
             label="Colley, cho_solve")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(5e-18, 1e7)
    ax1.set_xlabel(r"$\kappa_2([X;\mathbf{1}^\top])$  (dimensionless)")
    ax1.set_ylabel(r"relative error $\|r-r_{\rm true}\|_2/\|r_{\rm true}\|_2$")
    ax1.set_title("(a) accuracy vs. conditioning, $n=32$", fontsize=8, loc="left")
    ax1.legend(loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.8,
               borderaxespad=0.1, fontsize=6.3)

    # ---- panel (b)
    n = b["n"]
    ax2.plot(n, b["qr"], "-o", color=COL["qr"], ms=3, lw=1.5, label="QR (ours)")
    ax2.plot(n, b["lstsq"], "-s", color=COL["qr"], ms=3.5, lw=1.5, mfc="white", label="lstsq")
    ax2.plot(n, b["chol"], "-o", color=COL["colley"], ms=3, lw=1.5, label="Cholesky (ours)")
    ax2.plot(n, b["cho_solve"], "-s", color=COL["colley"], ms=3.5, lw=1.5, mfc="white",
             label="cho_factor+cho_solve")
    ref = b["qr"][-1] * (n / n[-1])**3
    ax2.plot(n, ref, ":", color="#9c9c9c", lw=1)
    ax2.text(n[-3], ref[-3] * 2.5, r"$\propto n^3$", color="#6b6b6b", fontsize=7)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("number of teams $n$ ($m=6n$ games)")
    ax2.set_ylabel("runtime, best of 3 (s)")
    ax2.set_title("(b) runtime vs. size", fontsize=8, loc="left")
    ax2.legend(loc="upper left", handlelength=2.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(ROOT / "figures" / "fig1_comparison.pdf")
    fig.savefig(ROOT / "figures" / "fig1_comparison.png", dpi=200)

    # ---- numbers quoted in the report
    big = k > 10
    lines = [f"machine: {platform.processor() or platform.machine()}, "
             f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}",
             "", "(a) noiseless, slopes of log10(error) vs log10(kappa) for kappa > 10:"]
    ne_ok = big & np.isfinite(a["ne"]) & (a["ne"] < 0.5)
    lines.append(f"  normal equations {slope(k, a['ne'], ne_ok):.2f}  (points with error < 0.5)")
    for key in ["lstsq", "qr", "qr_first"]:
        lines.append(f"  {key:16s} {slope(k, np.maximum(a[key], 1e-17), big):.2f}")
    lines.append(f"  kappa range {k.min():.2f} .. {k.max():.3g}; kappa(C) range "
                 f"{a['kappaC'].min():.2f} .. {a['kappaC'].max():.2f}")
    lines.append("  eps, kappa, err NE, err lstsq, err QR last, err QR first, err Colley, Colley lib:")
    for i in range(len(k)):
        lines.append(f"  {a['eps'][i]:8.1e} {k[i]:10.3e} {a['ne'][i]:9.1e} {a['lstsq'][i]:9.1e} "
                     f"{a['qr'][i]:9.1e} {a['qr_first'][i]:9.1e} {a['colley'][i]:9.1e} "
                     f"{a['colley_lib'][i]:9.1e}")
    kn = a_noisy["kappa"]
    lines += ["", "(a') noisy margins sigma=5: rel. difference ours QR vs lstsq",
              f"  slope vs kappa (kappa>10): {slope(kn, a_noisy['qr_vs_lstsq'], kn > 10):.2f}"]
    for i in range(0, len(kn), 4):
        lines.append(f"  kappa {kn[i]:10.3e}  |QR-lstsq|/|lstsq| {a_noisy['qr_vs_lstsq'][i]:9.1e}")
    sel = n >= 200
    lines += ["", "(b) runtime slopes (n >= 200):",
              f"  ours QR {slope(n, b['qr'], sel):.2f}, lstsq {slope(n, b['lstsq'], sel):.2f}, "
              f"ours Cholesky {slope(n, b['chol'], sel):.2f}, cho_solve {slope(n, b['cho_solve'], sel):.2f}",
              "  n, ours QR, lstsq, ours Cholesky, cho_solve (seconds):"]
    for i in range(len(n)):
        lines.append(f"  {n[i]:5d} {b['qr'][i]:9.4f} {b['lstsq'][i]:9.4f} {b['chol'][i]:9.5f} "
                     f"{b['cho_solve'][i]:9.5f}")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "fig1_numbers.txt").write_text(text + "\n")
    print("saved figures/fig1_comparison.pdf")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, replot="--replot" in sys.argv)
