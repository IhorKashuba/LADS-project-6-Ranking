"""E2, final report: accuracy near disconnection, now also with noisy margins.

Interim report 2 measured the noiseless case against r_true and left the noisy
case open, because with noise the exact answer is not r_true but the exact
least-squares solution of the noisy data.  Here every method is compared with
that exact solution, computed with mpmath at 60 significant digits (the normal
equations in 60 digits lose at most 2*log10(kappa) ~ 19 of them).

Graph: two 16-team round robins and one bridge game (team 0 vs 16) whose row
is scaled by sqrt(eps), so the bridge adds eps to the Laplacian; 33 values of
eps from 1 to 1e-16 as in Figure 1 of interim report 2; 5 planted rating
vectors (seeds 2026..2030).
    noiseless:  y = X r_true
    noisy:      y = X r_true + N(0, 5^2) per game (sigma = 5 points)
Methods: normal equations (our Cholesky of M + 11^T), our QR with the bridge
row last and first, np.linalg.lstsq, Colley with our Cholesky and with
scipy cho_solve (planted b = C c_true, also compared with a 60-digit solve).

Produces figures/fig_e2.pdf and results/e2_numbers.txt.
Usage:  python scripts/e2_accuracy.py      (about 1-2 minutes)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import scipy.linalg as sla

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranking import (augmented_system, cholesky, cholesky_solve,
                     incidence_matrix, massey_normal_equations, qr_least_squares)
from ranking.data import two_conferences

SEEDS = range(2026, 2031)
SIGMA = 5.0
N_HALF = 16
EPS_GRID = np.logspace(0, -16, 33)
U = np.finfo(float).eps / 2
mp.mp.dps = 60
COL = {"ne": "#f47230", "lstsq": "#257de0", "qr": "#257de0", "qr_first": "#00b894",
       "colley": "#008a17", "colley_lib": "#008a17"}


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def exact_least_squares(A, c):
    """60-digit solution of A^T A x = A^T c; also kappa_2(A) from the eigenvalues.

    A is sparse (at most n non-zeros per row, 2 for a game), so A^T A is
    accumulated row by row from the exact binary values of the floats.
    """
    n = A.shape[1]
    G = mp.zeros(n, n)
    h = mp.zeros(n, 1)
    for row, rhs in zip(A, c):
        idx = [int(i) for i in np.flatnonzero(row)]
        vals = [mp.mpf(float(row[i])) for i in idx]
        for a, va in zip(idx, vals):
            h[a] += va * mp.mpf(float(rhs))
            for b, vb in zip(idx, vals):
                G[a, b] += va * vb
    lam = mp.eigsy(G, eigvals_only=True)
    x = mp.lu_solve(G, h)
    return np.array([float(v) for v in x]), float(mp.sqrt(max(lam) / min(lam)))


def exact_solve(C, b):
    x = mp.lu_solve(mp.matrix(C.tolist()), mp.matrix(b.tolist()))
    return np.array([float(v) for v in x])


def one_run(seed, sigma):
    rng = np.random.default_rng(seed)
    home, away, bridge = two_conferences(N_HALF)
    n, m = 2 * N_HALF, len(home)
    r_true = rng.normal(0, 10, n)
    r_true -= r_true.mean()
    c_true = rng.uniform(0, 1, n)
    y = incidence_matrix(home, away, n) @ r_true + sigma * rng.standard_normal(m)
    res = {k: [] for k in ["kappa", "ne", "lstsq", "qr", "qr_first", "colley",
                           "colley_lib", "kappaC", "truth"]}
    for eps in EPS_GRID:
        w = np.ones(m)
        w[bridge] = np.sqrt(eps)
        A, c = augmented_system(home, away, y, n, w)
        x_exact, kappa = exact_least_squares(A, c)
        order = np.r_[bridge, np.delete(np.arange(m + 1), bridge)]   # bridge row first
        res["kappa"].append(kappa)
        res["qr"].append(rel(qr_least_squares(A, c), x_exact))
        res["qr_first"].append(rel(qr_least_squares(A[order], c[order]), x_exact))
        res["lstsq"].append(rel(np.linalg.lstsq(A, c, rcond=None)[0], x_exact))
        try:
            res["ne"].append(rel(massey_normal_equations(home, away, y, n, w), x_exact))
        except np.linalg.LinAlgError:
            res["ne"].append(np.nan)
        res["truth"].append(rel(x_exact, r_true))
        X = incidence_matrix(home, away, n, w)
        C = 2 * np.eye(n) + X.T @ X
        b = C @ c_true
        c_exact = exact_solve(C, b)
        res["colley"].append(rel(cholesky_solve(cholesky(C), b), c_exact))
        res["colley_lib"].append(rel(sla.cho_solve(sla.cho_factor(C, lower=True), b), c_exact))
        res["kappaC"].append(np.linalg.cond(C))
    return {k: np.array(v) for k, v in res.items()}


def slope(kappa, err):
    ok = (kappa > 10) & np.isfinite(err) & (err > 0)
    return np.polyfit(np.log10(kappa[ok]), np.log10(err[ok]), 1)[0]


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    runs = {s: [one_run(seed, s) for seed in SEEDS] for s in (0.0, SIGMA)}

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                         "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    styles = [("ne", "normal eq. (ours)", "-o", "#f47230", None),
              ("lstsq", "lstsq", "-s", COL["lstsq"], "white"),
              ("qr", "QR, bridge last (ours)", "-o", COL["qr"], None),
              ("qr_first", "QR, bridge first (ours)", "-^", COL["qr_first"], None),
              ("colley", "Colley (ours)", "-o", COL["colley"], None),
              ("colley_lib", "Colley, cho_solve", "s", COL["colley_lib"], "white")]
    lines = ["E2: relative error against the 60-digit least-squares solution",
             f"median over seeds {list(SEEDS)}; slopes of log10(median error) vs "
             "log10(kappa) for kappa > 10", ""]
    for ax, sigma in zip(axes, (0.0, SIGMA)):
        rs = runs[sigma]
        kappa = np.median([r["kappa"] for r in rs], axis=0)
        lines.append(f"sigma = {sigma:g}: kappa {kappa[0]:.3g} .. {kappa[-1]:.3g}")
        for key, label, style, color, mfc in styles:
            vals = np.array([r[key] for r in rs])
            med = np.median(vals, axis=0)
            ax.plot(kappa, np.maximum(med, 1e-17), style, color=color, mfc=mfc or color,
                    ms=3.5, lw=1.4, label=label)
            ax.fill_between(kappa, np.maximum(np.nanmin(vals, axis=0), 1e-17),
                            np.maximum(np.nanmax(vals, axis=0), 1e-17),
                            color=color, alpha=0.12, lw=0)
            lines.append(f"  {key:11s} slope {slope(kappa, med):5.2f}   median error at "
                         f"kappa {kappa[16]:.1e}: {med[16]:.1e}, at {kappa[-1]:.1e}: {med[-1]:.1e}")
        if sigma > 0:
            truth = np.median([r["truth"] for r in rs], axis=0)
            ax.plot(kappa, truth, "k--", lw=1.2, label=r"exact LS vs. $r_{\rm true}$")
            cross = kappa[np.argmax(np.median([r["qr"] for r in rs], axis=0) > truth)]
            lines.append(f"  statistical error of the exact solution: {truth.min():.3f}"
                         f" .. {truth.max():.3f}; our QR error exceeds it from kappa {cross:.1e}")
        ax.plot(kappa, U * kappa, "--", color="#9c9c9c", lw=1)
        ax.plot(kappa, U * kappa**2, ":", color="#9c9c9c", lw=1)
        ax.text(kappa[-1] / 4, U * kappa[-1] * 6, r"$u\kappa$", color="#6b6b6b")
        ax.text(kappa[12], U * kappa[12]**2 * 12, r"$u\kappa^2$", color="#6b6b6b")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(5e-18, 1e4)
        ax.set_xlabel(r"$\kappa_2([X;\mathbf{1}^\top])$  (dimensionless)")
        ax.set_title("(a) exact margins" if sigma == 0 else
                     rf"(b) noisy margins, $\sigma={SIGMA:g}$ points", loc="left", fontsize=9)
        lines.append("")
    axes[0].set_ylabel("relative error vs. exact LS solution")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(ROOT / "figures" / "fig_e2.pdf")
    fig.savefig(ROOT / "figures" / "fig_e2.png", dpi=200)

    kC = np.concatenate([r["kappaC"] for rr in runs.values() for r in rr])
    lines.append(f"kappa(C) over all runs: {kC.min():.2f} .. {kC.max():.2f}")
    ne_nan = sum(int(np.isnan(r["ne"]).sum()) for rr in runs.values() for r in rr)
    lines.append(f"normal equations: Cholesky stopped (non-positive pivot) in {ne_nan} cases")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "e2_numbers.txt").write_text(text + "\n")
    print("saved figures/fig_e2.pdf")


if __name__ == "__main__":
    main()
