"""E3, final report: runtime and memory against problem size and predicted cost.

Extends panel (b) of Figure 1 in interim report 2:
  * our QR up to n = 2000 and our Cholesky up to n = 3000 (12 games per team, m = 6n);
  * scipy.linalg.qr (Householder QR in LAPACK, geqrf) as the library routine that
    does the same job as our QR; np.linalg.lstsq (gelsd) is SVD based;
  * best and worst of 3 runs, flop rates against the predicted counts
        QR of [X;1^T]:  2(m+1)n^2 - 2n^3/3      Cholesky:  n^3/3;
  * peak memory of our QR and our Cholesky (tracemalloc) against the prediction
        QR: the copy of A plus the rank-one update block, 2 (m+1) n * 8 bytes;
        Cholesky: L, n^2 * 8 bytes.

Produces figures/fig_e3.pdf and results/e3_numbers.txt.
Usage:  python scripts/e3_runtime.py           (about 6 minutes on 2 cores)
        python scripts/e3_runtime.py --quick   (n <= 800)
"""
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import scipy.linalg as sla

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranking import (augmented_system, cholesky, cholesky_solve, colley_system,
                     householder_qr, qr_least_squares)
from ranking.data import random_schedule

SEED = 2028
REPEATS = 3
SIZES_QR = [100, 200, 300, 500, 700, 1000, 1400, 2000]
SIZES_CHOL = SIZES_QR + [3000]


def times(f):
    out = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        f()
        out.append(time.perf_counter() - t)
    return min(out), max(out)


def peak_bytes(f):
    tracemalloc.start()
    f()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def library_qr(A, c):
    Q, R = sla.qr(A, mode="economic")
    return sla.solve_triangular(R, Q.T @ c)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def main(quick=False):
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    sizes_qr = [n for n in SIZES_QR if not quick or n <= 800]
    sizes_chol = [n for n in SIZES_CHOL if not quick or n <= 800]
    rng = np.random.default_rng(SEED)
    rows = []
    for n in sorted(set(sizes_qr) | set(sizes_chol)):
        home, away = random_schedule(n, 12, rng)
        y = rng.normal(0, 15, len(home))
        m = len(home)
        row = {"n": n, "m": m, "flops_qr": 2 * (m + 1) * n**2 - 2 * n**3 / 3,
               "flops_chol": n**3 / 3}
        if n in sizes_qr:
            A, c = augmented_system(home, away, y, n)
            row["qr"] = times(lambda: qr_least_squares(A, c))
            row["qr_lib"] = times(lambda: library_qr(A, c))
            row["lstsq"] = times(lambda: np.linalg.lstsq(A, c, rcond=None))
            if n <= 1000:
                row["mem_qr"] = peak_bytes(lambda: householder_qr(A))
                row["mem_qr_pred"] = 2 * (m + 1) * n * 8
            del A
        if n in sizes_chol:
            C, b = colley_system(home, away, y, n)
            row["chol"] = times(lambda: cholesky_solve(cholesky(C), b))
            row["chol_lib"] = times(lambda: sla.cho_solve(sla.cho_factor(C, lower=True), b))
            if n <= 1000:
                row["mem_chol"] = peak_bytes(lambda: cholesky(C))
                row["mem_chol_pred"] = n * n * 8
        rows.append(row)
        print(f"  n={n:5d} " + "  ".join(f"{k} {row[k][0]:.4g}s" for k in
                                        ("qr", "qr_lib", "lstsq", "chol", "chol_lib") if k in row))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                         "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    styles = [("qr", "Householder QR (ours)", "-o", "#257de0", None, "flops_qr"),
              ("qr_lib", "scipy qr (geqrf)", "-^", "#257de0", "white", "flops_qr"),
              ("lstsq", "lstsq (gelsd)", "-s", "#7f8c8d", "white", "flops_qr"),
              ("chol", "Cholesky (ours)", "-o", "#008a17", None, "flops_chol"),
              ("chol_lib", "cho_factor + cho_solve", "-s", "#008a17", "white", "flops_chol")]
    lines = [f"machine: {platform.processor() or platform.machine()}, python "
             f"{platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}",
             "", "slopes of log(time) vs log(n) for n >= 500; best and worst of 3 runs at "
             "the largest n; Gflop/s = predicted flops / best time"]
    for key, label, style, color, mfc, fkey in styles:
        sel = [r for r in rows if key in r]
        n = np.array([r["n"] for r in sel], float)
        best = np.array([r[key][0] for r in sel])
        worst = np.array([r[key][1] for r in sel])
        ax.errorbar(n, best, yerr=[np.zeros_like(best), worst - best], fmt=style, color=color,
                    mfc=mfc or color, ms=4, lw=1.3, capsize=2, label=label)
        rate = np.array([r[fkey] for r in sel]) / best / 1e9
        lines.append(f"  {key:9s} slope {slope(n[n >= 500], best[n >= 500]):.2f}; n={int(n[-1])}: "
                     f"{best[-1]:.3g} s (worst {worst[-1]:.3g} s); Gflop/s "
                     + ", ".join(f"n={int(a)}: {b:.2f}" for a, b in zip(n, rate) if a >= 1000))
    ref = next(r for r in rows if r["n"] == 1000)
    nq = np.array(sizes_qr, float)
    ax.plot(nq, ref["qr"][0] * (nq / 1000)**3, ":", color="#9c9c9c", lw=1)
    ax.text(1150, ref["qr"][0] * 2.4, r"$\propto n^3$", color="#6b6b6b")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of teams $n$ ($m=6n$ games)")
    ax.set_ylabel("runtime, best of 3 (s); bar up to the worst")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig_e3.pdf")
    fig.savefig(ROOT / "figures" / "fig_e3.png", dpi=200)

    lines += ["", "peak memory (tracemalloc) against the prediction:"]
    for r in rows:
        if "mem_qr" in r:
            lines.append(f"  n={r['n']:5d}: QR {r['mem_qr'] / 1e6:7.2f} MB (pred "
                         f"{r['mem_qr_pred'] / 1e6:7.2f}),  Cholesky {r['mem_chol'] / 1e6:6.2f} MB "
                         f"(pred {r['mem_chol_pred'] / 1e6:6.2f})")
    lines += ["", f"n=1000: our QR / our Cholesky = {ref['qr'][0] / ref['chol'][0]:.0f}x, "
              f"flop ratio {ref['flops_qr'] / ref['flops_chol']:.0f}x; our QR / scipy qr = "
              f"{ref['qr'][0] / ref['qr_lib'][0]:.1f}x; our Cholesky / LAPACK = "
              f"{ref['chol'][0] / ref['chol_lib'][0]:.1f}x"]
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "e3_numbers.txt").write_text(text + "\n")
    print("saved figures/fig_e3.pdf")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
