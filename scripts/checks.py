"""E1: correctness of our code on data with known answers, and checks of P1, P2.

Produces results/table1_checks.txt (Table 1 of the report),
results/weekly_prefixes.txt (every prefix of weeks 1..17 of FBS 2025) and
results/all_prefixes.txt (criterion S1 on every connected partial season of
FBS and of the three soccer leagues, also for Massey with a home edge).

Usage:  python scripts/checks.py
"""
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sla

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranking import (RankDeficientError, augmented_system, cholesky, cholesky_solve,
                     colley_system, form_q, householder_qr, apply_qt, back_substitution,
                     massey_normal_equations, massey_qr, n_components, incidence_matrix,
                     qr_least_squares)
from ranking.data import SOCCER, load_fbs, load_soccer, random_schedule

SEED = 2026
OUT = ROOT / "results"


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def check_instance(home, away, margin, n, r_massey_true=None, r_colley_true=None):
    """All numbers of one column of Table 1."""
    out = {}
    A, c = augmented_system(home, away, margin, n)
    m1 = A.shape[0]
    out["kappa_A"] = np.linalg.cond(A)

    # --- Massey by our QR
    R, V = householder_qr(A)
    Q = form_q(V, m1)
    out["orth"] = np.linalg.norm(Q.T @ Q - np.eye(n), 2)
    out["fact"] = np.linalg.norm(Q @ R - A, 2) / np.linalg.norm(A, 2)
    r_qr = back_substitution(R, apply_qt(V, c)[:n])
    r_lib = np.linalg.lstsq(A, c, rcond=None)[0]
    out["massey_vs_truth"] = rel(r_qr, r_massey_true) if r_massey_true is not None else None
    out["massey_vs_lib"] = rel(r_qr, r_lib)
    # P1: three formulas for the same vector
    r_ne = massey_normal_equations(home, away, margin, n)
    r_pinv = np.linalg.pinv(incidence_matrix(home, away, n), rcond=1e-10) @ margin
    out["P1"] = max(rel(r_ne, r_qr), rel(r_pinv, r_qr))

    # --- Colley by our Cholesky
    C, b = colley_system(home, away, margin, n)
    if r_colley_true is not None:
        b = C @ r_colley_true                    # planted solution
    L = cholesky(C)
    out["chol"] = np.linalg.norm(L @ L.T - C, 2) / np.linalg.norm(C, 2)
    r_col = cholesky_solve(L, b)
    r_col_lib = sla.cho_solve(sla.cho_factor(C, lower=True), b)
    out["colley_vs_truth"] = rel(r_col, r_colley_true) if r_colley_true is not None else None
    out["colley_vs_lib"] = rel(r_col, r_col_lib)
    # P2: kappa(C) = 1 + lambda_n(M)/2 <= 1 + d_max
    M = C - 2 * np.eye(n)
    out["kappa_C"] = np.linalg.cond(C)
    out["P2_formula"] = 1 + np.linalg.eigvalsh(M)[-1] / 2
    out["P2_bound"] = 1 + np.diag(M).max()
    # P3 formula for kappa([X;1^T])
    lam = np.linalg.eigvalsh(M)
    out["P3_formula"] = np.sqrt(max(n, lam[-1]) / min(n, lam[1]))
    return out


def fmt(x):
    if x is None:
        return "--"
    if x == 0:
        return "0"
    if abs(x) < 1e-3:
        return f"{x:.1e}"
    return f"{x:.2f}"


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    cols = {}

    # (i) three teams, solved by hand
    home, away, y = np.array([0, 1, 0]), np.array([1, 2, 2]), np.array([3.0, 2.0, 5.0])
    cols["3 teams (hand)"] = check_instance(home, away, y, 3,
                                            np.array([8, -1, -7]) / 3, None)
    C, b = colley_system(home, away, y, 3)
    hand_colley = np.array([0.7, 0.5, 0.3])
    cols["3 teams (hand)"]["colley_vs_truth"] = rel(cholesky_solve(cholesky(C), b), hand_colley)

    # (ii) planted ratings on a random schedule of FBS size
    n = 136
    home, away = random_schedule(n, 12, rng)
    r_true = rng.normal(0, 10, n)
    r_true -= r_true.mean()
    y = incidence_matrix(home, away, n) @ r_true
    r_col_true = rng.uniform(0, 1, n)
    cols[f"planted (n={n}, m={len(home)})"] = check_instance(home, away, y, n, r_true, r_col_true)

    # (iii) FBS 2025, whole season
    g = load_fbs()
    cols[f"FBS 2025 (n={g.n}, m={g.m})"] = check_instance(g.home, g.away, g.margin, g.n)

    # (iv) one soccer league-season (complete double round robin)
    e = load_soccer("EPL 2015/16")
    cols[f"EPL 2015/16 (n={e.n}, m={e.m})"] = check_instance(e.home, e.away, e.margin, e.n)

    rows = [("kappa_2([X;1^T])", "kappa_A"), ("P3 formula sqrt(max(n,l_n)/min(n,l_2))", "P3_formula"),
            ("||Q^TQ-I||_2", "orth"), ("||QR-A||/||A||", "fact"),
            ("Massey: rel. error vs truth", "massey_vs_truth"),
            ("Massey: rel. diff vs lstsq", "massey_vs_lib"),
            ("P1: max rel. diff (normal eq., pinv) vs QR", "P1"),
            ("||LL^T-C||/||C||", "chol"),
            ("Colley: rel. error vs truth", "colley_vs_truth"),
            ("Colley: rel. diff vs cho_solve", "colley_vs_lib"),
            ("P2: kappa(C)", "kappa_C"), ("P2: 1+lambda_n(M)/2", "P2_formula"),
            ("P2: bound 1+d_max", "P2_bound")]
    names = list(cols)
    lines = ["Table 1. Correctness checks (relative errors in the 2-norm)", "",
             f"{'':46s}" + "".join(f"{nm:>26s}" for nm in names)]
    for label, key in rows:
        lines.append(f"{label:46s}" + "".join(f"{fmt(cols[nm][key]):>26s}" for nm in names))
    text = "\n".join(lines)
    print(text)
    (OUT / "table1_checks.txt").write_text(text + "\n")

    # every prefix of weeks: components, Massey/Colley agreement with library
    lines = ["Prefixes of the FBS 2025 season: games of weeks 1..k (17 = postseason)", "",
             f"{'k':>3s}{'games':>7s}{'teams':>7s}{'comp.':>7s}{'kappa([X;1])':>14s}"
             f"{'Massey vs lstsq':>17s}{'Colley vs cho':>15s}{'max Colley r':>14s}{'sum r - n/2':>13s}"]
    for k in range(1, 18):
        s = g.subset(g.week <= k)
        comp = n_components(s.home, s.away, g.n)
        A, c = augmented_system(s.home, s.away, s.margin, g.n)
        C, b = colley_system(s.home, s.away, s.margin, g.n)
        r_col = cholesky_solve(cholesky(C), b)
        d_col = rel(r_col, sla.cho_solve(sla.cho_factor(C, lower=True), b))
        teams = len(set(s.home) | set(s.away))
        try:
            r_qr = qr_least_squares(A, c)
            d_mas = f"{rel(r_qr, np.linalg.lstsq(A, c, rcond=None)[0]):.1e}"
            kap = f"{np.linalg.cond(A):.1f}"
        except RankDeficientError:
            d_mas, kap = "rank-def.", "inf"
        lines.append(f"{k:>3d}{s.m:>7d}{teams:>7d}{comp:>7d}{kap:>14s}{d_mas:>17s}"
                     f"{d_col:>15.1e}{r_col.max():>14.3f}{r_col.sum() - g.n / 2:>13.1e}")
    r_full = cholesky_solve(*[cholesky(colley_system(g.home, g.away, g.margin, g.n)[0])],
                            colley_system(g.home, g.away, g.margin, g.n)[1])
    top = np.argsort(-r_full)[:3]
    lines += ["", "Colley top 3, full season: " +
              ", ".join(f"{g.teams[i]} {r_full[i]:.3f}" for i in top)]
    # full season, Massey with home edge against Colley
    r_h = massey_qr(g.home, g.away, g.margin, g.n, neutral=g.neutral)
    rank_m = np.argsort(np.argsort(-r_h[:g.n]))
    rank_c = np.argsort(np.argsort(-r_full))
    top_m = np.argsort(-r_h[:g.n])[:3]
    lines += ["Massey with home edge top 3: " +
              ", ".join(f"{g.teams[i]} {r_h[i]:.1f}" for i in top_m) +
              f"; home edge h = {r_h[g.n]:.2f} points",
              f"Spearman correlation of the two rankings: {np.corrcoef(rank_m, rank_c)[0, 1]:.3f}",
              f"Colley ratings outside (0, 1): {int(((r_full <= 0) | (r_full >= 1)).sum())}"]
    # library tolerance: pinv with its default cut-off on the FBS incidence matrix
    X = incidence_matrix(g.home, g.away, g.n)
    sv = np.linalg.svd(X, compute_uv=False)
    r_pinv_default = np.linalg.pinv(X) @ g.margin
    r_qr = massey_qr(g.home, g.away, g.margin, g.n)
    lines += [f"smallest singular value of X (exactly 0): computed {sv[-1]:.1e}, "
              f"sigma_max {sv[0]:.2f}",
              f"pinv with default rcond: ||r|| = {np.linalg.norm(r_pinv_default):.1e}, "
              f"rel. diff vs QR {rel(r_pinv_default, r_qr):.1e}"]
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "weekly_prefixes.txt").write_text(text + "\n")

    # S1 on every connected partial season of every data set
    sets = {"FBS 2025": g}
    sets.update({name: load_soccer(name) for name in SOCCER})
    lines = ["Criterion S1 on every connected partial season (max over k)", "",
             f"{'data':20s}{'k':>8s}{'count':>7s}{'max kappa':>11s}{'Massey':>10s}"
             f"{'Massey+h':>10s}{'Colley':>10s}{'|sum r-n/2|':>13s}"]
    total = 0
    for name, d in sets.items():
        ks, kap, dm, dh, dc, ds = [], [], [], [], [], []
        for k in range(1, d.week.max() + 1):
            s = d.subset(d.week <= k)
            if n_components(s.home, s.away, d.n) > 1:
                continue
            A, c = augmented_system(s.home, s.away, s.margin, d.n)
            Ah, ch = augmented_system(s.home, s.away, s.margin, d.n, neutral=s.neutral)
            ks.append(k)
            kap.append(np.linalg.cond(A))
            dm.append(rel(qr_least_squares(A, c), np.linalg.lstsq(A, c, rcond=None)[0]))
            dh.append(rel(qr_least_squares(Ah, ch), np.linalg.lstsq(Ah, ch, rcond=None)[0]))
            C, b = colley_system(s.home, s.away, s.margin, d.n)
            r_c = cholesky_solve(cholesky(C), b)
            dc.append(rel(r_c, sla.cho_solve(sla.cho_factor(C, lower=True), b)))
            ds.append(abs(r_c.sum() - d.n / 2) / (d.n / 2))
        total += len(ks)
        lines.append(f"{name:20s}{f'{ks[0]}..{ks[-1]}':>8s}{len(ks):>7d}{max(kap):>11.1f}"
                     f"{max(dm):>10.1e}{max(dh):>10.1e}{max(dc):>10.1e}{max(ds):>13.1e}")
    lines.append(f"\ntotal partial seasons: {total}")
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "all_prefixes.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
