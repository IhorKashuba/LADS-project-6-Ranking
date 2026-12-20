"""E4: fit on weeks 1..k, predict all later games (criterion S3).

Interim report 2 ran this on FBS 2025 with Massey and Colley.  For the final
report we add, as planned there:
  * Massey with a home-field column (unknowns r and h), see ranking/models.py;
  * the three soccer league-seasons, one league at a time (week = matchday);
  * for FBS, the CFBD Elo rating of every team after week k as an outside
    benchmark (Elo also uses earlier seasons and non-FBS games);
  * every k with a connected training graph, up to the last week but one.

Margins: Massey predicts r_home - r_away (+ h if the game has a home side);
baseline B0 predicts the mean home margin of the training games for every game.
Winners (draws are left out): the team with the higher rating; baseline B1
picks the better win percentage so far (a draw is half a win; ties -> home team).
"Better" means the paired bootstrap 95% interval of the difference lies above 0.

Usage:  python scripts/forecast.py
        ->  results/forecast.txt, results/forecast_table.tex, figures/fig_e4.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranking import colley, massey_qr, n_components
from ranking.data import SOCCER, load_fbs, load_soccer

SEED = 2026
N_BOOT = 5000


def win_percentage(home, away, margin, n):
    wins = np.zeros(n)
    games = np.zeros(n)
    np.add.at(wins, home, (margin > 0) + 0.5 * (margin == 0))
    np.add.at(wins, away, (margin < 0) + 0.5 * (margin == 0))
    np.add.at(games, home, 1)
    np.add.at(games, away, 1)
    return np.divide(wins, games, out=np.full(n, 0.5), where=games > 0)


def elo_after(train, n):
    """Elo of every team after its last training game (NaN if it has none)."""
    elo = np.full(n, np.nan)
    for i in np.argsort(train.week, kind="stable"):
        elo[train.home[i]] = train.elo_home[i]
        elo[train.away[i]] = train.elo_away[i]
    return elo


def bootstrap_ci(diff, rng):
    """95% percentile interval of the mean of `diff` (paired bootstrap over games)."""
    idx = rng.integers(0, len(diff), (N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def evaluate(g, k, rng):
    tr, te = g.subset(g.week <= k), g.subset(g.week > k)
    n = g.n
    if n_components(tr.home, tr.away, n) > 1:
        return None
    r_m = massey_qr(tr.home, tr.away, tr.margin, n)
    r_h = massey_qr(tr.home, tr.away, tr.margin, n, neutral=tr.neutral)
    r_c = colley(tr.home, tr.away, tr.margin, n)
    wp = win_percentage(tr.home, tr.away, tr.margin, n)
    H, A, Y = te.home, te.away, te.margin
    pred = {"Massey": r_m[H] - r_m[A],
            "Massey+h": r_h[H] - r_h[A] + r_h[n] * ~te.neutral,
            "B0": np.full(len(Y), tr.margin.mean())}
    se = {name: (Y - p) ** 2 for name, p in pred.items()}
    score = {"Massey+h": pred["Massey+h"], "Colley": r_c[H] - r_c[A], "B1": wp[H] - wp[A]}
    if g.elo_home is not None:
        elo = elo_after(tr, n)
        score["Elo"] = elo[H] - elo[A]
    decided = Y != 0
    home_won = Y[decided] > 0
    hit = {name: ((s[decided] >= 0) == home_won).astype(float) for name, s in score.items()}
    out = {"k": k, "test": te.m, "h": r_h[n]}
    out.update({f"rmse {name}": np.sqrt(v.mean()) for name, v in se.items()})
    out.update({f"acc {name}": 100 * v.mean() for name, v in hit.items()})
    out["gain CI"] = bootstrap_ci(se["B0"] - se["Massey+h"], rng)
    out["gain CI no h"] = bootstrap_ci(se["B0"] - se["Massey"], rng)
    out["Mas-B1 CI"] = 100 * bootstrap_ci(hit["Massey+h"] - hit["B1"], rng)
    out["Col-B1 CI"] = 100 * bootstrap_ci(hit["Colley"] - hit["B1"], rng)
    if "Elo" in hit:
        out["Mas-Elo CI"] = 100 * bootstrap_ci(hit["Massey+h"] - hit["Elo"], rng)
    return out


def ci(x, digits=0):
    return f"[{x[0]:.{digits}f}, {x[1]:.{digits}f}]"


def main():
    rng = np.random.default_rng(SEED)
    sets = {"FBS 2025": load_fbs()}
    sets.update({name: load_soccer(name) for name in SOCCER})
    results = {}
    lines = ["E4 forecasting: train on weeks <= k, test on all later games",
             "RMSE in points (FBS) or goals (soccer); accuracy in %, draws left out; "
             f"CI = paired bootstrap 95% interval ({N_BOOT} resamples)", ""]
    for name, g in sets.items():
        rows = [r for r in (evaluate(g, k, rng) for k in range(1, g.week.max())) if r]
        results[name] = rows
        d = 0 if name.startswith("FBS") else 2
        lines.append(f"== {name}")
        lines.append(f"{'k':>3s}{'test':>6s}{'h':>6s}{'RMSE B0':>9s}{'Massey':>8s}{'+h':>7s}"
                     f"{'MSE gain CI (+h)':>20s}{'acc B1':>8s}{'+h':>7s}{'Colley':>8s}"
                     f"{'Elo':>7s}{'Mas+h-B1 (pp)':>17s}{'Col-B1 (pp)':>16s}{'Mas+h-Elo (pp)':>17s}")
        for r in rows:
            elo = f"{r['acc Elo']:.1f}" if "acc Elo" in r else "--"
            me = ci(r["Mas-Elo CI"], 1) if "Mas-Elo CI" in r else "--"
            lines.append(
                f"{r['k']:>3d}{r['test']:>6d}{r['h']:>6.2f}{r['rmse B0']:>9.{d + 1}f}"
                f"{r['rmse Massey']:>8.{d + 1}f}{r['rmse Massey+h']:>7.{d + 1}f}"
                f"{ci(r['gain CI'], d):>20s}{r['acc B1']:>8.1f}{r['acc Massey+h']:>7.1f}"
                f"{r['acc Colley']:>8.1f}{elo:>7s}{ci(r['Mas-B1 CI'], 1):>17s}"
                f"{ci(r['Col-B1 CI'], 1):>16s}{me:>17s}")
        lines.append("  Massey+h beats B0 on margins at k = "
                     f"{[r['k'] for r in rows if r['gain CI'][0] > 0]}")
        lines.append("  Massey without h beats B0 at k = "
                     f"{[r['k'] for r in rows if r['gain CI no h'][0] > 0]}")
        lines.append("  Massey+h beats B1 on winners at k = "
                     f"{[r['k'] for r in rows if r['Mas-B1 CI'][0] > 0]}")
        lines.append("  Colley beats B1 at k = "
                     f"{[r['k'] for r in rows if r['Col-B1 CI'][0] > 0]}; worse at k = "
                     f"{[r['k'] for r in rows if r['Col-B1 CI'][1] < 0]}")
        if "Mas-Elo CI" in rows[0]:
            lines.append("  Massey+h differs from Elo at k = "
                         f"{[r['k'] for r in rows if r['Mas-Elo CI'][0] > 0 or r['Mas-Elo CI'][1] < 0]}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "forecast.txt").write_text(text + "\n")

    tex = []
    for name, rows in results.items():
        K = sets[name].week.max()
        d, dc = (1, 0) if name.startswith("FBS") else (2, 2)
        for i, k in enumerate((K // 3, 2 * K // 3)):
            r = next(x for x in rows if x["k"] == k)
            elo = f"{r['acc Elo']:.1f}" if "acc Elo" in r else "--"
            lo, hi = r["gain CI"]
            tex.append(f"{name.rsplit(' ', 1)[0] if i == 0 else ''} & {k} & {r['test']} & "
                       f"{r['rmse Massey']:.{d}f} & {r['rmse Massey+h']:.{d}f} & "
                       f"{r['rmse B0']:.{d}f} & $[{lo:.{dc}f},\\,{hi:.{dc}f}]$ & {r['acc Massey+h']:.1f} & "
                       f"{r['acc Colley']:.1f} & {r['acc B1']:.1f} & {elo} \\\\")
    (ROOT / "results" / "forecast_table.tex").write_text("\n".join(tex) + "\n")

    rows = results["FBS 2025"]
    k = [r["k"] for r in rows]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                         "legend.frameon": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for key, label, style, color in (("Massey", "Massey", "-o", "#257de0"),
                                     ("Massey+h", "Massey + home edge", "-^", "#f47230"),
                                     ("B0", "B0: mean home margin", "--s", "#7f8c8d")):
        ax1.plot(k, [r[f"rmse {key}"] for r in rows], style, color=color, ms=4, label=label)
    sig = [r["k"] for r in rows if r["gain CI"][0] > 0]
    ax1.plot(sig, [13.5] * len(sig), "|", color="#333333", ms=8,
             label="95% CI of MSE gain (+h vs B0) > 0")
    ax1.set_xlabel("training weeks $k$")
    ax1.set_ylabel("RMSE of margins on later games (points)")
    ax1.set_title("(a) FBS 2025, margins", loc="left", fontsize=9)
    ax1.legend(fontsize=8)
    for key, label, style, color in (("Massey+h", "Massey + home edge", "-^", "#f47230"),
                                     ("Colley", "Colley", "-o", "#008a17"),
                                     ("B1", "B1: better win %", "--s", "#7f8c8d"),
                                     ("Elo", "CFBD Elo after week $k$", ":x", "#8e44ad")):
        ax2.plot(k, [r[f"acc {key}"] for r in rows], style, color=color, ms=4, label=label)
    ax2.set_xlabel("training weeks $k$")
    ax2.set_ylabel("winners predicted correctly (%)")
    ax2.set_title("(b) FBS 2025, winners", loc="left", fontsize=9)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "fig_e4.pdf")
    fig.savefig(ROOT / "figures" / "fig_e4.png", dpi=200)
    print("saved figures/fig_e4.pdf")


if __name__ == "__main__":
    main()
