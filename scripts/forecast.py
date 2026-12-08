"""E4, first run: fit on weeks 1..k of FBS 2025, predict all later games (criterion S3).

Margins: Massey predicts home margin r_home - r_away; baseline B0 predicts the
mean home margin of the training games for every game.
Winners: Massey and Colley pick the team with the higher rating; baseline B1
picks the team with the higher win percentage so far (ties -> home team).
"Better" means the paired bootstrap 95% interval of the difference lies above 0.

Usage:  python scripts/forecast.py   ->  results/forecast.txt
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranking import colley, massey_qr, n_components  # noqa: E402
from ranking.data import load_fbs  # noqa: E402

SEED = 2026
N_BOOT = 5000


def win_percentage(home, away, margin, n):
    wins = np.zeros(n)
    games = np.zeros(n)
    np.add.at(wins, home, margin > 0)
    np.add.at(wins, away, margin < 0)
    np.add.at(games, home, 1)
    np.add.at(games, away, 1)
    return np.divide(wins, games, out=np.full(n, 0.5), where=games > 0)


def bootstrap_ci(diff, rng):
    """95% percentile interval of the mean of `diff` (paired bootstrap over games)."""
    idx = rng.integers(0, len(diff), (N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    g = load_fbs()
    rng = np.random.default_rng(SEED)
    lines = ["E4 forecasting, FBS 2025: train on weeks <= k, test on weeks > k",
             "RMSE in points; accuracy in %; CI = paired bootstrap 95% interval "
             f"({N_BOOT} resamples)", "",
             f"{'k':>3s}{'test':>6s}{'RMSE B0':>9s}{'RMSE Mas':>10s}{'MSE gain CI':>20s}"
             f"{'acc B1':>8s}{'acc Mas':>9s}{'acc Col':>9s}{'Mas-B1 CI (pp)':>18s}{'Col-B1 CI (pp)':>18s}"]
    for k in range(4, 16):
        tr, te = g.week <= k, g.week > k
        h, a, y = g.home[tr], g.away[tr], g.margin[tr]
        if n_components(h, a, g.n) > 1:
            continue
        r_m = massey_qr(h, a, y, g.n)
        r_c = colley(h, a, y, g.n)
        wp = win_percentage(h, a, y, g.n)
        H, A, Y = g.home[te], g.away[te], g.margin[te]
        pred_m = r_m[H] - r_m[A]
        pred_b0 = np.full(len(Y), y.mean())
        se_m, se_b0 = (Y - pred_m) ** 2, (Y - pred_b0) ** 2
        gain_ci = bootstrap_ci(se_b0 - se_m, rng)         # > 0: Massey better
        home_won = Y > 0                                  # no draws in college football
        hit_m = ((r_m[H] > r_m[A]) == home_won).astype(float)
        hit_c = ((r_c[H] > r_c[A]) == home_won).astype(float)
        hit_b1 = ((wp[H] >= wp[A]) == home_won).astype(float)
        ci_m = 100 * bootstrap_ci(hit_m - hit_b1, rng)
        ci_c = 100 * bootstrap_ci(hit_c - hit_b1, rng)
        lines.append(
            f"{k:>3d}{len(Y):>6d}{np.sqrt(se_b0.mean()):>9.1f}{np.sqrt(se_m.mean()):>10.1f}"
            f"{f'[{gain_ci[0]:.0f}, {gain_ci[1]:.0f}]':>20s}"
            f"{100 * hit_b1.mean():>8.1f}{100 * hit_m.mean():>9.1f}{100 * hit_c.mean():>9.1f}"
            f"{f'[{ci_m[0]:.1f}, {ci_m[1]:.1f}]':>18s}{f'[{ci_c[0]:.1f}, {ci_c[1]:.1f}]':>18s}")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "forecast.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
