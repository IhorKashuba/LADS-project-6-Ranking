"""Data: NCAA FBS 2025 game results (CollegeFootballData export) and synthetic schedules.

Real data
---------
data/cfb_schedules_2025.csv is downloaded by scripts/download_data.py from
sportsdataverse/cfbfastR-data at a pinned commit and checked by SHA-256.
We keep completed games in which both teams are FBS.  Postseason games
(bowls, playoff) are listed there as week 1 of the postseason; we give them
week 17, after the last regular week (16).

Synthetic data
--------------
random_schedule:  each team plays about `games_per_team` random opponents.
two_conferences:  two round robins of size n_half joined by one bridge game.
"""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_NAME = "cfb_schedules_2025.csv"
PINNED_COMMIT = "50f25f51e99265c4ad1f0eeb84f5d2dba817c1f1"
CSV_URL = ("https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/"
           f"{PINNED_COMMIT}/schedules/csv/{CSV_NAME}")
SHA256 = "bfecf10bc5a8ffd2e3b6a76b5f0b03b406e17c1a0e03b2000bdf7e2263712db4"
POSTSEASON_WEEK = 17


@dataclass
class Games:
    home: np.ndarray      # team index of the home team (or listed first at a neutral site)
    away: np.ndarray      # team index of the away team
    margin: np.ndarray    # home points - away points
    week: np.ndarray      # 1..16 regular season, 17 postseason
    teams: list           # team names, index -> name

    @property
    def n(self):
        return len(self.teams)

    @property
    def m(self):
        return len(self.home)

    def subset(self, mask):
        return Games(self.home[mask], self.away[mask], self.margin[mask],
                     self.week[mask], self.teams)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def load_fbs(path=None):
    """Load the completed FBS-vs-FBS games of 2025 (808 games, 136 teams)."""
    path = Path(path) if path else DATA_DIR / CSV_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run  python scripts/download_data.py")
    if sha256_of(path) != SHA256:
        raise ValueError(f"{path}: SHA-256 differs from the pinned file")
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["completed"] != "TRUE":
                continue
            if r["home_division"] != "fbs" or r["away_division"] != "fbs":
                continue
            week = int(r["week"])
            if r["season_type"] == "postseason":
                week = POSTSEASON_WEEK
            rows.append((r["home_team"], r["away_team"],
                         int(r["home_points"]) - int(r["away_points"]), week))
    teams = sorted({t for r in rows for t in r[:2]})
    idx = {t: i for i, t in enumerate(teams)}
    home = np.array([idx[r[0]] for r in rows])
    away = np.array([idx[r[1]] for r in rows])
    margin = np.array([r[2] for r in rows], dtype=float)
    week = np.array([r[3] for r in rows])
    return Games(home, away, margin, week, teams)


def random_schedule(n, games_per_team, rng):
    """m = n * games_per_team / 2 games between uniformly random distinct pairs.

    Resampled until the graph is connected (needed for Massey).
    """
    from .models import n_components
    m = n * games_per_team // 2
    while True:
        home = rng.integers(0, n, m)
        away = rng.integers(0, n - 1, m)
        away = away + (away >= home)          # distinct opponent
        if n_components(home, away, n) == 1:
            return home, away


def two_conferences(n_half):
    """Two complete round robins (teams 0..h-1 and h..2h-1) plus one bridge game.

    The bridge (team 0 vs team h) is the LAST game in the list.
    Returns home, away and the index of the bridge game.
    """
    home, away = [], []
    for base in (0, n_half):
        for i in range(n_half):
            for j in range(i + 1, n_half):
                home.append(base + i)
                away.append(base + j)
    home.append(0)
    away.append(n_half)
    return np.array(home), np.array(away), len(home) - 1
