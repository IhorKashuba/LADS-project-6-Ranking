"""Data: NCAA FBS 2025 game results (CollegeFootballData export), three soccer
league-seasons (openfootball) and synthetic schedules.

Real data
---------
data/cfb_schedules_2025.csv is downloaded by scripts/download_data.py from
sportsdataverse/cfbfastR-data at a pinned commit and checked by SHA-256.
We keep completed games in which both teams are FBS.  Postseason games
(bowls, playoff) are listed there as week 1 of the postseason; we give them
week 17, after the last regular week (16).  We also keep the neutral-site
flag (for the home-field column) and the CFBD Elo rating of both teams after
the game (an outside benchmark in E4).

Soccer: Premier League, Bundesliga and La Liga 2015/16 from
openfootball/football.json (pinned commit, SHA-256 checked).  One league is
one data set; "week" is the matchday.  The European Soccer Database on Kaggle
planned in report 1 needs an account, so we take the same seasons here.

Synthetic data
--------------
random_schedule:  each team plays about `games_per_team` random opponents.
two_conferences:  two round robins of size n_half joined by one bridge game.
"""
import csv
import hashlib
import json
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

SOCCER_COMMIT = "254520874b77d916d77ce64888e7889963b4efc6"
SOCCER = {   # name -> (file in the repository, local file name, SHA-256)
    "EPL 2015/16": ("2015-16/en.1.json", "en.1_2015-16.json",
                    "4d8ab70f5d2c29231320be7404310bc1b0fbc6e6be0284e5ee667f581406fead"),
    "Bundesliga 2015/16": ("2015-16/de.1.json", "de.1_2015-16.json",
                           "dc8d2581ecbdd0752dfb50695c50ff29290e0442f07bf6b46d0d8ad07ac8e843"),
    "La Liga 2015/16": ("2015-16/es.1.json", "es.1_2015-16.json",
                        "a5ded1e65f1e1a3f8fed6617c3287bac91a0855386b12fb236890ab624dec98e"),
}


def soccer_url(remote):
    return f"https://raw.githubusercontent.com/openfootball/football.json/{SOCCER_COMMIT}/{remote}"


@dataclass
class Games:
    home: np.ndarray      # team index of the home team (or listed first at a neutral site)
    away: np.ndarray      # team index of the away team
    margin: np.ndarray    # home points - away points
    week: np.ndarray      # 1..16 regular season, 17 postseason (soccer: matchday)
    teams: list           # team names, index -> name
    neutral: np.ndarray = None    # True if the game had no home side
    elo_home: np.ndarray = None   # CFBD Elo of the home team after the game (FBS only)
    elo_away: np.ndarray = None

    def __post_init__(self):
        if self.neutral is None:
            self.neutral = np.zeros(len(self.home), dtype=bool)

    @property
    def n(self):
        return len(self.teams)

    @property
    def m(self):
        return len(self.home)

    def subset(self, mask):
        elo_h = None if self.elo_home is None else self.elo_home[mask]
        elo_a = None if self.elo_away is None else self.elo_away[mask]
        return Games(self.home[mask], self.away[mask], self.margin[mask],
                     self.week[mask], self.teams, self.neutral[mask], elo_h, elo_a)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def _number(text):
    return float(text) if text not in ("", "NA") else np.nan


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
                         int(r["home_points"]) - int(r["away_points"]), week,
                         r["neutral_site"] == "TRUE",
                         _number(r["home_postgame_elo"]), _number(r["away_postgame_elo"])))
    teams = sorted({t for r in rows for t in r[:2]})
    idx = {t: i for i, t in enumerate(teams)}
    home = np.array([idx[r[0]] for r in rows])
    away = np.array([idx[r[1]] for r in rows])
    margin = np.array([r[2] for r in rows], dtype=float)
    week = np.array([r[3] for r in rows])
    neutral = np.array([r[4] for r in rows])
    elo_home = np.array([r[5] for r in rows])
    elo_away = np.array([r[6] for r in rows])
    return Games(home, away, margin, week, teams, neutral, elo_home, elo_away)


def load_soccer(name):
    """One league-season, e.g. load_soccer("EPL 2015/16"); week = matchday."""
    _, local, sha = SOCCER[name]
    path = DATA_DIR / local
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run  python scripts/download_data.py")
    if sha256_of(path) != sha:
        raise ValueError(f"{path}: SHA-256 differs from the pinned file")
    with open(path, encoding="utf-8") as f:
        matches = [g for g in json.load(f)["matches"] if "ft" in g.get("score", {})]
    teams = sorted({g["team1"] for g in matches} | {g["team2"] for g in matches})
    idx = {t: i for i, t in enumerate(teams)}
    home = np.array([idx[g["team1"]] for g in matches])
    away = np.array([idx[g["team2"]] for g in matches])
    margin = np.array([g["score"]["ft"][0] - g["score"]["ft"][1] for g in matches], dtype=float)
    week = np.array([int(g["round"].split()[-1]) for g in matches])   # "Matchday 7" -> 7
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
