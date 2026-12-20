# LADS project 6: Ranking from pairwise results

**Massey's least-squares graph Laplacian versus Colley's Cholesky-factored SPD system**

Linear Algebra for Data Science, UCU, Autumn 2026.
Team: Artem Serbin, Ihor Kashuba (contact), Yulian Melnychuk.

From the results of m games among n teams we compute a rating vector r in R^n:

* **Massey**: least squares `min ||X r - y||` with `1^T r = 0`, solved by **our own
  Householder QR** of the augmented matrix `[X; 1^T]`;
* **Colley**: the SPD system `C r = b`, `C = 2I + X^T X`, `b = 1 + (wins - losses)/2`,
  solved by **our own Cholesky** factorization `C = L L^T` and two triangular solves.

Here `X` is the m x n game-incidence matrix (row `e_home - e_away`) and `y` the
home-minus-away margins.

## What is ours and what comes from a library

| File | Contents | Ours? |
|---|---|---|
| `ranking/linalg.py` | Householder QR, `Q^T b`, back/forward substitution, Cholesky, least squares with a rank test | yes, NumPy building blocks only (slicing, products, `norm`, `sqrt`) |
| `ranking/models.py` | assembly of `X`, `M`, `C`, `b`; connectivity check; Massey (QR and normal equations), Colley | yes |
| `ranking/data.py` | loading the FBS and soccer data, synthetic schedules | yes |
| `scripts/*.py` | experiments; call `np.linalg.lstsq`, `pinv`, `cond`, `eigvalsh`, `scipy.linalg.qr`, `scipy.linalg.cho_factor/cho_solve` **only as references and diagnostics**; `mpmath` (60 digits) only for the exact reference solutions in E2 | library for comparison |

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/IhorKashuba/LADS-project-6-Ranking.git
cd LADS-project-6-Ranking
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

* NCAA FBS 2025 season, CollegeFootballData.com results as exported by
  [sportsdataverse/cfbfastR-data](https://github.com/sportsdataverse/cfbfastR-data)
  (`schedules/csv/cfb_schedules_2025.csv`, commit `50f25f5`, 0.8 MB). We keep completed
  games in which both teams are FBS: **808 games, 136 teams**, 64 on a neutral field.
  Postseason games get week 17. The file also gives the CFBD Elo ratings (benchmark in E4).
* Premier League, Bundesliga and La Liga 2015/16 from
  [openfootball/football.json](https://github.com/openfootball/football.json)
  (commit `2545208`): 380, 306 and 380 games, 20, 18 and 20 teams, week = matchday.

The files are not stored in this repository; download them (the script checks the SHA-256):

```bash
python scripts/download_data.py
```

## Reproduce the final report

All random numbers come from `numpy.random.default_rng` with fixed seeds (2026–2030).

| Command | Produces | Final report |
|---|---|---|
| `python -m pytest -q` | 14 unit tests with known answers (3-team example by hand, planted ratings, P1, P2, disconnected graph, home edge, soccer data) | §4 |
| `python scripts/checks.py` | `results/table1_checks.txt`, `results/weekly_prefixes.txt`, `results/all_prefixes.txt` | Table 1, §4.1, §5 |
| `python scripts/e2_accuracy.py` | **`figures/fig_e2.pdf`** (Figure 1), `results/e2_numbers.txt` | Figure 1, §4.2 |
| `python scripts/e3_runtime.py` | **`figures/fig_e3.pdf`** (Figure 2), `results/e3_numbers.txt` | Figure 2, §4.3 |
| `python scripts/forecast.py` | **`figures/fig_e4.pdf`** (Figure 3), `results/forecast.txt`, `results/forecast_table.tex` | Figure 3, Table 2, §4.4 |
| `cd report && latexmk -pdf final_report.tex` | `report/final_report.pdf` | — |

Run times: `e2_accuracy.py` 1–2 minutes, `e3_runtime.py` about 10 minutes (`--quick`: n ≤ 800),
the others a few seconds. Runtimes depend on the machine and vary between runs; the
numbers in the final report were measured, as in interim report 2, on a laptop with an
Intel Core i5-13450HX, 16 GB RAM, Windows, Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1,
plugged in and with no other programs running.

### Interim report 2

`python scripts/make_figure1.py` still reproduces Figure 1 of interim report 2
(`figures/fig1_comparison.pdf`, `results/fig1_numbers.txt`); it takes 1–2 minutes,
`--quick` runs a small runtime sweep and `--replot` redraws from `results/fig1_data.npz`.
Its timings were measured on a laptop with an Intel Core i5-13450HX, 16 GB RAM, Windows,
Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1.

## Repository layout

```
ranking/            our implementation (package)
  linalg.py         Householder QR, triangular solves, Cholesky
  models.py         X, M, C, b; Massey; Colley; connectivity
  data.py           FBS and soccer loaders (pinned, SHA-256 checked), synthetic schedules
tests/test_core.py  unit tests
scripts/            download_data.py, checks.py (E1), e2_accuracy.py (E2),
                    e3_runtime.py (E3), forecast.py (E4), make_figure1.py (interim 2)
results/            text outputs of the scripts
figures/            fig_e2, fig_e3, fig_e4 (final), fig1_comparison (interim 2)
report/             LaTeX sources of interim report 2 and of the final report
data/               downloaded data (not in git)
```

## References

* W. N. Colley, *Colley's Bias Free College Football Ranking Method*, 2002.
* K. Massey, *Statistical Models Applied to the Rating of Sports Teams*, 1997, Ch. 4.
* E. Bozzo, M. Franceschet, *The Massey's method for sport rating: a network science perspective*, arXiv:1701.03363.
* G. Strang, *Introduction to Linear Algebra*, 5th ed., 2016.
* N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, Ch. 19.
* openfootball, *football.json* (soccer results), https://github.com/openfootball/football.json
