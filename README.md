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
| `ranking/data.py` | loading the FBS data, synthetic schedules | yes |
| `scripts/*.py` | experiments; call `np.linalg.lstsq`, `pinv`, `cond`, `eigvalsh`, `scipy.linalg.cho_factor/cho_solve` **only as references and diagnostics** | library for comparison |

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

NCAA FBS 2025 season, CollegeFootballData.com results as exported by
[sportsdataverse/cfbfastR-data](https://github.com/sportsdataverse/cfbfastR-data)
(`schedules/csv/cfb_schedules_2025.csv`, commit `50f25f5`, 0.8 MB). The file is not
stored in this repository; download it (the script checks its SHA-256):

```bash
python scripts/download_data.py
```

We keep completed games in which both teams are FBS: **808 games, 136 teams**.
Postseason games get week 17.

## Reproduce the report (interim report 2)

All random numbers come from `numpy.random.default_rng` with fixed seeds (2026, 2027, 2028).

| Command | Produces | Report |
|---|---|---|
| `python -m pytest -q` | 11 unit tests with known answers (3-team example by hand, planted ratings, P1, P2, disconnected graph) | §2 |
| `python scripts/checks.py` | `results/table1_checks.txt`, `results/weekly_prefixes.txt` | Table 1, §3, §5 |
| `python scripts/make_figure1.py` | **`figures/fig1_comparison.pdf`** (Figure 1), `results/fig1_numbers.txt` (slopes quoted in §3–4), `results/fig1_data.npz` | Figure 1, §3, §4 |
| `python scripts/forecast.py` | `results/forecast.txt` | §5 (S3) |
| `cd report && latexmk -pdf interim2_report.tex` | `report/interim2_report.pdf` | — |

`make_figure1.py` takes 1–2 minutes (our QR at n = 1000 dominates); `--quick` runs a
small runtime sweep. In panel (a) the curves of our own code (normal equations, QR,
Colley) are the same on every machine; the `lstsq` curve depends on the LAPACK build
that NumPy uses (OpenBLAS or MKL), so its points and slope can differ slightly (we saw
0.93 and 1.05), but it always follows u*kappa. Panel (b) contains wall-clock times,
which depend on the machine and vary between runs. Each full run also saves `results/fig1_data.npz`; to redraw the figure from it
without re-timing, run `python scripts/make_figure1.py --replot`. The timings in the report were measured on
a laptop with an Intel Core i5-13450HX, 16 GB RAM, Windows, Python 3.13.5,
NumPy 2.5.5, SciPy 1.18.1.

## Repository layout

```
ranking/            our implementation (package)
  linalg.py         Householder QR, triangular solves, Cholesky
  models.py         X, M, C, b; Massey; Colley; connectivity
  data.py           FBS loader (pinned, SHA-256 checked), synthetic schedules
tests/test_core.py  unit tests
scripts/            download_data.py, checks.py, make_figure1.py, forecast.py
results/            text outputs of the scripts
figures/            fig1_comparison.pdf / .png
report/             LaTeX source of interim report 2
data/               downloaded data (not in git)
```

## References

* W. N. Colley, *Colley's Bias Free College Football Ranking Method*, 2002.
* K. Massey, *Statistical Models Applied to the Rating of Sports Teams*, 1997, Ch. 4.
* E. Bozzo, M. Franceschet, *The Massey's method for sport rating: a network science perspective*, arXiv:1701.03363.
* G. Strang, *Introduction to Linear Algebra*, 5th ed., 2016.
* N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, Ch. 19.
