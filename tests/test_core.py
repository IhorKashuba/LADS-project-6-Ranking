"""Unit tests with known answers.  Run:  python -m pytest -q"""
import numpy as np
import pytest

from ranking import (RankDeficientError, augmented_system, back_substitution,
                     cholesky, cholesky_solve, colley, colley_system, form_q,
                     forward_substitution, householder_qr, incidence_matrix,
                     massey_normal_equations, massey_qr, n_components)
from ranking.data import DATA_DIR, CSV_NAME, random_schedule

# A beats B by 3, B beats C by 2, A beats C by 5  (A=0, B=1, C=2)
HOME = np.array([0, 1, 0])
AWAY = np.array([1, 2, 2])
MARGIN = np.array([3.0, 2.0, 5.0])


def test_massey_by_hand():
    # r_A - r_B = 3, r_B - r_C = 2, sum = 0  =>  r = (8, -1, -7)/3
    r = massey_qr(HOME, AWAY, MARGIN, 3)
    assert np.allclose(r, np.array([8, -1, -7]) / 3, atol=1e-14)


def test_colley_by_hand():
    # C = 5I - 11^T, b = (2, 1, 0)  =>  r = (0.7, 0.5, 0.3)
    C, b = colley_system(HOME, AWAY, MARGIN, 3)
    assert np.allclose(C, 5 * np.eye(3) - np.ones((3, 3)))
    assert np.allclose(b, [2, 1, 0])
    assert np.allclose(colley(HOME, AWAY, MARGIN, 3), [0.7, 0.5, 0.3], atol=1e-15)


def test_householder_qr_random():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((40, 12))
    R, V = householder_qr(A)
    Q = form_q(V, 40)
    assert np.linalg.norm(Q.T @ Q - np.eye(12), 2) < 1e-14
    assert np.linalg.norm(Q @ R - A, 2) / np.linalg.norm(A, 2) < 1e-14
    assert np.allclose(R, np.triu(R))


def test_cholesky_and_triangular_solves():
    rng = np.random.default_rng(1)
    B = rng.standard_normal((30, 30))
    C = B @ B.T + 30 * np.eye(30)
    L = cholesky(C)
    assert np.allclose(L, np.tril(L)) and np.all(np.diag(L) > 0)
    assert np.linalg.norm(L @ L.T - C, 2) / np.linalg.norm(C, 2) < 1e-15
    x = rng.standard_normal(30)
    assert np.allclose(forward_substitution(L, L @ x), x)
    assert np.allclose(back_substitution(L.T, L.T @ x), x)
    assert np.allclose(cholesky_solve(L, C @ x), x)


def test_cholesky_rejects_indefinite():
    with pytest.raises(np.linalg.LinAlgError):
        cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_planted_massey_and_colley():
    rng = np.random.default_rng(2)
    n = 60
    home, away = random_schedule(n, 12, rng)
    r_true = rng.standard_normal(n)
    r_true -= r_true.mean()
    y = incidence_matrix(home, away, n) @ r_true          # noiseless margins
    assert np.allclose(massey_qr(home, away, y, n), r_true, atol=1e-13)
    # Colley with a planted solution: b = C r_true
    C, _ = colley_system(home, away, y, n)
    L = cholesky(C)
    assert np.allclose(cholesky_solve(L, C @ r_true), r_true, atol=1e-14)


def test_p1_three_formulas_agree():
    """P1: QR of [X;1^T], (M + 11^T)^{-1} X^T y and X^+ y are the same vector."""
    rng = np.random.default_rng(3)
    n = 40
    home, away = random_schedule(n, 8, rng)
    y = rng.normal(0, 10, len(home))
    r_qr = massey_qr(home, away, y, n)
    r_ne = massey_normal_equations(home, away, y, n)
    r_pinv = np.linalg.pinv(incidence_matrix(home, away, n), rcond=1e-10) @ y
    assert np.linalg.norm(r_qr - r_ne) / np.linalg.norm(r_qr) < 1e-12
    assert np.linalg.norm(r_qr - r_pinv) / np.linalg.norm(r_qr) < 1e-12
    assert abs(r_qr.sum()) < 1e-10


def test_disconnected_graph_is_detected():
    # the 3-team example twice, with no game between the groups:
    # 6 teams, 2 components -> [X;1^T] has rank 5 < 6
    home = np.concatenate([HOME, HOME + 3])
    away = np.concatenate([AWAY, AWAY + 3])
    y = np.concatenate([MARGIN, MARGIN])
    assert n_components(home, away, 6) == 2
    with pytest.raises(RankDeficientError):
        massey_qr(home, away, y, 6)
    r = colley(home, away, y, 6)                         # Colley still works
    assert np.allclose(r, [0.7, 0.5, 0.3, 0.7, 0.5, 0.3])


def test_p2_condition_number_of_colley():
    rng = np.random.default_rng(4)
    n = 50
    home, away = random_schedule(n, 10, rng)
    C, b = colley_system(home, away, np.ones(len(home)), n)
    lam = np.linalg.eigvalsh(C)
    M = C - 2 * np.eye(n)
    dmax = np.diag(M).max()
    assert abs(lam[0] - 2) < 1e-12                        # C 1 = 2 1
    kappa = lam[-1] / lam[0]
    assert abs(kappa - (1 + np.linalg.eigvalsh(M)[-1] / 2)) < 1e-12
    assert kappa <= 1 + dmax
    # sum of Colley ratings is n/2 because 1^T C = 2 1^T and 1^T b = n
    assert abs(colley(home, away, np.ones(len(home)), n).sum() - n / 2) < 1e-12


def test_constraint_row_position_does_not_change_solution():
    rng = np.random.default_rng(5)
    n = 30
    home, away = random_schedule(n, 6, rng)
    y = rng.normal(0, 5, len(home))
    from ranking import qr_least_squares
    A1, c1 = augmented_system(home, away, y, n)
    A2, c2 = augmented_system(home, away, y, n, constraint_first=True)
    assert np.allclose(qr_least_squares(A1, c1), qr_least_squares(A2, c2))


@pytest.mark.skipif(not (DATA_DIR / CSV_NAME).exists(), reason="data not downloaded")
def test_fbs_data():
    from ranking.data import load_fbs
    g = load_fbs()
    assert (g.m, g.n) == (808, 136)
    assert n_components(g.home, g.away, g.n) == 1


def test_home_field_column():
    """Massey with a home edge: planted ratings and h = 3 are recovered."""
    rng = np.random.default_rng(6)
    n = 30
    home, away = random_schedule(n, 10, rng)
    neutral = rng.random(len(home)) < 0.1
    r_true = rng.normal(0, 7, n)
    r_true -= r_true.mean()
    y = incidence_matrix(home, away, n) @ r_true + 3.0 * ~neutral
    sol = massey_qr(home, away, y, n, neutral=neutral)
    assert np.allclose(sol[:n], r_true, atol=1e-12)
    assert abs(sol[n] - 3.0) < 1e-12


def test_weighted_colley_matrix():
    """Row weight w puts w^2 on the edge of M (used for the bridge game in E2)."""
    C, _ = colley_system(np.array([0]), np.array([1]), np.array([1.0]), 2,
                         weights=np.array([0.5]))
    assert np.allclose(C, [[2.25, -0.25], [-0.25, 2.25]])


@pytest.mark.skipif(not (DATA_DIR / "en.1_2015-16.json").exists(), reason="data not downloaded")
def test_soccer_data():
    from ranking.data import SOCCER, load_soccer
    sizes = {"EPL 2015/16": (380, 20), "Bundesliga 2015/16": (306, 18),
             "La Liga 2015/16": (380, 20)}
    for name in SOCCER:
        g = load_soccer(name)
        assert (g.m, g.n) == sizes[name]
        # double round robin: every ordered pair (home, away) exactly once
        assert len(set(zip(g.home, g.away))) == g.m == g.n * (g.n - 1)
