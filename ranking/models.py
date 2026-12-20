"""Massey and Colley ratings from a list of games.

A game list is given by integer arrays (home, away) of team indices 0..n-1,
the margins y = home points - away points, and optional row weights w > 0.

Massey:  row k of X is w_k (e_home - e_away),  rhs w_k y_k.
         minimize ||X r - y||_2 subject to 1^T r = 0, solved as the
         least-squares problem  [X; 1^T] r ~ [y; 0]  (prediction P1).
         With a home-field term (final report) the unknowns are (r, h):
         one more column, w_k for a game with a home side, 0 on a neutral
         field, and 0 in the constraint row.
Colley:  C = 2I + X^T X (unweighted games),  b_i = 1 + (wins_i - losses_i)/2,
         solve C r = b by our Cholesky.
"""
import numpy as np

from .linalg import cholesky, cholesky_solve, qr_least_squares


# ----------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------
def incidence_matrix(home, away, n, weights=None):
    """Game-incidence matrix X (m x n): row k = w_k (e_home_k - e_away_k)."""
    m = len(home)
    w = np.ones(m) if weights is None else np.asarray(weights, float)
    X = np.zeros((m, n))
    rows = np.arange(m)
    X[rows, home] = w
    X[rows, away] = -w
    return X


def massey_matrix(X):
    """M = X^T X: the (weighted) Laplacian D - A of the game graph."""
    return X.T @ X


def colley_system(home, away, margin, n, weights=None):
    """Colley matrix C = 2I + M and right-hand side b = 1 + (w - l)/2.

    A draw (margin 0) counts as half a win for both teams, so it adds 0 to w - l.
    With row weights (E2) M = X^T X of the weighted X; b is unchanged.
    """
    X = incidence_matrix(home, away, n, weights)
    C = 2.0 * np.eye(n) + massey_matrix(X)
    s = np.sign(margin)                          # +1 home win, -1 away win, 0 draw
    wins_minus_losses = np.zeros(n)
    np.add.at(wins_minus_losses, home, s)
    np.add.at(wins_minus_losses, away, -s)
    b = 1.0 + wins_minus_losses / 2.0
    return C, b


def n_components(home, away, n):
    """Number of connected components of the game graph (union-find)."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for h, a in zip(home, away):
        rh, ra = find(int(h)), find(int(a))
        if rh != ra:
            parent[rh] = ra
    return len({find(i) for i in range(n)})


# ----------------------------------------------------------------------
# solvers
# ----------------------------------------------------------------------
def augmented_system(home, away, margin, n, weights=None, constraint_first=False,
                     neutral=None):
    """A = [X; 1^T], rhs = [w*y; 0].  Optionally put the constraint row first.

    If `neutral` (bool per game) is given, A gets the home-field column
    [w * (not neutral); 0] and the solution is (r_1, ..., r_n, h).
    """
    w = np.ones(len(home)) if weights is None else np.asarray(weights, float)
    X = incidence_matrix(home, away, n, w)
    ones = np.ones((1, n))
    if neutral is not None:
        X = np.column_stack([X, w * ~np.asarray(neutral, bool)])
        ones = np.append(ones, 0.0)[None, :]
    rhs = w * np.asarray(margin, float)
    if constraint_first:
        A = np.vstack([ones, X])
        c = np.concatenate([[0.0], rhs])
    else:
        A = np.vstack([X, ones])
        c = np.concatenate([rhs, [0.0]])
    return A, c


def massey_qr(home, away, margin, n, weights=None, neutral=None):
    """Massey ratings by our Householder QR of [X; 1^T] (approach A2).

    With `neutral` given, returns n + 1 numbers: the ratings and the home edge h.
    """
    A, c = augmented_system(home, away, margin, n, weights, neutral=neutral)
    return qr_least_squares(A, c)


def massey_normal_equations(home, away, margin, n, weights=None):
    """Massey ratings from (M + 1 1^T) r = X^T y with our Cholesky (approach A1)."""
    w = np.ones(len(home)) if weights is None else np.asarray(weights, float)
    X = incidence_matrix(home, away, n, w)
    G = X.T @ X + np.ones((n, n))
    L = cholesky(G)
    return cholesky_solve(L, X.T @ (w * np.asarray(margin, float)))


def colley(home, away, margin, n):
    """Colley ratings by our Cholesky of C (approach A3)."""
    C, b = colley_system(home, away, margin, n)
    L = cholesky(C)
    return cholesky_solve(L, b)
