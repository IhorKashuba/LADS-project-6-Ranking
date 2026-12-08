"""Our own dense factorizations, written from NumPy building blocks only.

Allowed building blocks: slicing, matrix-vector and outer products, dot
products, np.sqrt and np.linalg.norm (a vector 2-norm).  No call here
uses LAPACK factorizations (qr, cholesky, solve, lstsq).

Functions
---------
householder_qr(A)            A = QR, Q stored implicitly as unit reflectors
apply_qt(V, b)               computes Q^T b from the stored reflectors
form_q(V, m)                 builds the explicit m x n matrix Q (for checks only)
back_substitution(R, c)      solves R x = c, R upper triangular
forward_substitution(L, c)   solves L x = c, L lower triangular
cholesky(C)                  C = L L^T for symmetric positive definite C
cholesky_solve(L, b)         solves L L^T x = b with two triangular solves
qr_least_squares(A, b)       min ||A x - b||_2 via our QR, with a rank test
"""
import numpy as np

EPS = np.finfo(float).eps / 2  # unit roundoff u = 1.1e-16 for float64


class RankDeficientError(ValueError):
    """Raised when a diagonal entry of R is negligible (A has dependent columns)."""


def householder_qr(A):
    """Householder QR of a tall matrix A (m >= n).

    Step k zeroes A[k+1:, k] with the reflector H_k = I - 2 v v^T, ||v|| = 1,
    built from x = A[k:, k] as v ~ x + sign(x_1) ||x|| e_1.  The sign is chosen
    so that no cancellation happens in v_1 = x_1 + sign(x_1)||x||.

    Returns
    -------
    R : (n, n) upper triangular
    V : list of n unit vectors; V[k] has length m - k and acts on rows k..m-1
    """
    A = np.array(A, dtype=float)          # work on a copy
    m, n = A.shape
    if m < n:
        raise ValueError("householder_qr needs m >= n")
    V = []
    for k in range(n):
        x = A[k:, k]
        normx = np.linalg.norm(x)         # LAPACK-style scaled 2-norm (no overflow)
        if normx == 0.0:                  # column already zero below the diagonal
            v = np.zeros_like(x)
            V.append(v)
            continue
        sign = 1.0 if x[0] >= 0 else -1.0
        v = x.copy()
        v[0] += sign * normx              # v = x + sign(x1) ||x|| e1
        v /= np.linalg.norm(v)            # unit reflector vector
        # apply H_k = I - 2 v v^T to the trailing block (rank-one update)
        A[k:, k:] -= 2.0 * np.outer(v, v @ A[k:, k:])
        V.append(v)
    R = np.triu(A[:n, :n])
    return R, V


def apply_qt(V, b):
    """Return Q^T b = H_{n-1} ... H_1 H_0 b using the stored reflectors."""
    y = np.array(b, dtype=float)
    for k, v in enumerate(V):
        y[k:] -= 2.0 * v * (v @ y[k:])
    return y


def form_q(V, m):
    """Explicit thin Q (m x n) = H_0 H_1 ... H_{n-1} [I_n; 0].  Used only in checks."""
    n = len(V)
    Q = np.zeros((m, n))
    Q[:n, :n] = np.eye(n)
    for k in reversed(range(n)):
        v = V[k]
        Q[k:, :] -= 2.0 * np.outer(v, v @ Q[k:, :])
    return Q


def back_substitution(R, c):
    """Solve R x = c for upper triangular R, from the last row upwards."""
    n = R.shape[0]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


def forward_substitution(L, c):
    """Solve L x = c for lower triangular L, from the first row downwards."""
    n = L.shape[0]
    x = np.zeros(n)
    for i in range(n):
        x[i] = (c[i] - L[i, :i] @ x[:i]) / L[i, i]
    return x


def cholesky(C):
    """Cholesky factor L (lower triangular, positive diagonal) with C = L L^T.

    Column j (left-looking form):
        L[j, j]    = sqrt(C[j, j] - sum_k L[j, k]^2)
        L[j+1:, j] = (C[j+1:, j] - L[j+1:, :j] L[j, :j]^T) / L[j, j]
    No pivoting is needed for SPD C.  A non-positive pivot means C is not SPD.
    """
    C = np.asarray(C, dtype=float)
    n = C.shape[0]
    L = np.zeros((n, n))
    for j in range(n):
        d = C[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0.0:
            raise np.linalg.LinAlgError(f"matrix not positive definite (pivot {j})")
        L[j, j] = np.sqrt(d)
        L[j + 1:, j] = (C[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


def cholesky_solve(L, b):
    """Solve (L L^T) x = b: first L z = b, then L^T x = z."""
    z = forward_substitution(L, b)
    return back_substitution(L.T, z)


def qr_least_squares(A, b, return_factors=False):
    """Least-squares solution of min ||A x - b||_2 by our Householder QR.

    x = R^{-1} (Q^T b)[:n].  Before back substitution we test the rank:
    if |r_kk| <= max(m, n) * u * max_i |r_ii| the columns are dependent and
    the solution is not unique (for Massey: the game graph is disconnected).
    """
    m, n = A.shape
    if m < n:
        raise RankDeficientError(f"only {m} equations for {n} unknowns")
    R, V = householder_qr(A)
    d = np.abs(np.diag(R))
    tol = max(m, n) * EPS * d.max()
    if d.min() <= tol:
        raise RankDeficientError(
            f"rank deficient: min |r_kk| = {d.min():.2e} <= tol = {tol:.2e}")
    c = apply_qt(V, b)
    x = back_substitution(R, c[:n])
    if return_factors:
        return x, R, V
    return x
