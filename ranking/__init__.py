"""Massey (least squares on the game graph) and Colley (SPD system) ratings."""
from .linalg import (back_substitution, cholesky, cholesky_solve, form_q,
                     forward_substitution, householder_qr, apply_qt,
                     qr_least_squares, RankDeficientError)
from .models import (incidence_matrix, massey_matrix, colley_system, n_components,
                     augmented_system, massey_qr, massey_normal_equations, colley)
