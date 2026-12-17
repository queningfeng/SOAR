"""Input checks shared by depth and time evaluation."""

import numpy as np
from scipy import sparse


def population(xy, expression):
    xy = np.asarray(xy)
    matrix = expression.tocsr() if sparse.issparse(expression) else np.asarray(expression)
    if matrix.ndim != 2 or not matrix.shape[1] or xy.shape != (matrix.shape[0], 2):
        raise ValueError("Each expression row needs one pair of planar coordinates")
    if (
        not np.isfinite(xy).all()
        or not np.isfinite(matrix.data if sparse.issparse(matrix) else matrix).all()
    ):
        raise ValueError("Nonfinite coordinates or expression")
    return xy, matrix


def counts(predicted, observed):
    if not observed.shape[0]:
        raise ValueError("The reference population must contain at least one cell")
    if predicted.shape[1] != observed.shape[1]:
        raise ValueError("The feature panels must have the same width and order")
    n, m = predicted.shape[0], observed.shape[0]
    return dict(predicted_cells=n, reference_cells=m, count_re=abs(n - m) / m)
