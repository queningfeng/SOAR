"""Full-population TP-DATE metrics in the fixed evaluation basis."""

import math
import tempfile
from pathlib import Path

import numpy as np
import ot
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from .common import counts, population


def fit_basis(training_xy, training_expression):
    """Fit once on concatenated training observations. Reuse for every method in this split."""
    xy, x = population(training_xy, training_expression)
    if min(x.shape) < 50:
        raise ValueError("PCA50 requires at least 50 training cells and 50 channels")
    low = xy.min(axis=0).astype(float)
    span = xy.max(axis=0) - low
    if np.any(span <= 0):
        raise ValueError("Training coordinates must span both dimensions")
    positions = 2 * (xy - low) / span - 1
    solver = "arpack" if sparse.issparse(x) and min(x.shape) > 50 else "full"
    if solver == "full" and sparse.issparse(x):
        x = x.toarray()
    pca = PCA(n_components=50, svd_solver=solver, random_state=42)
    projected = pca.fit_transform(x.astype(np.float64, copy=False))
    alpha = projected.std(axis=0).sum() / positions.std(axis=0).sum()
    return dict(
        mean=pca.mean_, components=pca.components_, affine_lo=low, affine_span=span, alpha=alpha
    )


def project(matrix, basis):
    out = np.empty((matrix.shape[0], basis["components"].shape[0]), np.float64)
    for lo in range(0, len(out), 256):
        e = matrix[lo : lo + 256]
        e = e.toarray() if hasattr(e, "toarray") else e
        out[lo : lo + len(e)] = (np.asarray(e, float) - basis["mean"]) @ basis["components"].T
    return out


def _exact_disk(x, y, cost_path, *, expression=None):
    n, m = len(x), len(y)
    cost = np.memmap(cost_path, dtype=np.float64, mode="w+", shape=(n, m))
    for start in range(0, n, 256):
        cdist(x[start : start + 256], y, "sqeuclidean", out=cost[start : start + 256])
    cost.flush()
    a, b = ot.unif(n), ot.unif(m)
    sc = None
    if expression is None:
        objective, diagnostics = ot.emd2(a, b, cost, numItermax=10000000, log=True)
        if diagnostics["warning"]:
            raise RuntimeError(diagnostics["warning"])
    else:
        plan, diagnostics = ot.emd(a, b, cost, numItermax=10000000, log=True)
        if diagnostics["warning"]:
            raise RuntimeError(diagnostics["warning"])
        pc, gt = expression
        objective = sc = 0.0
        row_mass = np.zeros(n)
        column_mass = np.zeros(m)
        for start in range(0, n, 64):
            row, col = np.nonzero(plan[start : start + 64])
            row += start
            weight = plan[row, col]
            objective += float(weight @ cost[row, col])
            sc += float(weight @ np.square(pc[row] - gt[col]).sum(1)) / pc.shape[1]
            np.add.at(row_mass, row, weight)
            np.add.at(column_mass, col, weight)
        if max(abs(row_mass - a).max(), abs(column_mass - b).max()) >= 1e-8:
            raise RuntimeError("Incorrect mass in spatial optimal transport plan")
        del plan
    del cost
    cost_path.unlink()
    if not math.isfinite(objective) or (sc is not None and not math.isfinite(sc)):
        raise RuntimeError("Nonfinite TP-DATE objective")
    return math.sqrt(max(0, objective)), sc


def evaluate(prediction, reference_xy, reference_expression, basis, *, scratch_dir=None):
    """Use the same fitted expression and coordinate transforms for both populations."""
    pxy, px = population(prediction["xy"], prediction["expression"])
    xy, x = population(reference_xy, reference_expression)
    result = counts(px, x)
    result.update(spatial_w2=np.nan, sc_emse=np.nan, balanced_fused_w2=np.nan)
    if not len(pxy):
        return result
    basis = {
        key: np.asarray(basis[key])
        for key in ("mean", "components", "affine_lo", "affine_span", "alpha")
    }
    components = basis["components"]
    if (
        components.ndim != 2
        or components.shape[0] != 50
        or components.shape[1] != x.shape[1]
        or basis["mean"].size != x.shape[1]
        or basis["affine_lo"].size != 2
        or basis["affine_span"].size not in (1, 2)
        or np.any(basis["affine_span"] <= 0)
        or basis["alpha"].size != 1
        or not all(np.isfinite(v).all() for v in basis.values())
    ):
        raise ValueError("Invalid frozen projection, coordinate transform or fusion scale")
    pc, gt = project(px, basis), project(x, basis)
    s = 2 * (np.asarray(pxy, float) - basis["affine_lo"]) / basis["affine_span"] - 1
    t = 2 * (np.asarray(xy, float) - basis["affine_lo"]) / basis["affine_span"] - 1
    alpha = float(basis["alpha"].item())
    if not all(np.isfinite(a).all() for a in (s, t, pc, gt)):
        raise ValueError("Nonfinite projected data")
    # Both spatial scores must use the same position-only optimal coupling.
    with tempfile.TemporaryDirectory(dir=scratch_dir) as work:
        path = Path(work) / "cost.dat"
        spatial, sc = _exact_disk(s, t, path, expression=(pc, gt))
        fused, _ = _exact_disk(np.c_[pc, alpha * s], np.c_[gt, alpha * t], path)
    result.update(spatial_w2=spatial, sc_emse=sc, balanced_fused_w2=fused)
    return result
