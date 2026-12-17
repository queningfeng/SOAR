"""Spatial scores for one measured section in the shared crop frame."""

import warnings

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, rankdata

from .common import counts, population


def chamfer(a, b):
    return 0.5 * (
        cKDTree(b).query(a, k=1, workers=4)[0].mean()
        + cKDTree(a).query(b, k=1, workers=4)[0].mean()
    )


def knn_graph(xy, k=8):
    """Eight neighbors are used only for Moran's I, independently of the dynamics graph."""
    k = min(k, len(xy) - 1)
    ix = cKDTree(xy).query(xy, k=k + 1, workers=4)[1]
    self_id = np.arange(len(xy))[:, None]
    order = np.argsort(
        np.where(ix == self_id, k + 1, np.arange(k + 1)[None, :]), axis=1, kind="stable"
    )
    ix = np.take_along_axis(ix, order, 1)[:, :k]
    assert not (ix == self_id).any()
    return ix


def moran(expression, neighbors, device="cpu", chunk=128):
    n, k = neighbors.shape
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        w = torch.sparse_csr_tensor(
            torch.arange(0, n * k + 1, k, dtype=torch.int64, device=device),
            torch.as_tensor(neighbors.reshape(-1), dtype=torch.int64, device=device),
            torch.full((n * k,), 1 / k, dtype=torch.float64, device=device),
            size=(n, n),
        )
    result = []
    with torch.no_grad():
        for start in range(0, expression.shape[1], chunk):
            block = expression[:, start : start + chunk]
            if hasattr(block, "toarray"):
                block = block.toarray()
            y = torch.as_tensor(np.ascontiguousarray(block), dtype=torch.float64, device=device)
            y = y - y.mean(0)
            den = y.square().sum(0)
            num = (y * torch.sparse.mm(w, y)).sum(0)
            v = torch.where(den > 1e-20, num / den, torch.nan)
            result.append(v.cpu().numpy())
    del w
    return np.concatenate(result)


def _moran_values(xy, matrix, device):
    if len(xy) < 2:
        return np.full(matrix.shape[1], np.nan)
    return moran(matrix, knn_graph(xy), device=device)


def _grid(xy, expression):
    # Encode signed grid indices in a single sortable key.
    ij = np.floor((xy - np.zeros(2)) / 200).astype(np.int64)
    if (np.abs(ij) >= 1000000).any():
        raise ValueError("Check the spatial coordinate units")
    keys = (ij[:, 0].astype(np.uint32).astype(np.uint64) << np.uint64(32)) | ij[:, 1].astype(
        np.uint32
    ).astype(np.uint64)
    unique, inv = np.unique(keys, return_inverse=True)
    sizes = np.bincount(inv)
    aggregation = csr_matrix(
        (np.ones(len(xy), np.float64), (inv, np.arange(len(xy)))), shape=(len(unique), len(xy))
    )
    sums = aggregation @ expression
    if hasattr(sums, "toarray"):
        sums = sums.toarray()
    return unique, sizes, sums / sizes[:, None]


def grid_gene_spearman(pred_xy, pred_x, true_xy, true_x):
    keys, sizes, gt = _grid(true_xy, true_x)
    valid = sizes >= 5
    if valid.sum() < 2:
        return np.nan, 0
    keys, gt = keys[valid], gt[valid]
    pred_keys, _, pred = _grid(pred_xy, pred_x)
    pos = np.searchsorted(pred_keys, keys)
    exists = pos < len(pred_keys)
    exists[exists] = pred_keys[pos[exists]] == keys[exists]
    x = np.zeros_like(gt)
    x[exists] = pred[pos[exists]]
    rp = rankdata(x, axis=0)
    rt = rankdata(gt, axis=0)
    rp -= rp.mean(0)
    rt -= rt.mean(0)
    den = np.sqrt((rp * rp).sum(0) * (rt * rt).sum(0))
    corr = np.full(gt.shape[1], np.nan)
    good = den > 0
    corr[good] = (rp * rt).sum(0)[good] / den[good]
    return (float(np.nanmean(corr)) if good.any() else np.nan), int(good.sum())


def evaluate(prediction, reference_xy_um, reference_expression, *, device="cpu"):
    """Compare spatial.generate output to a reference with the same ordered panel."""
    pxy, px = population(prediction["xy_um"], prediction["anchor_residual"])
    xy, x = population(reference_xy_um, reference_expression)
    result = counts(px, x)
    result.update(
        moran_consistency=np.nan,
        grid_gene_spearman=np.nan,
        chamfer_um=np.nan,
        moran_valid_genes=0,
        valid_spearman_genes=0,
    )
    if not len(pxy):
        return result
    px, x = px.astype(np.float32, copy=False), x.astype(np.float32, copy=False)
    pm = _moran_values(pxy, px, device)
    gm = _moran_values(xy, x, device)
    valid = np.isfinite(pm) & np.isfinite(gm)
    result["moran_valid_genes"] = int(valid.sum())
    if valid.sum() > 2 and np.ptp(pm[valid]) and np.ptp(gm[valid]):
        result["moran_consistency"] = float(pearsonr(pm[valid], gm[valid]).statistic)
    result["grid_gene_spearman"], result["valid_spearman_genes"] = grid_gene_spearman(
        pxy, px, xy, x
    )
    result["chamfer_um"] = float(chamfer(pxy, xy))
    return result
