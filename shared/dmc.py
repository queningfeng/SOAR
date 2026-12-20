"""Distance-adaptive morphological correction (DMC) from two observed image grids."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ImageGrid:
    """Normalized observation axis, physical region centers and unit image descriptors."""

    axis: float
    xy: np.ndarray
    features: np.ndarray
    valid: np.ndarray
    shape: tuple
    origin: np.ndarray
    spacing: np.ndarray

    def assign(self, xy):
        col_row = np.floor((xy - self.origin) / self.spacing + 0.5).astype(np.int64)
        h, w = self.shape
        inside = ((col_row >= 0) & (col_row < [w, h])).all(axis=1)
        rows = np.full(len(xy), -1, dtype=np.int64)
        rows[inside] = col_row[inside, 1] * w + col_row[inside, 0]
        rows[inside & ~self.valid[rows]] = -1
        return rows


def grid(axis, features, support, origin, spacing, *, min_support=0.02):
    """Use C×H×W image descriptors. Origin is the first patch center in physical XY (µm)."""
    features = np.asarray(features, dtype=np.float32)
    support = np.asarray(support)
    origin = np.asarray(origin, dtype=float)
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (2,))
    if (
        features.ndim != 3
        or support.shape != features.shape[1:]
        or not support.size
        or origin.shape != (2,)
        or not np.isfinite(origin).all()
        or not np.isfinite(spacing).all()
        or np.any(spacing <= 0)
    ):
        raise ValueError("Invalid image grid or physical coordinates")
    h, w = support.shape
    y, x = np.indices((h, w))
    xy = np.column_stack((x.ravel(), y.ravel())) * spacing + origin
    vectors = features.reshape(features.shape[0], -1).T
    lengths = np.linalg.norm(vectors, axis=1)
    valid = (support.ravel() >= min_support) & np.isfinite(lengths) & (lengths > 0)
    vectors = np.divide(vectors, lengths[:, None], out=np.zeros_like(vectors), where=valid[:, None])
    return ImageGrid(axis, xy, vectors, valid, (h, w), origin, spacing)


def _nearest(source, target):
    """Find cosine maxima in blocks without storing the full pairwise matrix."""
    ids = np.flatnonzero(source.valid)
    candidates = np.flatnonzero(target.valid)
    match = np.full(len(source.xy), -1, dtype=np.int64)
    if not candidates.size:
        return match
    vectors = target.features[candidates].T
    for start in range(0, len(ids), 256):
        rows = ids[start : start + 256]
        match[rows] = candidates[(source.features[rows] @ vectors).argmax(axis=1)]
    return match


class DMC:
    """Match two flanks once. The physical gap and length scale use the same axis units."""

    def __init__(self, left, right, *, physical_gap, length_scale, max_shift_um):
        if not left.axis < right.axis or not np.isfinite([left.axis, right.axis]).all():
            raise ValueError("DMC requires ordered observations")
        scales = np.asarray([physical_gap, length_scale, max_shift_um])
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Expected a positive gap, length scale and displacement limit")
        self.left, self.right = left, right
        self.decay = physical_gap / length_scale
        self.limit = max_shift_um
        forward, reverse = _nearest(left, right), _nearest(right, left)
        rows = np.flatnonzero(forward >= 0)
        self.a = rows[reverse[forward[rows]] == rows]
        self.b = forward[self.a]
        cosine = (left.features[self.a] * right.features[self.b]).sum(axis=1)
        self.confidence = cosine.clip(0, 1)

    def correct(self, source_axis, target, source_xy, predicted_xy):
        """Translate all descendants of a matched source region by one clipped vector."""
        if not self.left.axis < target < self.right.axis:
            raise ValueError("DMC is defined only inside the matched interval")
        rho = (target - self.left.axis) / (self.right.axis - self.left.axis)
        if source_axis == self.left.axis:
            image, ids, distance = self.left, self.a, rho
        elif source_axis == self.right.axis:
            image, ids, distance = self.right, self.b, 1 - rho
        else:
            raise ValueError("Source must be one of the two matched observations")
        source_xy = np.asarray(source_xy, dtype=float)
        out = np.asarray(predicted_xy, dtype=float).copy()
        if out.shape != source_xy.shape or out.shape != (len(out), 2):
            raise ValueError("Expected one source XY per emitted cell")
        regions = image.assign(source_xy)
        valid = regions >= 0
        counts = np.bincount(regions[valid], minlength=len(image.xy))
        sums = np.zeros_like(image.xy)
        np.add.at(sums, regions[valid], out[valid])
        centers = sums[ids] / np.maximum(counts[ids, None], 1)
        ref = (1 - rho) * self.left.xy[self.a] + rho * self.right.xy[self.b]
        strength = -np.expm1(-distance * self.decay)
        delta = strength * self.confidence[:, None] * (ref - centers)
        norms = np.linalg.norm(delta, axis=1, keepdims=True)
        delta *= self.limit / np.maximum(norms, self.limit)
        shifts = np.zeros_like(image.xy)
        shifts[ids] = delta
        out[valid] += shifts[regions[valid]]
        return out
