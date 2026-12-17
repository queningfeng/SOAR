"""Generation-only H&E patch tracking and spatial residual correction."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class ImageGrid:
    xy: np.ndarray
    features: np.ndarray
    valid: np.ndarray
    shape: tuple
    origin: np.ndarray
    spacing: np.ndarray

    def assign(self, xy):
        """Assign points to half-open, nonoverlapping patch rectangles."""
        col_row = np.floor((xy - self.origin) / self.spacing + 0.5).astype(np.int64)
        h, w = self.shape
        inside = ((col_row >= 0) & (col_row < [w, h])).all(axis=1)
        rows = np.full(len(xy), -1, dtype=np.int64)
        rows[inside] = col_row[inside, 1] * w + col_row[inside, 0]
        rows[inside & ~self.valid[rows]] = -1
        return rows


def grid(features, support, origin, spacing, min_support):
    h, w = support.shape
    y, x = np.indices((h, w))
    xy = np.stack((x.ravel(), y.ravel()), axis=-1) * spacing + origin
    vectors = features.reshape(features.shape[0], -1).T.astype(np.float32)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = (support.ravel() >= min_support) & np.isfinite(lengths) & (lengths > 0)
    vectors = np.divide(vectors, lengths[:, None], out=np.zeros_like(vectors), where=valid[:, None])
    return ImageGrid(xy, vectors, valid, (h, w), origin, spacing)


class SpatialCorrection:
    def __init__(self, images, depths, settings):
        self.images, self.depths = images, depths
        self.settings = settings
        self.axis = sorted(images, key=depths.__getitem__)
        self.links = {}
        for key in ("tau_um", "max_shift_um", "search_radius_um", "validation_decay_um"):
            if not np.isfinite(settings[key]) or settings[key] <= 0:
                raise ValueError(f"DMSC {key} must be finite and positive")
        for key in ("min_tissue_support", "min_similarity", "min_margin"):
            if not 0 <= settings[key] <= 1:
                raise ValueError(f"DMSC {key} must be in [0, 1]")
        growth = settings["search_growth_um_per_um"]
        count = settings["validation_images_per_side"]
        if not np.isfinite(growth) or growth < 0 or not isinstance(count, int) or count < 1:
            raise ValueError("Invalid DMSC search growth or validation image count")

    def _best(self, source, target, radius):
        match = np.full(len(source.xy), -1, dtype=int)
        similarity = np.zeros(len(match))
        valid = np.flatnonzero(target.valid)
        if not len(valid):
            return match, similarity
        rows = np.flatnonzero(source.valid)
        choices = cKDTree(target.xy[valid]).query_ball_point(source.xy[rows], radius)
        for row, options in zip(rows, choices):
            if not options:
                continue
            candidates = valid[options]
            scores = target.features[candidates] @ source.features[row]
            best = int(np.argmax(scores))
            score = float(scores[best])
            runner_up = np.partition(scores, -2)[-2] if len(scores) > 1 else -1.0
            if (
                score >= self.settings["min_similarity"]
                and score - runner_up > self.settings["min_margin"]
            ):
                match[row], similarity[row] = candidates[best], np.clip(score, 0, 1)
        return match, similarity

    def match(self, source, target):
        if (source, target) not in self.links:
            gap = abs(self.depths[source] - self.depths[target])
            radius = (
                self.settings["search_radius_um"] + self.settings["search_growth_um_per_um"] * gap
            )
            a, b = self.images[source], self.images[target]
            ab, sa = self._best(a, b, radius)
            ba, sb = self._best(b, a, radius)
            for key, forward, score, reverse, reverse_score in (
                ((source, target), ab, sa, ba, sb),
                ((target, source), ba, sb, ab, sa),
            ):
                rows = np.flatnonzero(forward >= 0)
                rows = rows[reverse[forward[rows]] == rows]
                indices, confidence = np.full_like(forward, -1), np.zeros_like(score)
                indices[rows] = forward[rows]
                confidence[rows] = np.minimum(score[rows], reverse_score[forward[rows]])
                self.links[key] = indices, confidence
        return self.links[source, target]

    def path(self, source, target):
        lo, hi = sorted((self.depths[source], self.depths[target]))
        frames = [s for s in self.axis if lo <= self.depths[s] <= hi]
        return frames if self.depths[source] < self.depths[target] else frames[::-1]

    def trace(self, anchor, frames):
        confidence = 1.0
        for left, right in zip(frames, frames[1:]):
            indices, scores = self.match(left, right)
            confidence = min(confidence, float(scores[anchor]))
            anchor = indices[anchor]
            if anchor < 0:
                return -1, 0.0
        return anchor, confidence

    def validate_target(self, target, anchor):
        index = self.axis.index(target)
        n = self.settings["validation_images_per_side"]
        sections = self.axis[max(0, index - n) : index] + self.axis[index + 1 : index + 1 + n]
        weight, support = 0.0, 0.0
        for section in sections:
            distance = abs(self.depths[section] - self.depths[target])
            w = float(np.exp(-distance / self.settings["validation_decay_um"]))
            _, scores = self.match(target, section)
            weight += w
            support += w * float(scores[anchor])
        return support / weight if weight else 0.0

    def correct(self, source, target, source_xy, predicted_xy):
        """Translate emitted cells by their region's confidence-weighted centroid residual."""
        original = np.asarray(predicted_xy, dtype=np.float64)
        source_xy = np.asarray(source_xy, dtype=np.float64)
        if original.shape != source_xy.shape or original.ndim != 2 or original.shape[1] != 2:
            raise ValueError("DMSC requires aligned source and generated XY rows")
        result = original.copy()
        if source not in self.images or target not in self.images or not len(original):
            return result
        distance = abs(self.depths[target] - self.depths[source])
        if distance == 0:
            return result
        strength = float(-np.expm1(-distance / self.settings["tau_um"]))
        regions = self.images[source].assign(source_xy)
        frames = self.path(source, target)
        for anchor in np.unique(regions[regions >= 0]):
            rows = np.flatnonzero(regions == anchor)
            match, track = self.trace(anchor, frames)
            if match < 0:
                continue
            local = self.validate_target(target, match)
            if local == 0:
                continue
            shift_he = self.images[target].xy[match] - self.images[source].xy[anchor]
            residual = (
                np.average(source_xy[rows], axis=0) + shift_he - np.average(original[rows], axis=0)
            )
            shift = (strength * (track * local)) * residual
            norm = np.linalg.norm(shift)
            limit = self.settings["max_shift_um"]
            if norm > limit:
                shift *= limit / norm
            result[rows] += shift
        return result
