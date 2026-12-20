"""Same-plane radius patches and observation inputs."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

DEFAULT_RADIUS_UM = 50.0


def normalize_axis(observed, query=None):
    """Fit the unit interval to ordered training knots and optionally map a query."""
    values = np.asarray(observed, dtype=np.float64)
    if (
        values.ndim != 1
        or len(values) < 2
        or not np.isfinite(values).all()
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError("Supply strictly increasing training depths or times")
    x = values if query is None else np.asarray(query, dtype=np.float64)
    return (x - values[0]) / (values[-1] - values[0])


class RadiusGraph:
    def __init__(self, xy_um, radius=DEFAULT_RADIUS_UM):
        self.xy = np.asarray(xy_um, dtype=np.float64)
        self.radius = radius
        self.tree = cKDTree(self.xy)

    def neighbors(self, rows):
        result = []
        for root, candidates in zip(rows, self.tree.query_ball_point(self.xy[rows], self.radius)):
            indices = np.asarray(candidates, dtype=np.int64)
            indices = indices[indices != root]
            distances = np.square(self.xy[indices] - self.xy[root]).sum(1)
            result.append(indices[np.lexsort((indices, distances))])
        return result

    def patches(self, state, roots, metric, neighbors=None):
        roots = np.asarray(roots, dtype=np.int64)
        neighbors = self.neighbors(roots) if neighbors is None else neighbors
        width = max(map(len, neighbors))
        indices = np.broadcast_to(roots[:, None], (len(roots), width + 1)).copy()
        valid = np.zeros_like(indices, dtype=bool)
        valid[:, 0] = True
        for row, index in enumerate(neighbors):
            indices[row, 1 : len(index) + 1] = index
            valid[row, 1 : len(index) + 1] = True
        values = state[torch.as_tensor(indices, device=state.device)]
        mask = torch.as_tensor(valid, device=state.device, dtype=state.dtype)
        physical_metric = state.new_tensor(metric).reshape(1, 1, 4).expand(*mask.shape, 4)
        return torch.cat((values, mask[..., None], physical_metric), -1)


def paired_patches(
    left, right, left_rows, right_rows, left_state, right_state, left_metric, right_metric
):
    left_neighbors = left.neighbors(left_rows)
    right_neighbors = right.neighbors(right_rows)
    counts = [min(len(a), len(b)) for a, b in zip(left_neighbors, right_neighbors)]
    return (
        left.patches(
            left_state, left_rows, left_metric, [a[:n] for a, n in zip(left_neighbors, counts)]
        ),
        right.patches(
            right_state, right_rows, right_metric, [a[:n] for a, n in zip(right_neighbors, counts)]
        ),
    )


@dataclass
class Observation:
    """Aligned cells at one normalized axis value.

    graph.xy is physical XY in µm. A standardized planar displacement
    multiplied on the right by metric gives its displacement in that frame.
    """

    axis: float
    state: torch.Tensor
    graph: RadiusGraph
    metric: np.ndarray
    labels: np.ndarray | None = None
    itr_pairs: np.ndarray | None = None
    image: torch.Tensor | None = None
    valid: torch.Tensor | None = None

    def build_itr_pairs(self, limit=10):
        """Rank same-type physical neighbors by squared latent distance within this plane."""
        if self.labels is None or limit < 1:
            raise ValueError("ITR needs type labels and a positive neighbor limit")
        labels = np.asarray(self.labels)
        z = self.state[:, 2:26].detach().cpu().numpy()
        pairs = np.full((len(z), limit), -1, dtype=np.int64)
        for start in range(0, len(z), 1024):
            rows = np.arange(start, min(start + 1024, len(z)))
            for i, near in zip(rows, self.graph.neighbors(rows)):
                if labels[i] < 0:
                    continue
                same = near[labels[near] == labels[i]]
                distance = np.square(z[same] - z[i]).sum(axis=1)
                chosen = same[np.argsort(distance, kind="stable")[:limit]]
                pairs[i, : len(chosen)] = chosen
        self.itr_pairs = pairs
        return pairs

    def patches(self, rows):
        return self.graph.patches(self.state, rows, self.metric)
