"""Same-plane radius patches and observation inputs."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

DEFAULT_RADIUS_UM = 50.0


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
    """All arrays use local row indices within this observation."""

    axis: float
    state: torch.Tensor
    graph: RadiusGraph
    metric: np.ndarray
    labels: np.ndarray | None = None
    itr_pairs: np.ndarray | None = None
    image: torch.Tensor | None = None
    valid: torch.Tensor | None = None

    def patches(self, rows):
        return self.graph.patches(self.state, rows, self.metric)
