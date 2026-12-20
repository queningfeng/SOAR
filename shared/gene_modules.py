"""Dynamics-aware molecular modules (DMM) from training observations."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .radius_graph import normalize_axis


def build(genes, types, frames, task, *, modules=None):
    """Cluster channel rates on the normalized training axis. Frames store unscaled profiles."""
    if task not in ("spatial", "temporal"):
        raise ValueError("Unknown observation axis")
    width = len(genes)
    if modules is None:
        modules = 5 if width == 25 else 32
    if not 1 <= modules <= width:
        raise ValueError("Expected between one and G molecular modules")
    frames = sorted(frames, key=lambda f: f["axis"])
    axes = normalize_axis([frame["axis"] for frame in frames])
    rates = []
    previous = {}
    for k, frame in enumerate(frames):
        x = frame["expression"]
        labels = np.asarray(frame["labels"])
        if labels.ndim != 1 or x.shape != (len(labels), width):
            raise ValueError("Expected one label per row and a common molecular panel")
        present = np.unique(labels[labels >= 0])
        if np.any(present >= len(types)):
            raise ValueError("Unknown cell type index")
        current = {}
        for c in present:
            mean = np.asarray(x[labels == c].mean(axis=0, dtype=np.float64)).ravel()
            current[c] = mean
            if c in previous:
                rates.append((mean - previous[c]) / (axes[k] - axes[k - 1]))
        previous = current
    if not rates:
        raise ValueError("No cell type occurs in adjacent observations")
    changes = np.column_stack(rates)
    with threadpool_limits(limits=1):
        assignment = KMeans(n_clusters=modules, n_init=20, random_state=42).fit_predict(changes)
    if np.unique(assignment).size != modules:
        raise ValueError("Too few distinct molecular trajectories for the requested K")
    return dict(assignment=assignment, changes=changes)
