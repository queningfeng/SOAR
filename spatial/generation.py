"""Uniform bilateral sampling and SDE reconstruction in a common crop frame."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse

from shared.radius_graph import Observation
from shared.sde import ScoreDiffusion, integrate_particles

from .decoder import decode


@dataclass
class Slice:
    key: int
    cells: Observation
    expression: sparse.csr_matrix

    @property
    def xy_um(self):
        return self.cells.graph.xy


def quotas(rho, left, right):
    expected = [(1 - rho) * left, rho * right]
    count = round(sum(expected))
    n_left = min(left, max(count - right, round(expected[0])))
    return n_left, count - n_left


@torch.no_grad()
def generate(
    net,
    codec,
    left,
    right,
    target,
    knots,
    stats,
    settings,
    config,
    *,
    correction=None,
):
    """Return the two sides in left-to-right order. DMC acts on each side before pooling."""
    if not left.cells.axis <= target <= right.cells.axis or left.cells.axis >= right.cells.axis:
        raise ValueError("The target must lie between ordered observations")
    if correction is not None and (correction.left.axis, correction.right.axis) != (
        left.cells.axis,
        right.cells.axis,
    ):
        raise ValueError("Use only the two flanking observation images")

    def field(axis, patch):
        return net.transport(axis, patch, config["spatial_velocity_multiplier"], with_mass=False)

    rho = (target - left.cells.axis) / (right.cells.axis - left.cells.axis)
    counts = quotas(rho, len(left.cells.state), len(right.cells.state))
    seed = config["generation_seed"]
    rng = np.random.default_rng(seed)
    diffusion = ScoreDiffusion(
        tuple(knots),
        settings["generation_sde"]["bridge_sigma"],
        torch.Generator(device=left.cells.state.device).manual_seed(seed),
    )
    chunk = config["chunk"]
    direct, residual, labels, xy, rows, sources = [], [], [], [], [], []
    for section, count in zip((left, right), counts):
        if not count:
            continue
        frame = section.cells
        pool = np.arange(len(frame.state))
        ids = pool if count == len(pool) else rng.choice(pool, count, replace=False)
        rows.append(ids)
        sources.append(np.full(count, section.key))
        coordinates = []
        for start in range(0, count, chunk):
            selected = ids[start : start + chunk]
            end, _ = integrate_particles(
                field,
                frame.patches,
                selected,
                frame.axis,
                target,
                config["max_ds"],
                chunk,
                diffusion=diffusion,
                accumulate_mass=False,
            )
            x, y, types = decode(
                codec, frame.state[selected], end, section.expression[selected].toarray(), stats
            )
            direct.append(sparse.csr_matrix(x))
            residual.append(sparse.csr_matrix(y))
            labels.append(types)
            displacement = (end[:, :2] - frame.state[selected, :2]).cpu().numpy()
            coordinates.append(section.xy_um[selected] + displacement @ frame.metric)
        positions = np.concatenate(coordinates)
        if correction is not None and 0 < rho < 1:
            positions = correction.correct(frame.axis, target, section.xy_um[ids], positions)
        xy.append(positions)
    return dict(
        xy_um=np.concatenate(xy),
        direct=sparse.vstack(direct, format="csr"),
        anchor_residual=sparse.vstack(residual, format="csr"),
        cell_type=np.concatenate(labels),
        source=np.concatenate(sources),
        rows=np.concatenate(rows),
    )
