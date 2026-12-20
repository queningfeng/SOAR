"""Generate one population from a single observed source, including forecast queries."""

import math

import numpy as np
import torch
from scipy import sparse

from shared.mass_variation import residual_resampling
from shared.sde import ScoreDiffusion, integrate_particles

from .decoder import decode


@torch.no_grad()
def generate(net, codec, source, target, knots, stats, settings, config, *, correction=None):
    """Start at the preceding fitted observation. Only interpolation uses a right image."""
    knots = tuple(knots)
    diffusion = ScoreDiffusion(
        knots,
        settings["generation_sde"]["bridge_sigma"],
        torch.Generator(device=source.state.device).manual_seed(config["generation_seed"]),
    )
    if not np.isfinite(target) or target <= knots[0]:
        raise ValueError("Temporal queries must follow the first observation")
    index = int(np.searchsorted(knots, target, side="left"))
    if source.axis != knots[index - 1]:
        raise ValueError("Use the immediately preceding observation as the source")
    if index == len(knots) or target == knots[index]:
        correction = None
    elif correction is not None and (correction.left.axis, correction.right.axis) != (
        source.axis,
        knots[index],
    ):
        raise ValueError("Use images from the observations bracketing the query")
    rng = np.random.default_rng(config["generation_seed"])
    chunk = config["chunk"]
    mass = settings["mass_variation"]

    def field(axis, patches):
        return net.transport(axis, patches, config["spatial_velocity_multiplier"])

    def integrate(rows, offsets=None):
        return integrate_particles(
            field,
            source.patches,
            rows,
            source.axis,
            target,
            config["max_ds"],
            chunk,
            offsets=offsets,
            diffusion=diffusion,
        )

    endpoints, log_mass = integrate(np.arange(len(source.state)))
    weights = np.exp(log_mass)
    total = float(weights.sum())
    if not math.isfinite(total) or total > np.iinfo(np.intp).max:
        raise ValueError("Invalid predicted population mass")
    counts = residual_resampling(weights, round(total), rng)
    rows = np.repeat(np.arange(len(counts)), counts)
    multiple = counts[rows] > 1
    state = endpoints[torch.as_tensor(rows, device=endpoints.device)]
    particle_log_mass = log_mass[rows]
    if multiple.any():
        # Every particle from a multiply selected parent receives its own initial perturbation.
        scale = np.array(
            [mass["spatial_perturbation_std"]] * 2 + [mass["latent_perturbation_std"]] * 24,
            dtype=np.float32,
        )
        offsets = rng.standard_normal((int(multiple.sum()), 26), dtype=np.float32) * scale
        trajectories, updated = integrate(rows[multiple], offsets)
        state[torch.as_tensor(multiple, device=state.device)] = trajectories
        particle_log_mass[multiple] = updated
    if correction is not None and len(rows):
        # Convert physical corrections back into the standardized state before export.
        origins = source.graph.xy[rows]
        parents = torch.as_tensor(rows, device=state.device)
        delta = (state[:, :2] - source.state[parents, :2]).cpu().numpy()
        xy_um = origins + delta @ source.metric
        corrected = correction.correct(source.axis, target, origins, xy_um)
        shift = np.linalg.solve(np.asarray(source.metric).T, (corrected - xy_um).T).T
        state[:, :2] += state.new_tensor(shift)
    expressions, labels = [], []
    for start in range(0, len(rows), chunk):
        values, types = decode(codec, state[start : start + chunk], stats)
        expressions.append(sparse.csr_matrix(values))
        labels.append(types)
    xy = state[:, :2] * state.new_tensor(stats["position_std"]) + state.new_tensor(
        stats["position_mean"]
    )
    return dict(
        xy=xy.cpu().numpy(),
        state=state,
        rows=rows,
        weight=weights,
        multiplicity=counts,
        particle_log_mass=particle_log_mass,
        expression=sparse.vstack(expressions, format="csr")
        if expressions
        else sparse.csr_matrix((0, codec.features), dtype=np.float32),
        cell_type=np.concatenate(labels) if labels else np.empty(0, dtype=np.intp),
    )
