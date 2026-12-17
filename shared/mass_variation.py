"""Temporal log-mass supervision and low-variance residual allocation."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from .sde import midpoint_steps


def mass_variation_loss(field, focal_rate, source, marginal, start, end, counts, settings, max_ds):
    """Supervise a signed log-mass trajectory with fixed kinematics for the mass loss."""
    delta = end - start
    with torch.no_grad():
        midpoints = [
            (focal.clone(), time, h)
            for _, focal, _, time, h in midpoint_steps(field, source, start, end, max_ds)
        ]
    log_mass = sum(h * focal_rate(time, focal).double() for focal, time, h in midpoints)
    log_count_ratio = torch.logsumexp(log_mass, dim=0) - math.log(len(log_mass))
    observed_log_ratio = math.log(counts[1] / counts[0])
    count_loss = ((log_count_ratio - observed_log_ratio) / delta).square()
    support = torch.as_tensor(marginal, device=log_mass.device, dtype=log_mass.dtype)
    support = support / support.sum()
    # Temper matching support toward uniform mass. It is sensitive to match cost and KL slack.
    relative = support.lerp(torch.full_like(support, 1 / len(support)), settings["uniform_mix"])
    relative_loss = F.kl_div(log_mass.log_softmax(dim=0), relative, reduction="sum") / delta**2
    loss = settings["relative_weight"] * relative_loss + settings["count_weight"] * count_loss
    return loss.to(source.dtype)


def residual_resampling(weights, count, rng):
    """Allocate the integer part, then systematically sample the fractional remainder."""
    if count == 0:
        return np.zeros(len(weights), dtype=np.intp)
    expected = count * (weights / weights.sum())
    allocated = np.floor(expected).astype(np.intp)
    remaining = count - int(allocated.sum())
    if remaining:
        residual = expected - allocated
        cumulative = np.cumsum(residual)
        positions = ((np.arange(remaining) + rng.random()) / remaining) * cumulative[-1]
        positions = np.minimum(positions, np.nextafter(cumulative[-1], 0.0))
        np.add.at(allocated, np.searchsorted(cumulative, positions, side="right"), 1)
    return allocated
