"""Bidirectional depth counts, temporal marginal supervision and particle allocation."""

import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .sde import step_size


def _mass_error(net, source, destination, rows, config, *, coupled):
    """Integrate unit masses over signed midpoint steps on every candidate trajectory."""
    state = source.patches(rows)
    start = source.axis
    steps, h = step_size(start, destination.axis, config["max_ds"])
    if not steps or not len(rows):
        raise ValueError("Mass supervision needs distinct observations and nonempty candidates")
    beta = config["spatial_velocity_multiplier"]
    log_mass = state.new_zeros(len(rows), dtype=torch.float64)

    def advance(x, t):
        velocity = net.transport(t, x, beta, with_mass=False)[0]
        mid = x + (h / 2) * velocity
        if not coupled:
            mid = mid.detach()
        velocity, rate, _ = net.transport(t + h / 2, mid, beta)
        return x + h * velocity, rate[:, 0, 0]

    for k in range(steps):
        state, rate = checkpoint(advance, state, start + k * h, use_reentrant=False)
        if not coupled:
            state = state.detach()
        log_mass = log_mass + h * rate.double()
    predicted = torch.logsumexp(log_mass, dim=0) - math.log(len(rows))
    observed = math.log(len(destination.state) / len(source.state))
    return predicted - observed, log_mass


def depth_mass_loss(net, left, right, rows_a, rows_b, config):
    """The two independent count constraints also supervise the velocity trajectories."""
    forward, _ = _mass_error(net, left, right, rows_a, config, coupled=True)
    reverse, _ = _mass_error(net, right, left, rows_b, config, coupled=True)
    loss = (forward.square() + reverse.square()) / (2 * (right.axis - left.axis) ** 2)
    return loss.to(left.state.dtype)


def temporal_mass_loss(net, left, right, rows, plan, uniform_mix, config):
    """Keep temporal kinematics fixed for the mass objective. Row support is a proxy."""
    error, log_mass = _mass_error(net, left, right, rows, config, coupled=False)
    support = torch.as_tensor(plan.sum(axis=1), device=log_mass.device, dtype=log_mass.dtype)
    support = support / support.sum()
    q = (1 - uniform_mix) * support + uniform_mix / len(rows)
    relative = F.kl_div(log_mass.log_softmax(dim=0), q, reduction="sum")
    loss = (error.square() + relative) / (right.axis - left.axis) ** 2
    return loss.to(left.state.dtype)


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
