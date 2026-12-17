"""Signed midpoint trajectories for mass supervision and score-guided generation."""

import math
from bisect import bisect_right
from dataclasses import dataclass

import torch


def step_size(start, end, max_ds):
    steps = math.ceil(abs(end - start) / max_ds)
    return steps, (end - start) / steps if steps else 0.0


def midpoint_steps(field, state, start, end, max_ds):
    steps, h = step_size(start, end, max_ds)
    for k in range(steps):
        time = start + k * h
        mid_time = time + h / 2
        first = field(time, state)[0]
        midpoint = state + (h / 2) * first
        velocity, rate, _ = field(mid_time, midpoint)
        state = state + h * velocity
        yield state, midpoint[:, 0, :26], rate[:, 0, 0], mid_time, h


@dataclass
class ScoreDiffusion:
    observed_axis: tuple[float, ...]
    bridge_sigma: float
    generator: torch.Generator

    def schedule(self, start, end, max_ds):
        knots = self.observed_axis
        cuts = [knot for knot in knots if min(start, end) < knot < max(start, end)]
        edges = [start, *sorted(cuts, reverse=end < start), end]
        for left, right in zip(edges, edges[1:]):
            steps, h = step_size(left, right, max_ds)
            interval = min(max(bisect_right(knots, (left + right) / 2) - 1, 0), len(knots) - 2)
            width = knots[interval + 1] - knots[interval]
            # Training uses the bridge fraction; scale diffusion to the global observation axis.
            amplitude = self.bridge_sigma / math.sqrt(width)
            for k in range(steps):
                yield left + k * h, h, amplitude


def sde_steps(field, state, schedule, generator):
    # The loss supervises score/scale in bridge coordinates, so the returned
    # score is already in the state coordinates used here.
    bridge_scale = state.new_tensor([2**-0.5] * 2 + [24**-0.5] * 24)
    for time, h, amplitude in schedule:
        mid_time = time + h / 2
        diffusion = amplitude / bridge_scale
        correction = (abs(h) / 2) * diffusion.square()
        root = state[:, 0, :26]
        increments = torch.randn(
            (2, *root.shape), device=state.device, dtype=state.dtype, generator=generator
        )
        increments *= math.sqrt(abs(h) / 2) * diffusion
        first_noise, second_noise = increments.unbind()

        velocity, _, score = field(time, state)
        midpoint = state + (h / 2) * velocity
        # In the marching direction the score term is positive in both
        # directions, while the signed step reverses the flow and the mass rate.
        midpoint[:, 0, :26] += (correction / 2) * score[:, 0] + first_noise
        velocity, mass_rate, score = field(mid_time, midpoint)
        state = state + h * velocity
        state[:, 0, :26] += correction * score[:, 0] + first_noise + second_noise
        yield state, midpoint[:, 0, :26], mass_rate[:, 0, 0], mid_time, h


@torch.no_grad()
def integrate_particles(
    field,
    patches,
    rows,
    start,
    end,
    max_ds,
    chunk,
    *,
    diffusion,
    offsets=None,
    accumulate_mass=True,
):
    states, weights = [], []
    schedule = tuple(diffusion.schedule(start, end, max_ds))
    for lo in range(0, len(rows), chunk):
        x = patches(rows[lo : lo + chunk])
        if offsets is not None:
            x[:, 0, :26] += x.new_tensor(offsets[lo : lo + chunk])
        log_mass = x.new_zeros(len(x), dtype=torch.float64)
        for updated, _, rate, _, h in sde_steps(field, x, schedule, diffusion.generator):
            x = updated
            if accumulate_mass:
                log_mass += h * rate.double()
        states.append(x[:, 0, :26].contiguous())
        weights.append(log_mass)
    state, log_mass = torch.cat(states), torch.cat(weights)
    if not torch.isfinite(state).all() or not torch.isfinite(log_mass).all():
        raise ValueError("Nonfinite joint state or log mass after particle integration")
    return state, log_mass.cpu().numpy()
