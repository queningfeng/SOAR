"""Gaussian bridge in scaled joint coordinates for a batch of matched cell patches."""

import torch


def _patch_noise(prototype, step):
    """Separate the center draw from all draws whose size depends on graph degree."""
    count, width, channels = prototype.shape
    centers = torch.randn_like(prototype.select(1, 0))
    stream = torch.Generator(device=prototype.device)
    stream.manual_seed(97_000 + step)
    surroundings = torch.randn(
        (count, width - 1, channels),
        dtype=prototype.dtype,
        device=prototype.device,
        generator=stream,
    )
    return centers, torch.cat([centers.unsqueeze(1), surroundings], dim=1)


def bridge(left, right, step, fraction, duration, scale, sigma):
    """Return the patch, focal velocity target, per-cell noise scale and focal noise.

    In scaled coordinates the conditional variance is sigma² u (1-u).
    The target differentiates the bridge with respect to the observation axis.
    """
    dimension = 26
    source, metadata = left.split((dimension, 5), dim=-1)
    destination = right.narrow(-1, 0, dimension)
    focal_noise, draws = _patch_noise(source, step)
    if not 0 < fraction < 1 or duration <= 0:
        raise ValueError("Bridge sampling needs an interior fraction and increasing coordinates")
    u = float(fraction)
    width = (u * (1 - u)) ** 0.5
    deviation = source.new_full((len(source),), sigma * width)
    mean = (1 - u) * source + u * destination
    sample = mean + deviation[:, None, None] * draws / scale
    noise_rate = sigma * (1 - 2 * u) / (2 * width)
    target = (destination[:, 0] - source[:, 0] + noise_rate * focal_noise / scale) / duration
    patch = torch.cat([sample, metadata], dim=2)
    return patch, target, deviation, focal_noise
