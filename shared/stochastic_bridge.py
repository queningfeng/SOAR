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
    The velocity uses the logarithmic derivative of the standard deviation.
    """
    dimension = 26
    source, metadata = left.split((dimension, 5), dim=-1)
    destination = right.narrow(-1, 0, dimension)
    focal_noise, draws = _patch_noise(source, step)
    u = source.new_full((source.size(0),), float(fraction))
    remaining = 1.0 - u
    deviation = (u * remaining).sqrt() * sigma

    start = scale * source
    finish = scale * destination
    mean = finish * u[:, None, None] + start * remaining[:, None, None]
    sample = mean + draws * deviation[:, None, None]

    # Only the first member of each patch contributes a velocity target.
    residual = sample[:, 0] - mean[:, 0]
    log_slope = (1.0 - 2.0 * u) / ((2.0 * u) * remaining + 1.0e-8)
    derivative = residual * log_slope[:, None] + finish[:, 0] - start[:, 0]
    target = derivative / (duration * scale)
    patch = torch.cat([sample / scale, metadata], dim=2)
    return patch, target, deviation, focal_noise
