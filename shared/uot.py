"""Focal matching cost, KL-relaxed entropic transport and sampling for SOAR."""

import math

import numpy as np
import torch


def image_active(step):
    """The UOT image switch is sampled once per training step."""
    generator = np.random.default_rng(step + 42)
    return generator.random() >= 0.5


def _mean_squared_distance(first, second):
    return torch.cdist(first, second).square() / first.size(-1)


def _type_disagreement(cell_types, shape, device):
    if cell_types is None:
        raise ValueError("Type-weighted pairing needs labels for each observation")
    source, target = [torch.as_tensor(column, device=device) for column in cell_types]
    if source.shape != shape[:1] or target.shape != shape[1:]:
        raise ValueError("Label counts do not match the two sets of candidates")
    source = source.unsqueeze(1)
    return (source >= 0) & (target >= 0) & (source != target)


def endpoint_cost(a, b, *, weights, fused=None, cell_types=None):
    """Compute all pairwise costs. Unknown types carry no mismatch penalty."""
    left_xy, left_z = a.split([2, 24], dim=1)
    right_xy, right_z = b.split([2, 24], dim=1)
    location = _mean_squared_distance(left_xy, right_xy)
    profile = _mean_squared_distance(left_z, right_z)

    if fused is not None:
        (first, ok_first), (second, ok_second) = fused
        available = torch.logical_and(ok_first.unsqueeze(1), ok_second)
        profile = torch.where(available, _mean_squared_distance(first, second), profile)

    result = location * weights["position"] + profile * weights["expression"]
    penalty = weights.get("cell_type", 0.0)
    if penalty:
        unequal = _type_disagreement(cell_types, result.shape, result.device)
        result = result + unequal.to(result.dtype) * penalty
    return result.detach().to(dtype=torch.float64, device="cpu").numpy()


@torch.no_grad()
def paired_cost(a, b, weights, image_pairs, *, image_weight, cell_types=None):
    """Combine a latent and its aligned projection only where image support exists."""

    def mix(cells, observation):
        vector, support = observation
        support = support.bool()
        safe = vector.masked_fill(~support[:, None], 0)
        combined = torch.lerp(cells[:, 2:26], safe, image_weight)
        return combined, support

    features = None
    if image_pairs is not None:
        if not 0 <= image_weight <= 1:
            raise ValueError("Image weight must be a convex mixing coefficient")
        features = (mix(a, image_pairs[0]), mix(b, image_pairs[1]))
    return endpoint_cost(a, b, weights=weights, fused=features, cell_types=cell_types)


def _dual_update(cost, other, axis, temperature, multiplier):
    """Log-domain soft minimum under the opposite uniform reference measure."""
    logits = (other - cost) / temperature
    log_prior = -math.log(cost.size(axis))
    return torch.logsumexp(logits + log_prior, dim=axis, keepdim=True) * multiplier


def _relax(cost, potentials, temperature, tau):
    row, column = potentials
    factor = -(tau / (tau + temperature)) * temperature
    # Check the final sweep of each group of sixteen against its immediate predecessor.
    for sweep in range(1, 1001):
        next_row = _dual_update(cost, column, 2, temperature, factor)
        next_column = _dual_update(cost, next_row, 1, temperature, factor)
        if sweep % 16 == 0:
            change = torch.maximum(
                torch.amax(torch.abs(next_row - row)),
                torch.amax(torch.abs(next_column - column)),
            )
            if change.item() < 1e-12:
                return next_row, next_column
        row, column = next_row, next_column
    raise ArithmeticError(f"KL transport failed to converge at temperature {temperature}")


@torch.no_grad()
def solve(costs, *, epsilon=0.005, tau=0.1, device="cuda"):
    """Return unnormalized plans for equally sized batches of rectangular cost matrices.

    The reference coupling is the product of the two uniform measures.
    The same KL penalty acts on both marginals. Each stage warm-starts the next.
    """
    matrix = torch.as_tensor(np.stack(costs, axis=0), dtype=torch.float64, device=device)
    batch, rows, columns = matrix.shape
    potentials = (matrix.new_zeros(batch, rows, 1), matrix.new_zeros(batch, 1, columns))
    for temperature in (0.5, 0.1, 0.02, epsilon):
        potentials = _relax(matrix, potentials, temperature, tau)

    row, column = potentials
    log_density = (row + column - matrix) / epsilon
    plan = torch.exp(log_density - math.log(rows * columns))
    if not torch.isfinite(plan).all() or not (plan.sum(dim=(-2, -1)) > 0).all():
        raise ArithmeticError("Invalid mass in the transport plan")
    return plan.cpu().numpy()


def sample_pairs(plan, state):
    """Normalize only for sampling. The mass objective uses the original row sums."""
    n_source, n_target = plan.shape
    probabilities = np.ravel(plan / np.sum(plan), order="C")
    flat = torch.multinomial(state.new_tensor(probabilities), n_source, replacement=True)
    return flat // n_target, torch.remainder(flat, n_target)
