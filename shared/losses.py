"""UOT candidates, bridge supervision, ITR and field optimization."""

import math

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .conditioning import sample_flow_condition
from .contrastive import project_pair
from .radius_graph import paired_patches
from .stochastic_bridge import bridge
from .uot import image_active, paired_cost, sample_pairs, solve


def clip_dynamics_gradients(optimizer, *, error_if_nonfinite=False):
    """Clip one global norm across active parameters of the dynamics optimizer."""
    params = (
        p
        for group in optimizer.param_groups
        for p in group["params"]
        if p.requires_grad and p.grad is not None
    )
    return torch.nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=error_if_nonfinite)


def field_training_loss(
    net,
    *,
    axis,
    start,
    end,
    state,
    patches,
    target,
    scale,
    sigma,
    focal,
    projections,
    mass_loss,
    image_condition=None,
):
    """Evaluate the bridge and auxiliary losses on the sampled molecular states."""
    condition = {} if image_condition is None else {"image_condition": image_condition}
    patch_velocity, _, patch_score = net(axis, state, **condition)
    # Flow and speed supervise only the focal XY and latent velocity, excluding patch metadata.
    velocity = patch_velocity[:, 0, :26]
    score = patch_score[:, 0]
    flow = ((velocity - target) * scale).square().sum(-1).mean()
    score_loss = (sigma[:, None] * score / scale + focal).square().mean()
    delta = end - start
    source, destination = patches
    initial_velocity = net(start, source, **condition)[0][:, 0]
    projected = ((source[:, 0, :26] + delta * initial_velocity[:, :26]) * scale) @ projections
    observed = (destination[:, 0, :26] * scale) @ projections
    endpoint = (projected.sort(0).values - observed.sort(0).values).square().mean()
    magnitude = (velocity * scale).square().sum(-1).mean()
    loss = flow + score_loss + 0.1 * endpoint + 0.01 * magnitude
    terms = dict(flow=flow, score=score_loss, endpoint=endpoint, speed=magnitude)
    if mass_loss is not None:
        loss = loss + 0.01 * mass_loss
        terms["mass_variation"] = mass_loss
    return loss, {name: float(value.detach()) for name, value in terms.items()}


def sample_interval(frames, rng, batch=64):
    """Draw local row IDs from one adjacent observed interval per update."""
    i = int(rng.integers(len(frames) - 1))
    left, right = frames[i : i + 2]

    def draw(frame):
        n = len(frame.state)
        return rng.choice(n, batch, replace=n < batch)

    return left, right, draw(left), draw(right), float(rng.uniform(0.02, 0.98))


def candidate_plan(net, left, right, rows_a, rows_b, step, settings, task):
    """Use all candidates for UOT before sampling dynamics pairs."""
    pairing = settings["pairing"]

    def project(frame, rows):
        if frame.image is None:
            return (
                frame.state.new_zeros((len(rows), 24)),
                torch.zeros(len(rows), dtype=torch.bool, device=frame.state.device),
            )
        return project_pair(net.image_molecule, frame.image[rows], frame.valid[rows])

    images = project(left, rows_a), project(right, rows_b)
    a, b = left.state[rows_a], right.state[rows_b]
    cost = paired_cost(
        a,
        b,
        settings[task]["ot"],
        images if image_active(step) else None,
        image_weight=pairing["image_weight"],
        cell_types=(left.labels[rows_a], right.labels[rows_b]),
    )
    plan = solve([cost], epsilon=pairing["epsilon"], tau=pairing["tau"], device=a.device)[0]
    return plan, images


def projection_matrix(device):
    rng = torch.Generator(device=device).manual_seed(42)
    directions = torch.randn(26, 64, device=device, generator=rng)
    return directions / directions.norm(dim=0)


def bridge_loss(
    net,
    left,
    right,
    rows_a,
    rows_b,
    step,
    fraction,
    settings,
    projections,
    plan,
    images,
    mass_loss=None,
):
    ia, ib = sample_pairs(plan, left.state)
    source, destination = paired_patches(
        left.graph,
        right.graph,
        rows_a[ia.cpu().numpy()],
        rows_b[ib.cpu().numpy()],
        left.state,
        right.state,
        left.metric,
        right.metric,
    )
    condition, _ = sample_flow_condition(
        images, (ia, ib), step, settings["flow_conditioning"]["image_dropout"]
    )
    delta = right.axis - left.axis
    scale = source.new_tensor([2**-0.5] * 2 + [24**-0.5] * 24)
    state, target, sigma, focal = bridge(
        source,
        destination,
        step,
        fraction,
        delta,
        scale,
        settings["generation_sde"]["bridge_sigma"],
    )
    return field_training_loss(
        net,
        axis=left.axis + fraction * delta,
        start=left.axis,
        end=right.axis,
        state=state,
        patches=(source, destination),
        target=target,
        scale=scale,
        sigma=sigma,
        focal=focal,
        projections=projections,
        mass_loss=mass_loss,
        image_condition=condition,
    )


def itr_loss(net, left, right, rows, *, temporal):
    """Integrate same-type planar velocity differences on the unscaled field."""
    neighbors = left.itr_pairs[rows]
    valid = neighbors >= 0
    counts = valid.sum(1)
    eligible = counts > 0
    if not eligible.any():
        return next(net.parameters()).sum() * 0
    width = neighbors.shape[1]
    anchors = np.repeat(rows, width)[valid.ravel()]
    targets = neighbors[valid]
    weights = np.repeat(1 / np.maximum(counts, 1) / eligible.sum(), width)[valid.ravel()]
    unique = np.unique(np.r_[rows if temporal else anchors, targets])
    device = left.state.device
    ai = torch.as_tensor(np.searchsorted(unique, anchors), device=device)
    ti = torch.as_tensor(np.searchsorted(unique, targets), device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    x = left.patches(unique)
    delta = right.axis - left.axis
    steps = max(1, math.ceil(delta / 0.025))
    h = delta / steps
    loss = x.new_zeros(())
    for k in range(steps):

        def advance(y, t=left.axis + k * h):
            v0 = net(t, y)[0]
            v = net(t + h / 2, y + h * v0 / 2)[0]
            if not temporal:
                return y + h * v, h * (
                    (v[ai, 0, :2] - v[ti, 0, :2]).square().sum(1) * weights
                ).sum()
            penalty = ((v[ai, 0, :2] - v[ti, 0, :2]).square().sum(1) * weights).sum()
            return y + h * v, h * penalty

        x, penalty = checkpoint(advance, x, use_reentrant=False)
        loss = loss + penalty
    return loss


def update_field(loss, net, optimizer, ema, *, temporal):
    """Apply one dynamics update and the task-specific moving average."""
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite dynamics loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    clip_dynamics_gradients(optimizer, error_if_nonfinite=temporal)
    optimizer.step()
    with torch.no_grad():
        for p, q in zip(ema.parameters(), net.parameters()):
            if temporal or q.requires_grad:
                p.lerp_(q, 0.005)
