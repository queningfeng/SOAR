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


def dynamics_optimizer(net, settings):
    options = settings["training"]
    return torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad),
        lr=options["learning_rate"],
        weight_decay=options["weight_decay"],
    )


def field_training_loss(net, axis, state, target, scale, sigma, focal, image_condition=None):
    """Only the center's joint state contributes to flow and score matching."""
    velocity, _, score = net(axis, state, image_condition=image_condition, with_mass=False)
    flow = ((velocity[:, 0, :26] - target) * scale).square().sum(-1).mean()
    score_loss = (sigma[:, None] * score[:, 0] / scale + focal).square().mean()
    return flow, score_loss


def sample_interval(frames, rng, batch=64):
    """Draw local row IDs from one adjacent observed interval per update."""
    i = int(rng.integers(len(frames) - 1))
    left, right = frames[i : i + 2]

    def draw(frame):
        n = len(frame.state)
        return rng.choice(n, batch, replace=n < batch)

    rows_a, rows_b = draw(left), draw(right)
    fraction = float(rng.random())
    while fraction == 0:
        fraction = float(rng.random())
    return left, right, rows_a, rows_b, fraction


def training_batches(frames, rng, settings):
    """Yield the adjacent observations, candidates, step and shared bridge fraction."""
    options = settings["training"]
    for step in range(1, options["steps"] + 1):
        a, b, ia, ib, rho = sample_interval(frames, rng, options["candidates_per_section"])
        yield a, b, ia, ib, step, rho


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


def bridge_loss(
    net,
    left,
    right,
    rows_a,
    rows_b,
    step,
    fraction,
    settings,
    plan,
    images,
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
        net, left.axis + fraction * delta, state, target, scale, sigma, focal, condition
    )


def itr_loss(net, left, right, rows, max_ds):
    """Equally weight anchors with at least one same-type, molecularly similar neighbor."""
    if left.itr_pairs is None:
        left.build_itr_pairs()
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
    unique = np.unique(np.r_[anchors, targets])
    device = left.state.device
    ai = torch.as_tensor(np.searchsorted(unique, anchors), device=device)
    ti = torch.as_tensor(np.searchsorted(unique, targets), device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    x = left.patches(unique)
    delta = right.axis - left.axis
    steps = max(1, math.ceil(delta / max_ds))
    h = delta / steps
    loss = x.new_zeros(())
    for k in range(steps):

        def advance(y, t=left.axis + k * h):
            v0 = net(t, y, with_mass=False)[0]
            v = net(t + h / 2, y + h * v0 / 2, with_mass=False)[0]
            penalty = ((v[ai, 0, :2] - v[ti, 0, :2]).square().sum(1) * weights).sum()
            return y + h * v, h * penalty

        x, penalty = checkpoint(advance, x, use_reentrant=False)
        loss = loss + penalty
    return loss


def objective(net, flow, score, itr, mass, weights, itr_weight):
    """Reuse a supplied ITR coefficient or calibrate it on the first informative batch."""
    main = flow + weights["score"] * score + weights["mass"] * mass
    if itr_weight is None:
        params = [p for p in net.parameters() if p.requires_grad]

        def norm(loss):
            grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            return math.sqrt(sum(float(g.detach().square().sum()) for g in grads if g is not None))

        base, reg = norm(main), norm(itr)
        if base <= 0 or reg <= 1e-12:
            raise ValueError("Calibrate ITR on a batch with eligible pairs and nonzero gradients")
        itr_weight = weights["itr_gradient_ratio"] * base / reg
    if not math.isfinite(itr_weight):
        raise ValueError("Nonfinite ITR coefficient")
    terms = dict(flow=flow, score=score, itr=itr, mass_variation=mass)
    metrics = {name: float(value.detach()) for name, value in terms.items()}
    metrics["itr_weight"] = itr_weight
    return main + itr_weight * itr, metrics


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
