"""Spatial bridge and ITR supervision with one initial gradient calibration."""

import math

import torch

from shared.losses import bridge_loss, candidate_plan, itr_loss


def training_loss(
    net, left, right, rows_a, rows_b, step, fraction, settings, config, projections, itr_weight=None
):
    plan, images = candidate_plan(net, left, right, rows_a, rows_b, step, settings, "spatial")
    main, terms = bridge_loss(
        net, left, right, rows_a, rows_b, step, fraction, settings, projections, plan, images
    )
    extra = itr_loss(net, left, right, rows_a[: config["itr_anchors"]], temporal=False)
    if itr_weight is None:
        # Reuse this bridge realization for the first update, then keep the coefficient fixed.
        params = [p for p in net.parameters() if p.requires_grad]

        def norm(loss):
            grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            return math.sqrt(sum(float(g.detach().square().sum()) for g in grads if g is not None))

        base, itr = norm(main), norm(extra)
        if base <= 0 or itr <= 1e-12:
            raise ValueError("The calibration batch must have nonzero field and ITR gradients")
        itr_weight = 0.1 * base / itr
        if not math.isfinite(itr_weight):
            raise ValueError("Nonfinite ITR coefficient")
    terms.update(itr=float(extra.detach()), itr_weight=itr_weight)
    return main + itr_weight * extra, terms
