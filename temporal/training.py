"""Temporal bridge, mass and ITR supervision."""

from shared.losses import bridge_loss, candidate_plan, itr_loss
from shared.mass_variation import mass_variation_loss

from .model import scaled_field


def training_loss(
    net, left, right, rows_a, rows_b, step, fraction, settings, config, projections, itr_weight
):
    plan, images = candidate_plan(net, left, right, rows_a, rows_b, step, settings, "temporal")

    def field(axis, patches):
        return scaled_field(net, axis, patches, config)

    def rate(axis, focal):
        return net.dynamics(axis, focal)[1]

    # All candidates contribute before the bridge samples any cell pairs.
    mass = mass_variation_loss(
        field,
        rate,
        left.patches(rows_a),
        plan.sum(axis=1),
        left.axis,
        right.axis,
        (len(left.state), len(right.state)),
        settings["mass_variation"],
        config["max_ds"],
    )
    main, terms = bridge_loss(
        net, left, right, rows_a, rows_b, step, fraction, settings, projections, plan, images, mass
    )
    extra = itr_loss(net, left, right, rows_a, temporal=True)
    terms.update(itr=float(extra.detach()), itr_weight=itr_weight)
    return main + itr_weight * extra, terms
