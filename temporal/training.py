"""Temporal supervision on adjacent training observations."""

from shared.losses import bridge_loss, candidate_plan, itr_loss, objective
from shared.mass_variation import temporal_mass_loss


def training_loss(
    net, left, right, rows_a, rows_b, step, fraction, settings, config, itr_weight=None
):
    if right.axis <= left.axis:
        raise ValueError("Training observations must be ordered")
    plan, images = candidate_plan(net, left, right, rows_a, rows_b, step, settings, "temporal")
    mass = temporal_mass_loss(
        net, left, right, rows_a, plan, settings["mass_variation"]["uniform_mix"], config
    )
    flow, score = bridge_loss(
        net, left, right, rows_a, rows_b, step, fraction, settings, plan, images
    )
    itr = itr_loss(net, left, right, rows_a, config["max_ds"])
    return objective(net, flow, score, itr, mass, settings["loss"], itr_weight)
