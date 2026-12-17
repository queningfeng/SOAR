"""The temporal field and molecular codec."""

import torch

from shared.dynamics import PatchField
from shared.molecular_encoder import ModuleCodec
from shared.radius_graph import DEFAULT_RADIUS_UM


class TemporalField(PatchField):
    def __init__(self, radius=DEFAULT_RADIUS_UM):
        super().__init__(temporal=True, image_width=384, radius=radius)


class TemporalCodec(ModuleCodec):
    def __init__(self, types, assignment):
        super().__init__(2000, types, assignment, temporal=True)


def scaled_field(net, axis, state, config):
    velocity, mass_rate, score = net(axis, state)
    scaled = torch.cat(
        (
            velocity[..., :2] * config["spatial_velocity_multiplier"],
            velocity[..., 2:] * config["expression_velocity_multiplier"],
        ),
        dim=-1,
    )
    return scaled, mass_rate, score
