"""Cell and graph dynamics for spatial depth and biological time."""

import torch
from torch import nn

from .conditioning import AdaLNZeroVelocity
from .contrastive import projector

XY = 2
LATENT = 24
JOINT = XY + LATENT
FIELD_INPUT = JOINT + 1 + 2  # Observation axis and two task indicators.
WIDTH = 128


def _mlp(sizes, activation):
    """Use the last affine map as the unbounded prediction layer."""
    blocks = []
    for index, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        if index:
            blocks.append(activation())
        blocks.append(nn.Linear(n_in, n_out))
    return nn.Sequential(*blocks)


class CellField(nn.Module):
    """Map standardized cell states to velocity, log-mass derivative and score."""

    def __init__(self, temporal):
        super().__init__()
        domain_code = [0.0, 1.0] if temporal else [1.0, 0.0]
        self.register_buffer("task_code", torch.tensor(domain_code), persistent=False)
        hidden = (FIELD_INPUT, WIDTH, WIDTH, WIDTH)
        self.flows = nn.ModuleDict()
        for name, channels in (("xy", XY), ("latent", LATENT)):
            self.flows[name] = nn.ModuleDict(
                {
                    "hidden": nn.Sequential(_mlp(hidden, nn.Tanh), nn.Tanh()),
                    "readout": nn.Linear(WIDTH, channels),
                }
            )
        self.mass_rate = _mlp((*hidden, 1), nn.Tanh)
        self.spatial_image_condition = AdaLNZeroVelocity(WIDTH)
        self.gene_image_condition = AdaLNZeroVelocity(WIDTH)
        self.score = _mlp((FIELD_INPUT, WIDTH, WIDTH, JOINT), nn.SiLU)

    def forward(self, s, x, *, image_condition=None, with_mass=True):
        code = self.task_code.to(x).expand(x.size(0), -1)
        time = torch.full_like(x[:, :1], float(s))
        features = torch.cat([time, x, code], 1)

        # Apply focal modulation between the last nonlinearity and the readout.
        xy, latent = self.flows["xy"], self.flows["latent"]
        spatial_hidden = xy["hidden"](features)
        molecular_hidden = latent["hidden"](features)
        if image_condition is not None:
            image, enabled = image_condition
            spatial_hidden = self.spatial_image_condition(spatial_hidden, image, enabled)
            molecular_hidden = self.gene_image_condition(molecular_hidden, image, enabled)
        velocity = torch.cat(
            [xy["readout"](spatial_hidden), latent["readout"](molecular_hidden)], dim=1
        )

        rate = self.mass_rate(features).flatten() if with_mass else x.new_zeros(x.size(0))
        score_input = torch.cat([x, time, code], dim=1)
        return velocity, rate, self.score(score_input)


class GraphExpressionVelocity(nn.Module):
    """Aggregate unnormalized, distance-weighted edge messages at each patch center."""

    def __init__(self, radius):
        super().__init__()
        self.register_buffer("radius", torch.tensor(float(radius), dtype=torch.float32))
        edge_width = 2 * JOINT + 2  # Focal state, displacement, squared radius and axis.
        self.message = nn.Sequential(_mlp((edge_width, 32, 32), nn.SiLU), nn.SiLU())
        self.readout = nn.Linear(32, LATENT, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, state, axis, valid, metric):
        batch, width, _ = state.shape
        center = state.narrow(1, 0, 1)
        offsets = state.narrow(1, 1, width - 1) - center
        planar, molecular = offsets.split((XY, LATENT), dim=2)
        displacement = torch.bmm(planar, metric) / self.radius
        r2 = displacement.square().sum(dim=2, keepdim=True)
        kernel = (1.0 - r2).clamp_min(0).square()
        weights = kernel * valid[:, 1:].unsqueeze(2)
        edges = torch.cat(
            [
                center.expand(batch, width - 1, JOINT),
                displacement,
                molecular,
                r2,
                r2.new_full(r2.shape, float(axis)),
            ],
            dim=2,
        )
        aggregate = torch.sum(self.message(edges) * weights, dim=1)
        return self.readout(aggregate)


class PatchField(nn.Module):
    """Evolve every valid joint state and apply the graph residual to the center only."""

    def __init__(self, *, temporal, image_width, radius):
        super().__init__()
        self.dynamics = CellField(temporal)
        self.image_molecule = projector(image_width).requires_grad_(False)
        self.context = GraphExpressionVelocity(radius)

    def forward(self, axis, patch, *, image_condition=None, with_mass=True):
        cells, flags, transform = patch.split([JOINT, 1, 4], dim=-1)
        shape = cells.shape[:2]
        velocity, rate, score = self.dynamics(
            axis, cells.flatten(0, 1), image_condition=image_condition, with_mass=with_mass
        )
        velocity = velocity.unflatten(0, shape)
        metric = transform[:, 0].reshape(-1, XY, XY)
        update = self.context(cells, axis, flags.squeeze(-1), metric)
        focal_xy, focal_latent = velocity[:, 0].split((XY, LATENT), dim=-1)
        focal = torch.cat([focal_xy, focal_latent + update], dim=-1)
        motion = torch.cat([focal.unsqueeze(1), velocity[:, 1:]], dim=1)
        # The validity flag and local coordinate transform stay constant along the path.
        full_velocity = nn.functional.pad(motion, (0, 5))
        return full_velocity, rate.reshape(*shape, 1), score.unflatten(0, shape)

    def transport(self, axis, patch, beta, *, with_mass=True):
        """Scale planar velocity only for propagation and mass integration."""
        velocity, rate, score = self(axis, patch, with_mass=with_mass)
        scaled = torch.cat((velocity[..., :2] * beta, velocity[..., 2:]), dim=-1)
        return scaled, rate, score
