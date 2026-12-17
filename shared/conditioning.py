"""Focal image conditioning inside the two velocity networks."""

import torch
from torch import nn


class AdaLNZeroVelocity(nn.Module):
    """Modulate the focal cell's velocity hidden state using its source image."""

    def __init__(self, width):
        super().__init__()
        self.affine = nn.Linear(24, 2 * width)
        self.gate = nn.Linear(24, width)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, hidden, image, active):
        patches = hidden.reshape(len(image), -1, hidden.shape[-1])
        focal = patches[:, 0]
        image = torch.where(active[:, None], image, torch.zeros_like(image))
        scale, shift = self.affine(image).chunk(2, dim=-1)
        normalized = torch.nn.functional.layer_norm(focal, (focal.shape[-1],))
        residual = self.gate(image) * (scale * normalized + shift)
        focal = torch.where(active[:, None], focal + residual, focal)
        return torch.cat((focal[:, None], patches[:, 1:]), dim=1).reshape_as(hidden)


@torch.no_grad()
def sample_flow_condition(image_pairs, indices, step, dropout):
    """Keep source image conditions independently on eligible sampled pairs."""
    (source_image, source_valid), (_, target_valid) = image_pairs
    source, target = indices
    valid = source_valid[source].bool() & target_valid[target].bool()
    generator = torch.Generator(device=source_image.device).manual_seed(109000 + step)
    active = valid & (
        torch.rand(len(source), device=source_image.device, generator=generator) >= dropout
    )
    count = int(active.sum())
    return ((source_image[source], active) if count else None), count
