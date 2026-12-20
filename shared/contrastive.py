"""Fit a frozen image-to-molecule projection on observed cells only."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def projector(features):
    return nn.Sequential(nn.LayerNorm(features), nn.Linear(features, 24))


def fit_image_projection(model, sections, sample, settings):
    """Align same-cell image and molecular features, then freeze the projection."""
    contrastive = settings["contrastive"]
    rng = np.random.default_rng(42)
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=contrastive["lr"])
    updates = contrastive["steps"]
    completed = 0
    for attempt in range(updates * 10):
        features, valid, latent, locations, footprint = sample(
            sections[attempt % len(sections)], rng, contrastive["batch"]
        )
        features, latent, locations = (x[valid].detach() for x in (features, latent, locations))
        if len(features) < 2:
            continue
        separate = ((locations[:, None] - locations[None, :]).abs() >= footprint).any(-1)
        anchors = separate.any(-1)
        if not anchors.any():
            continue
        matches = torch.arange(len(features), device=features.device)
        permitted = separate | torch.eye(len(features), dtype=torch.bool, device=features.device)
        image = F.normalize(model(features), dim=-1)
        target = F.normalize(latent, dim=-1)
        logits = image @ target.T / contrastive["temperature"]
        loss = F.cross_entropy(
            logits.masked_fill(~permitted, -torch.inf)[anchors], matches[anchors]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        completed += 1
        if completed == updates:
            break
    else:
        raise RuntimeError("Insufficient valid non-overlapping image–molecule pairs")

    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def project_pair(model, features, valid):
    return F.normalize(model(features), dim=-1), valid
