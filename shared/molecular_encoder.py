"""DMM codec. The temporal task adds a two-channel domain code."""

import torch
from torch import nn
from torch.nn import functional as F


class ModuleCodec(nn.Module):
    def __init__(self, features, types, assignment, *, temporal):
        super().__init__()
        if features < 1 or len(assignment) != features:
            raise ValueError("Expected one group per molecular channel")
        self.temporal = temporal
        self.features = features
        code = 2 if temporal else 0
        self.encoder = nn.Sequential(
            nn.Linear(features * 2 + code, 192),
            nn.SiLU(),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Linear(96, 24),
        )
        self.decoder = nn.Sequential(
            nn.Linear(24 + code, 96),
            nn.SiLU(),
            nn.Linear(96, 192),
            nn.SiLU(),
            nn.Linear(192, features + types),
        )
        assignment = torch.as_tensor(assignment, dtype=torch.long)
        ids = torch.unique(assignment)
        if assignment.ndim != 1 or not torch.equal(ids, torch.arange(len(ids), device=ids.device)):
            raise ValueError("Module indices must be contiguous and start at zero")
        self.register_buffer("assignment", assignment)
        self.groups = nn.ModuleList()
        for k in range(int(assignment.max()) + 1):
            idx = torch.where(assignment == k)[0]
            self.register_buffer("indices_" + str(k), idx)
            self.groups.append(nn.Sequential(nn.Linear(len(idx), 32), nn.SiLU(), nn.LayerNorm(32)))
        self.module_id = nn.Parameter(torch.randn(len(self.groups), 32) * 0.02)
        layer = nn.TransformerEncoderLayer(
            32, 4, 96, dropout=0.0, batch_first=True, norm_first=True
        )
        self.interaction = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.fusion = nn.Sequential(
            nn.Flatten(1), nn.Linear(32 * len(self.groups), 96), nn.SiLU(), nn.Linear(96, 24)
        )

    def _with_task(self, x):
        if not self.temporal:
            return x
        domain = torch.ones(len(x), device=x.device, dtype=torch.long)
        return torch.cat((x, F.one_hot(domain, 2).to(x)), -1)

    def encode(self, x, mask=None):
        if mask is None:
            mask = torch.ones_like(x)
        values = x * mask
        base = self.encoder(self._with_task(torch.cat([values, mask], -1)))
        tokens = torch.stack(
            [
                group(values[:, getattr(self, "indices_" + str(k))])
                for k, group in enumerate(self.groups)
            ],
            1,
        )
        return base + self.fusion(self.interaction(tokens + self.module_id))

    def decode(self, z):
        out = self.decoder(self._with_task(z))
        return out[..., : self.features], out[..., self.features :]

    def training_loss(self, x, labels, *, type_weight=0.15, latent_weight=1e-4):
        """Reconstruct standardized profiles and classify cells with known labels."""
        latent = self.encode(x)
        prediction, logits = self.decode(latent)
        labels = torch.as_tensor(labels, dtype=torch.long, device=x.device)
        known = labels >= 0
        loss = F.mse_loss(prediction, x) + latent_weight * latent.square().mean()
        if known.any():
            loss = loss + type_weight * F.cross_entropy(logits[known], labels[known])
        return loss

    def freeze(self):
        self.eval().requires_grad_(False)
        self.zero_grad(set_to_none=True)
        return self

    @torch.no_grad()
    def standardized_latent(self, x, stats):
        """Apply frozen training-set latent statistics to standardized profiles."""
        z = self.encode(x)
        mean = z.new_tensor(stats["latent_mean"])
        std = z.new_tensor(stats["latent_std"])
        if not (std > 0).all():
            raise ValueError("Latent standard deviations must be positive")
        return (z - mean) / std
