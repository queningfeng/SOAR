"""DMME codec. The temporal task adds a two-channel domain code."""

import torch
from torch import nn
from torch.nn import functional as F


class ModuleCodec(nn.Module):
    def __init__(self, features, types, assignment, *, temporal):
        super().__init__()
        if features != 2000 or len(assignment) != features:
            raise ValueError("Expected one group index per feature in the 2,000-channel panel")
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

    def encode(self, x, mask):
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
