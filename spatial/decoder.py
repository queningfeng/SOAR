"""Recover direct and source-residual expression on the observed feature scale."""

import numpy as np
import torch


@torch.no_grad()
def decode(codec, start, end, anchor, stats):
    mean = end.new_tensor(stats["latent_mean"])
    std = end.new_tensor(stats["latent_std"])
    decoded, logits = codec.decode(end[:, 2:] * std + mean)
    baseline, _ = codec.decode(start[:, 2:] * std + mean)
    values = decoded.cpu().numpy()
    direct = np.maximum(values * stats["expr_std"] + stats["expr_mean"], 0)
    residual = np.maximum(anchor + (values - baseline.cpu().numpy()) * stats["expr_std"], 0)
    return direct, residual, logits.argmax(-1).cpu().numpy()
