"""Direct molecular and cell type prediction at the queried time."""

import numpy as np
import torch


@torch.no_grad()
def decode(codec, state, stats):
    latent = state[:, 2:] * state.new_tensor(stats["latent_std"]) + state.new_tensor(
        stats["latent_mean"]
    )
    values, logits = codec.decode(latent)
    expression = np.maximum(0, values.cpu().numpy() * stats["expr_std"] + stats["expr_mean"])
    return expression, logits.argmax(-1).cpu().numpy()
