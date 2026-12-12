"""Noise-space adaptation for the fixed four-step G1 sampler."""
import torch
from torch import nn


class NoisePolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.framework.qwenvl.vl_hidden_dim
        hidden = cfg.flowdagger.hidden_dim
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 50 * 114), nn.Unflatten(-1, (50, 114)))

    def forward(self, context, mask=None):
        # Compiled runtime uses one fixed prompt and no padding.
        with torch.autocast(context.device.type, enabled=False):
            if mask is None:
                pooled = context.mean(1, dtype=torch.float32)
            else:
                weights = mask.float().unsqueeze(-1)
                pooled = (context * weights).sum(1) / weights.sum(1)
            return self.net(pooled)

    @classmethod
    def load(cls, cfg, path, device):
        from safetensors.torch import load_file
        policy = cls(cfg)
        policy.load_state_dict(load_file(str(path)))
        return policy.to(device).eval().requires_grad_(False)


@torch.no_grad()
def invert(velocity, context, target, steps, iterations):
    """Invert x_next = x + dt * velocity(x) by solving for x at each left endpoint."""
    dt = 1.0 / len(steps)
    x = target.float()
    residuals = []
    for t in reversed(steps):
        endpoint = x
        for _ in range(iterations):
            previous = x
            x = endpoint - dt * velocity(x, context, t).float()
        residuals.append((x - previous).square().mean((1, 2)).sqrt())
    reconstructed = x
    for t in steps:
        reconstructed = reconstructed + dt * velocity(reconstructed, context, t).float()
    error = (reconstructed - target).square().mean((1, 2)).sqrt()
    return x, error, torch.stack(residuals, dim=1)
