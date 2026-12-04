"""Clean executed prefixes for flow matching; unknown suffix alone contributes loss."""
import torch


def apply_rtc_prefix(actions, noise, times, prefix_lengths):
    horizon = actions.shape[1]
    prefix = torch.arange(horizon, device=actions.device)[None, :] < prefix_lengths[:, None]
    step_times = torch.where(prefix, torch.ones_like(times[:, None]), times[:, None])
    noisy = (1-step_times[..., None])*noise + step_times[..., None]*actions
    return noisy, step_times, (~prefix)[..., None]


def pack_inference_prefix(actions, lengths, shape, device, dtype):
    """Validate normalized prefixes and expand short chunks into the fixed horizon."""
    batch, horizon, width = shape
    lengths = torch.as_tensor(lengths, device=device)
    if lengths.ndim == 0:
        lengths = lengths.expand(batch)
    if lengths.shape != (batch,) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("RTC prefix lengths must be integers, with one length per batch member.")
    if torch.any((lengths < 0) | (lengths >= horizon)):
        raise ValueError("RTC prefix length must be in [0, action_horizon).")

    prefix = torch.arange(horizon, device=device)[None, :] < lengths[:, None]
    values = torch.zeros(shape, dtype=dtype, device=device)
    if actions is None:
        if torch.any(lengths):
            raise ValueError("RTC prefix actions are required for nonzero prefix lengths.")
    else:
        actions = torch.as_tensor(actions, device=device, dtype=dtype)
        if (actions.ndim != 3 or actions.shape[0] != batch or actions.shape[2] != width
                or actions.shape[1] > horizon or torch.any(lengths > actions.shape[1])):
            raise ValueError("RTC prefix actions must cover each requested prefix.")
        values[:, :actions.shape[1]].copy_(actions)
    return values, prefix
