"""Timestamped Pre-RoPE camera history for a prepared Runtime."""

from bisect import bisect_left, insort
from math import isfinite

import torch

from unifolm_wla.image_history import VIDEO_FPS


class SlidingWindowKVCache:
    """Keep the last history window of head frames for synchronized input streams."""

    def __init__(self, runtime):
        if not len(runtime.history_offsets) or runtime.prompt is None:
            raise ValueError("SlidingWindowKVCache requires a prepared image-history runtime.")
        self.runtime = runtime
        self.offsets_s = tuple(float(offset) / VIDEO_FPS for offset in runtime.history_offsets)
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self._times = []
        self._entries = {}
        self._latest_step = None
        self._version = self.runtime.cache_version
        self.runtime.core.hist_slot_valid.zero_()

    def _sync_version(self):
        if self._version != self.runtime.cache_version:
            self.reset()

    def _evict(self, timestamp_s, tolerance_s):
        end = bisect_left(self._times, timestamp_s - self.offsets_s[0] - tolerance_s)
        for old in self._times[:end]:
            del self._entries[old]
        del self._times[:end]

    def _remember(self, timestamp_s, keys, values):
        if timestamp_s not in self._entries:
            insort(self._times, timestamp_s)
        self._entries[timestamp_s] = (keys, values)

    def encode_head_kv_only(self, head_image):
        return self.runtime.encode_head_kv_only(head_image)

    def add_head(self, head_image, timestamp_s):
        """Backfill a real observation, reusing a stored exact timestamp when present."""
        self._sync_version()
        timestamp_s = float(timestamp_s)
        if not isfinite(timestamp_s):
            raise ValueError("A history frame requires a finite timestamp.")
        if timestamp_s not in self._entries:
            self._remember(timestamp_s, *self.encode_head_kv_only(head_image))

    def has_timestamp(self, timestamp_s):
        self._sync_version()
        return timestamp_s in self._entries

    @torch.inference_mode()
    def gather_10s_slots(self, timestamp_s, max_time_error_s=0.12):
        self._sync_version()
        if not isfinite(timestamp_s) or not 0 <= max_time_error_s < self.offsets_s[-1]:
            raise ValueError("Invalid history query timestamp or tolerance.")
        self._evict(timestamp_s, max(0.12, max_time_error_s))
        core = self.runtime.core
        matched = []
        for slot, seconds in enumerate(self.offsets_s):
            tap = timestamp_s - seconds
            i = bisect_left(self._times, tap)
            candidates = self._times[max(0, i - 1):i + 1]
            nearest = min(candidates, key=lambda t: abs(t - tap)) if candidates else None
            valid = nearest is not None and abs(nearest - tap) <= max_time_error_s
            matched.append(nearest if valid else None)
            if valid:
                keys, values = self._entries[nearest]
                core.hist_k_prerope[:, :, :, slot].copy_(keys)
                core.hist_v[:, :, :, slot].copy_(values)
        valid = torch.tensor([t is not None for t in matched], dtype=torch.bool, device=core.hist_slot_valid.device)
        core.hist_slot_valid.copy_(valid.expand_as(core.hist_slot_valid))
        return tuple(matched)

    @torch.inference_mode()
    def step(self, images_3cam, state47, timestamp_s, rtc_prefix_actions=None, rtc_prefix_len=0, seed=None,
             *, max_time_error_s=0.12, noise=None):
        timestamp_s = float(timestamp_s)
        self._sync_version()
        if self._latest_step is not None and timestamp_s < self._latest_step:
            raise ValueError("Observation timestamps must be monotonic within a segment. Reset at a segment boundary.")
        self.gather_10s_slots(timestamp_s, max_time_error_s)
        prediction = self.runtime.infer(
            images_3cam, state47, None, seed,
            rtc_prefix_actions=rtc_prefix_actions, rtc_prefix_lengths=rtc_prefix_len, noise=noise,
        )
        core = self.runtime.core
        self._remember(timestamp_s, core.out_curr_head_k_prerope.clone(), core.out_curr_head_v.clone())
        self._latest_step = timestamp_s
        return prediction
