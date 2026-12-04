"""Temporal layout shared by full-pipeline training and evaluation."""
from fractions import Fraction

import numpy as np


VIDEO_FPS = 20
USER_PREFIX_LENGTH = 2
CURRENT_IMAGE_ROLES = ("head_left", "cam_wrist_left", "cam_wrist_right")


def image_history_offsets(data):
    """Return the front-camera row offsets, from oldest to newest."""
    seconds = Fraction(str(data.get("image_history_seconds", 0)))
    stride = Fraction(str(data.get("image_history_stride_seconds", 1)))
    if seconds == 0:
        return np.empty(0, dtype=np.int64)
    if (seconds < 0 or stride <= 0 or seconds % stride or seconds > 10
            or (stride * 10).denominator != 1):
        raise ValueError("Image history requires up to 10 seconds and a stride divisible by 0.1 seconds.")
    if data.get("history_frames", 0) or data.get("head_camera", "front_head") != "front_head":
        raise ValueError("Image history requires front_head and current state only.")
    return np.arange(int(seconds / stride), 0, -1) * int(stride * VIDEO_FPS)


def history_rows(row, offsets, *, segment_start=0, state_valid=None):
    rows = row - offsets
    valid = rows >= segment_start
    if state_valid is not None:
        # The prepared 10s mask has 100 (10Hz) or 200 (20Hz) bins. Its last
        # bin includes the current state. Use the validity bin at each tap.
        slots = len(state_valid) - offsets * len(state_valid) // (10 * VIDEO_FPS)
        valid &= state_valid[slots]
    return rows, valid
