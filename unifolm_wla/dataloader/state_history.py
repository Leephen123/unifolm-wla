"""50 past observations on the published 20 Hz camera timeline (-5s..-0.1s)."""
import numpy as np
from .full_pipeline import STATE_SLOTS, WRIST_STATE_SLOTS, normalized_state


def history_rows(row, segment_start=0):
    rows = row - np.arange(100, 0, -2)
    valid = rows >= segment_start
    return np.maximum(rows, segment_start), valid


def pack_history(raw, valid, offset, scale, hand_ee_pose_input=False):
    assert raw.shape == (50, 47) and valid.shape == (50,)
    width = 65 if hand_ee_pose_input else 60
    slots = WRIST_STATE_SLOTS if hand_ee_pose_input else STATE_SLOTS
    values = np.zeros((50, width), dtype=np.float32)
    masks = np.zeros((50, width), dtype=bool)
    values[:, slots] = normalized_state(raw, offset, scale, hand_ee_pose_input) * valid[:, None]
    masks[:, slots] = valid[:, None]
    return values, masks
