"""MPDS-only current-state47 / incoming-root-delta action114 training data contract.

Note: Small video/state helpers (`CAMERAS`, `STATE_SLOTS`, `cameras_for_head`, `pad_resize`,
`pack_state`, `video_reader`, `read_frame`) are retained for open-loop evaluation and
state-history packing. Training data loading on branch 'main' strictly accepts MPDS manifests;
use branch 'wla' for LeRobot training datasets.
"""

import json
from collections import OrderedDict
from fractions import Fraction
from math import gcd
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from .mpds_backend import read_mpds_sample
from .recolor_config import palette_colors, recolor_surfaces, resolve_palettes, resolve_training_palettes

CAMERAS = (("front_head", "head_left"), ("left_hand", "cam_wrist_left"),
           ("right_hand", "cam_wrist_right"))
# Source G1_29_BODY_NAMES: wr_rel_1010/data_res/dds.py. Keep every state47 channel.
STATE_SLOTS = np.array(list(range(48, 54)) + list(range(54, 60)) +
                       list(range(32, 35)) + list(range(0, 7)) +
                       list(range(16, 23)) + list(range(41, 47)) +
                       list(range(10, 16)) + list(range(26, 32)))


def cameras_for_head(head_camera):
    recolor_surfaces(head_camera)
    return ((head_camera, CAMERAS[0][1]), *CAMERAS[1:])


def pad_resize(image: Image.Image, size=(448, 320)) -> Image.Image:
    """Center black padding to exact target aspect ratio, then resize (W,H)."""
    w, h = image.size
    tw, th = size
    divisor = gcd(tw, th)
    rw, rh = tw // divisor, th // divisor
    k = max((w + rw - 1) // rw, (h + rh - 1) // rh)
    dx, dy = k * rw - w, k * rh - h
    image = ImageOps.expand(image, (dx // 2, dy // 2, dx - dx // 2, dy - dy // 2), fill=0)
    return image.resize(size, Image.Resampling.BILINEAR)


def pack_state(state47):
    state47 = np.asarray(state47, dtype=np.float32)
    assert state47.shape == (47,) and np.isfinite(state47).all()
    state = np.zeros(60, dtype=np.float32)
    mask = np.zeros(60, dtype=bool)
    state[STATE_SLOTS] = state47
    mask[STATE_SLOTS] = True
    return state, mask


# Retained for open_loop_eval.py and training_validation.py (fixed open-loop validation videos).
_video_readers = OrderedDict()


def video_reader(path):
    import av
    if path in _video_readers:
        _video_readers.move_to_end(path)
        return _video_readers[path]
    if len(_video_readers) == 24:
        _, oldest = _video_readers.popitem(last=False)
        oldest.close()
    container = av.open(path)
    stream = container.streams.video[0]
    stream.thread_count = 1
    if stream.average_rate != 20:
        container.close()
        raise AssertionError(path)
    _video_readers[path] = container
    return container


def read_frame(path, index):
    container = video_reader(path)
    stream = container.streams.video[0]
    target = Fraction(int(index), 20)
    container.seek(int(target / stream.time_base), stream=stream, backward=True, any_frame=False)
    for frame in container.decode(stream):
        timestamp = frame.pts * stream.time_base
        if timestamp >= target:
            assert timestamp == target, (path, index, timestamp)
            return frame.to_image()
    raise IndexError((path, index))


DEFAULT_BACKGROUND_RECOLOR_PROBABILITY = 0.5


def _recolor_probability(value):
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("background_recolor_probability must be between 0 and 1.")
    return probability


def resolve_training_data(data):
    probability = _recolor_probability(
        data.get("background_recolor_probability", DEFAULT_BACKGROUND_RECOLOR_PROBABILITY)
    )
    if data.get("table_appearance") is not None:
        if data.get("background_recolor", False) and probability > 0:
            raise ValueError("Choose either background_recolor or table_appearance.")
        return Path(data["background_recolor_manifest_path"]), 0.0
    if data.get("background_recolor", False) and probability > 0:
        return Path(data.get("background_recolor_manifest_path") or data.manifest_path), probability
    return Path(data.manifest_path), 0.0


class FullPipelineDataset(Dataset):
    """MPDS-only training dataset for the current-state47 / action114 contract."""

    def __init__(self, manifest_path, statistics_path, history_frames=0, *,
                 background_recolor=False, prompt_mode=None,
                 background_recolor_probability=DEFAULT_BACKGROUND_RECOLOR_PROBABILITY,
                 head_camera="front_head", recolor_palettes=None, table_appearance=None,
                 mpds_feature_map=None, allow_missing_mask=False, require_root_ray=False,
                 root_ray_head_role="head_left"):
        manifest = json.loads(Path(manifest_path).read_text())
        if manifest.get("source_format") != "mpds":
            raise ValueError(
                "Branch 'main' only supports MPDS training manifests (source_format='mpds'); "
                f"got source_format={manifest.get('source_format')!r} in {manifest_path}. "
                "Switch to branch 'wla' for LeRobot datasets."
            )
        self.episodes = manifest["episodes"]
        if not self.episodes:
            raise ValueError(f"Empty MPDS training manifest: {manifest_path}")
        self.head_camera = head_camera
        self.cameras = cameras_for_head(head_camera)
        self.mpds_feature_map = dict(mpds_feature_map) if mpds_feature_map is not None else None
        if manifest.get("head_camera", head_camera) != head_camera:
            raise ValueError(f"Training manifest does not match head camera {head_camera}.")
        for entry in self.episodes:
            if not entry.get("mpds_path"):
                raise ValueError(
                    "Branch 'main' only supports MPDS training episodes with 'mpds_path'; "
                    f"episode {entry.get('episode_index')} in {manifest_path} is missing 'mpds_path'. "
                    "Switch to branch 'wla' for LeRobot datasets."
                )
        probability = _recolor_probability(background_recolor_probability)
        self.background_recolor_probability = probability if background_recolor else 0.0
        self.prompt_mode = prompt_mode
        self.table_appearance = table_appearance
        self.allow_missing_mask = bool(allow_missing_mask)
        self.require_root_ray = bool(require_root_ray)
        self.root_ray_head_role = str(root_ray_head_role)
        if table_appearance is not None and self.background_recolor_probability:
            raise ValueError("Choose either background recoloring or table appearance.")
        if self.background_recolor_probability > 0 or table_appearance is not None:
            mask_camera = manifest.get("background_mask_camera", "front_head")
            if mask_camera != head_camera:
                raise ValueError(f"Mask camera {mask_camera} does not match training head camera {head_camera}.")
            if not self.allow_missing_mask:
                if any(not e.get("background_masks_parquet") for e in self.episodes):
                    raise ValueError("background_recolor requires background_masks_parquet for every episode.")
        if self.background_recolor_probability > 0:
            palettes = recolor_palettes if recolor_palettes is not None else resolve_palettes(head_camera)
            self.recolor_palettes = palette_colors(head_camera, palettes)
        self.history_frames = int(history_frames)
        assert self.history_frames in (0, 50)
        self.prompt = manifest["prompt"]
        self.ends = np.cumsum([len(e["valid_rows"]) for e in self.episodes])
        self.statistics = json.loads(Path(statistics_path).read_text())["full_pipeline"]
        self.so = np.asarray(self.statistics["state"]["offset"], dtype=np.float32)
        self.ss = np.asarray(self.statistics["state"]["scale"], dtype=np.float32)
        self.ao = np.asarray(self.statistics["action"]["offset"], dtype=np.float32)
        self.asc = np.asarray(self.statistics["action"]["scale"], dtype=np.float32)

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        episode_id = int(np.searchsorted(self.ends, index, side="right"))
        start = 0 if episode_id == 0 else int(self.ends[episode_id - 1])
        entry = self.episodes[episode_id]
        row = entry["valid_rows"][index - start]
        feature_map = entry.get("mpds_feature_map") or self.mpds_feature_map
        ep_mpds_cams = entry.get("mpds_camera_roles")
        sample_tuple = read_mpds_sample(
            entry["mpds_path"],
            row,
            head_camera=self.head_camera,
            camera_roles=ep_mpds_cams,
            time_anchor_camera=entry.get("time_anchor_camera"),
            history_frames=self.history_frames,
            feature_map=feature_map,
            row_timestamps=entry.get("row_timestamps"),
            layout=entry.get("mpds_layout"),
            body_cache=entry.get("mpds_body_cache"),
            return_geometry=self.require_root_ray,
        )
        if self.require_root_ray:
            (
                images,
                raw_state,
                state_ok,
                action,
                mpds_hist_raw,
                mpds_hist_valid,
                mpds_prompt,
                root_ray_geo,
            ) = sample_tuple
        else:
            (
                images,
                raw_state,
                state_ok,
                action,
                mpds_hist_raw,
                mpds_hist_valid,
                mpds_prompt,
            ) = sample_tuple
            root_ray_geo = None
        if not state_ok:
            state, state_mask = np.zeros(60, np.float32), np.zeros(60, bool)
        else:
            state, state_mask = pack_state((raw_state - self.so) / self.ss)
        action = ((action - self.ao) / self.asc).astype(np.float32)
        assert action.shape == (50, 114) and np.isfinite(action).all()
        probability = self.background_recolor_probability
        has_mask = bool(entry.get("background_masks_parquet"))
        mask_row = entry["mask_rows"][row] if (has_mask and entry.get("mask_rows") is not None) else row
        appearance = None
        if self.table_appearance is not None:
            if has_mask:
                images[0], appearance = self.table_appearance(images[0], entry, mask_row)
            elif self.allow_missing_mask:
                appearance = "original"
            else:
                raise ValueError(f"Episode missing background_masks_parquet: {entry['mpds_path']}")
        elif probability == 1.0 or (probability > 0 and np.random.random() < probability):
            if has_mask:
                from .background_recolor import recolor_head
                images[0] = recolor_head(images[0], entry["background_masks_parquet"], mask_row,
                                         self.head_camera, self.recolor_palettes)
            elif not self.allow_missing_mask:
                raise ValueError(f"Episode missing background_masks_parquet: {entry['mpds_path']}")
        images = [pad_resize(image) for image in images]
        default_prompt = entry.get("task_prompt") or mpds_prompt or self.prompt
        image_roles = list(entry["image_roles"]) if "image_roles" in entry else [role for _, role in self.cameras]
        camera_ids = [int(c) for c in entry["camera_ids"]] if "camera_ids" in entry else [0 for _ in image_roles]
        if len(images) != len(image_roles) or len(images) != len(camera_ids):
            raise ValueError(
                f"Mismatched image/role/camera_ids lengths: {len(images)}, {len(image_roles)}, {len(camera_ids)}"
            )
        calibration_id = entry.get("calibration_id", "legacy_A")
        dataset_name = Path(entry.get("dataset", "")).name if entry.get("dataset") else ""
        example = {"image": images, "image_roles": image_roles,
                   "camera_ids": camera_ids, "calibration_id": calibration_id,
                   "synthetic": bool(entry.get("synthetic", False)),
                   "dataset_name": dataset_name,
                   "episode_index": int(entry.get("episode_index", episode_id)),
                   "frame_row": int(row),
                   "lang": default_prompt, "state": state, "state_mask": state_mask,
                   "action": action, "action_mask": np.ones(114, dtype=bool),
                   "arm_type": "dual_with_legs", "robot_type": "unitree"}
        if self.table_appearance is not None:
            example["table_appearance"] = appearance
        if root_ray_geo is not None:
            if self.root_ray_head_role not in image_roles:
                raise ValueError(
                    f"Required root_ray head_role {self.root_ray_head_role!r} not in image_roles {image_roles!r}"
                )
            head_idx = image_roles.index(self.root_ray_head_role)
            example["T_root_from_rgb"] = root_ray_geo["T_root_from_rgb"]
            example["geometry_valid"] = np.bool_(root_ray_geo["geometry_valid"])
            example["root_ray_head_index"] = int(head_idx)
            example["root_sn"] = root_ray_geo.get("root_sn", entry.get("root_sn", ""))
            example["head_frame_index"] = int(root_ray_geo["head_frame_index"])
            if len(image_roles) == 3 and image_roles == ["head_left", "cam_wrist_left", "cam_wrist_right"]:
                example["image_valid"] = np.array([True, False, True, True], dtype=bool)
                example["slot_geometry_valid"] = np.array(
                    [bool(root_ray_geo["geometry_valid"]), False, False, False], dtype=bool
                )
        if self.history_frames:
            from .state_history import pack_history
            example["state_history"], example["state_history_mask"] = pack_history(
                mpds_hist_raw, mpds_hist_valid, self.so, self.ss
            )
            draw = 0.0 if self.prompt_mode == "full_only" else np.random.random()
            if draw < .5:
                source, prompt = "full", default_prompt
            elif draw < .75:
                source, prompt = "scene", entry["scene_prompt"]
            else:
                from bisect import bisect_right
                captions = entry["captions"]
                k = bisect_right([c["start"] for c in captions], row) - 1
                if k >= 0 and row < captions[k]["end"]:
                    source, prompt = "caption", captions[k]["text"]
                else:
                    source, prompt = "caption_missing_scene", entry["scene_prompt"]
            example["lang"], example["prompt_source"] = prompt, source
        return example


def collate_examples(batch):
    return batch


def build_full_pipeline_dataloader(cfg, collate_fn=None):
    data = cfg.datasets.vla_data
    dataset_py = data.get("dataset_py", "mpds")
    if dataset_py != "mpds":
        raise ValueError(
            f"Branch 'main' only supports MPDS training (dataset_py='mpds'); got dataset_py={dataset_py!r}. "
            "Switch to branch 'wla' for LeRobot datasets."
        )
    assert list(data.image_size_wh) == [448, 320]
    manifest, probability = resolve_training_data(data)
    table_appearance = None
    if data.get("table_appearance") is not None:
        from .table_appearance import TableAppearance
        table_appearance = TableAppearance(data, manifest, cfg.seed)
    mpds_feature_map = data.get("mpds_feature_map")
    if mpds_feature_map is not None:
        from omegaconf import OmegaConf
        mpds_feature_map = OmegaConf.to_container(mpds_feature_map, resolve=True)
    from unifolm_wla.model.modules.vlm.root_ray import parse_root_ray_config
    rr_cfg = parse_root_ray_config(cfg)
    dataset = FullPipelineDataset(
        manifest, data.statistics_path, data.get("history_frames", 0),
        background_recolor=probability > 0,
        background_recolor_probability=probability,
        head_camera=data.get("head_camera", "front_head"),
        recolor_palettes=resolve_training_palettes(data) if probability > 0 else None,
        prompt_mode=data.get("prompt_mode"),
        table_appearance=table_appearance,
        mpds_feature_map=mpds_feature_map,
        allow_missing_mask=bool(data.get("root_ray_allow_missing_mask", False)),
        require_root_ray=bool(rr_cfg["enabled"]),
        root_ray_head_role=str(rr_cfg["head_role"]),
    )
    # Accelerate shards the ordinary dataloader exactly once across ranks.
    loader_kwargs = dict(
        batch_size=data.per_device_batch_size,
        shuffle=True,
        num_workers=data.num_workers,
        collate_fn=collate_examples if collate_fn is None else collate_fn,
        drop_last=True,
        persistent_workers=data.num_workers > 0,
        multiprocessing_context="spawn" if data.num_workers > 0 else None,
    )
    if data.num_workers > 0:
        loader_kwargs["prefetch_factor"] = int(data.get("prefetch_factor", 2))
    return DataLoader(dataset, **loader_kwargs)
