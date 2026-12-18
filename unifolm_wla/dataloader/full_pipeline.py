"""MPDS-only current-state47 / incoming-root-delta action114 training data contract.

Note: Small video/state helpers (`CAMERAS`, `STATE_SLOTS`, `cameras_for_head`, `pad_resize`,
`pack_state`, `video_reader`, `read_frame`) are retained for open-loop evaluation and
state-history packing. Training data loading on branch 'zbh-unifolm-mpds' strictly accepts MPDS manifests;
use branch 'zbh-unifolm-lerobot' for LeRobot training datasets.
"""

import json
from collections import OrderedDict
from fractions import Fraction
from math import gcd
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler

from .mpds_backend import read_mpds_sample
from .recolor_config import palette_colors, recolor_surfaces, resolve_palettes, resolve_training_palettes

CAMERAS = (("front_head", "head_left"), ("left_hand", "cam_wrist_left"),
           ("right_hand", "cam_wrist_right"))
# Source G1_29_BODY_NAMES: wr_rel_1010/data_res/dds.py. Keep every state47 channel.
STATE_SLOTS = np.array(list(range(48, 54)) + list(range(54, 60)) +
                       list(range(32, 35)) + list(range(0, 7)) +
                       list(range(16, 23)) + list(range(41, 47)) +
                       list(range(10, 16)) + list(range(26, 32)))

WRIST_STATE_SLOTS = np.concatenate((STATE_SLOTS, np.setdiff1d(np.arange(65), STATE_SLOTS)))


def normalized_state(raw, offset, scale, hand_ee_pose_input=False):
    values = ((raw - offset) / scale).astype(np.float32)
    if hand_ee_pose_input:
        from .g1_wrist_fk import compute_wrist_fk18_np
        values = np.concatenate((values, compute_wrist_fk18_np(raw[..., :35])), axis=-1)
    return values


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
    assert state47.shape in ((47,), (65,)) and np.isfinite(state47).all()
    slots = STATE_SLOTS if state47.shape == (47,) else WRIST_STATE_SLOTS
    width = 60 if state47.shape == (47,) else 65
    state = np.zeros(width, dtype=np.float32)
    mask = np.zeros(width, dtype=bool)
    state[slots] = state47
    mask[slots] = True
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
                 mpds_feature_map=None, hand_ee_pose_input=False, missing_mask_policy="error"):
        self.hand_ee_pose_input = bool(hand_ee_pose_input)
        manifest = json.loads(Path(manifest_path).read_text())
        if manifest.get("source_format") != "mpds":
            raise ValueError(
                "Branch 'zbh-unifolm-mpds' only supports MPDS training manifests (source_format='mpds'); "
                f"got source_format={manifest.get('source_format')!r} in {manifest_path}. "
                "Switch to branch 'zbh-unifolm-lerobot' for LeRobot datasets."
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
                    "Branch 'zbh-unifolm-mpds' only supports MPDS training episodes with 'mpds_path'; "
                    f"episode {entry.get('episode_index')} in {manifest_path} is missing 'mpds_path'. "
                    "Switch to branch 'zbh-unifolm-lerobot' for LeRobot datasets."
                )
        probability = _recolor_probability(background_recolor_probability)
        self.background_recolor_probability = probability if background_recolor else 0.0
        self.prompt_mode = prompt_mode
        self.table_appearance = table_appearance
        if missing_mask_policy not in ("error", "original"):
            raise ValueError("missing_mask_policy must be error or original.")
        if table_appearance is not None and self.background_recolor_probability:
            raise ValueError("Choose either background recoloring or table appearance.")
        if self.background_recolor_probability > 0 or table_appearance is not None:
            mask_camera = manifest.get("background_mask_camera", "front_head")
            if mask_camera != head_camera:
                raise ValueError(f"Mask camera {mask_camera} does not match training head camera {head_camera}.")
            if any("background_masks_parquet" not in e for e in self.episodes) and (
                table_appearance is None or missing_mask_policy == "error"
            ):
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
        (
            images,
            raw_state,
            state_ok,
            action,
            mpds_hist_raw,
            mpds_hist_valid,
            mpds_prompt,
        ) = read_mpds_sample(
            entry["mpds_path"],
            row,
            head_camera=self.head_camera,
            history_frames=self.history_frames,
            feature_map=feature_map,
            row_timestamps=entry.get("row_timestamps"),
            layout=entry.get("mpds_layout"),
            body_cache=entry.get("mpds_body_cache"),
        )
        if not state_ok:
            width = 65 if self.hand_ee_pose_input else 60
            state, state_mask = np.zeros(width, np.float32), np.zeros(width, bool)
        else:
            state, state_mask = pack_state(normalized_state(raw_state, self.so, self.ss, self.hand_ee_pose_input))
        action = ((action - self.ao) / self.asc).astype(np.float32)
        assert action.shape == (50, 114) and np.isfinite(action).all()
        probability = self.background_recolor_probability
        mask_row = entry["mask_rows"][row] if "mask_rows" in entry else row
        if self.table_appearance is not None:
            if "background_masks_parquet" in entry:
                images[0], appearance = self.table_appearance(images[0], entry, mask_row)
            else:
                appearance = "original"
        elif probability == 1.0 or (probability > 0 and np.random.random() < probability):
            from .background_recolor import recolor_head
            images[0] = recolor_head(images[0], entry["background_masks_parquet"], mask_row,
                                     self.head_camera, self.recolor_palettes)
        images = [pad_resize(image) for image in images]
        # full_only uses the shared training prompt, including when MPDS tasks differ.
        default_prompt = self.prompt if self.prompt_mode == "full_only" else (mpds_prompt or self.prompt)
        example = {"image": images, "image_roles": [role for _, role in self.cameras],
                   "lang": default_prompt, "state": state, "state_mask": state_mask,
                   "action": action, "action_mask": np.ones(114, dtype=bool),
                   "arm_type": "dual_with_legs", "robot_type": "unitree"}
        if self.table_appearance is not None:
            example["table_appearance"] = appearance
        if self.history_frames:
            from .state_history import pack_history
            example["state_history"], example["state_history_mask"] = pack_history(
                mpds_hist_raw, mpds_hist_valid, self.so, self.ss, self.hand_ee_pose_input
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


class EpochGroupSampler(Sampler):
    """Visit the reference/all groups once and subsample ratio groups each epoch."""

    def __init__(self, dataset, config, seed):
        self.seed, self.epoch = int(seed), 0
        groups = config["groups"]
        reference = config["reference_group"]
        if reference not in groups or groups[reference].get("take") is not None:
            raise ValueError("reference_group must name a ratio group.")
        ranges = {name: [] for name in groups}
        starts = np.concatenate(([0], dataset.ends[:-1]))

        def under(path, root):
            root = Path(root)
            if root.is_absolute() or ".." in root.parts or not root.parts:
                raise ValueError(f"Sampling paths must be nonempty paths relative to train/: {root}")
            return path == root or root in path.parents

        matched_roots = {name: set() for name in groups}
        for entry, start, end in zip(dataset.episodes, starts, dataset.ends, strict=True):
            if "train_path" not in entry:
                raise ValueError("epoch_sampling requires train_path in the prepared manifest.")
            path = Path(entry["train_path"])
            matches = []
            for name, group in groups.items():
                includes = group["include"]
                if not includes:
                    raise ValueError(f"Sampling group {name} has no include paths.")
                for root in includes:
                    if under(path, root):
                        matched_roots[name].add(root)
                if any(under(path, root) for root in includes) and not any(
                    under(path, root) for root in group.get("exclude", [])
                ):
                    matches.append(name)
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one sampling group for {path}, got {matches}.")
            if end > start:
                ranges[matches[0]].append(torch.arange(int(start), int(end)))
        self.indices, ratios = {}, {}
        for name, group in groups.items():
            missing = set(group["include"]) - matched_roots[name]
            if missing or not ranges[name]:
                raise ValueError(f"Sampling group {name} has missing paths {missing} or no valid samples.")
            self.indices[name] = torch.cat(ranges[name])
            if group.get("take") == "all" and "ratio" not in group:
                continue
            if "take" in group or "ratio" not in group:
                raise ValueError(f"Group {name} requires either take: all or a positive ratio.")
            ratios[name] = Fraction(str(group["ratio"]))
            if ratios[name] <= 0:
                raise ValueError(f"Group {name} ratio must be positive.")
        reference_count = len(self.indices[reference])
        self.counts = {
            name: (int(reference_count * ratios[name] / ratios[reference])
                   if name in ratios else len(indices))
            for name, indices in self.indices.items()
        }
        for name, count in self.counts.items():
            if count < 1 or count > len(self.indices[name]):
                raise ValueError(f"Group {name} requests {count} samples from {len(self.indices[name])}; "
                                 "sampling is without replacement.")
        self.summary = {name: {"available": len(self.indices[name]), "per_epoch": count}
                        for name, count in self.counts.items()}

    def __len__(self):
        return sum(self.counts.values())

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        selected = []
        for name, indices in self.indices.items():
            count = self.counts[name]
            selected.append(indices if count == len(indices) else
                            indices[torch.randperm(len(indices), generator=generator)[:count]])
        indices = torch.cat(selected)
        yield from indices[torch.randperm(len(indices), generator=generator)].tolist()

class BatchMixSampler(Sampler):
    """Mix independently shuffled demonstration/teleop pools in each global batch.

    Accelerate shards consecutive local batches across ranks. Keep the ordinary
    DataLoader batch_size so each block of world_size local batches is one mix.
    An epoch covers the full demonstration pool; either pool reshuffles on wrap.
    """

    def __init__(self, dataset, config, seed, global_batch):
        self.seed, self.epoch = int(seed), 0
        self.global_batch = int(global_batch)
        original_count = Fraction(str(config["original_fraction"])) * self.global_batch
        if not 0 < original_count < self.global_batch or original_count.denominator != 1:
            raise ValueError("original_fraction must give an integer count in each global batch, with both sources present.")
        self.counts = (int(original_count), self.global_batch - int(original_count))
        self.batch_counts = [self.counts]
        scope = config["hil_teleop_scope"]
        if scope not in ("anchor", "full_chunk"):
            raise ValueError("hil_teleop_scope must be anchor or full_chunk.")
        row_key = "teleop_anchor_rows" if scope == "anchor" else "teleop_chunk_rows"
        original, teleop = [], []
        starts = np.concatenate(([0], dataset.ends[:-1]))
        for entry, start, end in zip(dataset.episodes, starts, dataset.ends, strict=True):
            category = Path(entry["train_path"]).parts[0]
            if category == "fold_the_jeans_HIL":
                rows = np.asarray(entry[row_key], dtype=np.int64)
                if len(rows) and (len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= end-start):
                    raise ValueError(f"Invalid {row_key} in {entry['mpds_path']}")
                teleop.append(torch.as_tensor(rows + int(start)))
            elif category in ("fold_the_long_jeans", "fold_the_short_jeans"):
                original.append(torch.arange(int(start), int(end)))
            else:
                raise ValueError(f"Unknown batch sampling category: {category}")
        self.indices = (torch.cat(original) if original else torch.empty(0, dtype=torch.int64),
                        torch.cat(teleop) if teleop else torch.empty(0, dtype=torch.int64))
        if any(len(pool) == 0 for pool in self.indices):
            raise ValueError("batch_sampling requires nonempty demonstration and HIL teleop pools.")
        self.batches = (len(self.indices[0]) + self.counts[0] - 1) // self.counts[0]
        self.summary = {name: {"available": len(pool), "per_global_batch": count}
                        for name, pool, count in zip(("original", "hil_teleop"), self.indices, self.counts)}

    def __len__(self):
        return self.batches * self.global_batch

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generators = [torch.Generator().manual_seed(self.seed + (len(self.indices)+1)*self.epoch + i)
                      for i in range(len(self.indices)+1)]

        def shuffled_pool(pool, generator):
            while True:
                yield from pool[torch.randperm(len(pool), generator=generator)].tolist()

        streams = [shuffled_pool(pool, generator) for pool, generator in zip(self.indices, generators)]
        for step in range(self.batches):
            counts = self.batch_counts[step % len(self.batch_counts)]
            batch = [next(stream) for stream, count in zip(streams, counts) for _ in range(count)]
            order = torch.randperm(self.global_batch, generator=generators[-1]).tolist()
            yield from (batch[i] for i in order)



class LongShortMixSampler(BatchMixSampler):
    """Take configured long/short proportions in every global batch, including short mistakes."""

    def __init__(self, dataset, config, seed, global_batch):
        self.seed, self.epoch, self.global_batch = int(seed), 0, int(global_batch)
        names = ("original_long", "original_short")
        fractions = config["source_fractions"]
        if set(fractions) != set(names) or "original_fraction" in config:
            raise ValueError(f"source_fractions must contain exactly {names}; omit original_fraction.")
        weights = [Fraction(str(fractions[n])) for n in names]
        if sum(weights) != 1 or any(w <= 0 for w in weights):
            raise ValueError("Long/short source fractions must be positive and sum to 1.")
        long_count = round(weights[0] * self.global_batch)
        if not 0 < long_count < self.global_batch:
            raise ValueError("Rounded long/short counts must both be positive in each global batch.")
        self.counts = (long_count, self.global_batch - long_count)
        self.batch_counts = [self.counts]
        pools = ([], [])
        starts = np.r_[0, dataset.ends[:-1]]
        categories = ("fold_the_long_jeans", "fold_the_short_jeans")
        for entry, start, end in zip(dataset.episodes, starts, dataset.ends, strict=True):
            category = Path(entry["train_path"]).parts[0]
            if category not in categories:
                raise ValueError(f"Long/short batch sampling does not include category: {category}")
            pools[categories.index(category)].append(torch.arange(int(start), int(end)))
        self.indices = tuple(torch.cat(p) if p else torch.empty(0, dtype=torch.int64) for p in pools)
        if any(len(p) == 0 for p in self.indices):
            raise ValueError("Long/short batch sampling requires both nonempty pools.")
        # Cover both pools at their respective sampling rates.
        self.batches = max((len(pool) + count - 1) // count
                           for pool, count in zip(self.indices, self.counts))
        self.summary = {name: {"available": len(pool), "fraction": float(weight), "per_global_batch": count}
                        for name, pool, weight, count in zip(names, self.indices, weights, self.counts)}


class FourSourceMixSampler(BatchMixSampler):
    """Balance original long/short and mix HIL teleop/model anchors over exact cycles."""

    def __init__(self, dataset, config, seed, global_batch):
        from math import lcm
        self.seed, self.epoch, self.global_batch = int(seed), 0, int(global_batch)
        names = ("original_long", "original_short", "hil_teleop", "hil_model")
        fractions = config["source_fractions"]
        if set(fractions) != set(names) or "original_fraction" in config:
            raise ValueError(f"source_fractions must contain exactly {names}; omit original_fraction.")
        weights = [Fraction(str(fractions[n])) for n in names]
        if sum(weights) != 1 or any(w <= 0 for w in weights[:3]) or weights[3] < 0:
            raise ValueError("Require positive long/short weights, positive teleop, nonnegative hil_model and sum 1.")
        scope = config["hil_teleop_scope"]
        if scope not in ("anchor", "full_chunk"):
            raise ValueError("hil_teleop_scope must be anchor or full_chunk.")
        row_key = "teleop_anchor_rows" if scope == "anchor" else "teleop_chunk_rows"
        pools = [[] for _ in names]
        starts = np.r_[0, dataset.ends[:-1]]
        for entry, start, end in zip(dataset.episodes, starts, dataset.ends, strict=True):
            category = Path(entry["train_path"]).parts[0]
            if category == "fold_the_jeans_HIL":
                human = np.asarray(entry[row_key], dtype=np.int64)
                model = np.ones(int(end-start), dtype=bool)
                # Use anchor labels, including when teleop supervision uses full chunks.
                model[np.asarray(entry["teleop_anchor_rows"], dtype=np.int64)] = False
                pools[2].append(torch.as_tensor(human + int(start)))
                pools[3].append(torch.as_tensor(np.flatnonzero(model) + int(start)))
            elif category in ("fold_the_long_jeans", "fold_the_short_jeans"):
                # All mistake subdirectories belong to the original shorts pool.
                pools[category == "fold_the_short_jeans"].append(torch.arange(int(start), int(end)))
            else:
                raise ValueError(f"Unknown sampling category: {category}")
        self.indices = tuple(torch.cat(p) if p else torch.empty(0, dtype=torch.int64) for p in pools)
        if any(w and not len(p) for w, p in zip(weights, self.indices)):
            raise ValueError("Each positive source fraction requires a nonempty pool.")
        targets = [w*self.global_batch for w in weights]
        period = lcm(*(t.denominator for t in targets))
        remaining_human, remaining_model = (int(targets[i]*period) for i in (2, 3))
        self.batch_counts = []
        for step in range(period):
            if weights[3] == 0 or weights[0] != weights[1]:
                # Split cumulative counts, so rounding never changes the cycle totals.
                human = round((step+1)*targets[2]) - round(step*targets[2])
                previous = step*self.global_batch - round(step*targets[2])
                available = self.global_batch - human
                model_share = weights[3] / (1 - weights[2])
                model = round((previous+available)*model_share) - round(previous*model_share)
                demos = available - model
                previous -= round(previous*model_share)
                long_share = weights[0] / (weights[0] + weights[1])
                long_count = round((previous+demos)*long_share) - round(previous*long_share)
                self.batch_counts.append((long_count, demos-long_count, human, model))
                remaining_human -= human
                remaining_model -= model
                continue
            pair = round((step+1)*targets[0]) - round(step*targets[0])
            available = self.global_batch - 2*pair
            lo, hi = max(0, available-remaining_human), min(available, remaining_model)
            if lo > hi:
                raise ValueError("Cannot allocate source fractions with equal long/short counts at this global batch.")
            model = min(range(lo, hi+1), key=lambda n: (n-targets[3])**2 + (available-n-targets[2])**2)
            human = available-model
            self.batch_counts.append((pair, pair, human, model))
            remaining_human -= human
            remaining_model -= model
        assert remaining_human == remaining_model == 0
        per_cycle = [int(target*period) for target in targets]
        assert [sum(column) for column in zip(*self.batch_counts)] == per_cycle
        self.batches = max((len(pool)+count-1)//count for pool, count in
                           zip(self.indices[:2], per_cycle[:2])) * period
        self.summary = {n: {"available": len(p), "fraction": float(w),
                           "average_per_global_batch": float(t)}
                        for n,p,w,t in zip(names,self.indices,weights,targets)}


def build_full_pipeline_dataloader(cfg, collate_fn=None):
    data = cfg.datasets.vla_data
    dataset_py = data.get("dataset_py", "mpds")
    if dataset_py != "mpds":
        raise ValueError(
            f"Branch 'zbh-unifolm-mpds' only supports MPDS training (dataset_py='mpds'); got dataset_py={dataset_py!r}. "
            "Switch to branch 'zbh-unifolm-lerobot' for LeRobot datasets."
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
    dataset = FullPipelineDataset(
        manifest, data.statistics_path, data.get("history_frames", 0),
        background_recolor=probability > 0,
        background_recolor_probability=probability,
        head_camera=data.get("head_camera", "front_head"),
        recolor_palettes=resolve_training_palettes(data) if probability > 0 else None,
        prompt_mode=data.get("prompt_mode"),
        table_appearance=table_appearance,
        mpds_feature_map=mpds_feature_map,
        hand_ee_pose_input=data.get("hand_ee_pose_input", False),
        missing_mask_policy=data.table_appearance.get("missing_mask_policy", "error")
        if data.get("table_appearance") is not None else "error",
    )
    sampler = None
    if data.get("batch_sampling") is not None:
        if data.get("epoch_sampling") is not None:
            raise ValueError("Choose either batch_sampling or epoch_sampling.")
        global_batch = int(data.per_device_batch_size) * int(cfg.trainer.world_size)
        if "source_fractions" in data.batch_sampling:
            sampler_type = (LongShortMixSampler if set(data.batch_sampling.source_fractions) ==
                            {"original_long", "original_short"} else FourSourceMixSampler)
        else:
            sampler_type = BatchMixSampler
        sampler = sampler_type(dataset, data.batch_sampling, cfg.seed, global_batch)
        print("Batch sampling: " + json.dumps({"groups": sampler.summary,
              "global_batches_per_epoch": sampler.batches,
              "cycle_global_batch_counts": sampler.batch_counts}), flush=True)
    elif data.get("epoch_sampling") is not None:
        sampler = EpochGroupSampler(dataset, data.epoch_sampling, cfg.seed)
        global_batch = int(data.per_device_batch_size) * int(cfg.trainer.world_size)
        print("Epoch sampling: " + json.dumps({
            "groups": sampler.summary, "samples": len(sampler),
            "full_global_batches": len(sampler) // global_batch,
            "drop_last_samples": len(sampler) % global_batch,
        }), flush=True)
    # Accelerate shards the ordinary dataloader exactly once across ranks.
    loader_kwargs = dict(
        batch_size=data.per_device_batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=data.num_workers,
        collate_fn=collate_examples if collate_fn is None else collate_fn,
        drop_last=True,
        persistent_workers=data.num_workers > 0,
        multiprocessing_context="spawn" if data.num_workers > 0 else None,
    )
    if data.num_workers > 0:
        loader_kwargs["prefetch_factor"] = int(data.get("prefetch_factor", 2))
    return DataLoader(dataset, **loader_kwargs)
