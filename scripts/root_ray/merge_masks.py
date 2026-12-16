#!/usr/bin/env python3
"""Left-join verified front_head background masks onto a prepared MPDS manifest."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REQUIRED_MASK_COLUMNS = ("frame_index", "front_head_table_mask", "front_head_floor_mask", "front_head_clothes_mask", "front_head_pants_mask", "front_head_robot_arm_mask")


def _write_json_atomic(path: Path, value: object) -> str:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            payload = json.dumps(value, ensure_ascii=False) + "\n"
            tmp.write(payload)
            tmp.flush()
            tmp.close()
            tmp_path.replace(path)
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()
        finally:
            tmp_path.unlink(missing_ok=True)


def _verify_mask_parquet(job: tuple[int, str, int]) -> tuple[int, str, int]:
    idx, mask_path_str, expected_frames = job
    mp = Path(mask_path_str).resolve(strict=True)
    pf = pq.ParquetFile(mp)
    names = set(pf.schema_arrow.names)
    missing_cols = [c for c in REQUIRED_MASK_COLUMNS if c not in names]
    if missing_cols:
        raise ValueError(f"Mask parquet missing columns {missing_cols}: {mp}")
    tbl = pq.read_table(mp, columns=["frame_index"], use_threads=False)
    fi = tbl["frame_index"].to_numpy()
    if len(fi) != expected_frames:
        raise ValueError(
            f"Mask parquet frame count mismatch ({len(fi)} != head_video_frames {expected_frames}): {mp}"
        )
    if not np.array_equal(fi, np.arange(expected_frames, dtype=fi.dtype)):
        raise ValueError(f"Mask parquet frame_index is not 0..{expected_frames - 1}: {mp}")
    return idx, str(mp), len(fi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    prepared = args.prepared.resolve(strict=True)
    main_manifest_path = prepared / "manifest.json"
    prev_manifest_path = args.previous.resolve(strict=True)

    main_bytes = main_manifest_path.read_bytes()
    main_sha256 = hashlib.sha256(main_bytes).hexdigest()
    manifest = json.loads(main_bytes.decode("utf-8"))
    prev_manifest = json.loads(prev_manifest_path.read_text(encoding="utf-8"))

    if prev_manifest.get("background_mask_camera") != "front_head":
        raise ValueError(
            f"Previous masked manifest camera is {prev_manifest.get('background_mask_camera')!r}, expected 'front_head'"
        )

    prev_by_mpds: dict[str, str] = {}
    for item in prev_manifest.get("episodes", []):
        mp_raw = item.get("mpds_path")
        mask_raw = item.get("background_masks_parquet")
        if not mp_raw or not mask_raw:
            continue
        mp_canon = str(Path(mp_raw).resolve())
        mask_canon = str(Path(mask_raw).resolve())
        if mp_canon in prev_by_mpds and prev_by_mpds[mp_canon] != mask_canon:
            raise ValueError(f"Conflicting mask paths for {mp_canon} in {prev_manifest_path}")
        prev_by_mpds[mp_canon] = mask_canon

    masked = copy.deepcopy(manifest)
    masked["background_mask_camera"] = "front_head"

    verify_jobs: list[tuple[int, str, int]] = []
    for idx, entry in enumerate(masked["episodes"]):
        mp_canon = str(Path(entry["mpds_path"]).resolve(strict=True))
        cand = prev_by_mpds.get(mp_canon)
        if cand is not None:
            if not Path(cand).is_file():
                raise FileNotFoundError(f"Previous manifest references missing mask parquet: {cand}")
            verify_jobs.append((idx, cand, int(entry["head_video_frames"])))
        else:
            entry["background_masks_parquet"] = None
            entry.pop("mask_rows", None)

    print(
        f"[merge_masks] total_episodes={len(masked['episodes'])} "
        f"matched_masks_to_verify={len(verify_jobs)} "
        f"missing_mask_original_only={len(masked['episodes']) - len(verify_jobs)}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, verified_path, n_frames in pool.map(_verify_mask_parquet, verify_jobs):
            entry = masked["episodes"][idx]
            entry["background_masks_parquet"] = verified_path
            # Recompute mask_rows strictly from new head_frame_indices
            head_idx = list(entry["head_frame_indices"])
            if len(head_idx) != len(entry["valid_rows"]):
                raise ValueError(f"head_frame_indices length != valid_rows for {entry['mpds_path']}")
            if any(h < 0 or h >= n_frames for h in head_idx):
                raise IndexError(f"head_frame_indices out of mask range [0, {n_frames}) for {entry['mpds_path']}")
            entry["mask_rows"] = head_idx

    # Strict element-by-element equality assertions against main manifest before writing
    assert len(masked["episodes"]) == len(manifest["episodes"])
    for m_ep, o_ep in zip(masked["episodes"], manifest["episodes"], strict=True):
        assert m_ep["dataset"] == o_ep["dataset"]
        assert m_ep["episode_index"] == o_ep["episode_index"]
        assert m_ep["mpds_path"] == o_ep["mpds_path"]
        assert m_ep.get("task_prompt") == o_ep.get("task_prompt")
        assert m_ep.get("mpds_body_cache") == o_ep.get("mpds_body_cache")
        assert m_ep["valid_rows"] == o_ep["valid_rows"]
        assert m_ep["head_frame_indices"] == o_ep["head_frame_indices"]

    out_path = prepared / "manifest_background_masks_tracked.json"
    masked_sha256 = _write_json_atomic(out_path, masked)

    # Audit breakdown by group (1209 / other_long / short) and dataset
    group_counts = Counter()
    by_dataset: dict[str, dict[str, int]] = defaultdict(lambda: {
        "total_episodes": 0,
        "masked_episodes": 0,
        "original_only_episodes": 0,
        "total_anchors": 0,
        "masked_anchors": 0,
        "original_only_anchors": 0,
    })
    for e in masked["episodes"]:
        ds = e["dataset"]
        ds_name = Path(ds).name
        tg = e.get("task_group") or ("long" if "long_jeans" in ds.lower() else "short")
        grp = "1209" if (tg == "long" and ds_name.startswith("1209_")) else ("other_long" if tg == "long" else "short")
        has_mask = bool(e.get("background_masks_parquet"))
        n_anc = len(e["valid_rows"])
        group_counts[f"{grp}_total_episodes"] += 1
        group_counts[f"{grp}_total_anchors"] += n_anc
        if has_mask:
            group_counts[f"{grp}_masked_episodes"] += 1
            group_counts[f"{grp}_masked_anchors"] += n_anc
        else:
            group_counts[f"{grp}_original_only_episodes"] += 1
            group_counts[f"{grp}_original_only_anchors"] += n_anc
        b = by_dataset[ds]
        b["total_episodes"] += 1
        b["total_anchors"] += n_anc
        if has_mask:
            b["masked_episodes"] += 1
            b["masked_anchors"] += n_anc
        else:
            b["original_only_episodes"] += 1
            b["original_only_anchors"] += n_anc

    audit = {
        "manifest_path": str(main_manifest_path),
        "manifest_sha256": main_sha256,
        "masked_manifest_path": str(out_path),
        "masked_manifest_sha256": masked_sha256,
        "previous_masked_manifest": str(prev_manifest_path),
        "group_counts": dict(sorted(group_counts.items())),
        "datasets_with_missing_masks": {
            ds: info for ds, info in sorted(by_dataset.items()) if info["original_only_episodes"] > 0
        },
    }
    _write_json_atomic(prepared / "mask_merge_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
