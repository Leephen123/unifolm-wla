#!/usr/bin/env python3
"""Lightweight login-node data & config audit for WLA PRoPE 5-node verification.

Checks manifest counts, short/long jeans split, HIL/eval/synthetic exclusion, file
existence, dataset statistics, table/floor appearance caches, and pretrained paths
without running bulk video decoding on the login node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from unifolm_wla.dataloader.full_pipeline import resolve_training_data
from unifolm_wla.model.modules.vlm.prope import parse_prope_config


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    prope_cfg = parse_prope_config(cfg)
    assert prope_cfg["enabled"] is True, "check.yaml must enable framework.prope"
    assert prope_cfg["geo_dim"] == 32
    assert prope_cfg["mode"] == "after_mrope"
    assert cfg.training_optimization == "blocks_worker"

    d = cfg.datasets.vla_data
    assert d.dataset_py == "mpds", f"Expected dataset_py='mpds', got {d.dataset_py!r}"
    assert int(d.per_device_batch_size) == 32
    assert int(d.history_frames) == 50
    assert list(d.image_size_wh) == [448, 320]
    assert int(cfg.trainer.max_train_steps) == 40000
    assert int(cfg.trainer.world_size) == 40
    assert int(cfg.trainer.global_batch) == 1280

    pretrained = Path(cfg.trainer.pretrained_checkpoint)
    assert pretrained.is_file() and pretrained.stat().st_size > 0, f"Missing pretrained checkpoint: {pretrained}"
    base_vlm = Path(cfg.framework.qwenvl.base_vlm)
    assert base_vlm.is_dir(), f"Missing base_vlm dir: {base_vlm}"
    assert (base_vlm / "config.json").is_file(), f"Missing config.json in {base_vlm}"

    manifest_path, recolor_prob = resolve_training_data(d)
    assert manifest_path.is_file(), f"Manifest missing: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("source_format") == "mpds"
    assert manifest.get("head_camera", "front_head") == d.get("head_camera", "front_head")

    episodes = manifest["episodes"]
    short_eps = long_eps = other_eps = 0
    short_anchors = long_anchors = other_anchors = 0
    hil_hits: list[str] = []
    eval_hits: list[str] = []
    synthetic_hits: list[str] = []
    missing_mpds: list[str] = []
    missing_body: list[str] = []
    missing_mask: list[str] = []
    datasets_seen: Counter[str] = Counter()

    for idx, ep in enumerate(episodes):
        ds = str(ep.get("dataset", ""))
        ds_name = Path(ds).name
        ds_low = ds.lower()
        mpds_path = str(ep.get("mpds_path", ""))
        mpds_low = mpds_path.lower()
        n_rows = len(ep.get("valid_rows", []))
        assert n_rows > 0, f"Episode {idx} has empty valid_rows"

        if "hil" in ds_low or "hil" in mpds_low:
            hil_hits.append(ds)
        if "_eval" in ds_low or "/eval/" in ds_low:
            eval_hits.append(ds)
        if ep.get("synthetic", False) or "synthetic" in ds_low:
            synthetic_hits.append(ds)

        datasets_seen[ds_name] += 1
        if "short" in ds_low:
            short_eps += 1
            short_anchors += n_rows
        elif "long" in ds_low:
            long_eps += 1
            long_anchors += n_rows
        else:
            other_eps += 1
            other_anchors += n_rows

        if not Path(mpds_path).is_file():
            missing_mpds.append(mpds_path)
        body = ep.get("mpds_body_cache")
        if body and not Path(body).is_file():
            missing_body.append(str(body))
        mask = ep.get("background_masks_parquet")
        if d.get("table_appearance") is not None:
            if not mask or not Path(mask).is_file():
                missing_mask.append(str(mask))

    assert not hil_hits, f"HIL entries leaked into manifest: {hil_hits[:5]}"
    assert not eval_hits, f"Eval entries leaked into manifest: {eval_hits[:5]}"
    assert not synthetic_hits, f"Synthetic entries leaked into manifest: {synthetic_hits[:5]}"
    assert not missing_mpds, f"Missing {len(missing_mpds)} mpds_path files, e.g. {missing_mpds[:3]}"
    assert not missing_body, f"Missing {len(missing_body)} mpds_body_cache files, e.g. {missing_body[:3]}"
    assert not missing_mask, f"Missing {len(missing_mask)} background_masks_parquet files, e.g. {missing_mask[:3]}"

    total_eps = len(episodes)
    total_anchors = short_anchors + long_anchors + other_anchors
    assert len(datasets_seen) == 146, f"Expected 146 datasets, got {len(datasets_seen)}"
    assert total_eps == 12198, f"Expected 12198 episodes, got {total_eps}"
    assert total_anchors == 7989683, f"Expected 7989683 anchors, got {total_anchors}"
    assert short_eps == 9685 and short_anchors == 5861955, (short_eps, short_anchors)
    assert long_eps == 2513 and long_anchors == 2127728, (long_eps, long_anchors)
    assert other_eps == 0

    stats_path = Path(d.statistics_path)
    assert stats_path.is_file()
    stats = json.loads(stats_path.read_text(encoding="utf-8"))["full_pipeline"]
    for section, dim in (("state", 47), ("action", 114)):
        off = np.asarray(stats[section]["offset"], dtype=np.float64)
        sc = np.asarray(stats[section]["scale"], dtype=np.float64)
        assert off.shape == (dim,) and sc.shape == (dim,)
        assert np.isfinite(off).all() and np.isfinite(sc).all() and (sc > 0).all()

    ta = d.get("table_appearance")
    ta_info = {}
    if ta is not None:
        table_cache = Path(ta.cache_dir)
        floor_cache = Path(ta.floor_cache_dir)
        assert table_cache.is_dir(), f"Missing table cache dir: {table_cache}"
        assert floor_cache.is_dir(), f"Missing floor cache dir: {floor_cache}"
        ta_info = {
            "table_cache_dir": str(table_cache),
            "table_cache_entries": sum(1 for _ in table_cache.iterdir()),
            "floor_cache_dir": str(floor_cache),
            "floor_cache_entries": sum(1 for _ in floor_cache.iterdir()),
            "floor_textures": list(ta.get("floor_textures") or []),
            "unified_probability": float(ta.get("unified_probability", 0.0)),
        }

    report = {
        "status": "PASS",
        "config_path": str(args.config.resolve()),
        "config_sha256": sha256_file(args.config),
        "manifest_path": str(manifest_path.resolve()),
        "statistics_path": str(stats_path.resolve()),
        "pretrained_checkpoint": str(pretrained.resolve()),
        "base_vlm": str(base_vlm.resolve()),
        "prope": prope_cfg,
        "datasets": len(datasets_seen),
        "episodes": total_eps,
        "valid_anchors": total_anchors,
        "short_jeans": {"episodes": short_eps, "anchors": short_anchors},
        "long_jeans": {"episodes": long_eps, "anchors": long_anchors},
        "other": {"episodes": other_eps, "anchors": other_anchors},
        "hil_count": len(hil_hits),
        "eval_count": len(eval_hits),
        "synthetic_count": len(synthetic_hits),
        "recolor_probability": recolor_prob,
        "table_appearance": ta_info,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"PASS: audited {len(datasets_seen)} datasets, {total_eps} episodes "
        f"(short={short_eps}, long={long_eps}), {total_anchors} anchors, HIL=0, eval=0, synthetic=0"
    )


if __name__ == "__main__":
    main()
