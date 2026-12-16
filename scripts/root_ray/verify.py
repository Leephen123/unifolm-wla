#!/usr/bin/env python3
"""Multi-stage acceptance verification for G1 legacy RealSense dynamic Root-Ray + Fourier."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
from omegaconf import OmegaConf
import torch

REPO = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_stage_data(cfg: Any, out_dir: Path) -> dict[str, Any]:
    from scripts.root_ray.build_eval_geometry import load_eval_geometry_index, lookup_episode_anchor_geometry
    from unifolm_wla.dataloader.full_pipeline import (
        FullPipelineDataset,
        build_full_pipeline_dataloader,
        pad_resize,
        resolve_training_data,
    )
    from unifolm_wla.dataloader.mpds_backend import _load_delta_yaw_cache, clear_mpds_caches, read_mpds_sample
    from unifolm_wla.dataloader.recolor_config import resolve_floor_textures, resolve_training_palettes
    from unifolm_wla.model.modules.vlm.root_ray import RootRayResidualEncoder, build_fixed_ray_table, parse_root_ray_config

    vla = cfg.datasets.vla_data
    rr_cfg = parse_root_ray_config(cfg)
    assert rr_cfg["enabled"], "Expected framework.root_ray.enabled=True"
    assert not bool(cfg.framework.get("prope", {}).get("enabled", False)), "Expected prope.enabled=False"

    main_mp = Path(vla.manifest_path).resolve(strict=True)
    masked_mp = Path(vla.background_recolor_manifest_path).resolve(strict=True)
    stats_p = Path(vla.statistics_path).resolve(strict=True)
    cal_p = Path(rr_cfg["calibration_path"]).resolve(strict=True)
    cal_sha = _sha256(cal_p)

    sel_manifest, prob = resolve_training_data(vla)
    assert Path(sel_manifest).resolve() == masked_mp, (sel_manifest, masked_mp)
    assert prob == 0.0

    main_manifest = json.loads(main_mp.read_text(encoding="utf-8"))
    masked_manifest = json.loads(masked_mp.read_text(encoding="utf-8"))
    stats = json.loads(stats_p.read_text(encoding="utf-8"))["full_pipeline"]
    cal = json.loads(cal_p.read_text(encoding="utf-8"))

    # 1. Check statistics finiteness & shapes
    so = np.asarray(stats["state"]["offset"], dtype=np.float64)
    ss = np.asarray(stats["state"]["scale"], dtype=np.float64)
    ao = np.asarray(stats["action"]["offset"], dtype=np.float64)
    asc = np.asarray(stats["action"]["scale"], dtype=np.float64)
    assert so.shape == ss.shape == (47,) and np.isfinite(so).all() and np.isfinite(ss).all() and (ss > 0).all()
    assert ao.shape == asc.shape == (114,) and np.isfinite(ao).all() and np.isfinite(asc).all() and (asc > 0).all()

    # 2. Check calibration, fixed ray table, and FP32 buffer preservation across .bfloat16()/.float()
    table = build_fixed_ray_table(cal_p)
    assert table["calibration_id"] == cal["version"] == "legacy-rgb-root-v2"
    assert table["max_reproj_err_px"] < 0.01
    assert int(table["valid_center"].sum()) == 112

    enc_fp32_chk = RootRayResidualEncoder(calibration_path=cal_p, vl_hidden_dim=2560, num_frequencies=6, hidden_dim=256, zero_init=False)
    r_orig, f_orig = enc_fp32_chk.ray_cam.clone(), enc_fp32_chk.freqs.clone()
    enc_fp32_chk.bfloat16()
    assert enc_fp32_chk.ray_cam.dtype == enc_fp32_chk.freqs.dtype == torch.float32
    assert torch.equal(r_orig, enc_fp32_chk.ray_cam) and torch.equal(f_orig, enc_fp32_chk.freqs)
    assert enc_fp32_chk.ray_mlp[0].weight.dtype == torch.bfloat16
    enc_fp32_chk.float()
    assert torch.equal(r_orig, enc_fp32_chk.ray_cam) and torch.equal(f_orig, enc_fp32_chk.freqs)

    # 3. Check enhancement assets
    palettes = resolve_training_palettes(vla)
    floors = resolve_floor_textures(vla.table_appearance.floor_textures)
    assert len(palettes) == 18 and len(vla.table_appearance.extra_colors) == 1 and len(floors) == 10
    assert float(vla.table_appearance.unified_probability) == 0.5

    # 4. Manifest alignment, task labels, robot/task/dataset counts
    eps_main = main_manifest["episodes"]
    eps_mask = masked_manifest["episodes"]
    assert len(eps_main) == len(eps_mask) and len(eps_main) > 0

    by_robot = Counter()
    by_task = Counter()
    by_dataset: dict[str, dict[str, Any]] = {}
    first_entry_per_ds: dict[str, dict[str, Any]] = {}
    sample_long_masked = sample_short_masked = sample_1209_nomask = None
    reused_frame_checked = 0
    invalid_geo_checked = 0

    for em, ek in zip(eps_main, eps_mask, strict=True):
        assert em["dataset"] == ek["dataset"]
        assert em["episode_index"] == ek["episode_index"]
        assert em["mpds_path"] == ek["mpds_path"]
        assert em["valid_rows"] == ek["valid_rows"]
        assert em["head_frame_indices"] == ek["head_frame_indices"]
        assert em["task_prompt"] == ek["task_prompt"]
        ds = ek["dataset"]
        ds_name = Path(ds).name
        tg = ek.get("task_group") or ("long" if "long_jeans" in ds.lower() else "short")
        expected_prompt = "fold the long jeans" if tg == "long" else "fold the short jeans"
        assert ek["task_prompt"] == expected_prompt, (ds_name, ek["task_prompt"], expected_prompt)
        sn = str(ek.get("root_sn", ""))
        assert sn in ("5", "6", "8"), (ds_name, ek["episode_index"], sn)
        n_anc = len(ek["valid_rows"])
        n_gok = int(ek["geometry_valid_anchors"])
        n_gbad = int(ek["geometry_invalid_anchors"])
        assert n_gok + n_gbad == n_anc
        has_mask = bool(ek.get("background_masks_parquet"))

        by_robot[f"sn{sn}_episodes"] += 1
        by_robot[f"sn{sn}_anchors"] += n_anc
        by_robot[f"sn{sn}_geo_valid"] += n_gok
        by_robot[f"sn{sn}_geo_invalid"] += n_gbad
        by_task[f"{tg}_episodes"] += 1
        by_task[f"{tg}_anchors"] += n_anc
        by_task[f"{tg}_masked_episodes" if has_mask else f"{tg}_original_only_episodes"] += 1
        by_task[f"{tg}_masked_anchors" if has_mask else f"{tg}_original_only_anchors"] += n_anc

        drec = by_dataset.setdefault(ds, {
            "dataset_name": ds_name,
            "task_group": tg,
            "episodes": 0,
            "anchors": 0,
            "geo_valid_anchors": 0,
            "geo_invalid_anchors": 0,
            "masked_episodes": 0,
            "original_only_episodes": 0,
        })
        drec["episodes"] += 1
        drec["anchors"] += n_anc
        drec["geo_valid_anchors"] += n_gok
        drec["geo_invalid_anchors"] += n_gbad
        if has_mask:
            drec["masked_episodes"] += 1
        else:
            drec["original_only_episodes"] += 1

        if ds not in first_entry_per_ds:
            first_entry_per_ds[ds] = ek
        if tg == "long" and has_mask and sample_long_masked is None:
            sample_long_masked = ek
        if tg == "short" and has_mask and sample_short_masked is None:
            sample_short_masked = ek
        if tg == "long" and ds_name.startswith("1209_") and not has_mask and sample_1209_nomask is None:
            sample_1209_nomask = ek

    assert len(first_entry_per_ds) == 147, f"Expected 147 datasets, got {len(first_entry_per_ds)}"
    assert sample_long_masked and sample_short_masked and sample_1209_nomask

    # 5. Decode at least one real anchor per dataset (all 147)
    print(f"[verify:data] decoding real anchors across all {len(first_entry_per_ds)} datasets...", flush=True)
    for ds_idx, (ds, entry) in enumerate(sorted(first_entry_per_ds.items()), 1):
        vrows = entry["valid_rows"]
        check_rows = sorted({vrows[0], vrows[len(vrows) // 2], vrows[-1]}) if ds_idx <= 10 else [vrows[0]]
        cache = _load_delta_yaw_cache(entry["mpds_body_cache"])
        assert cache["geometry_calibration_id"] == "legacy-rgb-root-v2"
        hfi = cache["cam_frame_indices"][:, 0]
        frame_to_rows: dict[int, list[int]] = defaultdict(list)
        for r_i, fr in enumerate(hfi.tolist()):
            frame_to_rows[fr].append(r_i)
        for fr, rlist in frame_to_rows.items():
            if len(rlist) >= 2:
                T0 = cache["T_root_from_rgb"][rlist[0]]
                for r_other in rlist[1:]:
                    assert np.array_equal(T0, cache["T_root_from_rgb"][r_other])
                    assert cache["geometry_valid"][rlist[0]] == cache["geometry_valid"][r_other]
                reused_frame_checked += 1
                break
        for r in check_rows:
            imgs, raw_s, s_ok, act, h_raw, h_val, _p, geo = read_mpds_sample(
                entry["mpds_path"], r,
                head_camera=vla.head_camera, history_frames=int(vla.history_frames),
                layout=entry["mpds_layout"], body_cache=entry["mpds_body_cache"],
                return_geometry=True,
            )
            assert len(imgs) == 3 and imgs[0].size == (424, 240)
            assert all(pad_resize(im).size == (448, 320) for im in imgs)
            assert raw_s.shape == (47,) and np.isfinite(raw_s).all()
            assert act.shape == (50, 114) and np.isfinite(act).all()
            assert h_raw.shape == (50, 47) and h_val.shape == (50,)
            T = geo["T_root_from_rgb"]
            assert T.shape == (3, 4) and np.isfinite(T).all()
            if geo["geometry_valid"]:
                R = T[:3, :3].astype(np.float64)
                assert np.max(np.abs(R.T @ R - np.eye(3))) < 1e-4
                assert abs(np.linalg.det(R) - 1.0) < 1e-4
            else:
                invalid_geo_checked += 1

    for ek in eps_mask:
        if int(ek["geometry_invalid_anchors"]) > 0:
            cache = _load_delta_yaw_cache(ek["mpds_body_cache"])
            bad_rows = np.nonzero(~cache["geometry_valid"])[0]
            r_bad = int(bad_rows[0])
            imgs, raw_s, s_ok, act, h_raw, h_val, _p, geo = read_mpds_sample(
                ek["mpds_path"], r_bad,
                head_camera=vla.head_camera, history_frames=int(vla.history_frames),
                layout=ek["mpds_layout"], body_cache=ek["mpds_body_cache"],
                return_geometry=True,
            )
            assert not geo["geometry_valid"] and np.isfinite(geo["T_root_from_rgb"]).all()
            invalid_geo_checked += 1
            break

    # 6. Ray sensitivity to waist pose change + NaN-free invalid geometry check
    from model_server.unifolm_wla_action_adapter import compute_root_from_rgb_3x4
    T_a = compute_root_from_rgb_3x4([0.0, 0.0, 0.0], calibration=cal, root_sn="5")
    T_b = compute_root_from_rgb_3x4([0.2, -0.1, 0.15], calibration=cal, root_sn="5")
    T_batch = torch.from_numpy(np.stack([T_a, T_b, np.eye(3, 4, dtype=np.float32)], axis=0))
    v_batch = torch.tensor([True, True, False], dtype=torch.bool)
    res = enc_fp32_chk.compute_residual(T_batch, v_batch)
    assert torch.isfinite(res).all()
    assert torch.all(res[2] == 0)
    assert torch.all(res[0, ~enc_fp32_chk.valid_center] == 0)
    assert (res[0, enc_fp32_chk.valid_center] - res[1, enc_fp32_chk.valid_center]).abs().max().item() > 1e-4

    # 7. DataLoader & REAL 10,000-call TableAppearance acceptance (no simulated Bernoulli filler!)
    print("[verify:data] running DataLoader & REAL 10,000-call TableAppearance acceptance...", flush=True)
    from unittest.mock import patch as _patch
    import unifolm_wla.dataloader.table_appearance as ta_mod

    cfg_dl = copy.deepcopy(cfg)
    cfg_dl.datasets.vla_data.num_workers = 0
    loader = build_full_pipeline_dataloader(cfg_dl)
    ds_obj: FullPipelineDataset = loader.dataset
    assert ds_obj.allow_missing_mask is True and ds_obj.require_root_ray is True
    ta = ds_obj.table_appearance
    assert ta is not None

    idx_1209 = next(i for i, e in enumerate(ds_obj.episodes) if e["mpds_path"] == sample_1209_nomask["mpds_path"])
    flat_1209 = 0 if idx_1209 == 0 else int(ds_obj.ends[idx_1209 - 1])
    ex_1209 = ds_obj[flat_1209]
    assert ex_1209["table_appearance"] == "original" and ex_1209["lang"] == "fold the long jeans"
    assert ex_1209["T_root_from_rgb"].shape == (3, 4) and np.isfinite(ex_1209["T_root_from_rgb"]).all()

    aug_boundary_checks = {}
    for label, ep_entry in [("long_masked", sample_long_masked), ("short_masked", sample_short_masked)]:
        ep_idx_in_ds = next(i for i, e in enumerate(ds_obj.episodes) if e["mpds_path"] == ep_entry["mpds_path"])
        flat_idx = 0 if ep_idx_in_ds == 0 else int(ds_obj.ends[ep_idx_in_ds - 1])
        chosen_offset = 0
        for off in range(min(50, len(ep_entry["valid_rows"]))):
            r = ep_entry["valid_rows"][off]
            mr = ep_entry["mask_rows"][r]
            raw_imgs, _, _, _, _, _, _, _ = read_mpds_sample(
                ep_entry["mpds_path"], r, head_camera=vla.head_camera, history_frames=0,
                layout=ep_entry["mpds_layout"], body_cache=ep_entry["mpds_body_cache"], return_geometry=True,
            )
            _real_random = np.random.random
            def _make_first(v):
                calls = [0]
                def _fn(*a, **kw):
                    calls[0] += 1
                    if calls[0] == 1 and not a and not kw:
                        return v
                    return _real_random(*a, **kw)
                return _fn
            np.random.seed(12345)
            with _patch.object(np.random, "random", side_effect=_make_first(0.49)):
                img_hit, app_hit = ta(raw_imgs[0], ep_entry, mr)
            np.random.seed(12345)
            with _patch.object(np.random, "random", side_effect=_make_first(0.50)):
                img_miss, app_miss = ta(raw_imgs[0], ep_entry, mr)
            if app_hit != "empty_table_mask":
                assert app_miss == "original"
                assert np.array_equal(np.asarray(img_miss), np.asarray(raw_imgs[0]))
                assert not np.array_equal(np.asarray(img_hit), np.asarray(raw_imgs[0]))
                chosen_offset = off
                aug_boundary_checks[label] = {
                    "anchor_offset": off,
                    "p_0p49_appearance": app_hit,
                    "p_0p50_appearance": app_miss,
                }
                break
        assert label in aug_boundary_checks
        ex1 = ds_obj[flat_idx + chosen_offset]
        ex2 = ds_obj[flat_idx + chosen_offset]
        assert np.array_equal(np.asarray(ex1["image"][1]), np.asarray(ex2["image"][1]))
        assert np.array_equal(np.asarray(ex1["image"][2]), np.asarray(ex2["image"][2]))
        assert ex1["head_frame_index"] == ex2["head_frame_index"]
        assert np.array_equal(ex1["T_root_from_rgb"], ex2["T_root_from_rgb"])
        assert np.array_equal(ex1["action"], ex2["action"])

    valid_ep = sample_long_masked
    valid_off = aug_boundary_checks["long_masked"]["anchor_offset"]
    r_v = valid_ep["valid_rows"][valid_off]
    mr_v = valid_ep["mask_rows"][r_v]
    raw_imgs_v, _, _, _, _, _, _, _ = read_mpds_sample(
        valid_ep["mpds_path"], r_v, head_camera=vla.head_camera, history_frames=0,
        layout=valid_ep["mpds_layout"], body_cache=valid_ep["mpds_body_cache"], return_geometry=True,
    )
    with _patch.object(np.random, "random", return_value=0.10):
        with _patch.object(ta_mod, "_surface_frame", return_value=None):
            img_inv_t, app_inv_t = ta(raw_imgs_v[0], valid_ep, mr_v)
    assert app_inv_t == "empty_table_mask" and np.array_equal(np.asarray(img_inv_t), np.asarray(raw_imgs_v[0]))
    real_sf = ta_mod._surface_frame
    def _no_floor(cache, entry, row, size, surface):
        return None if surface == "floor" else real_sf(cache, entry, row, size, surface)
    np.random.seed(999)
    with _patch.object(np.random, "random", return_value=0.10):
        with _patch.object(ta_mod, "_surface_frame", side_effect=_no_floor):
            img_nof, app_nof = ta(raw_imgs_v[0], valid_ep, mr_v)
    assert app_nof == "color" and not np.array_equal(np.asarray(img_nof), np.asarray(raw_imgs_v[0]))
    aug_boundary_checks["invalid_table_appearance"] = app_inv_t
    aug_boundary_checks["missing_floor_appearance"] = app_nof

    # 10,000 REAL TableAppearance calls (zero simulation!)
    np.random.seed(42)
    real_calls = 10000
    real_app_counts = Counter()
    for _ in range(real_calls):
        _, app = ta(raw_imgs_v[0], valid_ep, mr_v)
        real_app_counts[app] += 1
    real_hits = sum(v for k, v in real_app_counts.items() if k not in ("original", "empty_table_mask"))
    trigger_rate_10k_real = real_hits / real_calls
    assert 0.48 <= trigger_rate_10k_real <= 0.52, f"Real 10k trigger rate out of [0.48, 0.52]: {trigger_rate_10k_real}"

    total_anchors = int(masked_manifest["valid_anchors"])
    masked_anchors = sum(len(e["valid_rows"]) for e in eps_mask if e.get("background_masks_parquet"))
    est_global_aug_rate = trigger_rate_10k_real * (masked_anchors / total_anchors)

    # 8. Shared geometry_index validation eligibility check (NEVER pass on 0 valid primary windows!)
    geo_idx_path = cfg.validation.get("geometry_index") if hasattr(cfg.validation, "get") else None
    if not geo_idx_path:
        raise ValueError(
            "validation.geometry_index is required for trainable Root-Ray PASS; "
            "run scripts.root_ray.build_eval_geometry first."
        )
    geo_index = load_eval_geometry_index(geo_idx_path, expected_calibration_sha256=cal_sha)
    ds_id = str(cfg.validation.get("dataset_id") or geo_index["dataset_id"])
    primary_eps = [int(e) for e in (cfg.validation.get("primary_episodes") or geo_index["primary_episodes"])]
    historical_eps = [int(e) for e in (cfg.validation.get("historical_episodes") or geo_index.get("historical_episodes", []))]
    val_ref = Path(cfg.validation.reference).resolve(strict=True)

    prim_valid_w = 0
    prim_total_w = 0
    hist_total_w = 0
    for eid in primary_eps:
        with np.load(val_ref / f"episode-{eid}.npz", allow_pickle=False) as pz:
            anc = np.asarray(pz["anchors"], dtype=np.int64)
        T_ep, v_ep, ep_meta = lookup_episode_anchor_geometry(geo_index, ds_id, eid, anc)
        assert ep_meta["role"] == "primary" and T_ep.shape == (len(anc), 3, 4) and np.isfinite(T_ep).all()
        prim_total_w += len(anc)
        prim_valid_w += int(v_ep.sum())
    for eid in historical_eps:
        with np.load(val_ref / f"episode-{eid}.npz", allow_pickle=False) as pz:
            anc = np.asarray(pz["anchors"], dtype=np.int64)
        T_ep, v_ep, ep_meta = lookup_episode_anchor_geometry(geo_index, ds_id, eid, anc)
        assert T_ep.shape == (len(anc), 3, 4) and np.isfinite(T_ep).all()
        hist_total_w += len(anc)

    if prim_valid_w == 0 or prim_valid_w != int(geo_index["expected_primary_valid_windows"]):
        raise RuntimeError(
            f"Primary geometry validation ineligible: valid={prim_valid_w}/{prim_total_w} "
            f"(expected {geo_index['expected_primary_valid_windows']})"
        )

    clear_mpds_caches()
    report = {
        "stage": "data",
        "status": "PASS",
        "training_data_check": "PASS",
        "geometry_validation_eligibility": "PASS",
        "manifest_sha256": _sha256(main_mp),
        "masked_manifest_sha256": _sha256(masked_mp),
        "statistics_sha256": _sha256(stats_p),
        "calibration_sha256": cal_sha,
        "calibration_id": table["calibration_id"],
        "ray_table_max_reproj_err_px": table["max_reproj_err_px"],
        "fp32_buffer_guard": "PASS",
        "datasets_total": len(by_dataset),
        "episodes_total": len(eps_mask),
        "anchors_total": total_anchors,
        "masked_anchors": masked_anchors,
        "original_only_anchors": total_anchors - masked_anchors,
        "reused_frame_groups_checked": reused_frame_checked,
        "invalid_geo_anchors_checked": invalid_geo_checked,
        "by_robot": dict(sorted(by_robot.items())),
        "by_task": dict(sorted(by_task.items())),
        "augmentation_checks": {
            "palettes": len(palettes),
            "extra_colors": len(vla.table_appearance.extra_colors),
            "floor_textures": len(floors),
            "boundary_checks": aug_boundary_checks,
            "real_calls_count": real_calls,
            "real_appearance_counts": dict(real_app_counts),
            "valid_mask_real_trigger_rate_10k": trigger_rate_10k_real,
            "estimated_global_aug_rate": est_global_aug_rate,
        },
        "geometry_validation": {
            "geometry_index": str(Path(geo_idx_path).resolve()),
            "dataset_id": ds_id,
            "primary_episodes": primary_eps,
            "primary_valid_windows": prim_valid_w,
            "primary_total_windows": prim_total_w,
            "primary_coverage": float(prim_valid_w / max(1, prim_total_w)),
            "historical_episodes": historical_eps,
            "historical_total_windows": hist_total_w,
            "counts_by_robot": geo_index.get("counts_by_robot"),
            "dedup_overlap_count": geo_index.get("dedup_overlap_count"),
            "scope_note": geo_index.get("scope_note"),
        },
        "by_dataset": by_dataset,
    }
    out_p = out_dir / "verify_data.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    brief = {k: v for k, v in report.items() if k != "by_dataset"}
    print(json.dumps(brief, indent=2, ensure_ascii=False), flush=True)
    return report


def run_stage_single(cfg: Any, out_dir: Path) -> dict[str, Any]:
    assert torch.cuda.is_available(), "--stage single requires a CUDA GPU"
    from safetensors.torch import load_file, save_file
    from examples.unifolm_wla.optimized_inference.runtime import Runtime
    from examples.unifolm_wla.train_full_pipeline import load_base
    from examples.unifolm_wla.training_fusion import apply_candidate
    from examples.unifolm_wla.training_validation import compare_standard_and_optimized_inference
    from examples.unifolm_wla.training_worker_inputs import CPUInputsCollator, _patchify_images_gpu, use_worker_inputs
    from unifolm_wla.dataloader.full_pipeline import STATE_SLOTS, FullPipelineDataset, resolve_training_data
    from unifolm_wla.model.framework.base_framework import build_framework

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    vla = cfg.datasets.vla_data
    manifest_p, _ = resolve_training_data(vla)
    ds = FullPipelineDataset(
        manifest_p, vla.statistics_path, int(vla.history_frames),
        head_camera=vla.head_camera, prompt_mode=vla.prompt_mode,
        allow_missing_mask=True, require_root_ray=True,
        root_ray_head_role=str(cfg.framework.root_ray.head_role),
    )
    raw_examples = [ds[0], ds[min(10, len(ds) - 1)], ds[min(500, len(ds) - 1)], ds[min(1000, len(ds) - 1)]]
    assert all(bool(e["geometry_valid"]) for e in raw_examples[:2])

    # 1. Build model WITH root_ray enabled (zero_init=True) and load Base checkpoint
    print("[verify:single] building Root-Ray model & verifying load_base + FP32 geometry buffers...", flush=True)
    model_rr = build_framework(cfg).to(device)
    load_report = load_base(model_rr, cfg.trainer.pretrained_checkpoint)
    assert len(load_report["newly_initialized_root_ray"]) == 4
    enc = model_rr.qwen_vl_interface.model.root_ray_encoder
    assert sum(p.numel() for p in enc.parameters()) == 678144
    assert torch.all(enc.ray_mlp[2].weight == 0) and torch.all(enc.ray_mlp[2].bias == 0)

    # Verify FP32 geometry buffer preservation across .bfloat16() / .float() on GPU
    # (test on VLM submodule which is natively bf16, and on an encoder copy, so model_rr dtypes stay identical to model_off)
    enc.assert_fp32_geometry_buffers()
    enc_dtype_probe = copy.deepcopy(enc).to(device)
    enc_dtype_probe.bfloat16()
    enc_dtype_probe.assert_fp32_geometry_buffers()
    enc_dtype_probe.float()
    enc_dtype_probe.assert_fp32_geometry_buffers()
    del enc_dtype_probe

    # Verify visual.merger spatial token order (10x14 row-major)
    with torch.inference_mode():
        test_img = np.zeros((320, 448, 3), dtype=np.uint8)
        for yy in range(10):
            for xx in range(14):
                test_img[yy * 32 : (yy + 1) * 32, xx * 32 : (xx + 1) * 32, 0] = yy * 25
                test_img[yy * 32 : (yy + 1) * 32, xx * 32 : (xx + 1) * 32, 1] = xx * 18
        ip = model_rr.qwen_vl_interface.processor.image_processor
        pv = _patchify_images_gpu(
            torch.from_numpy(test_img[None]).to(device),
            torch.tensor(ip.image_mean, device=device, dtype=torch.float32),
            torch.tensor(ip.image_std, device=device, dtype=torch.float32),
            int(ip.patch_size), int(ip.temporal_patch_size), int(ip.merge_size),
        )
        pv_4 = pv.reshape(140, 4, -1).mean(dim=1)
        assert not torch.allclose(pv_4[0], pv_4[13]) and not torch.allclose(pv_4[0], pv_4[9 * 14])

    # 2. Compare disabled vs zero-init enabled predict_action with fixed noise
    print("[verify:single] comparing disabled vs zero-init enabled predict_action...", flush=True)
    cfg_off = copy.deepcopy(cfg)
    cfg_off.framework.root_ray.enabled = False
    model_off = build_framework(cfg_off).to(device)
    sd_rr = {k: v for k, v in model_rr.state_dict().items() if "root_ray_encoder" not in k}
    res_off = model_off.load_state_dict(sd_rr, strict=True)
    assert not res_off.missing_keys and not res_off.unexpected_keys
    model_rr.eval()
    model_off.eval()

    fixed_noise = torch.randn((2, 50, 114), device=device, dtype=torch.float32)
    ex2 = copy.deepcopy(raw_examples[:2])
    with torch.inference_mode():
        pred_off = model_off.predict_action(copy.deepcopy(ex2), initial_noise=fixed_noise.clone())["normalized_actions"]
        pred_rr0 = model_rr.predict_action(copy.deepcopy(ex2), initial_noise=fixed_noise.clone())["normalized_actions"]
        pred_rr0_rep = model_rr.predict_action(copy.deepcopy(ex2), initial_noise=fixed_noise.clone())["normalized_actions"]
    zero_init_diff = float(np.max(np.abs(pred_off - pred_rr0)))
    repeat_diff = float(np.max(np.abs(pred_rr0 - pred_rr0_rep)))
    print(f"  zero_init max_abs_diff={zero_init_diff:.3e}, repeat_diff={repeat_diff:.3e}", flush=True)
    assert zero_init_diff <= max(1e-5, repeat_diff * 2 + 1e-6), (zero_init_diff, repeat_diff)

    # Also test compare_standard_and_optimized_inference with root_ray disabled (Section 4)
    so, ss = ds.so, ds.ss
    def _unpack_raw(ex_item):
        h_raw = ex_item["state_history"][:, STATE_SLOTS] * ss + so
        c_raw = ex_item["state"][STATE_SLOTS] * ss + so
        raw51 = np.concatenate([h_raw, c_raw[None]], axis=0).astype(np.float32)
        h_ok = ex_item["state_history_mask"].any(axis=-1)
        v51 = np.concatenate([h_ok, [bool(ex_item["state_mask"].any())]]).astype(np.float32)
        return raw51, v51

    prompt_str = raw_examples[0]["lang"]
    ex_cmp_base = copy.deepcopy(raw_examples[:2])
    ex_cmp_base[0]["lang"] = prompt_str
    ex_cmp_base[1]["lang"] = prompt_str
    s0, v0 = _unpack_raw(ex_cmp_base[0])
    s1, v1 = _unpack_raw(ex_cmp_base[1])
    states_np = np.stack([s0, s1], axis=0)
    hvalid_np = np.stack([v0, v1], axis=0)
    noise_cmp = torch.randn((2, 50, 114), device=device, dtype=torch.bfloat16)
    roles_3 = list(ex_cmp_base[0]["image_roles"])
    cam_ids_3 = [0, 0, 0]

    cmp_disabled = compare_standard_and_optimized_inference(
        model_off, cfg_off, copy.deepcopy(ex_cmp_base),
        raw_states=states_np, history_valid=hvalid_np, initial_noise=noise_cmp,
        roles=roles_3, camera_ids=cam_ids_3, compile_model=False,
    )
    print(f"  compare(root_ray=False): std_vs_opt={cmp_disabled['std_vs_opt']}", flush=True)

    del model_off
    torch.cuda.empty_cache()

    # 3. 2-step gradient & weight update test + verify T_root_from_rgb stays exact FP32 entering compute_residual
    print("[verify:single] running 2-step gradient, FP32-T guard & 4-slot compaction check...", flush=True)
    collator = CPUInputsCollator(cfg)

    ex_4slot = copy.deepcopy(raw_examples[0])
    ex_4slot["image"] = [ex_4slot["image"][0], ex_4slot["image"][0], ex_4slot["image"][1], ex_4slot["image"][2]]
    ex_4slot["image_roles"] = ["head_left", "head_right", "cam_wrist_left", "cam_wrist_right"]
    ex_4slot["camera_ids"] = [0, 0, 0, 0]
    ex_4slot["image_valid"] = np.array([True, False, True, True], dtype=bool)
    ex_4slot["root_ray_head_index"] = 0
    compacted_batch = collator([ex_4slot, copy.deepcopy(raw_examples[1])])
    assert compacted_batch["prepared_inputs"]["raw_images_u8"].shape[0] == 6
    assert compacted_batch["examples"][0]["image_roles"] == ["head_left", "cam_wrist_left", "cam_wrist_right"]

    model_rr.cpu()
    torch.cuda.empty_cache()
    model_train = copy.deepcopy(model_rr).to(device)
    model_train.train()
    model_train.qwen_vl_interface.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    apply_candidate(model_train, "blocks")
    use_worker_inputs(model_train)
    opt = torch.optim.AdamW(model_train.parameters(), lr=3.5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-8, foreach=False)

    batch_cpu = collator(copy.deepcopy(raw_examples[:2]))
    T_cpu_orig = batch_cpu["prepared_tensors"]["T_root_from_rgb"].clone()
    assert T_cpu_orig.dtype == torch.float32

    # Hook compute_residual to verify T_root_from_rgb is NEVER downgraded to bf16 before geometry math
    enc_tr = model_train.qwen_vl_interface.model.root_ray_encoder
    orig_compute_res = enc_tr.compute_residual
    seen_T_dtypes = []
    seen_T_exact = []
    def _checked_compute_res(T_in, v_in):
        seen_T_dtypes.append(T_in.dtype)
        seen_T_exact.append(bool(torch.equal(T_in.detach().cpu(), T_cpu_orig)))
        enc_tr.assert_fp32_geometry_buffers()
        return orig_compute_res(T_in, v_in)
    enc_tr.compute_residual = _checked_compute_res

    def _to_dev(obj):
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        if isinstance(obj, dict):
            return {k: _to_dev(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_dev(v) for v in obj]
        return obj

    step_logs = []
    for s_idx in (1, 2):
        opt.zero_grad(set_to_none=True)
        b_dev = _to_dev(batch_cpu)
        w0_before = enc_tr.ray_mlp[0].weight.detach().clone()
        w2_before = enc_tr.ray_mlp[2].weight.detach().clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model_train(b_dev)["action_loss"]
        assert torch.isfinite(loss)
        loss.backward()
        g0 = enc_tr.ray_mlp[0].weight.grad
        g2 = enc_tr.ray_mlp[2].weight.grad
        g0_norm = float(g0.float().norm().item()) if g0 is not None else 0.0
        g2_norm = float(g2.float().norm().item()) if g2 is not None else 0.0
        opt.step()
        dw0 = float((enc_tr.ray_mlp[0].weight.detach() - w0_before).float().norm().item())
        dw2 = float((enc_tr.ray_mlp[2].weight.detach() - w2_before).float().norm().item())
        with torch.inference_mode():
            r_norm = float(
                orig_compute_res(
                    b_dev["prepared_tensors"]["T_root_from_rgb"],
                    b_dev["prepared_tensors"]["geometry_valid"],
                ).float().norm().item()
            )
        step_logs.append({"step": s_idx, "loss": float(loss.item()), "g0_norm": g0_norm, "g2_norm": g2_norm, "dw0": dw0, "dw2": dw2, "residual_norm": r_norm})
        print(f"  step {s_idx}: {step_logs[-1]}", flush=True)

    enc_tr.compute_residual = orig_compute_res
    assert all(dt == torch.float32 for dt in seen_T_dtypes), f"T was downgraded: {seen_T_dtypes}"
    assert all(seen_T_exact), "T_root_from_rgb values changed before entering compute_residual!"
    assert step_logs[0]["g2_norm"] > 0.0 and step_logs[0]["g0_norm"] == 0.0
    assert step_logs[1]["g0_norm"] > 0.0 and step_logs[1]["dw0"] > 0.0

    # 4. Non-zero weight perturbation, wrist isolation, batch permutation invariance
    print("[verify:single] checking pose perturbation, wrist isolation, and batch permutation invariance...", flush=True)
    with torch.no_grad():
        enc_tr.ray_mlp[2].weight.normal_(0.0, 0.02)
        enc_tr.ray_mlp[2].bias.normal_(0.0, 0.01)

    T1 = torch.from_numpy(np.stack([raw_examples[0]["T_root_from_rgb"], raw_examples[1]["T_root_from_rgb"]], axis=0)).to(device)
    T2 = T1.clone()
    T2[:, :, 3] += 0.25
    valid_both = torch.tensor([True, True], device=device, dtype=torch.bool)
    merged_zero = torch.zeros((2 * 420, 2560), device=device, dtype=torch.bfloat16)
    starts = torch.tensor([0, 420], device=device, dtype=torch.long)
    out_T1 = enc_tr.inject_merged_features(merged_zero, T1, valid_both, starts)
    out_T2 = enc_tr.inject_merged_features(merged_zero, T2, valid_both, starts)
    assert (out_T1[0:140] - out_T2[0:140]).abs().max().item() > 1e-3
    assert torch.all(out_T1[140:420] == 0) and torch.all(out_T1[560:840] == 0)
    out_perm = enc_tr.inject_merged_features(merged_zero, T1.flip(0), valid_both, starts)
    assert torch.allclose(out_T1[0:140], out_perm[420:560], atol=1e-5)

    # 5. Section 4 comprehensive compare_standard_and_optimized_inference + CUDA Graph T1->T2->T1 + refresh
    print("[verify:single] running Section 4 compare_standard_and_optimized_inference matrix...", flush=True)
    sd_trained_cpu = {k: v.detach().cpu() for k, v in model_train.state_dict().items()}
    # Also verify full parent model .bfloat16() preserves FP32 geometry buffers on GPU
    model_train.to(dtype=torch.bfloat16)
    model_train.qwen_vl_interface.model.root_ray_encoder.assert_fp32_geometry_buffers()
    del model_train, opt
    torch.cuda.empty_cache()
    model_rr.load_state_dict(sd_trained_cpu, strict=True)
    del sd_trained_cpu
    model_rr.to(device)
    model_rr.qwen_vl_interface.model.root_ray_encoder.assert_fp32_geometry_buffers()
    model_rr.eval()

    # 5a. Mixed prompt rejection check
    ex_mix_prompt = copy.deepcopy(ex_cmp_base)
    ex_mix_prompt[1]["lang"] = "different task prompt"
    try:
        compare_standard_and_optimized_inference(
            model_rr, cfg, ex_mix_prompt,
            raw_states=states_np, history_valid=hvalid_np, initial_noise=noise_cmp,
            roles=roles_3, camera_ids=cam_ids_3, compile_model=False,
        )
        raise AssertionError("Mixed prompt batch must raise ValueError")
    except ValueError:
        pass

    # 5b. All-valid, all-invalid, mixed [True, False], invalid-pose-perturbation-invariant, single-sample B=1
    compare_reports = {"disabled": {"std_vs_opt": cmp_disabled["std_vs_opt"], "opt_repeat": cmp_disabled["opt_repeat_baseline"]}}
    thresh_max_abs = max(0.05, cmp_disabled["std_vs_opt"]["max_abs"] * 3.0 + 0.01)

    for case_name, mask_vals in [("all_valid", [True, True]), ("all_invalid", [False, False]), ("mixed_tf", [True, False])]:
        ex_c = copy.deepcopy(ex_cmp_base)
        for i, mv in enumerate(mask_vals):
            ex_c[i]["geometry_valid"] = np.bool_(mv)
        cr = compare_standard_and_optimized_inference(
            model_rr, cfg, ex_c,
            raw_states=states_np, history_valid=hvalid_np, initial_noise=noise_cmp,
            roles=roles_3, camera_ids=cam_ids_3, compile_model=False,
        )
        assert cr["std_vs_opt"]["max_abs"] <= thresh_max_abs, (case_name, cr["std_vs_opt"], thresh_max_abs)
        assert cr["opt_repeat_baseline"]["max_abs"] == 0.0
        compare_reports[case_name] = {
            "std_vs_opt": cr["std_vs_opt"],
            "std_repeat": cr["std_repeat_baseline"],
            "opt_repeat": cr["opt_repeat_baseline"],
        }
        if case_name == "mixed_tf":
            # Mutate ONLY the invalid sample's pose -> output must remain IDENTICAL!
            ex_c_mut = copy.deepcopy(ex_c)
            ex_c_mut[1]["T_root_from_rgb"] = ex_c_mut[1]["T_root_from_rgb"].copy()
            ex_c_mut[1]["T_root_from_rgb"][:, 3] += 1.5
            cr_mut = compare_standard_and_optimized_inference(
                model_rr, cfg, ex_c_mut,
                raw_states=states_np, history_valid=hvalid_np, initial_noise=noise_cmp,
                roles=roles_3, camera_ids=cam_ids_3, compile_model=False,
            )
            inv_mut_delta = float(np.max(np.abs(cr["opt_pred"] - cr_mut["opt_pred"])))
            assert inv_mut_delta == 0.0, f"Mutating invalid sample pose changed output: {inv_mut_delta}"
            compare_reports["invalid_sample_pose_mutation_delta"] = inv_mut_delta

    # Single-sample B=1
    cr_b1 = compare_standard_and_optimized_inference(
        model_rr, cfg, [copy.deepcopy(ex_cmp_base[0])],
        raw_states=states_np[:1], history_valid=hvalid_np[:1], initial_noise=noise_cmp[:1],
        roles=roles_3, camera_ids=cam_ids_3, compile_model=False,
    )
    assert cr_b1["std_vs_opt"]["max_abs"] <= thresh_max_abs
    compare_reports["single_sample_b1"] = {"std_vs_opt": cr_b1["std_vs_opt"], "opt_repeat": cr_b1["opt_repeat_baseline"]}

    # 5c. Compiled CUDA Graph T1 -> T2 -> T1 + refresh with non-zero weights
    rt = Runtime(model_rr, cfg, batch_size=2)
    rt.prepare(prompt_str, compile_model=True)
    imgs_np = np.stack([np.stack([np.asarray(im) for im in e["image"]]) for e in ex_cmp_base])
    T1_np = np.stack([ex_cmp_base[0]["T_root_from_rgb"], ex_cmp_base[1]["T_root_from_rgb"]], axis=0).astype(np.float32)
    T2_np = T1_np.copy()
    T2_np[:, :, 3] += 0.35
    gvalid_on = np.array([True, True], dtype=bool)
    rt.images.copy_(torch.as_tensor(imgs_np.reshape(-1, 320, 448, 3)))
    rt.state.copy_(torch.as_tensor(states_np))
    rt.history_valid.copy_(torch.as_tensor(hvalid_np))
    rt.root_ray_T.copy_(torch.as_tensor(T1_np))
    rt.root_ray_valid.copy_(torch.as_tensor(gvalid_on))
    rt.capture()

    opt_T1_a = rt.infer(imgs_np, states_np, hvalid_np, initial_noise=noise_cmp, root_ray_T=T1_np, root_ray_valid=gvalid_on).copy()
    opt_T2 = rt.infer(imgs_np, states_np, hvalid_np, initial_noise=noise_cmp, root_ray_T=T2_np, root_ray_valid=gvalid_on).copy()
    opt_T1_b = rt.infer(imgs_np, states_np, hvalid_np, initial_noise=noise_cmp, root_ray_T=T1_np, root_ray_valid=gvalid_on).copy()
    cg_delta_T1_T2 = float(np.max(np.abs(opt_T1_a - opt_T2)))
    cg_roundtrip_T1 = float(np.max(np.abs(opt_T1_a - opt_T1_b)))
    assert cg_delta_T1_T2 > 1e-4, "CUDA Graph froze initial T1 pose!"
    assert cg_roundtrip_T1 == 0.0, f"CUDA Graph T1->T2->T1 mismatch: {cg_roundtrip_T1}"

    with torch.no_grad():
        model_rr.qwen_vl_interface.model.root_ray_encoder.ray_mlp[2].weight.mul_(2.5)
    rt.refresh(model_rr)
    opt_refreshed = rt.infer(imgs_np, states_np, hvalid_np, initial_noise=noise_cmp, root_ray_T=T1_np, root_ray_valid=gvalid_on).copy()
    refresh_delta = float(np.max(np.abs(opt_refreshed - opt_T1_a)))
    assert refresh_delta > 1e-4, "Runtime.refresh failed to update root_ray_encoder weights!"

    # 6. Save -> strict reload -> verify non-zero MLP preserved & FP32 buffers intact
    print("[verify:single] verifying save -> strict reload...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "model.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in model_rr.state_dict().items()}, str(ckpt_p))
        loaded_sd = load_file(str(ckpt_p))
        w2_saved = loaded_sd["qwen_vl_interface.model.root_ray_encoder.ray_mlp.2.weight"].clone()
        assert float(w2_saved.abs().max().item()) > 0.0
        with torch.no_grad():
            model_rr.qwen_vl_interface.model.root_ray_encoder.ray_mlp[2].weight.zero_()
        res_reload = model_rr.load_state_dict(loaded_sd, strict=True)
        assert not res_reload.missing_keys and not res_reload.unexpected_keys
        assert torch.equal(
            model_rr.qwen_vl_interface.model.root_ray_encoder.ray_mlp[2].weight.detach().cpu(),
            w2_saved,
        )
        model_rr.qwen_vl_interface.model.root_ray_encoder.assert_fp32_geometry_buffers()

    peak_mem_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    report = {
        "stage": "single",
        "status": "PASS",
        "load_base_newly_initialized": load_report["newly_initialized_root_ray"],
        "fp32_geometry_buffers_and_T_guard": "PASS",
        "zero_init_vs_disabled_max_abs_diff": zero_init_diff,
        "repeat_max_abs_diff": repeat_diff,
        "two_step_grad_logs": step_logs,
        "compare_threshold_max_abs": thresh_max_abs,
        "compare_standard_vs_optimized": compare_reports,
        "cuda_graph_T1_to_T2_delta": cg_delta_T1_T2,
        "cuda_graph_T1_roundtrip_diff": cg_roundtrip_T1,
        "cuda_graph_refresh_delta": refresh_delta,
        "save_strict_reload": "PASS",
        "peak_gpu_mem_gb": peak_mem_gb,
    }
    out_p = out_dir / "verify_single.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("data", "single"))
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    out_dir = args.config.resolve().parent
    if args.stage == "data":
        run_stage_data(cfg, out_dir)
    else:
        run_stage_single(cfg, out_dir)


if __name__ == "__main__":
    main()
