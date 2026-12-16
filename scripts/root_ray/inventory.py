#!/usr/bin/env python3
"""Whitelist inventory, robot SN audit, missing-6D staging, and calibration sync for G1 Root-Ray."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import av

REPO = Path(__file__).resolve().parents[2]
CALIBRATION_SRC = Path(__file__).resolve().parent / "calibration_legacy_rgb_root_v2.json"
KNOWN_LEGACY_SNS = {"5", "6", "8"}
EXPECTED_HEAD_SIZE_WH = (424, 240)
REQUIRED_6D_CAM_FIELDS = (
    "front_head",
    "front_head_frame_index",
    "front_head_timestamp",
    "left_hand",
    "right_hand",
)
V2_FILENAME = "realsense_root_extrinsic_parameters_v2.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_sn(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.isdigit():
        return str(int(s))
    return s


def _parse_episode_index(ep_name: str, fallback: int) -> int:
    m = re.search(r"(\d+)$", ep_name)
    return int(m.group(1)) if m else fallback


def _inspect_mpds_stream_info(mpds_path: Path, delta_mod: Any) -> dict[str, Any]:
    with av.open(str(mpds_path)) as container:
        raw_meta = container.metadata.get("mpds_metadata")
        if not raw_meta:
            raise ValueError(f"Missing mpds_metadata in {mpds_path}")
        meta = json.loads(raw_meta)
        sensors, cameras = delta_mod.resolve_mpds_features(meta)
        head_key = cameras["front_head"]
        # Resolve exact front_head video stream dimensions from metadata or video streams.
        head_wh = None
        features = meta.get("features") or {}
        head_feat = features.get(head_key) if isinstance(features, dict) else None
        if isinstance(head_feat, dict):
            sid = head_feat.get("stream_index")
            if sid is not None:
                for s in container.streams.video:
                    if s.index == int(sid):
                        head_wh = [int(s.width), int(s.height)]
                        break
        if head_wh is None and container.streams.video:
            # Fallback: inspect first video stream matching front_head order in metadata
            video_keys = [
                k for k, v in features.items()
                if isinstance(v, dict) and str(v.get("type", "")).lower() in ("video", "image", "rgb")
            ] if isinstance(features, dict) else []
            if head_key in video_keys and video_keys.index(head_key) < len(container.streams.video):
                s = container.streams.video[video_keys.index(head_key)]
                head_wh = [int(s.width), int(s.height)]
            else:
                s = container.streams.video[0]
                head_wh = [int(s.width), int(s.height)]
        video_dims = [[int(s.width), int(s.height)] for s in container.streams.video]
    return {
        "head_key": head_key,
        "head_size_wh": head_wh,
        "video_streams_wh": video_dims,
        "cameras": cameras,
        "sensors_present": sorted(sensors.keys()),
    }


def _check_existing_6d_quick(json_path: Path) -> tuple[bool, str | None, str | None]:
    """Read first object of 6D JSON quickly without parsing entire 20MB file unless needed."""
    try:
        with json_path.open("r", encoding="utf-8") as f:
            head = f.read(65536)
        start = head.find("{")
        if start == -1:
            return False, "empty_or_invalid_6d", None
        dec = json.JSONDecoder()
        obj, _ = dec.raw_decode(head, start)
        if not isinstance(obj, dict):
            return False, "non_dict_6d_row", None
        missing = [k for k in REQUIRED_6D_CAM_FIELDS if k not in obj or obj[k] is None]
        if missing:
            return False, f"missing_cam_fields:{','.join(missing)}", obj.get("task")
        return True, None, obj.get("task")
    except Exception as exc:
        # Fallback to full load if first record exceeded 64KB
        try:
            rows = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not rows:
                return False, "empty_6d_array", None
            obj = rows[0]
            missing = [k for k in REQUIRED_6D_CAM_FIELDS if k not in obj or obj[k] is None]
            if missing:
                return False, f"missing_cam_fields:{','.join(missing)}", obj.get("task")
            return True, None, obj.get("task")
        except Exception as exc2:
            return False, f"corrupt_6d:{exc2}", None


def _process_episode_worker(job: dict[str, Any]) -> dict[str, Any]:
    wr_scripts = Path(job["wr"]) / ".agents/skills/mpds_to_delta_yaw_temp/scripts"
    if str(wr_scripts) not in sys.path:
        sys.path.insert(0, str(wr_scripts))
    import mpds_to_delta_yaw as delta

    ep_dir = Path(job["episode_dir"]).resolve(strict=True)
    logical_ds = job["logical_dataset"]
    canonical_ds = job["canonical_dataset"]
    ep_name = job["episode"]
    ep_idx = job["episode_index"]
    task_group = job["task_group"]
    task_prompt = "fold the long jeans" if task_group == "long" else "fold the short jeans"

    # 1. Read info.json and _info.json for root_sn, device, score, task_name
    meta_by_file: dict[str, dict[str, Any]] = {}
    meta_errors: list[str] = []
    for fname in ("info.json", "_info.json"):
        fp = ep_dir / fname
        if fp.is_file():
            try:
                meta_by_file[fname] = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                meta_errors.append(f"{fname}:{exc}")

    sn_info = _normalize_sn(meta_by_file.get("info.json", {}).get("root_sn"))
    sn_uinfo = _normalize_sn(meta_by_file.get("_info.json", {}).get("root_sn"))
    sn_conflict = bool(sn_info is not None and sn_uinfo is not None and sn_info != sn_uinfo)
    root_sn = sn_info if sn_info is not None else sn_uinfo

    dev_info = meta_by_file.get("info.json", {}).get("collection_device")
    dev_uinfo = meta_by_file.get("_info.json", {}).get("collection_device")
    collection_device = dev_info or dev_uinfo
    score_info = meta_by_file.get("info.json", {}).get("score")
    score_uinfo = meta_by_file.get("_info.json", {}).get("score")
    score = score_info if score_info is not None else score_uinfo
    info_task_name = meta_by_file.get("info.json", {}).get("task_name") or meta_by_file.get("_info.json", {}).get("task_name")

    # 2. Discover MPDS file
    mpds_files = sorted(p for p in ep_dir.iterdir() if p.is_file() and delta.is_mpds_file(p))
    mpds_path: Path | None = mpds_files[0].resolve() if len(mpds_files) == 1 else None

    # 3. Check zero_score_metadata (uses info.json and _info.json beside MPDS)
    zero_fields: list[str] = []
    if mpds_path is not None:
        zero_fields = delta.zero_score_metadata(mpds_path)
    else:
        # Check manually if no MPDS
        for fname, d in meta_by_file.items():
            for k in ("score", "remarks"):
                v = d.get(k)
                if v in (0, "0", 0.0):
                    zero_fields.append(f"{fname}:{k}={v}")

    # 4. Inspect MPDS stream info
    stream_info: dict[str, Any] | None = None
    stream_err: str | None = None
    if mpds_path is not None:
        try:
            stream_info = _inspect_mpds_stream_info(mpds_path, delta)
        except Exception as exc:
            stream_err = str(exc)

    # 5. Locate or stage 6D JSON
    existing_6d = ep_dir / delta.OUTPUT_FILENAME
    delta_yaw_json: str | None = None
    delta_yaw_source = "none"
    raw_6d_task: str | None = None
    reason = "ok"
    eligible = True

    if meta_errors:
        eligible = False
        reason = f"meta_json_error:{';'.join(meta_errors)}"
    elif len(mpds_files) == 0:
        eligible = False
        reason = "missing_mpds"
    elif len(mpds_files) > 1:
        eligible = False
        reason = f"multiple_mpds:{len(mpds_files)}"
    elif sn_conflict:
        eligible = False
        reason = f"sn_conflict:info={sn_info},_info={sn_uinfo}"
    elif root_sn is None:
        eligible = False
        reason = "sn_missing"
    elif root_sn not in KNOWN_LEGACY_SNS:
        eligible = False
        reason = f"unknown_robot_sn:{root_sn}"
    elif collection_device is not None and collection_device != "unitree_g1_29dof":
        eligible = False
        reason = f"unexpected_device:{collection_device}"
    elif stream_err is not None:
        eligible = False
        reason = f"mpds_stream_error:{stream_err}"
    elif stream_info is not None and tuple(stream_info["head_size_wh"] or ()) != EXPECTED_HEAD_SIZE_WH:
        eligible = False
        reason = f"unexpected_head_resolution:{stream_info['head_size_wh']}"
    elif zero_fields:
        eligible = False
        reason = f"score_zero:{','.join(zero_fields)}"
    else:
        need_stage = False
        stage_mode = None
        if existing_6d.is_file():
            ok_6d, err_6d, raw_6d_task = _check_existing_6d_quick(existing_6d)
            if ok_6d:
                delta_yaw_json = str(existing_6d.resolve())
                delta_yaw_source = "existing"
            elif err_6d and err_6d.startswith("missing_cam_fields:"):
                need_stage = True
                stage_mode = "staged_rebuilt_missing_cam"
            else:
                eligible = False
                reason = err_6d or "invalid_existing_6d"
        else:
            need_stage = True
            stage_mode = "staged_generated"

        if need_stage:
            if not job["prepare_missing_6d"]:
                eligible = False
                reason = "missing_6d" if stage_mode == "staged_generated" else "existing_6d_missing_cam_fields"
            else:
                ds_hash = hashlib.sha1(canonical_ds.encode("utf-8")).hexdigest()[:10]
                stage_dir = Path(job["staged_6d_root"]) / f"{Path(canonical_ds).name}_{ds_hash}" / ep_name
                stage_dir.mkdir(parents=True, exist_ok=True)
                staged_out = stage_dir / delta.OUTPUT_FILENAME
                if staged_out.is_file():
                    ok_s, err_s, raw_6d_task = _check_existing_6d_quick(staged_out)
                    if ok_s:
                        delta_yaw_json = str(staged_out.resolve())
                        delta_yaw_source = stage_mode
                    else:
                        eligible = False
                        reason = f"corrupt_staged_6d:{err_s}"
                else:
                    res = delta.process_mpds_episode(
                        mpds_path,
                        staged_out,
                        downsample_rate=2,
                        raw_freeze_threshold=100,
                        min_processed_frames=51,
                        overwrite=False,
                    )
                    if res["status"] == "written":
                        ok_s, err_s, raw_6d_task = _check_existing_6d_quick(staged_out)
                        if not ok_s:
                            eligible = False
                            reason = f"generated_6d_invalid:{err_s}"
                        else:
                            delta_yaw_json = str(staged_out.resolve())
                            delta_yaw_source = stage_mode
                    else:
                        eligible = False
                        reason = f"6d_skipped:{res.get('reason')}"

    v2_path = str((ep_dir / V2_FILENAME).resolve()) if mpds_path is not None else None
    return {
        "logical_dataset": logical_ds,
        "canonical_dataset": canonical_ds,
        "dataset": canonical_ds,
        "episode": ep_name,
        "episode_index": ep_idx,
        "task_group": task_group,
        "task_prompt": task_prompt,
        "info_task_name": info_task_name,
        "raw_6d_task": raw_6d_task,
        "mpds_path": str(mpds_path) if mpds_path is not None else None,
        "delta_yaw_json": delta_yaw_json,
        "delta_yaw_source": delta_yaw_source,
        "v2_extrinsics_path": v2_path,
        "root_sn": root_sn,
        "sn_info": sn_info,
        "sn_uinfo": sn_uinfo,
        "collection_device": collection_device,
        "score": score,
        "zero_score_fields": zero_fields,
        "stream_info": stream_info,
        "eligible": eligible,
        "reason": reason,
    }


def _record_baseline_snapshot(work: Path, wr: Path) -> None:
    def run_cmd(cmd: list[str], cwd: Path) -> str:
        return subprocess.check_output(cmd, cwd=str(cwd), text=True).strip()

    sk_dir = wr / ".agents/skills/g1-realsense-root/scripts"
    snap = {
        "repo": str(REPO),
        "branch": run_cmd(["git", "branch", "--show-current"], REPO),
        "head": run_cmd(["git", "rev-parse", "HEAD"], REPO),
        "status_short": run_cmd(["git", "status", "--short", "--branch"], REPO).splitlines(),
        "diff_stat": run_cmd(["git", "diff", "--stat"], REPO).splitlines(),
        "calibration_sha256": _sha256_file(work / "calibration.json"),
        "skill_scripts_sha256": {
            p.name: _sha256_file(p) for p in sorted(sk_dir.glob("*.py"))
        },
    }
    (work / "baseline_snapshot.json").write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--long-from", required=True, type=str)
    parser.add_argument("--long-through", required=True, type=str)
    parser.add_argument("--all-short", action="store_true")
    parser.add_argument("--exclude-hil", action="store_true")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--wr", required=True, type=Path)
    parser.add_argument("--prepare-missing-6d", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    wr = args.wr.resolve(strict=True)

    # Copy and verify versioned calibration.json
    cal_dst = work / "calibration.json"
    cal_src_sha = _sha256_file(CALIBRATION_SRC)
    if cal_dst.exists():
        if _sha256_file(cal_dst) != cal_src_sha:
            raise ValueError(f"Existing {cal_dst} differs from versioned {CALIBRATION_SRC}")
    else:
        shutil.copy2(CALIBRATION_SRC, cal_dst)
        assert _sha256_file(cal_dst) == cal_src_sha

    _record_baseline_snapshot(work, wr)

    long_root = root / "Fold_the_long_jeans"
    short_root = root / "Fold_the_short_jeans"
    longs = sorted(
        p for p in long_root.iterdir()
        if p.is_dir() and p.name[:4].isdigit() and args.long_from <= p.name[:4] <= args.long_through
    )
    shorts = sorted(p for p in short_root.glob("*/*") if p.is_dir()) if args.all_short else []

    if args.exclude_hil:
        for p in longs + shorts:
            low = str(p).lower()
            if "hil" in low or "/eval/" in low:
                raise ValueError(f"HIL/eval path leaked into whitelist: {p}")

    if len(longs) != 37 or (args.all_short and len(shorts) != 110):
        raise ValueError(f"Unexpected dataset counts: long={len(longs)}, short={len(shorts)}")

    canonical_set = {p.resolve() for p in longs + shorts}
    if len(canonical_set) != len(longs) + len(shorts):
        raise ValueError("Duplicate canonical dataset directories detected in whitelist")

    staged_6d_root = work / "staged_6d"
    jobs: list[dict[str, Any]] = []
    for task_group, ds_list in (("long", longs), ("short", shorts)):
        for ds in ds_list:
            logical_ds = str(ds.relative_to(root))
            canonical_ds = str(ds.resolve(strict=True))
            eps = sorted(p for p in ds.glob("episode_*") if p.is_dir())
            seen_idx = set()
            for fb_i, ep in enumerate(eps):
                ep_idx = _parse_episode_index(ep.name, fb_i)
                if ep_idx in seen_idx:
                    raise ValueError(f"Duplicate episode_index {ep_idx} in {canonical_ds}")
                seen_idx.add(ep_idx)
                jobs.append({
                    "logical_dataset": logical_ds,
                    "canonical_dataset": canonical_ds,
                    "episode": ep.name,
                    "episode_index": ep_idx,
                    "episode_dir": str(ep.resolve(strict=True)),
                    "task_group": task_group,
                    "wr": str(wr),
                    "prepare_missing_6d": bool(args.prepare_missing_6d),
                    "staged_6d_root": str(staged_6d_root),
                })

    print(f"[inventory] scanning {len(jobs)} episodes across {len(longs)} long + {len(shorts)} short datasets (workers={args.workers})", flush=True)

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_process_episode_worker, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 2000 == 0 or idx == len(jobs):
                print(f"[inventory] processed {idx}/{len(jobs)}", flush=True)

    # Deterministic order: task_group, canonical_dataset, episode_index
    results.sort(key=lambda r: (r["task_group"], r["canonical_dataset"], r["episode_index"], r["episode"]))

    # Strict deduplication check by (canonical_dataset, episode) and mpds_path
    seen_ep_keys = set()
    seen_mpds = set()
    for r in results:
        ek = (r["canonical_dataset"], r["episode"])
        if ek in seen_ep_keys:
            raise ValueError(f"Duplicate episode key: {ek}")
        seen_ep_keys.add(ek)
        if r["mpds_path"] is not None:
            if r["mpds_path"] in seen_mpds:
                raise ValueError(f"Duplicate physical mpds_path: {r['mpds_path']}")
            seen_mpds.add(r["mpds_path"])

    inv_path = work / "inventory.jsonl"
    with inv_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build per-dataset and global summaries
    reason_counts = Counter(r["reason"] for r in results)
    by_group = Counter((r["task_group"], r["eligible"]) for r in results)
    by_robot_task = Counter((r["root_sn"], r["task_group"], r["eligible"]) for r in results)
    delta_sources = Counter((r["task_group"], r["delta_yaw_source"]) for r in results)
    task_conflicts = Counter()
    per_dataset: dict[str, dict[str, Any]] = {}
    anomalies: list[dict[str, Any]] = []

    for r in results:
        ds = r["canonical_dataset"]
        entry = per_dataset.setdefault(
            ds,
            {
                "logical_dataset": r["logical_dataset"],
                "canonical_dataset": ds,
                "task_group": r["task_group"],
                "task_prompt": r["task_prompt"],
                "total_episodes": 0,
                "eligible_episodes": 0,
                "reasons": Counter(),
                "root_sns": Counter(),
                "delta_sources": Counter(),
            },
        )
        entry["total_episodes"] += 1
        if r["eligible"]:
            entry["eligible_episodes"] += 1
        else:
            anomalies.append({
                "logical_dataset": r["logical_dataset"],
                "canonical_dataset": ds,
                "episode": r["episode"],
                "task_group": r["task_group"],
                "root_sn": r["root_sn"],
                "mpds_path": r["mpds_path"],
                "reason": r["reason"],
            })
        entry["reasons"][r["reason"]] += 1
        entry["root_sns"][str(r["root_sn"])] += 1
        entry["delta_sources"][r["delta_yaw_source"]] += 1

        if r["info_task_name"] and r["info_task_name"].strip().lower() != r["task_prompt"]:
            task_conflicts[f"info:{r['task_group']}:{r['info_task_name']}"] += 1
        if r["raw_6d_task"] and r["raw_6d_task"].strip().lower() != r["task_prompt"]:
            task_conflicts[f"6d:{r['task_group']}:{r['raw_6d_task']}"] += 1

    for ds_entry in per_dataset.values():
        ds_entry["reasons"] = dict(ds_entry["reasons"])
        ds_entry["root_sns"] = dict(ds_entry["root_sns"])
        ds_entry["delta_sources"] = dict(ds_entry["delta_sources"])

    # Verify zero dataset was completely wiped out without notice
    empty_ds = [ds for ds, info in per_dataset.items() if info["eligible_episodes"] == 0]
    summary = {
        "inventory_jsonl": str(inv_path),
        "inventory_sha256": _sha256_file(inv_path),
        "calibration_json": str(cal_dst),
        "calibration_sha256": cal_src_sha,
        "dataset_counts": {
            "long": len(longs),
            "short": len(shorts),
            "total": len(per_dataset),
            "hil": 0,
            "zero_eligible_datasets": empty_ds,
        },
        "episode_counts": {
            "total": len(results),
            "eligible": sum(1 for r in results if r["eligible"]),
            "ineligible": sum(1 for r in results if not r["eligible"]),
            "long_eligible": by_group[("long", True)],
            "long_ineligible": by_group[("long", False)],
            "short_eligible": by_group[("short", True)],
            "short_ineligible": by_group[("short", False)],
        },
        "reasons": dict(reason_counts),
        "delta_yaw_sources": {f"{k[0]}:{k[1]}": v for k, v in delta_sources.items()},
        "by_robot_task": {f"sn{k[0]}:{k[1]}:eligible={k[2]}": v for k, v in sorted(by_robot_task.items(), key=lambda kv: str(kv[0]))},
        "task_label_conflicts": dict(task_conflicts),
        "per_dataset": per_dataset,
    }
    (work / "inventory_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (work / "inventory_anomalies.json").write_text(json.dumps(anomalies, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print concise report
    brief = {k: v for k, v in summary.items() if k != "per_dataset"}
    print(json.dumps(brief, indent=2, ensure_ascii=False), flush=True)
    if empty_ds:
        raise RuntimeError(f"Datasets with 0 eligible episodes: {empty_ds}")


if __name__ == "__main__":
    main()
