"""Batched GPU validation followed by CPU-only asynchronous artifact processing."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from examples.unifolm_wla.open_loop_eval import (
    canonical,
    metrics,
    plot_episode,
    prepare_episode,
    read_json,
    rotation_errors,
    write_json,
)


@contextmanager
def validation_state(model, device):
    modes = [(module, module.training) for module in model.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device]):
            model.eval()
            with torch.inference_mode():
                yield
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def native_actions(canonical_actions):
    body = canonical_actions[..., 3:102].reshape(*canonical_actions.shape[:-1], 11, 9)
    return np.concatenate(
        (
            canonical_actions[..., :3],
            body[..., :3].reshape(*body.shape[:-2], 33),
            body[..., 3:].reshape(*body.shape[:-2], 66),
            canonical_actions[..., 102:],
        ),
        axis=-1,
    )


def aggregate_validation_subsets(
    *,
    episode_records: list[dict],
    predictions_by_eid: dict[int, np.ndarray],
    targets_by_eid: dict[int, np.ndarray],
    valid_mask_by_eid: dict[int, np.ndarray],
    primary_episodes: list[int],
    historical_episodes: list[int],
    expected_primary_valid_windows: int | None,
    ablation_preds_by_eid: dict[str, dict[int, np.ndarray]] | None = None,
) -> dict:
    """Aggregate primary geometry-valid metrics separately from historical control and ablations.

    Primary metrics are computed strictly over geometry-valid windows in `primary_episodes`.
    Historical control metrics NEVER overwrite primary metrics.
    If primary valid window coverage is incomplete, `ranking_eligible` is False.
    """
    ep_map = {int(e["episode_index"]): e for e in episode_records}
    prim_set = list(primary_episodes)
    hist_set = list(historical_episodes)

    def _collect(eids: list[int], *, require_geo_valid: bool, pred_override: dict[int, np.ndarray] | None = None):
        p_list, t_list = [], []
        loss_sum = 0.0
        loss_count = 0
        valid_windows = 0
        total_windows = 0
        for eid in eids:
            rec = ep_map[eid]
            p = pred_override[eid] if (pred_override is not None and eid in pred_override) else predictions_by_eid[eid]
            t = targets_by_eid[eid]
            vmask_win = np.asarray(valid_mask_by_eid[eid], dtype=bool)
            total_windows += int(len(vmask_win))
            if require_geo_valid:
                valid_windows += int(vmask_win.sum())
                if vmask_win.any():
                    sample_mask = np.repeat(vmask_win, 50)
                    p_list.append(p[sample_mask])
                    t_list.append(t[sample_mask])
            else:
                valid_windows += int(vmask_win.sum())
                p_list.append(p)
                t_list.append(t)
            loss_sum += float(rec["loss_sum"])
            loss_count += int(rec["loss_count"])
        if not p_list:
            return None, valid_windows, total_windows, None
        m = metrics(np.concatenate(p_list), np.concatenate(t_list))
        m["loss"] = float(loss_sum / max(loss_count, 1))
        return m, valid_windows, total_windows, len(p_list)

    if prim_set:
        primary_metrics, prim_valid_w, prim_total_w, _ = _collect(prim_set, require_geo_valid=True)
        coverage = float(prim_valid_w / max(prim_total_w, 1))
        complete_coverage = (
            primary_metrics is not None
            and prim_valid_w > 0
            and (expected_primary_valid_windows is None or prim_valid_w == int(expected_primary_valid_windows))
        )
    else:
        primary_metrics, prim_valid_w, prim_total_w = None, 0, 0
        coverage = 0.0
        complete_coverage = False

    historical_metrics = None
    hist_valid_w = hist_total_w = 0
    if hist_set:
        historical_metrics, hist_valid_w, hist_total_w, _ = _collect(hist_set, require_geo_valid=False)

    ablation_metrics = {}
    if ablation_preds_by_eid and prim_set:
        for mode_name, pred_map in ablation_preds_by_eid.items():
            if all(eid in pred_map for eid in prim_set):
                am, _, _, _ = _collect(prim_set, require_geo_valid=True, pred_override=pred_map)
                if am is not None:
                    am.pop("loss", None)
                    ablation_metrics[mode_name] = am

    return {
        "primary_metrics": primary_metrics,
        "primary_valid_windows": int(prim_valid_w),
        "primary_total_windows": int(prim_total_w),
        "primary_coverage": coverage,
        "ranking_eligible": bool(complete_coverage),
        "historical_control_metrics": historical_metrics,
        "historical_valid_windows": int(hist_valid_w),
        "historical_total_windows": int(hist_total_w),
        "ablation_metrics": ablation_metrics,
    }


class TrainingValidation:
    def __init__(self, cfg, accelerator, out):
        from unifolm_wla.dataloader.full_pipeline import cameras_for_head, pack_state, pad_resize, read_frame
        from unifolm_wla.model.modules.vlm.root_ray import parse_root_ray_config

        self.accelerator, self.cfg = accelerator, cfg
        head_camera = cfg.datasets.vla_data.get("head_camera", "front_head")
        self.cameras = cameras_for_head(head_camera)
        assert int(cfg.datasets.vla_data.history_frames) == 50
        self.out = Path(out) / cfg.validation.output_subdir
        self.out.mkdir(exist_ok=True)
        self.batch_size = int(cfg.validation.batch_size)
        assert self.batch_size > 0
        self.dataset, self.reference = Path(cfg.validation.dataset), Path(cfg.validation.reference)
        self.meta = read_json(self.reference / "manifest.json")
        if self.meta.get("head_camera", "front_head") != head_camera:
            raise ValueError(f"Validation reference does not match head camera {head_camera}.")
        stats = read_json(cfg.datasets.vla_data.statistics_path)["full_pipeline"]
        so, ss = (np.asarray(stats["state"][k], dtype=np.float32) for k in ("offset", "scale"))
        self.ao, self.asc = (np.asarray(stats["action"][k], dtype=np.float32) for k in ("offset", "scale"))

        val_prompt = cfg.validation.get("prompt") if hasattr(cfg.validation, "get") else getattr(cfg.validation, "prompt", None)
        if not val_prompt:
            tasks_jsonl = self.dataset / "meta/tasks.jsonl"
            if tasks_jsonl.is_file():
                lines = [l for l in tasks_jsonl.read_text().splitlines() if l.strip()]
                if len(lines) == 1:
                    val_prompt = json.loads(lines[0]).get("task")
        self.prompt = val_prompt or read_json(cfg.datasets.vla_data.manifest_path)["prompt"]

        self.root_ray_cfg = parse_root_ray_config(cfg)
        self.geo_index = None
        self.dataset_id = str(cfg.validation.get("dataset_id") or self.dataset.resolve().name)
        self.expected_primary_valid_windows = None
        self.ablation_interval = int(cfg.validation.get("ablation_interval", 0) or 0)

        geo_index_path = cfg.validation.get("geometry_index") if hasattr(cfg.validation, "get") else None
        if self.root_ray_cfg["enabled"] and geo_index_path:
            from scripts.root_ray.build_eval_geometry import load_eval_geometry_index

            cal_sha = hashlib.sha256(Path(self.root_ray_cfg["calibration_path"]).read_bytes()).hexdigest()
            self.geo_index = load_eval_geometry_index(geo_index_path, expected_calibration_sha256=cal_sha)
            self.dataset_id = str(cfg.validation.get("dataset_id") or self.geo_index["dataset_id"])
            self.expected_primary_valid_windows = int(self.geo_index["expected_primary_valid_windows"])

        self.episodes = [int(e) for e in cfg.validation.episodes]
        if cfg.validation.get("primary_episodes"):
            self.primary_episodes = [int(e) for e in cfg.validation.primary_episodes]
            self.historical_episodes = [int(e) for e in (cfg.validation.get("historical_episodes") or [])]
        elif self.geo_index is not None:
            self.primary_episodes = [int(e) for e in self.geo_index["primary_episodes"] if int(e) in self.episodes]
            self.historical_episodes = [int(e) for e in self.geo_index.get("historical_episodes", []) if int(e) in self.episodes]
        else:
            self.primary_episodes = list(self.episodes)
            self.historical_episodes = []

        self.validation_geometry_stats = {
            "valid_windows": 0,
            "invalid_windows": 0,
            "by_episode": {},
            "geometry_index": str(geo_index_path) if geo_index_path else None,
        }

        if cfg.get("training_optimization") == "fp8_opt":
            from examples.unifolm_wla.fp8_opt import FastWLAInputsCollator
            collator = FastWLAInputsCollator(cfg, tight_seq=True, gpu_patch_unpack=True)
        else:
            from examples.unifolm_wla.training_worker_inputs import CPUInputsCollator
            collator = CPUInputsCollator(cfg)
        self.prepared, self.examples, self.batches = {}, {}, {}
        self.inference_batches = {}
        self.episode_geo_meta = {}
        self.episode_geo_valid = {}
        self.episode_geo_T = {}
        self.runtime = None

        ranks_per_node = int(cfg.trainer.gpus_per_node)
        node_count = accelerator.num_processes // ranks_per_node
        assert node_count > 0 and accelerator.num_processes % ranks_per_node == 0

        for index, eid in enumerate(self.episodes):
            owner = index % accelerator.num_processes
            if owner != accelerator.process_index:
                continue
            entry = prepare_episode(self.dataset, self.reference, eid)
            self.prepared[eid] = entry
            targets = native_actions(entry["targets"]).reshape(-1, 50, 114)
            anchors = np.asarray(entry["anchors"], dtype=np.int64)

            if self.root_ray_cfg["enabled"]:
                if self.geo_index is not None:
                    from scripts.root_ray.build_eval_geometry import lookup_episode_anchor_geometry
                    T_ep, v_ep, ep_meta = lookup_episode_anchor_geometry(
                        self.geo_index, self.dataset_id, eid, anchors
                    )
                    ep_role = str(ep_meta["role"])
                    ep_sn = ep_meta.get("root_sn")
                    ep_mode = str(ep_meta["mode"])
                    ep_reason = ep_meta.get("disable_reason")
                else:
                    val_sn_map = cfg.validation.get("root_sn_by_episode", None) if hasattr(cfg.validation, "get") else None
                    ep_sn = val_sn_map.get(str(eid), val_sn_map.get(int(eid))) if val_sn_map is not None else None
                    if ep_sn is not None:
                        from model_server.unifolm_wla_action_adapter import compute_root_from_rgb_3x4
                        cal_obj = json.loads(Path(self.root_ray_cfg["calibration_path"]).read_text(encoding="utf-8"))
                        T_ep = np.stack(
                            [compute_root_from_rgb_3x4(entry["states"][int(a), 12:15], calibration=cal_obj, root_sn=str(ep_sn)) for a in anchors],
                            axis=0,
                        ).astype(np.float32)
                        v_ep = np.ones((len(anchors),), dtype=bool)
                        ep_mode = f"approx_states_anchor_sn{ep_sn}"
                        ep_reason = None
                    else:
                        T_ep = np.broadcast_to(np.eye(3, 4, dtype=np.float32), (len(anchors), 3, 4)).copy()
                        v_ep = np.zeros((len(anchors),), dtype=bool)
                        ep_mode = "disabled"
                        ep_reason = "unverified_robot_sn"
                    ep_role = "primary" if eid in self.primary_episodes else "historical_control"
                self.episode_geo_T[eid] = T_ep
                self.episode_geo_valid[eid] = v_ep
                self.episode_geo_meta[eid] = {
                    "role": ep_role,
                    "root_sn": ep_sn,
                    "mode": ep_mode,
                    "disable_reason": ep_reason,
                    "valid_windows": int(v_ep.sum()),
                    "total_windows": int(len(v_ep)),
                }
                self.validation_geometry_stats["valid_windows"] += int(v_ep.sum())
                self.validation_geometry_stats["invalid_windows"] += int((~v_ep).sum())
                self.validation_geometry_stats["by_episode"][str(eid)] = dict(self.episode_geo_meta[eid])
            else:
                self.episode_geo_valid[eid] = np.ones((len(anchors),), dtype=bool)
                self.episode_geo_meta[eid] = {
                    "role": "primary" if eid in self.primary_episodes else "historical_control",
                    "root_sn": None,
                    "mode": "root_ray_disabled",
                    "disable_reason": None,
                    "valid_windows": int(len(anchors)),
                    "total_windows": int(len(anchors)),
                }

            examples = []
            head_idx = [role for _, role in self.cameras].index(self.root_ray_cfg["head_role"]) if self.root_ray_cfg["enabled"] else 0
            for k, anchor in enumerate(anchors):
                state, mask = pack_state((entry["states"][int(anchor)] - so) / ss)
                images = [
                    pad_resize(read_frame(str(self.dataset / f"videos/chunk-000/{camera}/episode_{eid:06d}.mp4"), int(anchor)))
                    for camera, _ in self.cameras
                ]
                ex = dict(
                    image=images,
                    image_roles=[role for _, role in self.cameras],
                    lang=self.prompt,
                    state=state,
                    state_mask=mask,
                    action=(targets[k] - self.ao) / self.asc,
                    action_mask=np.ones(114, dtype=bool),
                    arm_type="dual_with_legs",
                    robot_type="unitree",
                )
                if self.root_ray_cfg["enabled"]:
                    ex["T_root_from_rgb"] = self.episode_geo_T[eid][k]
                    ex["geometry_valid"] = np.bool_(self.episode_geo_valid[eid][k])
                    ex["root_ray_head_index"] = head_idx
                examples.append(ex)

            from unifolm_wla.dataloader.state_history import history_rows, pack_history
            raw_history, history_valid = [], []
            for k, anchor in enumerate(anchors):
                segment = next(s for s in entry["segments"] if s["frame_start"] <= anchor < s["frame_stop_exclusive"])
                rows, valid = history_rows(int(anchor), segment["frame_start"])
                raw = entry["states"][rows]
                examples[k]["state_history"], examples[k]["state_history_mask"] = pack_history(raw, valid, so, ss)
                raw_history.append(np.concatenate((raw, entry["states"][int(anchor)][None]), axis=0))
                history_valid.append(np.concatenate((valid, [True])))
            raw_history, history_valid = np.asarray(raw_history), np.asarray(history_valid)
            self.examples[eid] = examples
            self.batches[eid] = [
                collator(examples[start : start + self.batch_size])
                for start in range(0, len(examples), self.batch_size)
            ]
            self.inference_batches[eid] = []
            for start in range(0, len(examples), self.batch_size):
                selected = examples[start : start + self.batch_size]
                images = np.stack([np.stack([np.asarray(im) for im in item["image"]]) for item in selected])
                states = raw_history[start : start + self.batch_size]
                valid = history_valid[start : start + self.batch_size]
                padding = self.batch_size - len(selected)
                if self.root_ray_cfg["enabled"]:
                    Ts = np.stack([item["T_root_from_rgb"] for item in selected], axis=0).astype(np.float32)
                    gvs = np.asarray([bool(item["geometry_valid"]) for item in selected], dtype=bool)
                    self.inference_batches[eid].append((
                        np.concatenate((images, np.repeat(images[-1:], padding, axis=0))),
                        np.concatenate((states, np.repeat(states[-1:], padding, axis=0))),
                        np.concatenate((valid, np.repeat(valid[-1:], padding, axis=0))),
                        np.concatenate((Ts, np.repeat(Ts[-1:], padding, axis=0))),
                        np.concatenate((gvs, np.repeat(gvs[-1:], padding, axis=0))),
                    ))
                else:
                    self.inference_batches[eid].append((
                        np.concatenate((images, np.repeat(images[-1:], padding, axis=0))),
                        np.concatenate((states, np.repeat(states[-1:], padding, axis=0))),
                        np.concatenate((valid, np.repeat(valid[-1:], padding, axis=0))),
                    ))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="validation-cpu")
        self.pending = []

    def initialize_runtime(self, model):
        if not self.examples:
            return
        from examples.unifolm_wla.optimized_inference.runtime import Runtime
        bare = self.accelerator.unwrap_model(model)
        started = time.perf_counter()
        with validation_state(bare, self.accelerator.device):
            self.runtime = Runtime(bare, self.cfg, batch_size=self.batch_size)
            self.runtime.prepare(self.prompt)
            first_batch = next(iter(self.inference_batches.values()))[0]
            if self.root_ray_cfg["enabled"]:
                images, states, valid, rr_T, rr_valid = first_batch
                rr_kw = {"root_ray_T": rr_T, "root_ray_valid": rr_valid}
                self.runtime.root_ray_T.copy_(torch.as_tensor(rr_T, dtype=torch.float32))
                self.runtime.root_ray_valid.copy_(torch.as_tensor(rr_valid, dtype=torch.bool))
            else:
                images, states, valid = first_batch
                rr_kw = {}
            self.runtime.images.copy_(torch.as_tensor(images.reshape(-1, 320, 448, 3)))
            self.runtime.state.copy_(torch.as_tensor(states))
            self.runtime.history_valid.copy_(torch.as_tensor(valid))
            self.runtime.capture()
            before = self.runtime.infer(images, states, valid, seed=int(self.cfg.validation.seed), **rr_kw)
            # Verify that captured graphs read refreshed weights and derived caches.
            core = self.runtime.core
            core.head.action_decoder.layer2.bias.add_(1)
            core.backbone.language_model.layers[0].self_attn.qkv.weight.zero_()
            core.vision_positions.zero_()
            core.text_embeddings.zero_()
            core.head.model.output_mod_cache.zero_()
            for block in core.head.model.transformer_blocks:
                block.action_mod_cache.zero_()
                block.txt_mod_cache.zero_()
            changed = self.runtime.infer(images, states, valid, seed=int(self.cfg.validation.seed), **rr_kw)
            assert not np.array_equal(before, changed), "Captured inference ignored changed weights/caches"
            self.runtime.refresh(bare)
            after = self.runtime.infer(images, states, valid, seed=int(self.cfg.validation.seed), **rr_kw)
            np.testing.assert_array_equal(before, after)
        write_json(
            self.out / f"runtime-rank-{self.accelerator.process_index}.json",
            dict(
                setup_seconds=time.perf_counter() - started,
                batch=self.batch_size,
                prompt=self.prompt,
                root_ray_enabled=bool(self.root_ray_cfg["enabled"]),
                validation_geometry_stats=self.validation_geometry_stats,
                backend="optimized CUDA Graph",
                refresh_graph_check="PASS",
                initialized_from="live training model",
            ),
        )

    def _should_run_ablation(self, step: int) -> bool:
        if not self.root_ray_cfg["enabled"] or self.ablation_interval <= 0:
            return False
        max_steps = int(self.cfg.trainer.max_train_steps)
        val_interval = int(self.cfg.validation.interval)
        return (
            step == val_interval
            or step == max_steps
            or (step % self.ablation_interval == 0)
            or step <= 20  # smoke validation
        )

    def infer(self, model, step):
        accelerator = self.accelerator
        bare = accelerator.unwrap_model(model)
        folder = self.out / str(step)
        if accelerator.is_main_process:
            folder.mkdir(exist_ok=False)
        accelerator.wait_for_everyone()
        use_fp8_opt = getattr(bare, "_has_zero_sync_fwd", False)
        if use_fp8_opt:
            from examples.unifolm_wla.fp8_opt import clear_all_fp8_weights, flush_pending_weight_gather
            from examples.unifolm_wla.fp8_opt.cuda_ops import get_pool
            flush_pending_weight_gather(model)
        run_ablation = self._should_run_ablation(int(step))
        started = time.perf_counter()
        raw = {}
        ablation_raw = {"geo_off": {}, "geo_shuffled": {}} if run_ablation else None
        with validation_state(bare, accelerator.device):
            saved_pool_state = None
            if use_fp8_opt:
                pool = get_pool(accelerator.device)
                saved_pool_state = (
                    pool.next_amax_i32.clone(),
                    pool.curr_scale.clone(),
                    pool.curr_inv_scale.clone(),
                    int(pool.step_count),
                )
            try:
                if self.runtime is not None:
                    self.runtime.refresh(bare)
                if use_fp8_opt:
                    for _m in getattr(bare, "_fp8_opt_modules", ()):
                        _m.cache_step_weight()
                for eid, examples in self.examples.items():
                    predictions, losses = [], []
                    abl_off_preds, abl_shuf_preds = [], []
                    is_primary = eid in self.primary_episodes
                    # Deterministic cross-pose shuffled poses across the episode for ablation
                    if run_ablation and is_primary and eid in self.episode_geo_T:
                        ep_T_all = self.episode_geo_T[eid]
                        shift = max(1, len(ep_T_all) // 2)
                        shuf_T_all = np.roll(ep_T_all, shift=shift, axis=0)
                    else:
                        shuf_T_all = None

                    for start in range(0, len(examples), self.batch_size):
                        from accelerate.utils import send_to_device
                        batch = send_to_device(self.batches[eid][start // self.batch_size], accelerator.device)
                        batch_count = int(batch["batch_size"]) if "batch_size" in batch else len(batch["examples"])
                        seed = int(self.cfg.validation.seed) + eid * 100000 + start
                        torch.random.default_generator.manual_seed(seed)
                        torch.cuda.manual_seed(seed)
                        with torch.compiler.set_stance("force_eager"), accelerator.autocast():
                            loss = bare(batch)["action_loss"]
                        # Separate loss draws from open-loop noise; both repeat across checkpoints.
                        inf_item = self.inference_batches[eid][start // self.batch_size]
                        torch.cuda.manual_seed(seed + 1)
                        if self.root_ray_cfg["enabled"]:
                            predicted = self.runtime.infer(
                                inf_item[0], inf_item[1], inf_item[2],
                                root_ray_T=inf_item[3], root_ray_valid=inf_item[4],
                            )[:batch_count].copy()
                            if run_ablation and is_primary:
                                # Same fixed noise seed + 1 for strict apples-to-apples comparison
                                torch.cuda.manual_seed(seed + 1)
                                pred_off = self.runtime.infer(
                                    inf_item[0], inf_item[1], inf_item[2],
                                    root_ray_T=inf_item[3],
                                    root_ray_valid=np.zeros_like(inf_item[4], dtype=bool),
                                )[:batch_count].copy()
                                abl_off_preds.append(pred_off)

                                shuf_slice = shuf_T_all[start : start + batch_count]
                                pad_n = self.batch_size - len(shuf_slice)
                                shuf_padded = np.concatenate((shuf_slice, np.repeat(shuf_slice[-1:], pad_n, axis=0)))
                                torch.cuda.manual_seed(seed + 1)
                                pred_shuf = self.runtime.infer(
                                    inf_item[0], inf_item[1], inf_item[2],
                                    root_ray_T=shuf_padded, root_ray_valid=inf_item[4],
                                )[:batch_count].copy()
                                abl_shuf_preds.append(pred_shuf)
                        else:
                            predicted = self.runtime.infer(*inf_item)[:batch_count].copy()
                        losses.append((loss.detach().float().cpu().item(), batch_count))
                        predictions.append(predicted)
                    raw[eid] = (predictions, losses)
                    if run_ablation and is_primary:
                        ablation_raw["geo_off"][eid] = abl_off_preds
                        ablation_raw["geo_shuffled"][eid] = abl_shuf_preds
            finally:
                if use_fp8_opt:
                    clear_all_fp8_weights(bare)
                    if saved_pool_state is not None:
                        pool = get_pool(accelerator.device)
                        pool.next_amax_i32.copy_(saved_pool_state[0])
                        pool.curr_scale.copy_(saved_pool_state[1])
                        pool.curr_inv_scale.copy_(saved_pool_state[2])
                        pool.step_count = saved_pool_state[3]
        torch.cuda.synchronize(accelerator.device)
        accelerator.wait_for_everyone()
        gpu_seconds = time.perf_counter() - started
        # Everything below runs on CPU in the worker; no distributed calls there.
        self.pending.append(self.executor.submit(self._process_checked, raw, ablation_raw, step, gpu_seconds))

    def _process_checked(self, raw, ablation_raw, step, gpu_seconds):
        try:
            return self._process(raw, ablation_raw, step, gpu_seconds)
        except Exception as error:
            write_json(
                self.out / str(step) / f"error-rank-{self.accelerator.process_index}.json",
                {"error": repr(error)},
            )
            raise

    def _process(self, raw, ablation_raw, step, gpu_seconds):
        folder = self.out / str(step)
        base = f"/results/{self.cfg.validation.experiment_id}/{step}"
        (folder / "data").mkdir(exist_ok=True)
        for eid, (batches, losses) in raw.items():
            entry = self.prepared[eid]
            normalized = np.concatenate(batches)
            assert normalized.shape == (len(entry["anchors"]), 50, 114)
            assert np.isfinite(normalized).all() and all(np.isfinite(v) for v, n in losses)
            np.savez(folder / f"raw-{eid}.npz", normalized_actions=normalized, losses=np.asarray(losses))
            p = canonical(normalized * self.asc + self.ao).reshape(-1, 114)
            t = entry["targets"]
            g_vmask = np.asarray(self.episode_geo_valid[eid], dtype=bool)
            arrays = dict(
                predictions=p,
                targets=t,
                anchors=entry["anchors"],
                body_centers=entry["centers"],
                segment_ids=entry["segment_ids"],
                time_s=entry["time_s"],
                valid_mask=np.ones(len(p), dtype=bool),
                geometry_valid_windows=g_vmask,
                chunk_ids=np.repeat(np.arange(len(entry["anchors"])), 50),
                video_time_s=np.asarray(entry["group"]["times"]),
                checkpoint=np.asarray(str(self.out.parent / "checkpoints" / str(step))),
                step=np.asarray(step),
            )
            if ablation_raw is not None:
                for mode_name in ("geo_off", "geo_shuffled"):
                    if eid in ablation_raw[mode_name]:
                        norm_ab = np.concatenate(ablation_raw[mode_name][eid])
                        arrays[f"ablation_{mode_name}_predictions"] = canonical(norm_ab * self.asc + self.ao).reshape(-1, 114)
            np.savez_compressed(folder / f"episode_{eid:03d}.npz", **arrays)
            plot_episode(
                folder / f"episode_{eid:03d}/open_loop_errors_new.png",
                arrays,
                self.meta["channels"],
                f"UnifoLM-WLA step {step}, episode {eid}",
                history_frames=50,
            )
            write_json(folder / f"data/group-{eid}.json", entry["group"])
            t.astype("<f4").tofile(folder / f"data/gt-{eid}.f32")
            np.concatenate((p, rotation_errors(p, t)), axis=-1).astype("<f4").tofile(folder / f"data/pred-{step}-{eid}.f32")
            gmeta = self.episode_geo_meta[eid]
            episode = dict(
                episode_index=eid,
                role=gmeta["role"],
                root_sn=gmeta["root_sn"],
                geometry_mode=gmeta["mode"],
                disable_reason=gmeta["disable_reason"],
                valid_windows=gmeta["valid_windows"],
                total_windows=gmeta["total_windows"],
                samples=len(p),
                chunks=len(entry["anchors"]),
                metrics=metrics(p, t),
                loss_sum=sum(v * n for v, n in losses),
                loss_count=sum(n for v, n in losses),
                segments=[
                    dict(
                        scene=s["scene"],
                        samples=int((entry["segment_ids"] == s["segment_index"]).sum()),
                        metrics=metrics(
                            p[entry["segment_ids"] == s["segment_index"]],
                            t[entry["segment_ids"] == s["segment_index"]],
                        ),
                    )
                    for s in entry["segments"]
                ],
                assets=dict(
                    group_url=f"{base}/data/group-{eid}.json",
                    prediction_url=f"{base}/data/pred-{step}-{eid}.f32",
                    ground_truth_url=f"{base}/data/gt-{eid}.f32",
                    plot_url=f"{base}/episode_{eid:03d}/open_loop_errors_new.png",
                    arrays_url=f"{base}/episode_{eid:03d}.npz",
                    videos={camera: f"{base}/media/{camera}/episode_{eid:06d}.mp4" for camera, _ in self.cameras},
                ),
            )
            temporary = folder / f"episode-{eid}.json.tmp"
            write_json(temporary, episode)
            temporary.replace(folder / f"episode-{eid}.json")

        if not self.accelerator.is_main_process:
            return None

        paths = [folder / f"episode-{eid}.json" for eid in self.episodes]
        while not all(path.exists() for path in paths):
            errors = list(folder.glob("error-rank-*.json"))
            if errors:
                raise RuntimeError([read_json(path) for path in errors])
            time.sleep(0.5)

        episodes = [read_json(path) for path in paths]
        predictions_by_eid, targets_by_eid, valid_mask_by_eid = {}, {}, {}
        ablation_preds = {"geo_off": {}, "geo_shuffled": {}}
        for eid in self.episodes:
            with np.load(folder / f"episode_{eid:03d}.npz") as arrays:
                predictions_by_eid[eid] = arrays["predictions"]
                targets_by_eid[eid] = arrays["targets"]
                valid_mask_by_eid[eid] = (
                    arrays["geometry_valid_windows"]
                    if "geometry_valid_windows" in arrays.files
                    else np.ones(len(arrays["anchors"]), dtype=bool)
                )
                for mode_name in ("geo_off", "geo_shuffled"):
                    k = f"ablation_{mode_name}_predictions"
                    if k in arrays.files:
                        ablation_preds[mode_name][eid] = arrays[k]

        agg = aggregate_validation_subsets(
            episode_records=episodes,
            predictions_by_eid=predictions_by_eid,
            targets_by_eid=targets_by_eid,
            valid_mask_by_eid=valid_mask_by_eid,
            primary_episodes=self.primary_episodes,
            historical_episodes=self.historical_episodes,
            expected_primary_valid_windows=self.expected_primary_valid_windows,
            ablation_preds_by_eid=ablation_preds if ablation_preds["geo_off"] else None,
        )

        results = dict(agg["primary_metrics"]) if agg["primary_metrics"] is not None else {}
        results["gpu_phase_seconds"] = gpu_seconds
        results["primary_valid_windows"] = agg["primary_valid_windows"]
        results["primary_total_windows"] = agg["primary_total_windows"]
        results["primary_geometry_coverage"] = agg["primary_coverage"]

        val_status = "PASS" if agg["ranking_eligible"] else "INVALID_INCOMPLETE_COVERAGE"
        ckpt_doc = dict(
            step=step,
            metrics=results,
            historical_control_metrics=agg["historical_control_metrics"],
            ablation_metrics=agg["ablation_metrics"],
            geometry_summary={
                "primary_episodes": self.primary_episodes,
                "historical_episodes": self.historical_episodes,
                "primary_valid_windows": agg["primary_valid_windows"],
                "primary_total_windows": agg["primary_total_windows"],
                "primary_coverage": agg["primary_coverage"],
                "expected_primary_valid_windows": self.expected_primary_valid_windows,
                "ranking_eligible": agg["ranking_eligible"],
                "historical_valid_windows": agg["historical_valid_windows"],
                "historical_total_windows": agg["historical_total_windows"],
                "scope_note": self.geo_index.get("scope_note") if self.geo_index else None,
                "counts_by_robot": self.geo_index.get("counts_by_robot") if self.geo_index else None,
            },
            episodes=episodes,
            checkpoint_path=str(self.out.parent / "checkpoints" / str(step)),
            validation={"status": val_status},
        )
        write_json(folder / "checkpoint.json", ckpt_doc)
        (folder / "media").mkdir()
        for camera, _ in self.cameras:
            (folder / "media" / camera).symlink_to(self.dataset / "videos/chunk-000" / camera, target_is_directory=True)
        write_json(
            folder / "experiment.json",
            dict(
                id=self.cfg.validation.experiment_id,
                name=self.cfg.validation.experiment_id,
                comparison_group="1013-rotation-dt",
                kind="unifolm-wla",
                dataset=str(self.dataset),
                source_base=base + "/",
                status="evaluating",
                expected_steps=sorted(
                    set(
                        range(
                            int(self.cfg.validation.interval),
                            int(self.cfg.trainer.max_train_steps) + 1,
                            int(self.cfg.validation.interval),
                        )
                    )
                    | {int(self.cfg.trainer.max_train_steps)}
                ),
                groups=[g for g in self.meta["groups"] if g["id"] in self.episodes],
                channels=self.meta["channels"],
                prediction_stride=125,
                ground_truth_stride=114,
                chunk_length=50,
                prompt=self.prompt,
                config=dict(
                    inference_batch=self.batch_size,
                    seed=int(self.cfg.validation.seed),
                    history_frames=50,
                    history_seconds=5,
                    rtc=0,
                    effective_batch_size=int(self.cfg.trainer.global_batch),
                    denoising_steps=int(self.cfg.framework.action_model.num_inference_timesteps),
                ),
            ),
        )
        write_json(
            folder / "protocol.json",
            dict(
                episodes=self.episodes,
                primary_episodes=self.primary_episodes,
                historical_episodes=self.historical_episodes,
                inference_batch=self.batch_size,
                prediction_backend="optimized CUDA Graph, live weights refreshed",
                loss_backend="training eval forward",
                history_frames=50,
                history_seconds=5,
                history_time_base="20Hz observation timeline, offsets -5s..-0.1s",
                padded_tail=True,
                seed_formula="seed + episode_id * 100000 + batch_start; inference CUDA seed adds 1",
                seed=int(self.cfg.validation.seed),
                horizon=50,
                denoising_steps=int(self.cfg.framework.action_model.num_inference_timesteps),
                reference=str(self.reference),
                semantics="Root-relative body XYZ/rotation; incoming root displacement in previous root yaw",
            ),
        )
        # Only touch READY (which feeds checkpoint_retention top-5 ranking) when primary coverage is complete!
        if agg["ranking_eligible"]:
            (folder / "READY").touch()

        log_payload = {"validation/step": step, **{f"validation/{k}": v for k, v in results.items()}}
        if agg["historical_control_metrics"]:
            for k, v in agg["historical_control_metrics"].items():
                log_payload[f"validation/historical_{k}"] = v
        for mode_name, am in (agg["ablation_metrics"] or {}).items():
            for k, v in am.items():
                log_payload[f"validation/ablation_{mode_name}_{k}"] = v
        return log_payload

    def poll(self):
        completed = []
        remaining = []
        for future in self.pending:
            if future.done():
                result = future.result()
                if result is not None:
                    completed.append(result)
            else:
                remaining.append(future)
        self.pending = remaining
        return completed

    def close(self):
        self.executor.shutdown(wait=True)
        return self.poll()


@torch.inference_mode()
def compare_standard_and_optimized_inference(
    model,
    cfg,
    examples,
    *,
    raw_states,
    history_valid,
    initial_noise,
    roles,
    camera_ids,
    prope_table=None,
    force_prope=False,
    compile_model=False,
):
    """Compare standard Qwen_MMDiT.predict_action vs optimized Runtime in normalized action space.

    Uses identical weights, identical normalization, identical inputs, identical Root-Ray poses/masks,
    and the exact same initial diffusion noise tensor.
    """
    from examples.unifolm_wla.optimized_inference.runtime import Runtime

    batch_size = len(examples)
    prompts = [ex["lang"] for ex in examples]
    if len(set(prompts)) != 1:
        raise ValueError(
            f"compare_standard_and_optimized_inference requires identical prompt across batch "
            f"(optimized Runtime shares one prompt template); got {set(prompts)!r}"
        )
    prompt = prompts[0]
    imgs_u8 = np.stack(
        [np.stack([np.asarray(im, dtype=np.uint8) for im in ex["image"]], axis=0) for ex in examples],
        axis=0,
    )
    device = next(model.parameters()).device
    noise_t = torch.as_tensor(initial_noise, device=device, dtype=torch.bfloat16)

    with validation_state(model, device):
        std_pred_1 = model.predict_action(
            examples, initial_noise=noise_t, prope_force=force_prope
        )["normalized_actions"]
        std_pred_2 = model.predict_action(
            examples, initial_noise=noise_t, prope_force=force_prope
        )["normalized_actions"]

        rt = Runtime(
            model,
            cfg,
            batch_size=batch_size,
            roles=roles,
            camera_ids=camera_ids,
            prope_table=prope_table,
        )
        rt.prepare(
            prompt,
            compile_model=compile_model,
            roles=roles,
            camera_ids=camera_ids,
            prope_table=prope_table,
            force_prope=force_prope,
        )
        rr_kw = {}
        if rt.core.root_ray_encoder is not None:
            missing_T = [i for i, ex in enumerate(examples) if ex.get("T_root_from_rgb") is None]
            missing_v = [i for i, ex in enumerate(examples) if ex.get("geometry_valid") is None]
            if missing_T or missing_v:
                raise ValueError(
                    f"Root-Ray enabled but examples missing geometry fields: "
                    f"missing T_root_from_rgb={missing_T}, missing geometry_valid={missing_v}"
                )
            T = np.stack([ex["T_root_from_rgb"] for ex in examples]).astype(np.float32)
            valid = np.asarray([ex["geometry_valid"] for ex in examples], dtype=bool)
            assert T.shape == (len(examples), 3, 4) and valid.shape == (len(examples),)
            assert np.isfinite(T).all(), "Non-finite T_root_from_rgb in compare_standard_and_optimized_inference"
            rt.root_ray_T.copy_(torch.as_tensor(T))
            rt.root_ray_valid.copy_(torch.as_tensor(valid))
            rr_kw = dict(root_ray_T=T, root_ray_valid=valid)
        rt.capture()
        opt_pred_1 = rt.infer(imgs_u8, raw_states, history_valid, initial_noise=noise_t, **rr_kw).copy()
        opt_pred_2 = rt.infer(imgs_u8, raw_states, history_valid, initial_noise=noise_t, **rr_kw).copy()

    def _err(a, b):
        diff = (a - b).astype(np.float64)
        denom = max(float(np.linalg.norm(b.astype(np.float64))), 1e-12)
        return {
            "max_abs": float(np.max(np.abs(diff))),
            "rel_l2": float(np.linalg.norm(diff) / denom),
        }

    return {
        "std_vs_opt": _err(std_pred_1, opt_pred_1),
        "std_repeat_baseline": _err(std_pred_1, std_pred_2),
        "opt_repeat_baseline": _err(opt_pred_1, opt_pred_2),
        "std_pred": std_pred_1,
        "opt_pred": opt_pred_1,
    }
