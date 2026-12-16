"""Base post-training with our data contract and recoverable online runs."""
import gc
import argparse
import datetime
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

REINITIALIZED = {"action_model.action_encoder.layer1.weight",
                 "action_model.action_decoder.layer2.weight",
                 "action_model.action_decoder.layer2.bias"}

ROOT_RAY_NEW_KEYS = {
    "qwen_vl_interface.model.root_ray_encoder.ray_mlp.0.weight",
    "qwen_vl_interface.model.root_ray_encoder.ray_mlp.0.bias",
    "qwen_vl_interface.model.root_ray_encoder.ray_mlp.2.weight",
    "qwen_vl_interface.model.root_ray_encoder.ray_mlp.2.bias",
}


def load_base(model, path):
    from safetensors.torch import load_file
    weights = load_file(path)
    target = model.state_dict()
    missing_from_base = set(target) - set(weights)
    unexpected_in_base = set(weights) - set(target)
    allowed_new = ROOT_RAY_NEW_KEYS if (getattr(model.qwen_vl_interface.model, "root_ray_encoder", None) is not None) else set()
    assert not unexpected_in_base and missing_from_base.issubset(allowed_new), {
        "missing": sorted(missing_from_base),
        "unexpected": sorted(unexpected_in_base),
        "allowed_new": sorted(allowed_new),
    }
    common = set(weights) & set(target)
    mismatches = {k for k in common if weights[k].shape != target[k].shape}
    assert mismatches == REINITIALIZED, mismatches
    report = {k: {"pretrained": list(weights[k].shape), "new": list(target[k].shape)}
              for k in sorted(REINITIALIZED)}
    for k in REINITIALIZED:
        del weights[k]
    result = model.load_state_dict(weights, strict=False)
    expected_missing = REINITIALIZED | missing_from_base
    assert set(result.missing_keys) == expected_missing and not result.unexpected_keys, (
        result.missing_keys, result.unexpected_keys
    )
    return {
        "loaded_tensors": len(weights),
        "reinitialized": report,
        "newly_initialized_root_ray": sorted(missing_from_base),
    }


def save_checkpoint(accelerator, model, out, step, epoch, batches_in_epoch):
    from safetensors.torch import save_file
    bare = accelerator.unwrap_model(model)
    if getattr(bare, "_has_zero_sync_fwd", False):
        from examples.unifolm_wla.fp8_opt import flush_pending_weight_gather
        flush_pending_weight_gather(model)
    folder = out / "checkpoints" / str(step)
    # All ranks participate: this saves ZeRO optimizer partitions and RNG state.
    accelerator.save_state(str(folder), safe_serialization=True)
    state_dict = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        save_file({k: v.detach().cpu().contiguous() for k, v in state_dict.items()}, str(folder / "model.safetensors"))
        (folder / "progress.json").write_text(json.dumps({"step": step, "epoch": epoch,
                                                         "batches_in_epoch": batches_in_epoch}))
        (folder / "COMPLETE").touch()
        # Keep DeepSpeed model/optimizer and RNG states only for the newest checkpoint.
        for old in (out / "checkpoints").iterdir():
            if old == folder or not (old / "COMPLETE").is_file():
                continue
            if (old / "pytorch_model").exists():
                shutil.rmtree(old / "pytorch_model")
            for rng_state in old.rglob("random_states_*.pkl"):
                rng_state.unlink()
    accelerator.wait_for_everyone()


def main():
    # Spawned data workers import this module; keep model/DeepSpeed initialization
    # inside the training process so CPU video workers never create CUDA contexts.
    torch.set_float32_matmul_precision("high")
    from examples.unifolm_wla.pytree_cycle_fix import install_cycle_free_pytree
    install_cycle_free_pytree()
    import wandb
    from accelerate import Accelerator, DataLoaderConfiguration, DeepSpeedPlugin
    from accelerate.utils import set_seed
    from omegaconf import OmegaConf
    from transformers import get_scheduler
    from unifolm_wla.dataloader.full_pipeline import build_full_pipeline_dataloader, resolve_training_data
    from unifolm_wla.dataloader.recolor_config import (
        recolor_surfaces, resolve_floor_textures, resolve_table_textures, resolve_training_palettes,
    )
    from unifolm_wla.model.framework.base_framework import build_framework

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int, help="Override the configured per-device batch size")
    parser.add_argument("--output", help="Override the configured output directory")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--random-init", action="store_true", help="Explicit random-weight capacity test; requires --smoke-steps")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--disable-checkpointing", action="store_true")
    parser.add_argument("--gc-policy", choices=("full", "selective"), help="Gradient checkpointing policy")
    parser.add_argument("--num-workers", type=int, help="Override configured dataloader num_workers")
    parser.add_argument("--resume")
    parser.add_argument("--validate-smoke", action="store_true", help="Run full validation at the final smoke step")
    parser.add_argument("--fp8-opt", action="store_true", help="Enable SM90 native FP8 training optimization suite (fp8_opt)")
    parser.add_argument("--synthetic-check", action="store_true", help="Run standalone synthetic 4-view PRoPE verification and exit")
    args = parser.parse_args()
    if args.synthetic_check:
        from scripts.verify_prope_views import run_synthetic_verification
        run_synthetic_verification(args.config, args.output)
        return
    cfg = OmegaConf.load(args.config)
    data = cfg.datasets.vla_data
    manifest, recolor_probability = resolve_training_data(data)
    if not manifest.is_file():
        raise FileNotFoundError(f"Training manifest does not exist: {manifest}")
    data.head_camera = data.get("head_camera", "front_head")
    recolor_surfaces(data.head_camera)
    table_appearance = data.get("table_appearance")
    ta_has_color = False
    if table_appearance is not None:
        unified_prob = table_appearance.get("unified_probability")
        ta_has_color = bool(unified_prob) or float(table_appearance.get("color_probability", 0)) > 0
        ta_has_texture = bool(unified_prob) or float(table_appearance.get("texture_probability", 0)) > 0
        if ta_has_texture:
            ta_textures = table_appearance.get("textures") or ()
            ta_floor_textures = table_appearance.get("floor_textures") or ()
            if ta_textures:
                resolve_table_textures(ta_textures)
            if ta_floor_textures:
                resolve_floor_textures(ta_floor_textures)
            if not unified_prob and not ta_textures and not ta_floor_textures:
                raise ValueError("table_appearance requires textures or floor_textures when texture_probability > 0.")
    if recolor_probability > 0 or ta_has_color:
        resolved_palettes = resolve_training_palettes(data)
        data.background_recolor_palettes = list(resolved_palettes)
        data.background_recolor_resolved_palettes = resolved_palettes
    args.batch_size = (cfg.datasets.vla_data.per_device_batch_size
                       if args.batch_size is None else args.batch_size)
    args.output = args.output or cfg.output_dir
    cfg.datasets.vla_data.per_device_batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.datasets.vla_data.num_workers = args.num_workers
    cfg.output_dir = args.output
    cfg.trainer.is_resume = bool(args.resume)
    assert not args.random_init
    cfg.trainer.initialization = "pretrained"
    cfg.trainer.gradient_checkpointing = not args.disable_checkpointing
    assert not args.profile or args.smoke_steps >= 8
    assert not args.random_init or (args.smoke_steps > 0 and not args.resume)
    assert cfg.trainer.gradient_accumulation_steps == 1
    assert cfg.trainer.train_robot_state_projector
    assert cfg.trainer.save_format == "safetensors"
    assert 0 < cfg.trainer.max_train_steps <= 50000
    from unifolm_wla.model.modules.vlm.prope import parse_prope_config
    prope_cfg = parse_prope_config(cfg)
    raw_prope = cfg.framework.get("prope") if "framework" in cfg else None
    if raw_prope is not None and bool(raw_prope.get("enabled", False)):
        assert prope_cfg["enabled"], "framework.prope.enabled=True was ignored by config parser"
    use_fp8_opt = bool(args.fp8_opt or cfg.get("training_optimization") == "fp8_opt")
    from unifolm_wla.model.modules.vlm.root_ray import parse_root_ray_config
    root_ray_cfg = parse_root_ray_config(cfg)
    raw_rr = cfg.framework.get("root_ray") if "framework" in cfg else None
    if raw_rr is not None and bool(raw_rr.get("enabled", False)):
        assert root_ray_cfg["enabled"], "framework.root_ray.enabled=True was ignored by config parser"
        assert not prope_cfg["enabled"], "framework.root_ray.enabled=True requires framework.prope.enabled=False"
    if prope_cfg["enabled"] and use_fp8_opt:
        raise ValueError(
            "PRoPE (framework.prope.enabled=True) cannot be combined with fp8_opt "
            "(fp8_opt/language_backbone.py bypasses standard attention). "
            "Use BF16 training_optimization='blocks_worker' for PRoPE."
        )
    if use_fp8_opt:
        cfg.training_optimization = "fp8_opt"
        ds_dict = {
            "bf16": {"enabled": True},
            "fp16": {"enabled": False},
            "train_micro_batch_size_per_gpu": "auto",
            "train_batch_size": "auto",
            "gradient_accumulation_steps": 1,
            "gradient_clipping": float(cfg.trainer.gradient_clipping),
            "gradient_predivide_factor": 1.0,
            "zero_optimization": {
                "stage": 2,
                "allgather_partitions": True,
                "allgather_bucket_size": int(5e8),
                "reduce_scatter": (os.environ.get("DS_REDUCE_SCATTER", "0") == "1"),
                "reduce_bucket_size": int(os.environ.get("DS_BUCKET_SIZE", "500000000")),
                "use_multi_rank_bucket_allreduce": (os.environ.get("DS_MULTI_RANK_ALLREDUCE", "0") == "1"),
                "round_robin_gradients": (os.environ.get("DS_ROUND_ROBIN", "0") == "1"),
                "overlap_comm": (os.environ.get("DS_OVERLAP_COMM", "1") == "1"),
                "contiguous_gradients": True,
                "cpu_offload": False,
            },
        }
        plugin = DeepSpeedPlugin(hf_ds_config=ds_dict)
    else:
        plugin = DeepSpeedPlugin(zero_stage=2, gradient_accumulation_steps=1,
                                gradient_clipping=cfg.trainer.gradient_clipping)
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=1,
                              deepspeed_plugin=plugin,
                              dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=cfg.seed, non_blocking=True))
    cfg.trainer.world_size = accelerator.num_processes
    cfg.trainer.global_batch = args.batch_size * accelerator.num_processes
    set_seed(cfg.seed)
    out = Path(args.output)
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out / "config.yaml")
    accelerator.wait_for_everyone()
    model = build_framework(cfg)
    resume_weights_only = False
    if args.resume:
        resume_dir = Path(args.resume)
        assert (resume_dir / "COMPLETE").exists(), f"Incomplete checkpoint: {resume_dir}"
        optim_shards = list((resume_dir / "pytorch_model").glob("*zero_pp_rank_*_optim_states.pt"))
        if len(optim_shards) != accelerator.num_processes:
            resume_weights_only = True
    if resume_weights_only:
        from safetensors.torch import load_file
        ckpt_weights = load_file(str(Path(args.resume) / "model.safetensors"))
        res = model.load_state_dict(ckpt_weights, strict=True)
        assert not res.missing_keys and not res.unexpected_keys
        loaded = {
            "loaded_tensors": len(ckpt_weights),
            "reinitialized": {},
            "resume_mode": f"weights_only_world_size_change({len(optim_shards)}->{accelerator.num_processes})",
            "resumed_from": str(args.resume),
        }
    else:
        loaded = load_base(model, cfg.trainer.pretrained_checkpoint)
    model.qwen_vl_interface.requires_grad_(not cfg.trainer.freeze_vlm)
    model.qwen_vl_interface.model.robot_state_projector.requires_grad_(True)
    gc_policy = "full" if use_fp8_opt else (args.gc_policy or cfg.trainer.get("gradient_checkpointing_policy", "selective"))
    vlm = model.qwen_vl_interface.model.model
    if cfg.trainer.gradient_checkpointing:
        model.qwen_vl_interface.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if gc_policy == "full":
            model.action_model.model.enable_gradient_checkpointing()
        elif gc_policy == "selective":
            # Keep VLM vision+language layers checkpointed and checkpoint half (8/16) of the
            # MMDiT blocks (~13GB extra activation memory -> ~67GB peak with validation runtime).
            model.action_model.model.enable_gradient_checkpointing()
            for idx, block in enumerate(model.action_model.model.transformer_blocks):
                block.gradient_checkpointing = (idx % 2 == 0)
        else:
            raise ValueError(f"Unknown gradient_checkpointing_policy: {gc_policy!r}")
    model.qwen_vl_interface.model.config.use_cache = False
    dit_gc_blocks = sum(
        bool(getattr(b, "gradient_checkpointing", model.action_model.model.gradient_checkpointing))
        for b in model.action_model.model.transformer_blocks
    )
    loaded["gradient_checkpointing"] = {
        "policy": gc_policy if cfg.trainer.gradient_checkpointing else "disabled",
        "vision_blocks": sum(layer.gradient_checkpointing for layer in vlm.visual.blocks),
        "language_layers": sum(layer.gradient_checkpointing for layer in vlm.language_model.layers),
        "action_expert_blocks": dit_gc_blocks,
        "action_expert": bool(dit_gc_blocks > 0)}
    if cfg.trainer.gradient_checkpointing and gc_policy == "full":
        assert loaded["gradient_checkpointing"] == {
            "policy": "full", "vision_blocks": 24, "language_layers": 36, "action_expert_blocks": 16, "action_expert": True
        }
    if use_fp8_opt:
        from examples.unifolm_wla.fp8_opt import (
            FastWLAInputsCollator,
            cache_all_fp8_weights,
            clear_all_fp8_weights,
            flush_pending_weight_gather,
            install_fast_zero2_hooks,
            install_fp8_training_optimizations,
            install_zero_sync_forward,
        )
        fp8_report = install_fp8_training_optimizations(
            model,
            bwd_fast_accum=True,
            use_cudnn_qwen_sdpa=(os.environ.get("WLA_QWEN_CUDNN_SDPA", "1") == "1"),
            skip_last_txt_mlp=True,
            compile_blocks=True,
        )
        install_zero_sync_forward(model)
        if accelerator.is_main_process:
            (out / "fp8-modules.json").write_text(json.dumps(fp8_report, indent=2))
        collator = FastWLAInputsCollator(cfg, tight_seq=True, gpu_patch_unpack=True)
    else:
        from examples.unifolm_wla.training_fusion import apply_candidate
        from examples.unifolm_wla.training_worker_inputs import use_worker_inputs, CPUInputsCollator
        apply_candidate(model, "blocks")
        use_worker_inputs(model)
        collator = CPUInputsCollator(cfg)
    if args.profile and accelerator.is_main_process:
        def instrument(module, name):
            def enter(m, inputs):
                m._profile_scope = torch.profiler.record_function(name)
                m._profile_scope.__enter__()
            def leave(m, inputs, output):
                m._profile_scope.__exit__(None, None, None)
            module.register_forward_pre_hook(enter)
            module.register_forward_hook(leave)
        instrument(model.qwen_vl_interface, "VLM_forward")
        instrument(model.action_model, "MMDiT_forward")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if cfg.trainer.freeze_vlm:
        assert all(n.startswith("action_model.") or "robot_state_projector" in n for n, p in trainable)
    else:
        assert all(p.requires_grad for p in model.parameters())
    if accelerator.is_main_process:
        (out / "trainable-parameters.json").write_text(json.dumps({
            "freeze_vlm": cfg.trainer.freeze_vlm,
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for _, p in trainable),
            "vlm_trainable": sum(p.numel() for n, p in trainable if n.startswith("qwen_vl_interface.")),
        }, indent=2))
    optimizer = torch.optim.AdamW([p for n, p in trainable], lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas), eps=cfg.trainer.optimizer.eps,
        weight_decay=cfg.trainer.optimizer.weight_decay, fused=True)
    scheduler = get_scheduler(cfg.trainer.lr_scheduler_type, optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps, num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=OmegaConf.to_container(cfg.trainer.scheduler_specific_kwargs))
    loader = build_full_pipeline_dataloader(cfg, collate_fn=collator)
    loader.pin_memory = True
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    bare_model = accelerator.unwrap_model(model)
    if getattr(bare_model.qwen_vl_interface.model, "root_ray_encoder", None) is not None:
        bare_model.qwen_vl_interface.model.root_ray_encoder.assert_fp32_geometry_buffers()
    if use_fp8_opt and os.environ.get("WLA_FAST_ZERO2", "1") == "1":
        install_fast_zero2_hooks(model)
    accelerator.register_for_checkpointing(scheduler)
    set_seed(cfg.seed + accelerator.process_index)
    if accelerator.is_main_process:
        import hashlib as _hl
        from unifolm_wla.dataloader.full_pipeline import resolve_training_data
        sel_manifest, _ = resolve_training_data(cfg.datasets.vla_data)
        sel_manifest_sha = _hl.sha256(Path(sel_manifest).read_bytes()).hexdigest()
        loaded["selected_manifest_path"] = str(Path(sel_manifest).resolve())
        loaded["selected_manifest_sha256"] = sel_manifest_sha
        loaded["root_ray"] = dict(root_ray_cfg)
        if root_ray_cfg["enabled"] and root_ray_cfg["calibration_path"]:
            loaded["root_ray"]["calibration_sha256"] = _hl.sha256(
                Path(root_ray_cfg["calibration_path"]).read_bytes()
            ).hexdigest()
        (out / "weight-loading.json").write_text(json.dumps(loaded, indent=2))
        (out / "dataset_statistics.json").write_text(Path(cfg.datasets.vla_data.statistics_path).read_text())
    step = epoch = batches_in_epoch = 0
    if args.resume:
        resume = Path(args.resume)
        assert (resume / "COMPLETE").exists()
        progress = json.loads((resume / "progress.json").read_text())
        step, epoch, batches_in_epoch = progress["step"], progress["epoch"], progress["batches_in_epoch"]
        if resume_weights_only:
            for _ in range(step):
                scheduler.step()
        else:
            accelerator.load_state(str(resume))
    run = None
    if accelerator.is_main_process and not args.smoke_steps:
        wandb_mode = os.environ.get("WANDB_MODE", "offline")
        if wandb_mode not in {"online", "offline"}:
            raise ValueError(f"Training requires W&B online or offline mode, got {wandb_mode!r}")
        run = wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project,
                         name=out.name, mode=wandb_mode, dir=str(out),
                         config=OmegaConf.to_container(cfg, resolve=True))
        (out / "wandb-run.json").write_text(json.dumps({
            "url": run.url if wandb_mode == "online" else None,
            "id": run.id, "mode": wandb_mode, "dir": run.dir,
        }))
    if run:
        run.define_metric("*", step_metric="step")
        run.define_metric("validation/*", step_metric="validation/step")
    validation = None
    if cfg.validation.enabled and (not args.smoke_steps or args.validate_smoke):
        from examples.unifolm_wla.training_validation import TrainingValidation
        validation = TrainingValidation(cfg, accelerator, out)
        validation.initialize_runtime(model)
        accelerator.wait_for_everyone()

    from examples.unifolm_wla.checkpoint_retention import prune_checkpoints
    def log_validation(results):
        for result in results:
            print(json.dumps(result), flush=True)
            with (validation.out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(result) + "\n")
            if run:
                run.log(result)
            if (out / 'checkpoints').is_dir():
                prune_checkpoints(out)

    max_steps = args.smoke_steps or cfg.trainer.max_train_steps
    records = []
    prompt_counts = np.zeros(4, dtype=np.int64)
    jeans_counts = np.zeros(3, dtype=np.int64)  # [short, long, other]
    camera_token_counts = np.zeros(4, dtype=np.int64)  # [cam0, cam1, cam2, total_visual_tokens]
    if table_appearance is not None:
        from unifolm_wla.dataloader.table_appearance import TABLE_APPEARANCES
        appearance_counts = np.zeros(len(TABLE_APPEARANCES), dtype=np.int64)
    model.train()
    if validation and args.resume and cfg.validation.validate_on_resume:
        validation.infer(model, step)
    torch.cuda.reset_peak_memory_stats()
    prof = None
    if args.profile and accelerator.is_main_process:
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=2, warmup=1, active=3, repeat=1), record_shapes=True)
        prof.start()
    while step < max_steps:
        loader.set_epoch(epoch)
        current_loader = accelerator.skip_first_batches(loader, batches_in_epoch) if batches_in_epoch else loader
        last_end = time.perf_counter()
        window_data_seconds = 0.0
        window_model_seconds = 0.0
        window_steps = 0
        for batch in current_loader:
            if validation:
                log_validation(validation.poll())
            started = time.perf_counter()
            data_seconds = started - last_end
            optimizer.zero_grad(set_to_none=True)
            if use_fp8_opt:
                cache_all_fp8_weights(bare_model)
            with torch.profiler.record_function("training_forward"), accelerator.autocast():
                loss = model(batch)["action_loss"]
            with torch.profiler.record_function("backward_and_zero_optimizer"):
                accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            if use_fp8_opt:
                clear_all_fp8_weights(bare_model)
            grad_norm = model.get_global_grad_norm()
            step += 1
            batches_in_epoch += 1
            if cfg.datasets.vla_data.get('history_frames', 0):
                names = ['full', 'scene', 'caption', 'caption_missing_scene']
                if use_fp8_opt:
                    ft = batch["fast_tensors"]
                    if "prompt_counts_t" not in locals():
                        prompt_counts_t = torch.zeros(4, dtype=torch.long, device=accelerator.device)
                    prompt_counts_t.add_(ft["prompt_hist"])
                else:
                    for example in batch['examples']:
                        prompt_counts[names.index(example['prompt_source'])] += 1
            if not use_fp8_opt and "examples" in batch:
                for example in batch["examples"]:
                    ds_low = str(example.get("dataset_name", "")).lower()
                    if "short" in ds_low:
                        jeans_counts[0] += 1
                    elif "long" in ds_low:
                        jeans_counts[1] += 1
                    else:
                        jeans_counts[2] += 1
                    cids = example.get("camera_ids") or [0 for _ in (example.get("image_roles") or ())]
                    for cid in cids:
                        if 0 <= int(cid) < 3:
                            camera_token_counts[int(cid)] += 140
                        camera_token_counts[3] += 140
            if table_appearance is not None:
                if use_fp8_opt:
                    ft = batch["fast_tensors"]
                    if "appearance_counts_t" not in locals():
                        appearance_counts_t = torch.zeros(len(TABLE_APPEARANCES), dtype=torch.long, device=accelerator.device)
                    if "table_appearance_hist" in ft:
                        appearance_counts_t.add_(ft["table_appearance_hist"])
                else:
                    for example in batch["examples"]:
                        appearance_counts[TABLE_APPEARANCES.index(example["table_appearance"])] += 1
            is_sync_step = (
                bool(args.smoke_steps)
                or step == 1
                or step % cfg.trainer.logging_frequency == 0
                or step == max_steps
                or step % cfg.trainer.save_interval == 0
            )
            if is_sync_step:
                torch.cuda.synchronize()
            model_seconds = time.perf_counter() - started
            window_data_seconds += data_seconds
            window_model_seconds += model_seconds
            window_steps += 1
            if is_sync_step:
                loss_val = loss.detach().float()
                assert torch.isfinite(loss_val), "nonfinite loss"
                loss_mean = accelerator.reduce(loss_val, reduction="mean").item()
                avg_data = window_data_seconds / window_steps
                avg_model = window_model_seconds / window_steps
                local_timing = torch.tensor([avg_data, avg_model, avg_data + avg_model], device=accelerator.device)
                all_timing = accelerator.gather(local_timing[None])
                maximum_timing = all_timing.max(dim=0).values.cpu().tolist()
                window_data_seconds = 0.0
                window_model_seconds = 0.0
                window_steps = 0
                memory_stats = torch.cuda.memory_stats_as_nested_dict()
                record = {"step": step, "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          "loss": loss_mean, "grad_norm": float(grad_norm),
                          "learning_rate": scheduler.get_last_lr()[0], "step_seconds": maximum_timing[2],
                          "data_seconds": maximum_timing[0], "model_seconds": maximum_timing[1],
                          "samples_per_second": args.batch_size * accelerator.num_processes / maximum_timing[2],
                          "batch_per_device": args.batch_size, "world_size": accelerator.num_processes,
                          "global_batch": args.batch_size * accelerator.num_processes,
                          "peak_allocated_bytes": memory_stats["allocated_bytes"]["all"]["peak"],
                          "peak_reserved_bytes": memory_stats["reserved_bytes"]["all"]["peak"]}
                assert np.isfinite(record["grad_norm"]), record
                if cfg.datasets.vla_data.get('history_frames', 0):
                    if step == 1 or step % cfg.trainer.logging_frequency == 0:
                        src_counts = prompt_counts_t if use_fp8_opt else torch.tensor(prompt_counts, device=accelerator.device)
                        counts = accelerator.reduce(src_counts, reduction='sum').cpu().tolist()
                        record.update({f'prompt/{name}_fraction':count/sum(counts) for name,count in zip(names,counts)})
                if table_appearance is not None:
                    if step == 1 or step % cfg.trainer.logging_frequency == 0:
                        src_ta = appearance_counts_t if use_fp8_opt else torch.tensor(appearance_counts, device=accelerator.device)
                        counts = accelerator.reduce(src_ta, reduction="sum").cpu().tolist()
                        if sum(counts) > 0:
                            record.update({
                                f"table_appearance/{name}_fraction": count / sum(counts)
                                for name, count in zip(TABLE_APPEARANCES, counts, strict=True)
                            })
                if not use_fp8_opt and int(jeans_counts.sum()) > 0:
                    jc_global = accelerator.reduce(
                        torch.tensor(jeans_counts, device=accelerator.device), reduction="sum"
                    ).cpu().tolist()
                    ct_global = accelerator.reduce(
                        torch.tensor(camera_token_counts, device=accelerator.device), reduction="sum"
                    ).cpu().tolist()
                    record["data/short_jeans_samples"] = int(jc_global[0])
                    record["data/long_jeans_samples"] = int(jc_global[1])
                    record["data/other_samples"] = int(jc_global[2])
                    record["prope/enabled"] = bool(prope_cfg["enabled"])
                    record["prope/cam0_tokens"] = int(ct_global[0])
                    record["prope/cam1_tokens"] = int(ct_global[1])
                    record["prope/cam2_tokens"] = int(ct_global[2])
                    record["prope/total_visual_tokens"] = int(ct_global[3])
                records.append(record)
                if accelerator.is_main_process:
                    print(json.dumps(record), flush=True)
                    with (out / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    if run and (step == 1 or step % cfg.trainer.logging_frequency == 0):
                        run.log(record)
            if not args.smoke_steps and (step % cfg.trainer.save_interval == 0 or step == max_steps):
                save_checkpoint(accelerator, model, out, step, epoch, batches_in_epoch)
            if validation and (step % cfg.validation.interval == 0 or step == max_steps):
                validation.infer(model, step)
            if step == 3 or step % cfg.trainer.save_interval == 0 or step == max_steps:
                gc.unfreeze()
                gc.collect()
                gc.freeze()
            last_end = time.perf_counter()
            if prof:
                prof.step()
            if step >= max_steps:
                break
        else:
            epoch += 1
            batches_in_epoch = 0
    if prof:
        prof.stop()
        prof.export_chrome_trace(str(out / "trace.json"))
        events = prof.key_averages()
        (out / "profile-table.txt").write_text(events.table(sort_by="self_cuda_time_total", row_limit=50))
        names = {"VLM_forward", "MMDiT_forward", "training_forward", "backward_and_zero_optimizer"}
        summary = [{"name": e.key, "count": e.count, "cpu_total_us": e.cpu_time_total,
                    "device_total_us": e.device_time_total} for e in events if e.key in names]
        (out / "profile-scopes.json").write_text(json.dumps(summary, indent=2))
    if args.smoke_steps:
        bare = accelerator.unwrap_model(model)
        if use_fp8_opt:
            flush_pending_weight_gather(model)
            sd = bare.state_dict()
            assert len(sd) == 1256, f"Expected 1256 canonical keys, got {len(sd)}"
            report = {"status": "PASS", "rank": accelerator.process_index, "steps": step,
                      "canonical_keys": len(sd), "records": records}
        else:
            import socket
            bare.eval()
            predicted = bare.predict_action(batch)["normalized_actions"]
            assert predicted.shape == (args.batch_size, 50, 114) and np.isfinite(predicted).all()
            jc_global = accelerator.reduce(
                torch.tensor(jeans_counts, device=accelerator.device), reduction="sum"
            ).cpu().tolist()
            ct_global = accelerator.reduce(
                torch.tensor(camera_token_counts, device=accelerator.device), reduction="sum"
            ).cpu().tolist()
            report = {
                "status": "PASS",
                "rank": accelerator.process_index,
                "world_size": accelerator.num_processes,
                "hostname": socket.gethostname(),
                "synthetic": False,
                "prope": {
                    "enabled": bool(prope_cfg["enabled"]),
                    "geo_dim": int(prope_cfg["geo_dim"]),
                    "reference": str(prope_cfg["reference"]),
                    "mode": str(prope_cfg["mode"]),
                },
                "steps": step,
                "prediction_shape": list(predicted.shape),
                "local_jeans_counts": {
                    "short": int(jeans_counts[0]),
                    "long": int(jeans_counts[1]),
                    "other": int(jeans_counts[2]),
                },
                "global_jeans_counts": {
                    "short": int(jc_global[0]),
                    "long": int(jc_global[1]),
                    "other": int(jc_global[2]),
                    "total": int(sum(jc_global)),
                },
                "global_camera_tokens": {
                    "cam0": int(ct_global[0]),
                    "cam1": int(ct_global[1]),
                    "cam2": int(ct_global[2]),
                    "total_visual_tokens": int(ct_global[3]),
                },
                "records": records,
            }
        (out / f"smoke-rank-{accelerator.process_index:02d}.json").write_text(json.dumps(report, indent=2))
    if validation:
        log_validation(validation.close())
    if run:
        run.finish()
    accelerator.wait_for_everyone()
    gc.unfreeze()
    gc.collect()


if __name__ == "__main__":
    main()
