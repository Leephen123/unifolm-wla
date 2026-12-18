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


def load_base(model, path):
    from safetensors.torch import load_file
    weights = load_file(path)
    target = model.state_dict()
    assert set(weights) == set(target), {"missing": sorted(set(target) - set(weights)),
                                       "unexpected": sorted(set(weights) - set(target))}
    if model.config.datasets.vla_data.get("hand_ee_pose_input", False):
        from unifolm_wla.model.modules.projector.robot_state import expand_wrist_projector_weight
        key = "qwen_vl_interface.model.robot_state_projector.net.0.weight"
        if weights[key].shape[1] == 120:
            weights[key] = expand_wrist_projector_weight(weights[key])
    mismatches = {k for k in weights if weights[k].shape != target[k].shape}
    if not mismatches:
        model.load_state_dict(weights, strict=True)
        return {"loaded_tensors": len(weights), "reinitialized": {}}
    assert mismatches == REINITIALIZED, mismatches
    report = {k: {"pretrained": list(weights[k].shape), "new": list(target[k].shape)}
              for k in sorted(REINITIALIZED)}
    for k in REINITIALIZED:
        del weights[k]
    result = model.load_state_dict(weights, strict=False)
    assert set(result.missing_keys) == REINITIALIZED and not result.unexpected_keys
    return {"loaded_tensors": len(weights), "reinitialized": report}


def save_checkpoint(accelerator, model, out, step, epoch, batches_in_epoch, lora=None, lora_config=None):
    from safetensors.torch import save_file
    folder = out / "checkpoints" / str(step)
    # All ranks participate: this saves ZeRO optimizer partitions and RNG state.
    accelerator.save_state(str(folder), safe_serialization=True)
    state_dict = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        if lora is not None:
            state_dict = lora.export(folder, state_dict)
        save_file({k: v.detach().cpu().contiguous() for k, v in state_dict.items()}, str(folder / "model.safetensors"))
        progress = dict(step=step, epoch=epoch, batches_in_epoch=batches_in_epoch)
        if lora is not None:
            progress["lora"] = lora_config
        (folder / "progress.json").write_text(json.dumps(progress))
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
    parser.add_argument("--resume")
    parser.add_argument("--validate-smoke", action="store_true", help="Run full validation at the final smoke step")
    args = parser.parse_args()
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
        paired_prob = table_appearance.get("paired_probability")
        ta_has_color = bool(unified_prob) or bool(paired_prob) or float(table_appearance.get("color_probability", 0)) > 0
        ta_has_texture = bool(unified_prob) or bool(paired_prob) or float(table_appearance.get("texture_probability", 0)) > 0
        if ta_has_texture:
            ta_textures = table_appearance.get("textures") or ()
            ta_floor_textures = table_appearance.get("floor_textures") or ()
            if ta_textures:
                resolve_table_textures(ta_textures)
            if ta_floor_textures:
                resolve_floor_textures(ta_floor_textures)
            if not unified_prob and not paired_prob and not ta_textures and not ta_floor_textures:
                raise ValueError("table_appearance requires textures or floor_textures when texture_probability > 0.")
    if recolor_probability > 0 or ta_has_color:
        resolved_palettes = resolve_training_palettes(data)
        data.background_recolor_palettes = list(resolved_palettes)
        data.background_recolor_resolved_palettes = resolved_palettes
    args.batch_size = (cfg.datasets.vla_data.per_device_batch_size
                       if args.batch_size is None else args.batch_size)
    args.output = args.output or cfg.output_dir
    cfg.datasets.vla_data.per_device_batch_size = args.batch_size
    cfg.output_dir = args.output
    cfg.trainer.is_resume = bool(args.resume)
    assert not args.random_init
    cfg.trainer.initialization = "pretrained"
    cfg.trainer.gradient_checkpointing = not args.disable_checkpointing
    assert not args.profile or args.smoke_steps >= 8
    assert not args.random_init or (args.smoke_steps > 0 and not args.resume)
    assert cfg.trainer.gradient_accumulation_steps == 1
    lora_config = None
    if cfg.trainer.get("lora", {}).get("enabled", False):
        lora_config = OmegaConf.to_container(cfg.trainer.lora, resolve=True)
        cfg.trainer.freeze_vlm = True
        cfg.trainer.train_robot_state_projector = False
    else:
        assert cfg.trainer.train_robot_state_projector
    if args.resume:
        from examples.unifolm_wla.action_lora import check_resume
        resume = Path(args.resume)
        assert (resume / "COMPLETE").exists()
        progress = check_resume(resume, lora_config)
    assert cfg.trainer.save_format == "safetensors"
    assert 0 < cfg.trainer.max_train_steps <= 100000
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
        saved_config = OmegaConf.to_container(cfg, resolve=False)
        palettes = saved_config["datasets"]["vla_data"].pop("background_recolor_resolved_palettes", None)
        if palettes is not None:
            (out / "background_recolor_resolved_palettes.json").write_text(json.dumps(palettes, indent=2))
        OmegaConf.save(OmegaConf.create(saved_config), out / "config.yaml")
    accelerator.wait_for_everyone()
    model = build_framework(cfg)
    loaded = load_base(model, cfg.trainer.pretrained_checkpoint)
    lora = None
    if lora_config is not None:
        from examples.unifolm_wla.action_lora import ActionLoRA
        if loaded["reinitialized"]:
            raise ValueError("LoRA requires a trained 114-D checkpoint. Cannot freeze randomly initialized action layers.")
        lora = ActionLoRA(model, lora_config)
    else:
        model.qwen_vl_interface.requires_grad_(not cfg.trainer.freeze_vlm)
        model.qwen_vl_interface.model.robot_state_projector.requires_grad_(True)
    if cfg.trainer.gradient_checkpointing:
        model.qwen_vl_interface.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.qwen_vl_interface.model.config.use_cache = False
    if cfg.trainer.gradient_checkpointing:
        model.action_model.model.enable_gradient_checkpointing()
    vlm = model.qwen_vl_interface.model.model
    loaded["gradient_checkpointing"] = {
        "vision_blocks": sum(layer.gradient_checkpointing for layer in vlm.visual.blocks),
        "language_layers": sum(layer.gradient_checkpointing for layer in vlm.language_model.layers),
        "action_expert": bool(model.action_model.model.gradient_checkpointing)}
    assert loaded["gradient_checkpointing"] == {"vision_blocks": 24, "language_layers": 36, "action_expert": True}
    from examples.unifolm_wla.training_fusion import apply_candidate
    from examples.unifolm_wla.training_worker_inputs import use_worker_inputs, CPUInputsCollator
    apply_candidate(model, "blocks")
    use_worker_inputs(model)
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
    if lora is not None:
        lora.check_trainable()
    elif cfg.trainer.freeze_vlm:
        assert all(n.startswith("action_model.") or "robot_state_projector" in n for n, p in trainable)
    else:
        assert all(p.requires_grad for p in model.parameters())
    if accelerator.is_main_process:
        (out / "trainable-parameters.json").write_text(json.dumps({
            "freeze_vlm": cfg.trainer.freeze_vlm,
            "lora_layers": len(lora.scales) if lora else 0,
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
    loader = build_full_pipeline_dataloader(cfg, collate_fn=CPUInputsCollator(cfg))
    loader.pin_memory = True
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    accelerator.register_for_checkpointing(scheduler)
    set_seed(cfg.seed + accelerator.process_index)
    if accelerator.is_main_process:
        (out / "weight-loading.json").write_text(json.dumps(loaded, indent=2))
        (out / "dataset_statistics.json").write_text(Path(cfg.datasets.vla_data.statistics_path).read_text())
    step = epoch = batches_in_epoch = 0
    if args.resume:
        accelerator.load_state(str(resume))
        step, epoch, batches_in_epoch = progress["step"], progress["epoch"], progress["batches_in_epoch"]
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
        validation.initialize_runtime(model, lora=lora)
        accelerator.wait_for_everyone()

    from examples.unifolm_wla.checkpoint_retention import prune_checkpoints
    def log_validation(results):
        for result in results:
            print(json.dumps(result), flush=True)
            with (validation.out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(result) + "\n")
            if run:
                run.log(result)
            if not args.smoke_steps:
                prune_checkpoints(out, top_k=int(cfg.get("checkpoint_retention", {}).get("top_k", 20)))

    max_steps = args.smoke_steps or cfg.trainer.max_train_steps
    records = []
    prompt_counts = np.zeros(4, dtype=np.int64)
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
        if batches_in_epoch:
            current_loader.set_epoch(epoch)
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
            with torch.profiler.record_function("training_forward"), accelerator.autocast():
                loss = model(batch)["action_loss"]
            with torch.profiler.record_function("backward_and_zero_optimizer"):
                accelerator.backward(loss)
            grad_norm = model.get_global_grad_norm()
            optimizer.step()
            scheduler.step()
            step += 1
            batches_in_epoch += 1
            if cfg.datasets.vla_data.get('history_frames', 0):
                names = ['full', 'scene', 'caption', 'caption_missing_scene']
                for example in batch['examples']:
                    prompt_counts[names.index(example['prompt_source'])] += 1
            if table_appearance is not None:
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
                        counts = accelerator.reduce(torch.tensor(prompt_counts, device=accelerator.device), reduction='sum').cpu().tolist()
                        record.update({f'prompt/{name}_fraction':count/sum(counts) for name,count in zip(names,counts)})
                if table_appearance is not None:
                    if step == 1 or step % cfg.trainer.logging_frequency == 0:
                        counts = accelerator.reduce(torch.tensor(appearance_counts, device=accelerator.device),
                                                    reduction="sum").cpu().tolist()
                        record.update({
                            f"table_appearance/{name}_fraction": count / sum(counts)
                            for name, count in zip(TABLE_APPEARANCES, counts, strict=True)
                        })
                records.append(record)
                if accelerator.is_main_process:
                    print(json.dumps(record), flush=True)
                    with (out / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    if run and (step == 1 or step % cfg.trainer.logging_frequency == 0):
                        run.log(record)
            if not args.smoke_steps and (step % cfg.trainer.save_interval == 0 or step == max_steps):
                save_checkpoint(accelerator, model, out, step, epoch, batches_in_epoch, lora, lora_config)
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
        bare.eval()
        predicted = bare.predict_action(batch)["normalized_actions"]
        assert predicted.shape == (args.batch_size, 50, 114) and np.isfinite(predicted).all()
        report = {"status": "PASS", "rank": accelerator.process_index, "steps": step,
                  "prediction_shape": list(predicted.shape), "records": records}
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
