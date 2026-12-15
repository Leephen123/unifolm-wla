"""Train only the noise policy on a configurable mixture of corrections and successful HIL."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, Sampler

from unifolm_wla.model.flowdagger import NoisePolicy, invert


class BalancedBatches(Sampler):
    def __init__(self, dataset, batch, seed, start, stop, *, correction_per_batch=None,
                 world_size=1, rank=0):
        global_batch = batch * world_size
        if correction_per_batch is None:
            if global_batch % 2:
                raise ValueError("Equal sampling requires an even global batch size")
            correction_per_batch = global_batch // 2
        if not 0 < correction_per_batch < global_batch:
            raise ValueError("Both pools must contribute to each global training batch")
        local_correction, remainder = divmod(correction_per_batch, world_size)
        local_correction += rank < remainder
        if not 0 < local_correction < batch:
            raise ValueError("Both pools must contribute to each per-device training batch")
        pools = {"correction": [], "success": []}
        begin = 0
        for episode, end in zip(dataset.episodes, dataset.ends, strict=True):
            pools[episode["pool"]].extend(range(begin, int(end)))
            begin = int(end)
        self.pools = [np.asarray(pool) for pool in pools.values()]
        if any(not len(pool) for pool in self.pools):
            raise ValueError("Both FlowDAgger pools must have eligible samples")
        self.counts = (local_correction, batch - local_correction)
        self.seed, self.start, self.stop = seed, start, stop

    def __iter__(self):
        for step in range(self.start, self.stop):
            rng = np.random.default_rng([self.seed, step])
            yield np.concatenate([rng.choice(pool, count) for pool, count in
                                  zip(self.pools, self.counts, strict=True)]).tolist()

    def __len__(self):
        return self.stop - self.start


class IndexedDataset(Dataset):
    def __init__(self, dataset, appearance_seed=None):
        self.dataset = dataset
        self.appearance_seed = appearance_seed

    def __getitem__(self, index):
        if self.appearance_seed is None:
            return index, self.dataset[index]
        # The cached inverse label must always see the same image for this index.
        seed = np.random.SeedSequence([self.appearance_seed, int(index)]).generate_state(1)[0]
        previous = np.random.get_state()
        try:
            np.random.seed(seed)
            return index, self.dataset[index]
        finally:
            np.random.set_state(previous)

    def __len__(self):
        return len(self.dataset)


def collate(batch):
    from unifolm_wla.dataloader.full_pipeline import STATE_SLOTS

    indices, samples = zip(*batch)
    images = np.stack([[np.asarray(image) for image in s["image"]] for s in samples])
    states = np.stack([np.vstack((s["state_history"], s["state"]))[:, STATE_SLOTS] for s in samples])
    valid = np.stack([np.vstack((s["state_history_mask"], s["state_mask"]))[:, STATE_SLOTS].all(-1)
                      for s in samples])
    return indices, images, states, valid, np.stack([s["action"] for s in samples])


def cache_namespace(cfg):
    from omegaconf import OmegaConf

    digest = hashlib.sha256(OmegaConf.to_yaml(cfg.framework, resolve=True).encode())
    checkpoint = Path(cfg.trainer.pretrained_checkpoint)
    stat = checkpoint.stat()
    digest.update(str((checkpoint.resolve(), stat.st_size, stat.st_mtime_ns)).encode())
    for path in (cfg.datasets.vla_data.manifest_path, cfg.datasets.vla_data.statistics_path):
        digest.update(Path(path).read_bytes())
    data = cfg.datasets.vla_data
    if data.get("table_appearance") is not None:
        digest.update(OmegaConf.to_yaml(data, resolve=True).encode())
        digest.update(str(cfg.seed).encode())
    digest.update(str(cfg.flowdagger.iterations).encode())
    # Tie the labels to the numeric caches and event selection, including rebuilds.
    manifest = json.loads(Path(cfg.datasets.vla_data.manifest_path).read_text())
    for entry in manifest["episodes"]:
        for path in (entry["mpds_body_cache"], entry["mpds_path"]):
            stat = Path(path).stat()
            digest.update(str((stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()


@torch.no_grad()
def make_labels(runtime, indices, context, target, cache, iterations):
    labels, errors, residuals, misses = [], [], [], []
    for position, index in enumerate(indices):
        path = cache / f"{index}.npz"
        if path.exists():
            with np.load(path) as saved:
                labels.append(saved["label"])
                errors.append(saved["error"])
                residuals.append(saved["residual"])
        else:
            labels.append(None)
            errors.append(None)
            residuals.append(None)
            misses.append(position)
    if misses:
        steps = [t[:len(misses)] for t in runtime.timesteps]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            noise, rmse, residual = invert(runtime.core.velocity, context[misses], target[misses], steps, iterations)
        if not all(torch.isfinite(x).all() for x in (noise, rmse, residual)):
            raise FloatingPointError(f"Nonfinite FlowDAgger inverse for samples {[indices[i] for i in misses]}")
        for i, label, error, r in zip(misses, noise.cpu().numpy(), rmse.cpu().numpy(), residual.cpu().numpy(), strict=True):
            labels[i], errors[i], residuals[i] = label, error, r
            path = cache / f"{indices[i]}.npz"
            with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temporary:
                np.savez(temporary, label=label, error=error, residual=r)
            Path(temporary.name).replace(path)
    return torch.as_tensor(np.stack(labels), device=target.device), np.asarray(errors), np.stack(residuals), len(misses)


def validate(runtime, validation, step):
    from examples.unifolm_wla.open_loop_eval import canonical, metrics, write_json

    predictions, targets = [], []
    by_episode = {}
    for episode, batches in validation.inference_batches.items():
        normalized = np.concatenate([runtime.infer(*batch) for batch in batches])
        entry = validation.prepared[episode]
        pred = canonical(normalized[:len(entry["anchors"])] * validation.asc + validation.ao).reshape(-1, 114)
        target = entry["targets"]
        by_episode[episode] = dict(chunks=len(entry["anchors"]), metrics=metrics(pred, target))
        predictions.append(pred)
        targets.append(target)
    result = metrics(np.concatenate(predictions), np.concatenate(targets))
    folder = validation.out / str(step)
    folder.mkdir()
    write_json(folder / "metrics.json", dict(step=step, metrics=result, episodes=by_episode))
    write_json(folder / "checkpoint.json", dict(step=step, metrics=result,
        checkpoint_path=str(validation.out.parent / "checkpoints" / str(step)),
        validation={"status": "PASS"}))
    (folder / "READY").touch()
    return {f"validation/{key}": value for key, value in result.items()}


def prune_old_training_state(out, latest_step):
    for folder in (Path(out) / "checkpoints").iterdir():
        if not folder.is_dir() or folder.name == str(latest_step):
            continue
        model_state = folder / "pytorch_model"
        if model_state.exists():
            import shutil
            shutil.rmtree(model_state)
        for path in folder.glob("random_states_*.pkl"):
            path.unlink()
        for pattern in ("optimizer*.bin", "scheduler*.bin"):
            for path in folder.glob(pattern):
                path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from examples.unifolm_wla.optimized_inference.runtime import Runtime
    from examples.unifolm_wla.optimized_inference.kernels import image_patches
    from examples.unifolm_wla.checkpoint_retention import prune_checkpoints
    from examples.unifolm_wla.train_full_pipeline import load_base
    from unifolm_wla.dataloader.full_pipeline import FullPipelineDataset
    from unifolm_wla.model.framework.base_framework import build_framework

    cfg = OmegaConf.load(args.config)
    data, trainer = cfg.datasets.vla_data, cfg.trainer
    micro_batch = int(cfg.flowdagger.get("inversion_batch_size", data.per_device_batch_size))
    if micro_batch < 1 or data.per_device_batch_size % micro_batch:
        raise ValueError("inversion_batch_size must divide per_device_batch_size")
    if cfg.validation.enabled and cfg.validation.batch_size != micro_batch:
        raise ValueError("Validation batch size must match inversion_batch_size to share the frozen runtime")
    # BalancedBatches already shards each global update across ranks.
    accelerator = Accelerator(mixed_precision="no", step_scheduler_with_optimizer=False)
    torch.cuda.set_device(accelerator.local_process_index)
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    cache = Path(cfg.flowdagger.cache_dir) / cache_namespace(cfg)
    cache.mkdir(parents=True, exist_ok=True)
    appearance_config = data.get("table_appearance")
    appearance = None
    if appearance_config is not None:
        from unifolm_wla.dataloader.table_appearance import TableAppearance
        appearance = TableAppearance(data, data.manifest_path, cfg.seed)
    dataset = FullPipelineDataset(data.manifest_path, data.statistics_path, data.history_frames,
                                  prompt_mode="full_only", head_camera=data.head_camera,
                                  table_appearance=appearance,
                                  missing_mask_policy=appearance_config.get("missing_mask_policy", "error")
                                  if appearance_config is not None else "error")
    policy = NoisePolicy(cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=trainer.learning_rate)
    warmup_steps = int(trainer.num_warmup_steps)
    total_steps = int(trainer.max_train_steps)
    min_lr_ratio = float(trainer.min_learning_rate) / float(trainer.learning_rate)

    def cosine_with_min_lr(completed_steps):
        # LambdaLR initializes at zero before the first optimizer update.
        step = min(completed_steps + 1, total_steps)
        if step <= warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

    lr_scheduler = LambdaLR(optimizer, cosine_with_min_lr)
    policy, optimizer, lr_scheduler = accelerator.prepare(policy, optimizer, lr_scheduler)
    start = 0
    if args.resume is not None:
        progress = json.loads((args.resume / "progress.json").read_text())
        if progress["cache"] != cache.name:
            raise ValueError("The checkpoint uses different FlowDAgger data or inversion settings")
        start = progress["step"]
        # Older cosine schedules stored NumPy float64 values in optimizer state.
        numpy_scalars = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
        with torch.serialization.safe_globals(numpy_scalars):
            accelerator.load_state(str(args.resume))
        # Recompute the next LR from actual updates, including pre-fix checkpoints.
        lr_scheduler.scheduler.last_epoch = start - 1
        lr_scheduler.step()
    sampler = BalancedBatches(dataset, data.per_device_batch_size, cfg.seed + accelerator.process_index,
                              start, trainer.max_train_steps,
                              correction_per_batch=cfg.flowdagger.get("correction_per_batch"),
                              world_size=accelerator.num_processes, rank=accelerator.process_index)
    indexed = IndexedDataset(dataset, appearance_seed=cfg.seed if appearance is not None else None)
    loader = DataLoader(indexed, batch_sampler=sampler, collate_fn=collate,
                        num_workers=data.num_workers, multiprocessing_context="spawn" if data.num_workers else None)
    source = build_framework(cfg)
    load_base(source, trainer.pretrained_checkpoint)
    source.eval().requires_grad_(False)
    bare = accelerator.unwrap_model(policy)
    runtime = Runtime(source, cfg, batch_size=micro_batch, noise_policy=bare)
    del source
    runtime.prepare(dataset.prompt, compile_model=False)
    validation = None
    if cfg.validation.enabled and accelerator.is_main_process:
        from types import SimpleNamespace
        from examples.unifolm_wla.training_validation import TrainingValidation

        # Evaluate all held-out episodes on rank zero, using the existing evaluation inputs.
        validation_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        validation_cfg.trainer.gpus_per_node = 1
        validation = TrainingValidation(validation_cfg, SimpleNamespace(num_processes=1, process_index=0), out)
    run = None
    if accelerator.is_main_process:
        import wandb

        run = wandb.init(project="openpi", name=cfg.run_id, dir=str(out), mode=os.getenv("WANDB_MODE", "offline"))
    step_started = perf_counter()
    for step, (indices, images, states, valid, actions) in enumerate(loader, start + 1):
        optimizer.zero_grad()
        total_loss = torch.zeros((), device=accelerator.device)
        errors, residuals, misses = [], [], 0
        for begin in range(0, len(indices), micro_batch):
            rows = slice(begin, begin + micro_batch)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                # The dataloader supplies normalized state for the frozen projector.
                state = torch.as_tensor(states[rows], device=accelerator.device)
                history_valid = torch.as_tensor(valid[rows], device=accelerator.device)
                pixels = torch.as_tensor(images[rows], device=accelerator.device).flatten(0, 1)
                vision, deepstack = runtime.core.vision(image_patches(pixels))
                context = runtime.core.text_normalized(vision, deepstack, state, history_valid)
            target = torch.as_tensor(actions[rows], device=accelerator.device)
            labels, error, residual, missing = make_labels(
                runtime, indices[rows], context, target, cache, cfg.flowdagger.iterations
            )
            loss = (policy(context) - labels).square().mean() * (len(target) / len(indices))
            accelerator.backward(loss)
            total_loss += loss.detach()
            errors.append(error)
            residuals.append(residual)
            misses += missing
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        if not accelerator.optimizer_step_was_skipped:
            lr_scheduler.step()
        if run is not None:
            errors = np.concatenate(errors)
            noise_mse = total_loss.item()
            step_seconds = perf_counter() - step_started
            metrics = dict(noise_mse=noise_mse, reconstruction_rmse=float(errors.mean()),
                           max_reconstruction_rmse=float(errors.max()),
                           inverse_update_rmse=float(np.concatenate(residuals).mean()),
                           cache_misses=misses, learning_rate=learning_rate,
                           step_seconds=step_seconds,
                           samples_per_second=len(indices) * accelerator.num_processes / step_seconds)
            print(json.dumps(dict(step=step, **metrics)), flush=True)
            run.log(metrics, step=step)
        if step % trainer.save_interval == 0 or step == trainer.max_train_steps:
            folder = out / "checkpoints" / str(step)
            accelerator.save_state(str(folder), safe_serialization=True)
            if accelerator.is_main_process:
                save_file({k: v.detach().cpu() for k, v in bare.state_dict().items()}, str(folder / "noise_policy.safetensors"))
                (folder / "progress.json").write_text(json.dumps(dict(step=step, cache=cache.name,
                    base=trainer.pretrained_checkpoint, statistics=data.statistics_path)))
                (folder / "COMPLETE").touch()
                prune_old_training_state(out, step)
            accelerator.wait_for_everyone()
        if cfg.validation.enabled and (step % cfg.validation.interval == 0 or step == trainer.max_train_steps):
            if validation is not None:
                validation_metrics = validate(runtime, validation, step)
                print(json.dumps(dict(step=step, **validation_metrics)), flush=True)
                run.log(validation_metrics, step=step)
            if accelerator.is_main_process:
                prune_checkpoints(out, top_k=int(cfg.checkpoint_retention.top_k))
            accelerator.wait_for_everyone()
        step_started = perf_counter()
    if validation is not None:
        validation.close()
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
