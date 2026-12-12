"""Train only the noise policy on a configurable mixture of corrections and successful HIL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from unifolm_wla.model.flowdagger import NoisePolicy, invert


class BalancedBatches(Sampler):
    def __init__(self, dataset, batch, seed, start, stop, *, correction_per_batch=None):
        if correction_per_batch is None:
            if batch % 2:
                raise ValueError("Equal sampling requires an even per-device batch size")
            correction_per_batch = batch // 2
        if not 0 < correction_per_batch < batch:
            raise ValueError("Both pools must contribute to each training batch")
        pools = {"correction": [], "success": []}
        begin = 0
        for episode, end in zip(dataset.episodes, dataset.ends, strict=True):
            pools[episode["pool"]].extend(range(begin, int(end)))
            begin = int(end)
        self.pools = [np.asarray(pool) for pool in pools.values()]
        if any(not len(pool) for pool in self.pools):
            raise ValueError("Both FlowDAgger pools must have eligible samples")
        self.counts = (correction_per_batch, batch - correction_per_batch)
        self.seed, self.start, self.stop = seed, start, stop

    def __iter__(self):
        for step in range(self.start, self.stop):
            rng = np.random.default_rng([self.seed, step])
            yield np.concatenate([rng.choice(pool, count) for pool, count in
                                  zip(self.pools, self.counts, strict=True)]).tolist()

    def __len__(self):
        return self.stop - self.start


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        return index, self.dataset[index]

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
    return {f"validation/{key}": value for key, value in result.items()}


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
    accelerator = Accelerator(mixed_precision="no")
    torch.cuda.set_device(accelerator.local_process_index)
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    cache = Path(cfg.flowdagger.cache_dir) / cache_namespace(cfg)
    cache.mkdir(parents=True, exist_ok=True)
    dataset = FullPipelineDataset(data.manifest_path, data.statistics_path, data.history_frames,
                                  prompt_mode="full_only", head_camera=data.head_camera)
    policy = NoisePolicy(cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=trainer.learning_rate)
    policy, optimizer = accelerator.prepare(policy, optimizer)
    start = 0
    if args.resume is not None:
        progress = json.loads((args.resume / "progress.json").read_text())
        if progress["cache"] != cache.name:
            raise ValueError("The checkpoint uses different FlowDAgger data or inversion settings")
        start = progress["step"]
        accelerator.load_state(str(args.resume))
    sampler = BalancedBatches(dataset, data.per_device_batch_size, cfg.seed + accelerator.process_index,
                              start, trainer.max_train_steps,
                              correction_per_batch=cfg.flowdagger.get("correction_per_batch"))
    loader = DataLoader(IndexedDataset(dataset), batch_sampler=sampler, collate_fn=collate,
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
        optimizer.step()
        if run is not None:
            errors = np.concatenate(errors)
            run.log(dict(noise_mse=total_loss.item(), reconstruction_rmse=errors.mean(),
                         max_reconstruction_rmse=errors.max(), inverse_update_rmse=np.concatenate(residuals).mean(),
                         cache_misses=misses), step=step)
        if step % trainer.save_interval == 0 or step == trainer.max_train_steps:
            folder = out / "checkpoints" / str(step)
            accelerator.save_state(str(folder), safe_serialization=True)
            if accelerator.is_main_process:
                save_file({k: v.detach().cpu() for k, v in bare.state_dict().items()}, str(folder / "noise_policy.safetensors"))
                (folder / "progress.json").write_text(json.dumps(dict(step=step, cache=cache.name,
                    base=trainer.pretrained_checkpoint, statistics=data.statistics_path)))
            accelerator.wait_for_everyone()
        if cfg.validation.enabled and (step % cfg.validation.interval == 0 or step == trainer.max_train_steps):
            if validation is not None:
                run.log(validate(runtime, validation, step), step=step)
            accelerator.wait_for_everyone()
    if validation is not None:
        validation.close()
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
