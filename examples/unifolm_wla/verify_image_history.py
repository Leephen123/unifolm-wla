"""Run the image-history and RTC numerical gates against the configured WLA model."""

import argparse
import json
from pathlib import Path

from examples.unifolm_wla.pytree_cycle_fix import install_cycle_free_pytree

install_cycle_free_pytree()

import numpy as np
import torch
from omegaconf import OmegaConf

from examples.unifolm_wla.open_loop_eval import prepare_episode
from examples.unifolm_wla.optimized_inference.kv_cache import SlidingWindowKVCache
from examples.unifolm_wla.optimized_inference.runtime import Runtime
from examples.unifolm_wla.train_full_pipeline import load_base
from unifolm_wla.dataloader.full_pipeline import cameras_for_head, pack_state, pad_resize, read_frames_sorted
from unifolm_wla.image_history import VIDEO_FPS, history_rows, image_history_offsets
from unifolm_wla.model.framework.base_framework import build_framework


def build_models(cfg, dtype):
    cfg.framework.qwenvl.attn_implementation = "sdpa"
    torch.manual_seed(42)
    source = build_framework(cfg)
    load_base(source, cfg.trainer.pretrained_checkpoint)
    source.eval().requires_grad_(False).to(device="cuda", dtype=dtype)
    return source, Runtime(source, cfg, dtype=dtype)


def check_context(cfg, dtype):
    data = cfg.datasets.vla_data
    offsets = image_history_offsets(data)
    dataset = Path(cfg.validation.dataset)
    entry = prepare_episode(dataset, Path(cfg.validation.reference), 0)
    cameras = cameras_for_head(data.head_camera)
    timestamps = (0.0, 3.5, 10.0, 12.2, 14.85)
    anchors = [round(timestamp * VIDEO_FPS) for timestamp in timestamps]
    expected_rows = {row for anchor in anchors for row in [anchor, *(anchor - offsets)] if row >= 0}
    images = {}
    for i, (camera, _) in enumerate(cameras):
        rows = sorted(expected_rows if i == 0 else anchors)
        video = str(dataset / f"videos/chunk-000/{camera}/episode_000000.mp4")
        images[camera] = dict(zip(rows, map(pad_resize, read_frames_sorted(video, rows)), strict=True))
    stats = json.loads(Path(data.statistics_path).read_text())["full_pipeline"]["state"]
    so, ss = np.asarray(stats["offset"], np.float32), np.asarray(stats["scale"], np.float32)
    prompt = json.loads(Path(data.manifest_path).read_text())["prompt"]
    source, runtime = build_models(cfg, dtype)
    runtime.prepare(prompt, compile_model=False)
    cache = SlidingWindowKVCache(runtime)
    failures = []
    for t, anchor in zip(timestamps, anchors, strict=True):
        rows, valid = history_rows(anchor, offsets)
        history = [images[cameras[0][0]][row] if ok else images[cameras[0][0]][0].point(lambda _: 0)
                   for row, ok in zip(rows, valid, strict=True)]
        for row, ok, frame in zip(rows, valid, history, strict=True):
            if ok and not cache.has_timestamp(row / VIDEO_FPS):
                cache.add_head(np.array(frame), row / VIDEO_FPS)
        current = [images[camera][anchor] for camera, _ in cameras]
        state47 = entry["states"][anchor].astype(np.float32)
        state, mask = pack_state((state47 - so) / ss)
        qw = source.qwen_vl_interface
        batch = qw.build_qwenvl_inputs(
            [current], [prompt], image_roles=[[role for _, role in cameras]],
            arm_types=["dual_with_legs"], image_history=[history], image_history_valid=valid[None],
        )
        start = batch.pop("current_suffix_start")
        robot_state = torch.as_tensor(np.concatenate((state, mask))[None], device="cuda")
        ref = qw(**batch, robot_states=robot_state, return_dict=True).last_hidden_state[:, start:]
        matched = cache.gather_10s_slots(t, max_time_error_s=1e-6)
        np.testing.assert_array_equal([row is not None for row in matched], valid)
        for slot, time_s in enumerate(matched):
            if time_s is not None:
                k, v = cache._entries[time_s]
                torch.testing.assert_close(runtime.core.hist_k_prerope[:, :, :, slot], k, rtol=0, atol=0)
                torch.testing.assert_close(runtime.core.hist_v[:, :, :, slot], v, rtol=0, atol=0)
        live = cache.step(np.stack(list(map(np.asarray, current))), state47, t, seed=42, max_time_error_s=1e-6)
        assert np.isfinite(live).all()
        got = runtime.context
        delta = (got.float() - ref.float()).abs()
        report = {"dtype": str(dtype), "timestamp_s": t, "valid": int(valid.sum()), "max_abs": delta.max().item()}
        if dtype == torch.float32:
            passed = report["max_abs"] < 1e-5
        else:
            neighbor = torch.nextafter(ref, got)
            ulp = (neighbor.float() - ref.float()).abs()
            outside = delta > ulp
            report["outside_one_bf16_ulp"] = int(outside.sum().item())
            passed = not outside.any().item()
        saved = cache._entries[t]
        torch.testing.assert_close(saved[0], runtime.core.out_curr_head_k_prerope, rtol=0, atol=0)
        torch.testing.assert_close(saved[1], runtime.core.out_curr_head_v, rtol=0, atol=0)
        if anchor == 0:
            single_k, single_v = runtime.encode_head_kv_only(np.array(current[0]))
            torch.testing.assert_close(saved[0], single_k, rtol=0, atol=0)
            torch.testing.assert_close(saved[1], single_v, rtol=0, atol=0)
        print("CONTEXT", json.dumps(report), flush=True)
        if not passed:
            failures.append(report)
    assert not failures, failures


def check_rtc(cfg, compile_model):
    source, runtime = build_models(cfg, torch.bfloat16)
    data = cfg.datasets.vla_data
    prompt = json.loads(Path(data.manifest_path).read_text())["prompt"]
    runtime.prepare(prompt, compile_model=compile_model)
    dataset = Path(cfg.validation.dataset)
    cameras = cameras_for_head(data.head_camera)
    images = np.stack([
        np.asarray(pad_resize(read_frames_sorted(str(dataset / f"videos/chunk-000/{camera}/episode_000000.mp4"), [0])[0]))
        for camera, _ in cameras
    ])
    state = prepare_episode(dataset, Path(cfg.validation.reference), 0)["states"][0]
    noise = torch.randn(runtime.noise.shape, device="cuda", dtype=torch.bfloat16)
    prefix = torch.randn(runtime.noise.shape, device="cuda", dtype=torch.float32)
    if compile_model:
        runtime.capture()
    predictions = []
    for length in (0, 5, 15):
        got = runtime.infer(images, state, None, rtc_prefix_actions=prefix,
                            rtc_prefix_lengths=length, noise=noise)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = source.action_model.predict_action(
                runtime.context, action_mask=runtime.core.action_mask[:, 0],
                body_type_ids=runtime.core.body_ids, rtc_prefix_actions=prefix,
                rtc_prefix_lengths=length, noise=noise,
            ).cpu().numpy()
        np.testing.assert_array_equal(got[:, :length], prefix[:, :length].cpu().numpy())
        max_abs = float(np.max(np.abs(got[:, length:] - ref[:, length:])))
        print("RTC", json.dumps({"length": length, "max_suffix_error": max_abs, "capture": compile_model}), flush=True)
        np.testing.assert_allclose(got[:, length:], ref[:, length:], rtol=0.01, atol=0.01)
        predictions.append(got)
    runtime.core.head.action_decoder.layer2.bias.add_(1)
    changed = runtime.infer(images, state, None, rtc_prefix_actions=prefix, rtc_prefix_lengths=15, noise=noise)
    assert not np.array_equal(changed[:, 15:], predictions[-1][:, 15:])
    runtime.refresh(source)
    refreshed = runtime.infer(images, state, None, rtc_prefix_actions=prefix, rtc_prefix_lengths=15, noise=noise)
    np.testing.assert_array_equal(refreshed, predictions[-1])
    print("RTC refresh replay PASS", flush=True)



def check_appearance(cfg, preview):
    from unittest.mock import patch
    from PIL import Image, ImageDraw
    from examples.unifolm_wla.training_worker_inputs import CPUInputsCollator
    from unifolm_wla.dataloader.full_pipeline import FullPipelineDataset, resolve_training_data
    from unifolm_wla.dataloader.table_appearance import TableAppearance

    data = cfg.datasets.vla_data
    manifest, _ = resolve_training_data(data)
    offsets = image_history_offsets(data)
    appearance = TableAppearance(data, manifest, cfg.seed)
    ds = FullPipelineDataset(manifest, data.statistics_path, prompt_mode=data.prompt_mode,
                             table_appearance=appearance, image_offsets=offsets)
    np.random.seed(42)
    cold = ds[0]
    assert not cold["image_history_valid"].any()
    assert all(not np.asarray(image).any() for image in cold["image_history"])
    selected = None
    for episode_index, entry in enumerate(ds.episodes[:20]):
        rows = entry["valid_rows"]
        i = int(np.searchsorted(rows, offsets[0] + VIDEO_FPS))
        if i == len(rows):
            continue
        start = int(ds.ends[episode_index - 1]) if episode_index else 0
        # Exercise the floor texture as well as the usual white-table path.
        appearance.target_table_default_floor_probability = 0
        for seed in range(12):
            np.random.seed(seed)
            with patch.object(appearance, "_choose", wraps=appearance._choose) as choose, \
                    patch.object(appearance, "_render", wraps=appearance._render) as render:
                candidate = ds[start + i]
            if "floor_texture" not in candidate["table_appearance"] or not candidate["image_history_valid"].any():
                continue
            assert choose.call_count == 1
            assert render.call_count == int(candidate["image_history_valid"].sum()) + 1
            recipe = render.call_args_list[0].args[3]
            assert all(call.args[3] is recipe for call in render.call_args_list)
            assert recipe["floor"][1] is not None
            selected = candidate
            break
        if selected is not None:
            break
    assert selected is not None, "No textured-floor sequence found in the validation sample."
    batch = CPUInputsCollator(cfg)([cold, selected])["prepared_inputs"]
    assert list(batch["raw_images_u8"].shape) == [26, 320, 448, 3]
    assert batch["image_grid_thw"].shape == (26, 3)
    np.testing.assert_array_equal(batch["image_history_valid"][1].numpy(), selected["image_history_valid"])
    if preview is not None:
        sheet = Image.new("RGB", (4 * 224, 3 * 180), "#171717")
        labels = [f"-{offset / VIDEO_FPS:g}s" for offset in offsets] + ["current"]
        draw = ImageDraw.Draw(sheet)
        for i, (frame, label) in enumerate(zip([*selected["image_history"], selected["image"][0]], labels, strict=True)):
            x, y = i % 4 * 224, i // 4 * 180
            sheet.paste(frame.resize((224, 160)), (x, y))
            draw.text((x + 6, y + 162), label, fill="white")
        sheet.save(preview)
    print("APPEARANCE", json.dumps({"status": "PASS", "variant": selected["table_appearance"],
                                  "warm_slots": int(selected["image_history_valid"].sum()), "cold_slots": 0}), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate", choices=("context-fp32", "context-bf16", "rtc", "appearance"), required=True)
    parser.add_argument("--eager", action="store_true", help="Run RTC diagnostics without compilation and CUDA Graph")
    parser.add_argument("--appearance-preview", type=Path)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.gate == "appearance":
        check_appearance(cfg, args.appearance_preview)
    elif args.gate == "rtc":
        check_rtc(cfg, compile_model=not args.eager)
    else:
        check_context(cfg, torch.float32 if args.gate == "context-fp32" else torch.bfloat16)


if __name__ == "__main__":
    main()
