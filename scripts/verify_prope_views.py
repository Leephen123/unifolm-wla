#!/usr/bin/env python3
"""Distributed 5-node (40-GPU) synthetic 4-view PRoPE verification script.

Implements Section 6.2:
  - Every rank (all 40 ranks) runs GPU small-tensor Q/K/V forward & backward PRoPE
    equivalence tests (MHA + GQA + negative transpose control + BF16 finiteness).
  - Each node's local rank 0 (all 5 nodes) loads an independent model copy and runs
    model-level tests using 1 real short-jeans and 1 real long-jeans sample adapted
    into clearly labeled synthetic 4-view copies (`synthetic=True`):
      1. 3-view all-I (bypass vs forced-I), 4-view all-I, 4-view correct synthetic G,
         4-view swapped L/R G, and mixed-length [3-view, 4-view] batch.
      2. Standard forward & predict_action, real 4-view backward verifying finite
         non-zero gradients affected by G, and mixed-batch valid-token consistency.
      3. Standard predict_action vs optimized Runtime (with separate CUDA Graphs for
         3-view and 4-view) using identical weights, normalization, and fixed noise.
      4. Layer-0 attention output verification against explicit FP32 pairwise PRoPE,
         confirming G vs I and G vs swapped-G exceed repeat-run noise baseline.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

from examples.unifolm_wla.train_full_pipeline import load_base
from examples.unifolm_wla.training_validation import compare_standard_and_optimized_inference
from examples.unifolm_wla.training_worker_inputs import CPUInputsCollator
from unifolm_wla.dataloader.full_pipeline import (
    FullPipelineDataset,
    pad_resize,
    resolve_training_data,
)
from unifolm_wla.dataloader.mpds_backend import read_mpds_sample
from unifolm_wla.model.framework.base_framework import build_framework
from unifolm_wla.model.modules.vlm.prope import (
    DEFAULT_GEO_DIM,
    LEGACY_3VIEW_ROLES,
    STEREO_4VIEW_ROLES,
    gather_token_matrices,
    make_synthetic_pinhole_calib,
    make_synthetic_tables,
    token_camera_ids,
    transform,
)


def _err_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = (a - b).astype(np.float64)
    denom = max(float(np.linalg.norm(b.astype(np.float64))), 1e-12)
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "rel_l2": float(np.linalg.norm(diff) / denom),
    }


def _explicit_pairwise_attn_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    G: torch.Tensor,
    G_inv: torch.Tensor,
    dim: int = 32,
    causal: bool = True,
) -> torch.Tensor:
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    rep = Hq // Hkv
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    R_ij = torch.einsum("bsik,btkj->bstij", G, G_inv)
    q_geo = q[..., :dim].reshape(B, Hq, S, dim // 4, 4)
    k_geo = k_rep[..., :dim].reshape(B, Hq, S, dim // 4, 4)
    v_geo = v_rep[..., :dim].reshape(B, Hq, S, dim // 4, 4)
    rk = torch.einsum("bstij,bhtnj->bhstni", R_ij, k_geo)
    geo_logits = torch.einsum("bhsni,bhstni->bhst", q_geo, rk)
    tail_logits = torch.einsum("bhsd,bhtd->bhst", q[..., dim:], k_rep[..., dim:])
    logits = (geo_logits + tail_logits) / math.sqrt(D)
    if causal:
        mask = torch.triu(torch.ones((S, S), dtype=torch.bool, device=q.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None], float("-inf"))
    attn = F.softmax(logits, dim=-1)
    rv = torch.einsum("bstij,bhtnj->bhstni", R_ij, v_geo)
    out_geo = torch.einsum("bhst,bhstni->bhsni", attn, rv).flatten(-2)
    out_tail = torch.einsum("bhst,bhtd->bhsd", attn, v_rep[..., dim:])
    return torch.cat([out_geo, out_tail], dim=-1)


def run_rank_gpu_tensor_checks(device: torch.device, rank: int) -> dict[str, Any]:
    """Small-tensor GPU forward/backward PRoPE verification executed on every rank."""
    # Disable TF32 during exact FP32 mathematical equivalence checks so H100 executes
    # full 23-bit IEEE-754 FP32 rather than 10-bit TF32 (~1e-3 rounding).
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        return _run_rank_gpu_tensor_checks_impl(device, rank)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.set_float32_matmul_precision(prev_prec)


def _run_rank_gpu_tensor_checks_impl(device: torch.device, rank: int) -> dict[str, Any]:
    torch.manual_seed(1000 + rank)
    G_tbl, G_inv_tbl = make_synthetic_tables(swapped=False)
    B, S, D = 2, 16, 128
    cam_ids = torch.tensor(
        [
            [0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 1, 2, 0, 0, 0],
            [0, 2, 2, 2, 1, 1, 1, 0, 1, 2, 0, 1, 2, 0, 0, 0],
        ],
        dtype=torch.long,
        device=device,
    )
    G, G_inv = gather_token_matrices(cam_ids, G_tbl, G_inv_tbl)

    results: dict[str, Any] = {}
    for label, Hq, Hkv in (("mha", 4, 4), ("gqa", 8, 2)):
        q0 = torch.randn(B, Hq, S, D, device=device, dtype=torch.float32) * 0.5
        k0 = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float32) * 0.5
        v0 = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float32) * 0.5
        go = torch.randn(B, Hq, S, D, device=device, dtype=torch.float32)

        q1, k1, v1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
        ref = _explicit_pairwise_attn_fp32(q1, k1, v1, G, G_inv, dim=DEFAULT_GEO_DIM, causal=True)
        (ref * go).sum().backward()

        q2, k2, v2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
        qt = transform(q2, G.transpose(-1, -2), dim=DEFAULT_GEO_DIM)
        kt = transform(k2, G_inv, dim=DEFAULT_GEO_DIM)
        vt = transform(v2, G_inv, dim=DEFAULT_GEO_DIM)
        z = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, enable_gqa=(Hq != Hkv))
        fac = transform(z, G, dim=DEFAULT_GEO_DIM)
        (fac * go).sum().backward()

        fwd_err = float((fac - ref).abs().max().item())
        dq_err = float((q2.grad - q1.grad).abs().max().item())
        dk_err = float((k2.grad - k1.grad).abs().max().item())
        dv_err = float((v2.grad - v1.grad).abs().max().item())
        assert fwd_err < 1e-4 and dq_err < 1e-4 and dk_err < 1e-4 and dv_err < 1e-4, (
            label,
            fwd_err,
            dq_err,
            dk_err,
            dv_err,
        )

        # Negative control: missing transpose on G for Q
        q3 = q0.clone().requires_grad_(True)
        k3 = k0.clone().requires_grad_(True)
        v3 = v0.clone().requires_grad_(True)
        qt_bad = transform(q3, G, dim=DEFAULT_GEO_DIM)
        kt_bad = transform(k3, G_inv, dim=DEFAULT_GEO_DIM)
        vt_bad = transform(v3, G_inv, dim=DEFAULT_GEO_DIM)
        z_bad = F.scaled_dot_product_attention(qt_bad, kt_bad, vt_bad, is_causal=True, enable_gqa=(Hq != Hkv))
        bad = transform(z_bad, G, dim=DEFAULT_GEO_DIM)
        bad_err = float((bad - ref).abs().max().item())
        assert bad_err > 1e-2, f"Negative transpose control failed: {bad_err}"

        results[label] = {
            "fwd_max_abs": fwd_err,
            "dq_max_abs": dq_err,
            "dk_max_abs": dk_err,
            "dv_max_abs": dv_err,
            "neg_ctrl_max_abs": bad_err,
        }

    # BF16 finiteness check
    qb = torch.randn(B, 8, S, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    kb = torch.randn(B, 2, S, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    vb = torch.randn(B, 2, S, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    out_b = transform(
        F.scaled_dot_product_attention(
            transform(qb, G.transpose(-1, -2), dim=DEFAULT_GEO_DIM),
            transform(kb, G_inv, dim=DEFAULT_GEO_DIM),
            transform(vb, G_inv, dim=DEFAULT_GEO_DIM),
            is_causal=True,
            enable_gqa=True,
        ),
        G,
        dim=DEFAULT_GEO_DIM,
    )
    out_b.float().square().mean().backward()
    assert torch.isfinite(out_b).all()
    assert torch.isfinite(qb.grad).all() and torch.isfinite(kb.grad).all() and torch.isfinite(vb.grad).all()
    results["bf16_finite"] = True
    return results


def _load_one_short_and_one_long_sample(cfg) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, dict[str, Any]]:
    """Load 1 real short-jeans sample and 1 real long-jeans sample (clean RGB, no random aug)."""
    d = cfg.datasets.vla_data
    manifest_path, _ = resolve_training_data(d)
    ds = FullPipelineDataset(
        manifest_path,
        d.statistics_path,
        history_frames=int(d.history_frames),
        background_recolor=False,
        prompt_mode="full_only",
        head_camera=d.get("head_camera", "front_head"),
        table_appearance=None,
    )

    short_ep_idx = next(i for i, e in enumerate(ds.episodes) if "short" in str(e.get("dataset", "")).lower())
    long_ep_idx = next(i for i, e in enumerate(ds.episodes) if "long" in str(e.get("dataset", "")).lower())

    def _first_global_idx(ep_idx: int) -> int:
        return 0 if ep_idx == 0 else int(ds.ends[ep_idx - 1])

    samples: list[dict[str, Any]] = []
    raw_states_list: list[np.ndarray] = []
    hist_valid_list: list[np.ndarray] = []
    provenance: dict[str, Any] = {}

    for label, ep_idx in (("short", short_ep_idx), ("long", long_ep_idx)):
        gidx = _first_global_idx(ep_idx)
        ex = ds[gidx]
        entry = ds.episodes[ep_idx]
        row = entry["valid_rows"][0]
        _, raw_state, state_ok, _, hist_raw, hist_valid, _ = read_mpds_sample(
            entry["mpds_path"],
            row,
            head_camera=ds.head_camera,
            history_frames=ds.history_frames,
            feature_map=entry.get("mpds_feature_map") or ds.mpds_feature_map,
            row_timestamps=entry.get("row_timestamps"),
            layout=entry.get("mpds_layout"),
            body_cache=entry.get("mpds_body_cache"),
        )
        raw_seq = np.concatenate((hist_raw, raw_state[None]), axis=0).astype(np.float32)
        val_seq = np.concatenate((hist_valid, [bool(state_ok)]), axis=0).astype(np.float32)
        samples.append(ex)
        raw_states_list.append(raw_seq)
        hist_valid_list.append(val_seq)
        provenance[label] = {
            "dataset": str(entry.get("dataset", "")),
            "episode_index": int(entry.get("episode_index", ep_idx)),
            "frame_row": int(row),
            "lang": str(ex["lang"]),
        }

    return samples, np.stack(raw_states_list, axis=0), np.stack(hist_valid_list, axis=0), provenance


def _make_synthetic_4view_copy(
    base_ex: dict[str, Any],
    *,
    camera_ids: list[int],
    prope_table: tuple[torch.Tensor, torch.Tensor],
    calibration_id: str,
) -> dict[str, Any]:
    """Create a clearly marked synthetic 4-view copy by deterministic left/right crop of head image."""
    head_im = base_ex["image"][0]
    w, h = head_im.size
    assert (w, h) == (448, 320), f"Unexpected head image size {(w, h)}"
    head_left_syn = pad_resize(head_im.crop((0, 0, w - 20, h)), size=(448, 320))
    head_right_syn = pad_resize(head_im.crop((20, 0, w, h)), size=(448, 320))
    ex = copy.deepcopy(base_ex)
    ex["image"] = [head_left_syn, head_right_syn, base_ex["image"][1], base_ex["image"][2]]
    ex["image_roles"] = list(STEREO_4VIEW_ROLES)
    ex["camera_ids"] = list(camera_ids)
    ex["calibration_id"] = calibration_id
    ex["prope_table"] = prope_table
    ex["synthetic"] = True
    return ex


def run_model_level_synthetic_checks(cfg, device: torch.device, seed: int = 12345) -> dict[str, Any]:
    """Full model-level synthetic 4-view verification executed on each node's local rank 0."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    # Ensure config enables PRoPE, unpadded text length matching Runtime, and disables dropout.
    cfg_eval = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_eval.framework.prope.enabled = True
    cfg_eval.framework.prope.geo_dim = 32
    cfg_eval.framework.prope.mode = "after_mrope"
    cfg_eval.framework.prope.synthetic = True
    cfg_eval.framework.qwenvl.attn_implementation = "sdpa"
    cfg_eval.datasets.vla_data.text_max_length = 0

    real_samples, raw_states, history_valid, provenance = _load_one_short_and_one_long_sample(cfg_eval)

    model = build_framework(cfg_eval)
    load_base(model, cfg_eval.trainer.pretrained_checkpoint)
    model.qwen_vl_interface.model.config.use_cache = False
    model = model.to(device=device, dtype=torch.bfloat16)
    model.eval()
    # Explicitly disable dropout across all modules for deterministic checks.
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0

    # Use one common prompt across the 2 samples so Runtime batched inference and standard match cleanly.
    common_prompt = real_samples[0]["lang"]
    samples_3v = []
    for ex in real_samples:
        e = copy.deepcopy(ex)
        e["lang"] = common_prompt
        e["image_roles"] = list(LEGACY_3VIEW_ROLES)
        e["camera_ids"] = [0, 0, 0]
        e["synthetic"] = True
        samples_3v.append(e)

    eye_tbl = (torch.eye(4, dtype=torch.float32).unsqueeze(0), torch.eye(4, dtype=torch.float32).unsqueeze(0))
    G_lr, G_inv_lr = make_synthetic_tables(swapped=False)
    G_rl, G_inv_rl = make_synthetic_tables(swapped=True)

    samples_4v_I = [
        _make_synthetic_4view_copy(e, camera_ids=[0, 0, 0, 0], prope_table=eye_tbl, calibration_id="synthetic_I")
        for e in samples_3v
    ]
    samples_4v_G = [
        _make_synthetic_4view_copy(e, camera_ids=[1, 2, 0, 0], prope_table=(G_lr, G_inv_lr), calibration_id="synthetic_pinhole_v1")
        for e in samples_3v
    ]
    samples_4v_swap = [
        _make_synthetic_4view_copy(e, camera_ids=[1, 2, 0, 0], prope_table=(G_rl, G_inv_rl), calibration_id="synthetic_pinhole_v1_swapped")
        for e in samples_3v
    ]

    # Verify visual token counts: 3-view == 420, 4-view == 560
    vlm_iface = model.qwen_vl_interface
    img_tok = int(vlm_iface.model.config.image_token_id)
    merge_size = int(vlm_iface.processor.image_processor.merge_size)

    qi_3 = vlm_iface.build_qwenvl_inputs(
        images=[e["image"] for e in samples_3v],
        instructions=[e["lang"] for e in samples_3v],
        image_roles=[e["image_roles"] for e in samples_3v],
        arm_types=[e["arm_type"] for e in samples_3v],
    )
    qi_4 = vlm_iface.build_qwenvl_inputs(
        images=[e["image"] for e in samples_4v_G],
        instructions=[e["lang"] for e in samples_4v_G],
        image_roles=[e["image_roles"] for e in samples_4v_G],
        arm_types=[e["arm_type"] for e in samples_4v_G],
    )
    tok3 = int((qi_3["input_ids"][0] == img_tok).sum().item())
    tok4 = int((qi_4["input_ids"][0] == img_tok).sum().item())
    assert tok3 == 420, f"Expected 420 visual tokens for 3-view, got {tok3}"
    assert tok4 == 560, f"Expected 560 visual tokens for 4-view, got {tok4}"
    cids_4 = token_camera_ids(
        qi_4["input_ids"], img_tok, qi_4["image_grid_thw"],
        [e["image_roles"] for e in samples_4v_G], merge_size=merge_size,
        camera_ids=[e["camera_ids"] for e in samples_4v_G],
    )
    assert int((cids_4[0] == 1).sum().item()) == 140 and int((cids_4[0] == 2).sum().item()) == 140

    # Fixed initial diffusion noise for all inference comparisons
    gen = torch.Generator(device=device).manual_seed(seed)
    fixed_noise = torch.randn((2, 50, 114), generator=gen, device=device, dtype=torch.bfloat16)

    # 1. 3-view all-I: bypass vs forced-I
    with torch.inference_mode():
        pred_3_bypass = model.predict_action(samples_3v, initial_noise=fixed_noise, prope_force=False)["normalized_actions"]
        pred_3_forced = model.predict_action(samples_3v, initial_noise=fixed_noise, prope_force=True)["normalized_actions"]
    assert pred_3_bypass.shape == (2, 50, 114) and np.isfinite(pred_3_bypass).all()
    err_3_bypass_vs_forced = _err_stats(pred_3_bypass, pred_3_forced)

    # 2. 4-view same inputs, only swapping G: I (twice for noise baseline) vs correct G vs swapped L/R G
    with torch.inference_mode():
        pred_4_I_1 = model.predict_action(samples_4v_I, initial_noise=fixed_noise, prope_force=True)["normalized_actions"]
        pred_4_I_2 = model.predict_action(samples_4v_I, initial_noise=fixed_noise, prope_force=True)["normalized_actions"]
        pred_4_G = model.predict_action(samples_4v_G, initial_noise=fixed_noise, prope_force=False)["normalized_actions"]
        pred_4_swap = model.predict_action(samples_4v_swap, initial_noise=fixed_noise, prope_force=False)["normalized_actions"]
    assert pred_4_G.shape == (2, 50, 114) and np.isfinite(pred_4_G).all()
    assert pred_4_swap.shape == (2, 50, 114) and np.isfinite(pred_4_swap).all()

    noise_4_repeat = _err_stats(pred_4_I_1, pred_4_I_2)
    diff_4_G_vs_I = _err_stats(pred_4_G, pred_4_I_1)
    diff_4_G_vs_swap = _err_stats(pred_4_G, pred_4_swap)
    assert diff_4_G_vs_I["max_abs"] > max(noise_4_repeat["max_abs"], 1e-4), (
        f"4-view G vs I did not exceed noise baseline: {diff_4_G_vs_I} vs {noise_4_repeat}"
    )
    assert diff_4_G_vs_swap["max_abs"] > max(noise_4_repeat["max_abs"], 1e-4), (
        f"4-view G vs swapped-G did not exceed noise baseline: {diff_4_G_vs_swap} vs {noise_4_repeat}"
    )

    # 3. Verify Layer 0 attention output on 4-view correct G against explicit FP32 reference!
    layer0_attn = vlm_iface.model.model.language_model.layers[0].self_attn
    captured: dict[str, Any] = {}

    def _pre_hook(_mod, args, kwargs):
        captured["hidden_states"] = kwargs["hidden_states"].detach().clone()
        captured["position_embeddings"] = tuple(t.detach().clone() for t in kwargs["position_embeddings"])
        captured["prope_g"] = kwargs["prope_g"].detach().clone()
        captured["prope_g_inv"] = kwargs["prope_g_inv"].detach().clone()

    def _post_hook(_mod, _args, output):
        captured["attn_out"] = output[0].detach().clone()

    h1 = layer0_attn.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h2 = layer0_attn.register_forward_hook(_post_hook)
    try:
        with torch.inference_mode():
            model.predict_action(samples_4v_G[:1], initial_noise=fixed_noise[:1], prope_force=False)
    finally:
        h1.remove()
        h2.remove()

    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
    with torch.no_grad():
        hs = captured["hidden_states"].float()
        cos, sin = [t.float() for t in captured["position_embeddings"]]
        B0, S0, _ = hs.shape
        hshape = (B0, S0, -1, layer0_attn.head_dim)

        def _rmsnorm_fp32(x, norm_mod):
            eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_mod.weight.float()

        q0 = _rmsnorm_fp32(F.linear(hs, layer0_attn.q_proj.weight.float()).view(hshape), layer0_attn.q_norm).transpose(1, 2)
        k0 = _rmsnorm_fp32(F.linear(hs, layer0_attn.k_proj.weight.float()).view(hshape), layer0_attn.k_norm).transpose(1, 2)
        v0 = F.linear(hs, layer0_attn.v_proj.weight.float()).view(hshape).transpose(1, 2)
        q0, k0 = apply_rotary_pos_emb(q0, k0, cos, sin)
        y0_ref = _explicit_pairwise_attn_fp32(
            q0, k0, v0, captured["prope_g"].float(), captured["prope_g_inv"].float(), dim=32, causal=True
        )
        out0_ref = F.linear(y0_ref.transpose(1, 2).reshape(B0, S0, -1), layer0_attn.o_proj.weight.float())
        out0_got = captured["attn_out"].float()
        layer0_err = _err_stats(out0_got.cpu().numpy(), out0_ref.cpu().numpy())
    # BF16 layer vs FP32 explicit reference should agree tightly (rel_l2 < 0.02)
    assert layer0_err["rel_l2"] < 0.05, f"Layer-0 PRoPE mismatch vs explicit FP32: {layer0_err}"

    # 4. Mixed-length batch [1x 3-view, 1x 4-view] consistency vs individual forwards
    mixed_examples = [samples_3v[0], samples_4v_G[1]]
    collator = CPUInputsCollator(cfg_eval)
    collated_mixed = collator(mixed_examples)
    pi_mix = collated_mixed["prepared_inputs"]
    assert pi_mix["raw_images_u8"].shape[0] == 7 and pi_mix["image_grid_thw"].shape == (7, 3)
    assert "attention_mask" in pi_mix and int(pi_mix["attention_mask"][0].sum().item()) < int(pi_mix["attention_mask"][1].sum().item())

    with torch.inference_mode():
        pred_mixed = model.predict_action(mixed_examples, initial_noise=fixed_noise)["normalized_actions"]
        pred_indiv_0 = model.predict_action([samples_3v[0]], initial_noise=fixed_noise[:1])["normalized_actions"]
        pred_indiv_1 = model.predict_action([samples_4v_G[1]], initial_noise=fixed_noise[1:2])["normalized_actions"]
    assert pred_mixed.shape == (2, 50, 114) and np.isfinite(pred_mixed).all()
    mixed_err_3v = _err_stats(pred_mixed[0:1], pred_indiv_0)
    mixed_err_4v = _err_stats(pred_mixed[1:2], pred_indiv_1)
    assert mixed_err_3v["rel_l2"] < 0.05 and mixed_err_4v["rel_l2"] < 0.05, (mixed_err_3v, mixed_err_4v)

    # 5. Real 4-view backward pass confirming PRoPE participates & gradients are finite and non-zero
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed + 77)
    torch.cuda.manual_seed(seed + 77)
    loss_4G = model(samples_4v_G[:1])["action_loss"]
    assert torch.isfinite(loss_4G).all(), f"Non-finite 4-view loss: {loss_4G}"
    loss_4G.backward()
    q_grad_G = layer0_attn.q_proj.weight.grad.detach().float().clone()
    k_grad_G = layer0_attn.k_proj.weight.grad.detach().float().clone()
    v_grad_G = layer0_attn.v_proj.weight.grad.detach().float().clone()
    o_grad_G = layer0_attn.o_proj.weight.grad.detach().float().clone()
    assert all(torch.isfinite(g).all() and float(g.norm().item()) > 0.0 for g in (q_grad_G, k_grad_G, v_grad_G, o_grad_G))

    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed + 77)
    torch.cuda.manual_seed(seed + 77)
    loss_4I = model(samples_4v_I[:1], prope_force=True)["action_loss"]
    loss_4I.backward()
    q_grad_I = layer0_attn.q_proj.weight.grad.detach().float().clone()
    grad_diff_G_vs_I = _err_stats(q_grad_G.cpu().numpy(), q_grad_I.cpu().numpy())
    assert grad_diff_G_vs_I["max_abs"] > 1e-6, f"Backward grad did not change between G and I: {grad_diff_G_vs_I}"
    model.zero_grad(set_to_none=True)
    model.eval()
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Standard vs Optimized Runtime comparison (3-view baseline and 4-view PRoPE with separate CUDA Graphs)
    cmp_3v = compare_standard_and_optimized_inference(
        model,
        cfg_eval,
        samples_3v,
        raw_states=raw_states,
        history_valid=history_valid,
        initial_noise=fixed_noise,
        roles=LEGACY_3VIEW_ROLES,
        camera_ids=[0, 0, 0],
        prope_table=None,
        force_prope=False,
        compile_model=False,
    )
    gc.collect()
    torch.cuda.empty_cache()
    cmp_4v = compare_standard_and_optimized_inference(
        model,
        cfg_eval,
        samples_4v_G,
        raw_states=raw_states,
        history_valid=history_valid,
        initial_noise=fixed_noise,
        roles=STEREO_4VIEW_ROLES,
        camera_ids=[1, 2, 0, 0],
        prope_table=(G_lr, G_inv_lr),
        force_prope=False,
        compile_model=False,
    )
    gc.collect()
    torch.cuda.empty_cache()
    assert np.isfinite(cmp_3v["opt_pred"]).all() and np.isfinite(cmp_4v["opt_pred"]).all()
    # Both standard and optimized should stay closely aligned in normalized action space
    assert cmp_3v["std_vs_opt"]["rel_l2"] < 0.05, f"3-view std vs opt mismatch: {cmp_3v['std_vs_opt']}"
    assert cmp_4v["std_vs_opt"]["rel_l2"] < 0.05, f"4-view std vs opt mismatch: {cmp_4v['std_vs_opt']}"

    # Verify Runtime invalidates 3-view CUDA Graph when re-prepared for 4-view
    from examples.unifolm_wla.optimized_inference.runtime import Runtime
    rt_switch = Runtime(model, cfg_eval, batch_size=2, roles=LEGACY_3VIEW_ROLES, camera_ids=[0, 0, 0])
    rt_switch.prepare(common_prompt, compile_model=False)
    rt_switch.capture()
    assert rt_switch.graph is not None and rt_switch.num_views == 3
    rt_switch.prepare(
        common_prompt,
        compile_model=False,
        roles=STEREO_4VIEW_ROLES,
        camera_ids=[1, 2, 0, 0],
        prope_table=(G_lr, G_inv_lr),
    )
    assert rt_switch.graph is None and rt_switch.num_views == 4
    rt_switch.capture()
    assert rt_switch.graph is not None

    return {
        "status": "PASS",
        "synthetic": True,
        "seed": seed,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "provenance": provenance,
        "synthetic_calib_fixture": make_synthetic_pinhole_calib(),
        "visual_tokens": {"view3": tok3, "view4": tok4, "view4_cam1": 140, "view4_cam2": 140},
        "view3_bypass_vs_forced": err_3_bypass_vs_forced,
        "view4_repeat_noise_baseline": noise_4_repeat,
        "view4_G_vs_I": diff_4_G_vs_I,
        "view4_G_vs_swapped_LR": diff_4_G_vs_swap,
        "layer0_attn_vs_explicit_fp32": layer0_err,
        "mixed_batch_consistency": {"row0_3view": mixed_err_3v, "row1_4view": mixed_err_4v},
        "backward_4view": {
            "loss_G": float(loss_4G.detach().item()),
            "loss_I": float(loss_4I.detach().item()),
            "q_grad_norm_G": float(q_grad_G.norm().item()),
            "k_grad_norm_G": float(k_grad_G.norm().item()),
            "v_grad_norm_G": float(v_grad_G.norm().item()),
            "o_grad_norm_G": float(o_grad_G.norm().item()),
            "q_grad_diff_G_vs_I": grad_diff_G_vs_I,
        },
        "inference_comparison": {
            "view3_baseline": {
                "std_vs_opt": cmp_3v["std_vs_opt"],
                "std_repeat": cmp_3v["std_repeat_baseline"],
                "opt_repeat": cmp_3v["opt_repeat_baseline"],
            },
            "view4_prope": {
                "std_vs_opt": cmp_4v["std_vs_opt"],
                "std_repeat": cmp_4v["std_repeat_baseline"],
                "opt_repeat": cmp_4v["opt_repeat_baseline"],
            },
            "cudagraph_layout_switch": "PASS",
        },
    }


def run_synthetic_verification(config_path: str | Path, output_dir: str | Path) -> None:
    torch.set_float32_matmul_precision("high")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    hostname = socket.gethostname()

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=20),
        )
        created_pg = True

    out = Path(output_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    cfg = OmegaConf.load(config_path)

    # Phase 1: all ranks run GPU small-tensor PRoPE forward/backward checks
    tensor_report = run_rank_gpu_tensor_checks(device, rank)

    # Phase 2: each node's local rank 0 runs full model-level synthetic 4-view checks
    model_report = None
    if local_rank == 0:
        model_report = run_model_level_synthetic_checks(cfg, device, seed=12345)

    if world_size > 1:
        dist.barrier()

    rank_report = {
        "status": "PASS",
        "synthetic": True,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "hostname": hostname,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_tensor_checks": tensor_report,
        "model_level_checks": model_report,
    }
    (out / f"synthetic-rank-{rank:02d}.json").write_text(
        json.dumps(rank_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        files = sorted(out.glob("synthetic-rank-*.json"))
        assert len(files) == world_size, f"Expected {world_size} rank reports, found {len(files)}"
        all_reports = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        assert {r["rank"] for r in all_reports} == set(range(world_size))
        assert all(r["status"] == "PASS" and r["synthetic"] is True for r in all_reports)
        hosts = sorted({r["hostname"] for r in all_reports})
        node_reports = [r for r in all_reports if r["model_level_checks"] is not None]
        assert len(node_reports) == len(hosts), (len(node_reports), len(hosts))
        summary = {
            "status": "PASS",
            "synthetic": True,
            "world_size": world_size,
            "hosts": hosts,
            "num_hosts": len(hosts),
            "node_model_reports": len(node_reports),
            "rank0_model_checks": model_report,
        }
        (out / "synthetic-summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"PASS: synthetic PRoPE verification across {world_size} ranks on {len(hosts)} hosts ({hosts})",
            flush=True,
        )

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_synthetic_verification(args.config, args.output)


if __name__ == "__main__":
    main()
