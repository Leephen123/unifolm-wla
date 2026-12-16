"""Dynamic pelvis-frame camera ray + 6-frequency Fourier residual encoder for G1 legacy RealSense."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn


DEFAULT_NUM_FREQUENCIES = 6
DEFAULT_HIDDEN_DIM = 256
DEFAULT_HEAD_ROLE = "head_left"
LEGACY_HEAD_SIZE_WH = (424, 240)
TARGET_SIZE_WH = (448, 320)
MERGED_GRID_HW = (10, 14)  # 320/32=10, 448/32=14 -> 140 merged visual tokens


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    try:
        from omegaconf import OmegaConf
        return dict(OmegaConf.to_container(obj, resolve=True) or {})
    except Exception:
        return dict(obj)


def parse_root_ray_config(cfg: Any) -> dict[str, Any]:
    """Parse and validate `framework.root_ray` config."""
    fw = getattr(cfg, "framework", None) if cfg is not None else None
    if fw is None and isinstance(cfg, dict):
        fw = cfg.get("framework")
    raw = None
    if fw is not None:
        raw = fw.get("root_ray") if hasattr(fw, "get") else getattr(fw, "root_ray", None)
    d = _to_plain_dict(raw)
    enabled = bool(d.get("enabled", False))
    num_frequencies = int(d.get("num_frequencies", DEFAULT_NUM_FREQUENCIES))
    hidden_dim = int(d.get("hidden_dim", DEFAULT_HIDDEN_DIM))
    zero_init = bool(d.get("zero_init", True))
    calibration_path = d.get("calibration_path")
    head_role = str(d.get("head_role", DEFAULT_HEAD_ROLE))
    if enabled:
        if num_frequencies <= 0:
            raise ValueError(f"framework.root_ray.num_frequencies must be > 0, got {num_frequencies}")
        if hidden_dim <= 0:
            raise ValueError(f"framework.root_ray.hidden_dim must be > 0, got {hidden_dim}")
        if not calibration_path:
            raise ValueError("framework.root_ray.enabled=True requires calibration_path")
        cal_p = Path(str(calibration_path))
        if not cal_p.is_file():
            raise FileNotFoundError(f"framework.root_ray.calibration_path not found: {cal_p}")
    return {
        "enabled": enabled,
        "num_frequencies": num_frequencies,
        "hidden_dim": hidden_dim,
        "zero_init": zero_init,
        "calibration_path": str(calibration_path) if calibration_path else None,
        "head_role": head_role,
    }


def _pad_resize_geometry(src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> tuple[int, int, int, int, int, int]:
    """Mirror `full_pipeline.pad_resize` exact padding dimensions (w_pad, h_pad, left, top, right, bottom)."""
    from math import gcd
    src_w, src_h = int(src_wh[0]), int(src_wh[1])
    dst_w, dst_h = int(dst_wh[0]), int(dst_wh[1])
    divisor = gcd(dst_w, dst_h)
    rw, rh = dst_w // divisor, dst_h // divisor
    k = max((src_w + rw - 1) // rw, (src_h + rh - 1) // rh)
    new_w, new_h = k * rw, k * rh
    dx, dy = new_w - src_w, new_h - src_h
    left, top = dx // 2, dy // 2
    right, bottom = dx - left, dy - top
    return new_w, new_h, left, top, right, bottom


def _distort_radtan(xn: np.ndarray, yn: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2, k3 = [float(x) for x in dist]
    r2 = xn * xn + yn * yn
    rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return xd, yd


def _undistort_radtan_newton(
    xd_target: np.ndarray,
    yd_target: np.ndarray,
    dist: np.ndarray,
    *,
    max_iter: int = 30,
    tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert OpenCV 5-parameter Brown-Conrady distortion with exact 2D Newton iteration."""
    k1, k2, p1, p2, k3 = [float(x) for x in dist]
    x = xd_target.astype(np.float64).copy()
    y = yd_target.astype(np.float64).copy()
    for _ in range(max_iter):
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        drad_dr2 = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2)
        fx = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd_target
        fy = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd_target
        if np.max(np.abs(fx)) < tol and np.max(np.abs(fy)) < tol:
            break
        # Jacobian d(fx, fy)/d(x, y)
        j00 = rad + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
        j01 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j10 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j11 = rad + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x
        det = j00 * j11 - j01 * j10
        dx = (j11 * fx - j01 * fy) / det
        dy = (-j10 * fx + j00 * fy) / det
        x -= dx
        y -= dy
    return x, y


def build_fixed_ray_table(
    calibration_path: str | Path,
    *,
    target_size_wh: tuple[int, int] = TARGET_SIZE_WH,
    merged_grid_hw: tuple[int, int] = MERGED_GRID_HW,
) -> dict[str, Any]:
    """Offline-compute fixed unit ray table [140, 3] float32 and valid_center [140] bool."""
    cal_p = Path(calibration_path).resolve(strict=True)
    raw_bytes = cal_p.read_bytes()
    cal_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    cal = json.loads(raw_bytes.decode("utf-8"))

    src_w, src_h = int(cal["size_wh"][0]), int(cal["size_wh"][1])
    dst_w, dst_h = int(target_size_wh[0]), int(target_size_wh[1])
    gh, gw = int(merged_grid_hw[0]), int(merged_grid_hw[1])
    if dst_w % gw != 0 or dst_h % gh != 0:
        raise ValueError(f"Target size {target_size_wh} not divisible by merged grid {merged_grid_hw}")
    stride_x = dst_w / gw  # 32
    stride_y = dst_h / gh  # 32

    pad_w, pad_h, left, top, right, bottom = _pad_resize_geometry((src_w, src_h), (dst_w, dst_h))
    if (src_w, src_h) == LEGACY_HEAD_SIZE_WH and (dst_w, dst_h) == TARGET_SIZE_WH:
        assert (pad_w, pad_h, left, top, right, bottom) == (427, 305, 1, 32, 2, 33), (
            pad_w, pad_h, left, top, right, bottom
        )

    K = np.asarray(cal["K"], dtype=np.float64)
    dist = np.asarray(cal["dist_k1_k2_p1_p2_k3"], dtype=np.float64)
    assert K.shape == (3, 3) and dist.shape == (5,)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    # Row-major grid matching Qwen3-VL visual merger: y=0..gh-1, x=0..gw-1
    y, x = np.mgrid[0:gh, 0:gw]
    u = (stride_x * x + stride_x * 0.5) * (pad_w / dst_w) - 0.5 - left
    v = (stride_y * y + stride_y * 0.5) * (pad_h / dst_h) - 0.5 - top
    valid = (u >= -0.5) & (u < src_w - 0.5) & (v >= -0.5) & (v < src_h - 0.5)

    u_flat = u.reshape(-1)
    v_flat = v.reshape(-1)
    valid_flat = valid.reshape(-1)

    ray_cam = np.zeros((gh * gw, 3), dtype=np.float32)
    max_reproj_err_px = 0.0
    if valid_flat.any():
        uv_valid_u = u_flat[valid_flat]
        uv_valid_v = v_flat[valid_flat]
        xd = (uv_valid_u - cx) / fx
        yd = (uv_valid_v - cy) / fy
        xn, yn = _undistort_radtan_newton(xd, yd, dist)
        xd_re, yd_re = _distort_radtan(xn, yn, dist)
        u_re = fx * xd_re + cx
        v_re = fy * yd_re + cy
        reproj_err = np.hypot(u_re - uv_valid_u, v_re - uv_valid_v)
        max_reproj_err_px = float(np.max(reproj_err))
        if max_reproj_err_px >= 0.01:
            raise ValueError(f"Radtan undistortion reprojection error too high: {max_reproj_err_px:.6f} px")
        dirs = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        ray_cam[valid_flat] = dirs.astype(np.float32)

    assert np.isfinite(ray_cam).all()
    if (src_w, src_h) == LEGACY_HEAD_SIZE_WH and (dst_w, dst_h) == TARGET_SIZE_WH:
        assert int(valid_flat.sum()) == 112, f"Expected 112 valid centers, got {int(valid_flat.sum())}"

    return {
        "ray_cam": ray_cam,
        "valid_center": valid_flat.astype(bool),
        "calibration_id": str(cal.get("version", "legacy-rgb-root-v2")),
        "calibration_sha256": cal_sha256,
        "max_reproj_err_px": max_reproj_err_px,
        "pad_geometry": (pad_w, pad_h, left, top, right, bottom),
    }


def compute_head_token_starts(
    image_grid_thw: torch.Tensor,
    merge_size: int,
    examples: list[dict[str, Any]],
    *,
    head_role: str = DEFAULT_HEAD_ROLE,
) -> tuple[torch.Tensor, int]:
    """Compute exact per-sample head image token start offsets into flattened merged visual features.

    Returns:
      (head_token_starts [B] int64 on image_grid_thw.device, total_visual_tokens int)
    """
    if image_grid_thw.ndim != 2 or image_grid_thw.shape[1] != 3:
        raise ValueError(f"Expected image_grid_thw [N_img, 3], got {tuple(image_grid_thw.shape)}")
    ms2 = int(merge_size) * int(merge_size)
    tokens_per_image = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]) // ms2
    tokens_list = [int(x) for x in tokens_per_image.tolist()]
    total_tokens = sum(tokens_list)

    starts: list[int] = []
    img_cursor = 0
    tok_cursor = 0
    for b_idx, ex in enumerate(examples):
        roles = list(ex.get("image_roles") or ())
        if not roles:
            raise ValueError(f"Example {b_idx} missing image_roles required for root-ray head lookup")
        n_imgs = len(roles)
        if img_cursor + n_imgs > len(tokens_list):
            raise ValueError(
                f"image_grid_thw has fewer images ({len(tokens_list)}) than examples require "
                f"(need at least {img_cursor + n_imgs})"
            )
        head_idx = ex.get("root_ray_head_index")
        if head_idx is None:
            if head_role in roles:
                head_idx = roles.index(head_role)
            else:
                raise ValueError(f"Head role {head_role!r} not found in example {b_idx} roles {roles!r}")
        head_idx = int(head_idx)
        if not (0 <= head_idx < n_imgs):
            raise ValueError(f"Invalid root_ray_head_index={head_idx} for roles={roles!r}")
        if roles[head_idx] != head_role:
            raise ValueError(
                f"Head index {head_idx} points to role {roles[head_idx]!r}, expected {head_role!r}"
            )
        head_tok_offset = tok_cursor + sum(tokens_list[img_cursor : img_cursor + head_idx])
        head_tok_len = tokens_list[img_cursor + head_idx]
        if head_tok_len != MERGED_GRID_HW[0] * MERGED_GRID_HW[1]:
            raise ValueError(
                f"Expected {MERGED_GRID_HW[0] * MERGED_GRID_HW[1]} head tokens, got {head_tok_len} "
                f"(grid={image_grid_thw[img_cursor + head_idx].tolist()})"
            )
        starts.append(head_tok_offset)
        tok_cursor += sum(tokens_list[img_cursor : img_cursor + n_imgs])
        img_cursor += n_imgs

    if img_cursor != len(tokens_list):
        raise ValueError(
            f"Unconsumed images in image_grid_thw: consumed {img_cursor} of {len(tokens_list)}"
        )
    if tok_cursor != total_tokens:
        raise ValueError(f"Token accounting mismatch: {tok_cursor} vs {total_tokens}")
    return torch.tensor(starts, dtype=torch.long, device=image_grid_thw.device), total_tokens


class RootRayResidualEncoder(nn.Module):
    """Pelvis-frame dynamic ray -> 6-freq Fourier (78-dim) -> 2-layer zero-init MLP -> residual."""

    def __init__(
        self,
        *,
        calibration_path: str | Path,
        vl_hidden_dim: int,
        num_frequencies: int = DEFAULT_NUM_FREQUENCIES,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        zero_init: bool = True,
        head_role: str = DEFAULT_HEAD_ROLE,
    ) -> None:
        super().__init__()
        table = build_fixed_ray_table(calibration_path)
        self.calibration_id: str = table["calibration_id"]
        self.calibration_sha256: str = table["calibration_sha256"]
        self.max_reproj_err_px: float = table["max_reproj_err_px"]
        self.num_frequencies: int = int(num_frequencies)
        self.hidden_dim: int = int(hidden_dim)
        self.vl_hidden_dim: int = int(vl_hidden_dim)
        self.head_role: str = str(head_role)
        self.num_head_tokens: int = int(table["ray_cam"].shape[0])

        # Immutable CPU FP32 / bool / long sources so recursive parent .bfloat16()/.to() NEVER quantizes ray_cam/freqs.
        self._ray_cam_cpu_fp32 = torch.from_numpy(np.array(table["ray_cam"], dtype=np.float32, copy=True))
        self._valid_center_cpu_bool = torch.from_numpy(np.array(table["valid_center"], dtype=bool, copy=True))
        self._freqs_cpu_fp32 = (2.0 ** torch.arange(self.num_frequencies, dtype=torch.float32)) * float(np.pi)
        self._token_offsets_cpu_long = torch.arange(self.num_head_tokens, dtype=torch.long)

        # Non-persistent buffers keep state_dict strictly limited to trainable MLP weights/biases.
        self.register_buffer("ray_cam", self._ray_cam_cpu_fp32.clone(), persistent=False)
        self.register_buffer("valid_center", self._valid_center_cpu_bool.clone(), persistent=False)
        self.register_buffer("freqs", self._freqs_cpu_fp32.clone(), persistent=False)
        self.register_buffer("token_offsets", self._token_offsets_cpu_long.clone(), persistent=False)

        in_dim = 6 + 6 * self.num_frequencies * 2  # 78 for num_frequencies=6
        self.ray_mlp = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.vl_hidden_dim),
        )
        if zero_init:
            nn.init.zeros_(self.ray_mlp[2].weight)
            nn.init.zeros_(self.ray_mlp[2].bias)

    def reset_geometry_buffers(self, device: Optional[torch.device] = None) -> None:
        """Restore exact FP32 ray_cam & freqs, bool valid_center, and long token_offsets on target device."""
        if device is None:
            device = self.ray_mlp[0].weight.device
        self._buffers["ray_cam"] = self._ray_cam_cpu_fp32.to(device=device, dtype=torch.float32).contiguous()
        self._buffers["freqs"] = self._freqs_cpu_fp32.to(device=device, dtype=torch.float32).contiguous()
        self._buffers["valid_center"] = self._valid_center_cpu_bool.to(device=device, dtype=torch.bool).contiguous()
        self._buffers["token_offsets"] = self._token_offsets_cpu_long.to(device=device, dtype=torch.long).contiguous()

    def assert_fp32_geometry_buffers(self) -> None:
        """Assert non-quantized exact FP32 geometry buffers (guards against parent .bfloat16() casts)."""
        dev = self.ray_mlp[0].weight.device
        assert self.ray_cam.dtype == torch.float32 and self.freqs.dtype == torch.float32, (
            self.ray_cam.dtype, self.freqs.dtype
        )
        assert self.valid_center.dtype == torch.bool and self.token_offsets.dtype == torch.long
        assert self.ray_cam.device == dev and self.freqs.device == dev
        assert torch.equal(self.ray_cam.cpu(), self._ray_cam_cpu_fp32), "ray_cam was quantized or modified!"
        assert torch.equal(self.freqs.cpu(), self._freqs_cpu_fp32), "freqs was quantized or modified!"

    def _apply(self, fn, recurse=True):
        # Let parameters (ray_mlp) follow parent .to()/.bfloat16()/.cuda(), then restore exact FP32 geometry tables.
        super()._apply(fn, recurse=recurse)
        target_device = self.ray_mlp[0].weight.device
        if target_device.type != "meta":
            self.reset_geometry_buffers(device=target_device)
        return self

    def compute_residual(
        self,
        T_root_from_rgb: torch.Tensor,
        geometry_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [B, 140, vl_hidden_dim] residual; exact FP32 ray math (no TF32 matmul), mask AFTER MLP."""
        if T_root_from_rgb.ndim != 3 or T_root_from_rgb.shape[1:] != (3, 4):
            raise ValueError(f"Expected T_root_from_rgb [B, 3, 4], got {tuple(T_root_from_rgb.shape)}")
        if geometry_valid.ndim != 1 or geometry_valid.shape[0] != T_root_from_rgb.shape[0]:
            raise ValueError(
                f"Expected geometry_valid [B], got {tuple(geometry_valid.shape)} for B={T_root_from_rgb.shape[0]}"
            )
        device = self.ray_mlp[0].weight.device
        mlp_dtype = self.ray_mlp[0].weight.dtype
        T = T_root_from_rgb.to(device=device)
        g_valid = geometry_valid.to(device=device, dtype=torch.bool)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            T_f = T.float()
            R = T_f[:, :, :3]  # [B, 3, 3]
            t = T_f[:, :, 3]   # [B, 3]
            # Elementwise mul-sum avoids TF32 rounding on small 3x3 rotation matmul
            d = (R[:, None, :, :] * self.ray_cam[None, :, None, :]).sum(dim=-1)  # [B, 140, 3]
            o = t[:, None, :].expand_as(d)
            g = torch.cat([o, d], dim=-1)  # [B, 140, 6]
            phase = g.unsqueeze(-1) * self.freqs  # [B, 140, 6, F]
            phi = torch.cat([g, phase.sin().flatten(-2), phase.cos().flatten(-2)], dim=-1)

        residual = self.ray_mlp(phi.to(dtype=mlp_dtype))
        mask = g_valid[:, None] & self.valid_center[None, :]
        residual = torch.where(mask[..., None], residual, torch.zeros_like(residual))
        return residual

    def inject_merged_features(
        self,
        merged_features: torch.Tensor,
        T_root_from_rgb: torch.Tensor,
        geometry_valid: torch.Tensor,
        head_token_starts: torch.Tensor,
    ) -> torch.Tensor:
        """Non-inplace index_add of head residuals into flattened merged visual features [N_tok, D]."""
        residual = self.compute_residual(T_root_from_rgb, geometry_valid)
        B, N, D = residual.shape
        if merged_features.ndim != 2 or merged_features.shape[1] != D:
            raise ValueError(
                f"Expected merged_features [TotalTok, {D}], got {tuple(merged_features.shape)}"
            )
        starts = head_token_starts.to(device=merged_features.device, dtype=torch.long)
        if starts.shape != (B,):
            raise ValueError(f"Expected head_token_starts [{B}], got {tuple(starts.shape)}")
        indices = (starts[:, None] + self.token_offsets[None, :]).reshape(-1)
        flat_res = residual.reshape(B * N, D).to(device=merged_features.device, dtype=merged_features.dtype)
        return merged_features.index_add(0, indices, flat_res)
