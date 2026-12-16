"""PRoPE (Projective Relative Positional Encoding) geometry and Qwen3-VL attention adapter.

Applies relative camera projection matrices G_i = P_i @ inv(P_A) directly to Qwen3-VL
language decoder attention after existing M-RoPE, while keeping ViT, robot state
projector, and MMDiT untouched.

Coordinate conventions (Section 3.1):
  - OpenCV camera frame: X right, Y down, Z forward, translation in meters.
  - Extrinsics direction: p_i = R_iA @ p_A + t_iA, with T_AA = I.
  - Pixel-center convention for both image transforms A_img and normalization N.
"""

from __future__ import annotations

import math
from types import MethodType
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

ALLOWED_PINHOLE_MODELS = frozenset(
    {"pinhole", "pinhole_undistorted", "pinhole_rectified", "pinhole_radtan"}
)
DEFAULT_TARGET_SIZE = (448, 320)
DEFAULT_GEO_DIM = 32
DEFAULT_MAX_COND = 1e6

# Default canonical camera layouts used across training, inference, and server.
LEGACY_3VIEW_ROLES = ("head_left", "cam_wrist_left", "cam_wrist_right")
STEREO_4VIEW_ROLES = ("head_left", "head_right", "cam_wrist_left", "cam_wrist_right")


def parse_prope_config(cfg: Any) -> dict[str, Any]:
    """Extract and validate PRoPE config from either a root config or a prope sub-dict."""
    if cfg is None:
        return {"enabled": False, "geo_dim": DEFAULT_GEO_DIM, "reference": "A", "mode": "after_mrope"}

    sub = None
    if isinstance(cfg, Mapping):
        if "enabled" in cfg or "geo_dim" in cfg or "mode" in cfg:
            sub = cfg
        elif "framework" in cfg and isinstance(cfg["framework"], Mapping):
            sub = cfg["framework"].get("prope")
        elif "prope" in cfg:
            sub = cfg["prope"]
    else:
        fw = getattr(cfg, "framework", None)
        if fw is not None:
            sub = fw.get("prope", None) if hasattr(fw, "get") else getattr(fw, "prope", None)
        elif hasattr(cfg, "enabled") or hasattr(cfg, "geo_dim"):
            sub = cfg

    if sub is None:
        return {"enabled": False, "geo_dim": DEFAULT_GEO_DIM, "reference": "A", "mode": "after_mrope"}

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping) or hasattr(obj, "get"):
            return obj.get(key, default)
        return getattr(obj, key, default)

    enabled = bool(_get(sub, "enabled", False))
    geo_dim = int(_get(sub, "geo_dim", DEFAULT_GEO_DIM))
    reference = str(_get(sub, "reference", "A"))
    mode = str(_get(sub, "mode", "after_mrope"))
    synthetic = bool(_get(sub, "synthetic", False))
    force_apply = bool(_get(sub, "force_apply", False))

    if enabled:
        if geo_dim <= 0 or geo_dim % 4 != 0:
            raise ValueError(f"framework.prope.geo_dim must be a positive multiple of 4, got {geo_dim}")
        if mode != "after_mrope":
            raise ValueError(f"Unsupported framework.prope.mode={mode!r}; expected 'after_mrope'")
        if not reference:
            raise ValueError("framework.prope.reference must be a non-empty camera name")

    return {
        "enabled": enabled,
        "geo_dim": geo_dim,
        "reference": reference,
        "mode": mode,
        "synthetic": synthetic,
        "force_apply": force_apply,
        "calib": _get(sub, "calib", None),
        "calibration_id": _get(sub, "calibration_id", None),
    }


def pad_resize_affine(
    width: int,
    height: int,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    """2D homogeneous pixel-center affine matching `full_pipeline.pad_resize`."""
    w, h = int(width), int(height)
    tw, th = int(target_size[0]), int(target_size[1])
    if w <= 0 or h <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"Invalid dimensions: src=({w}, {h}), target=({tw}, {th})")
    if w == tw and h == th:
        return np.eye(3, dtype=np.float64)
    divisor = math.gcd(tw, th)
    rw, rh = tw // divisor, th // divisor
    k = max((w + rw - 1) // rw, (h + rh - 1) // rh)
    pw, ph = rw * k, rh * k
    left = (pw - w) // 2
    top = (ph - h) // 2
    sx = tw / float(pw)
    sy = th / float(ph)
    return np.array(
        [
            [sx, 0.0, sx * (left + 0.5) - 0.5],
            [0.0, sy, sy * (top + 0.5) - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def rotation_affine(width: int, height: int, rot_cw_deg: int) -> tuple[np.ndarray, int, int]:
    """2D homogeneous pixel-center affine for clockwise 90-degree multiples."""
    w, h = int(width), int(height)
    deg = int(rot_cw_deg) % 360
    if deg == 0:
        return np.eye(3, dtype=np.float64), w, h
    if deg == 90:
        mat = np.array(
            [[0.0, -1.0, float(h - 1)], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return mat, h, w
    if deg == 180:
        mat = np.array(
            [[-1.0, 0.0, float(w - 1)], [0.0, -1.0, float(h - 1)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return mat, w, h
    if deg == 270:
        mat = np.array(
            [[0.0, 1.0, 0.0], [-1.0, 0.0, float(w - 1)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return mat, h, w
    raise ValueError(f"rot_cw_deg must be a multiple of 90, got {rot_cw_deg}")


def crop_affine(x0: float, y0: float) -> np.ndarray:
    """2D homogeneous affine shifting pixel origin by (-x0, -y0)."""
    return np.array(
        [[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def compose_image_transform(
    width: int,
    height: int,
    *,
    rot_cw_deg: int = 0,
    crop: tuple[int, int, int, int] | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    apply_pad_resize: bool = True,
) -> np.ndarray:
    """Compose rotation -> optional crop (x0, y0, cw, ch) -> pad_resize in pixel-center coords."""
    a_rot, cur_w, cur_h = rotation_affine(width, height, rot_cw_deg)
    mat = a_rot
    if crop is not None:
        x0, y0, cw, ch = [int(v) for v in crop]
        if cw <= 0 or ch <= 0:
            raise ValueError(f"Invalid crop size: {crop}")
        mat = crop_affine(x0, y0) @ mat
        cur_w, cur_h = cw, ch
    if apply_pad_resize:
        mat = pad_resize_affine(cur_w, cur_h, target_size=target_size) @ mat
    return mat


def normalization_matrix(target_size: tuple[int, int] = DEFAULT_TARGET_SIZE) -> np.ndarray:
    """Pixel-center normalization N mapping [0, W-1] x [0, H-1] -> (-0.5, 0.5)^2."""
    tw, th = int(target_size[0]), int(target_size[1])
    if tw <= 0 or th <= 0:
        raise ValueError(f"Invalid target_size={target_size}")
    return np.array(
        [
            [1.0 / tw, 0.0, 0.5 / tw - 0.5],
            [0.0, 1.0 / th, 0.5 / th - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _check_matrix(name: str, mat: np.ndarray, *, max_cond: float = DEFAULT_MAX_COND) -> None:
    if not np.isfinite(mat).all():
        raise ValueError(f"Non-finite values in {name}")
    det = float(np.linalg.det(mat))
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError(f"Singular matrix {name} (det={det})")
    cond = float(np.linalg.cond(mat))
    if not math.isfinite(cond) or cond > max_cond:
        raise ValueError(f"Ill-conditioned matrix {name} (cond={cond:.3e} > {max_cond:.3e})")


def _validate_camera_entry(cam_name: str, cam: Mapping[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    if not isinstance(cam, Mapping):
        raise ValueError(f"Camera entry {cam_name!r} must be a mapping")
    model = cam.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"Camera {cam_name!r} is missing a declared lens 'model'")
    model_norm = model.strip().lower()
    if model_norm not in ALLOWED_PINHOLE_MODELS:
        raise ValueError(
            f"Camera {cam_name!r} uses unsupported lens model {model!r}; "
            f"PRoPE pinhole table accepts only {sorted(ALLOWED_PINHOLE_MODELS)}"
        )
    if model_norm == "pinhole_radtan":
        dist = cam.get("dist")
        if dist is not None and not bool(cam.get("rectified", False)) and not bool(cam.get("undistorted", False)):
            dist_arr = np.asarray(dist, dtype=np.float64).ravel()
            if not np.isfinite(dist_arr).all():
                raise ValueError(f"Camera {cam_name!r} has non-finite distortion coefficients")
            if dist_arr.size > 0 and float(np.max(np.abs(dist_arr))) > 1e-9:
                raise ValueError(
                    f"Camera {cam_name!r} has unrectified non-zero distortion for 'pinhole_radtan'; "
                    "undistort/rectify images and declare rectified=True or model='pinhole'"
                )

    if "K" not in cam:
        raise ValueError(f"Camera {cam_name!r} is missing intrinsics matrix 'K'")
    K = np.asarray(cam["K"], dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"Camera {cam_name!r} intrinsics K must have shape (3, 3), got {K.shape}")
    _check_matrix(f"K[{cam_name}]", K)

    size = cam.get("size")
    if size is None:
        raise ValueError(f"Camera {cam_name!r} is missing image 'size' [W, H]")
    if len(size) != 2 or int(size[0]) <= 0 or int(size[1]) <= 0:
        raise ValueError(f"Camera {cam_name!r} has invalid size={size!r}")
    return K, (int(size[0]), int(size[1]))


def _extract_extrinsics(calib: Mapping[str, Any], cam_name: str, reference: str) -> np.ndarray:
    """Return 4x4 SE(3) matrix T_{cam, ref} such that p_cam = R @ p_ref + t."""
    if cam_name == reference:
        return np.eye(4, dtype=np.float64)

    raw = None
    pair_key = f"T_{cam_name}{reference}"
    if pair_key in calib:
        raw = calib[pair_key]
    else:
        cam_entry = calib.get(cam_name, {})
        if isinstance(cam_entry, Mapping):
            for k in (pair_key, "T_to_ref", "extrinsics", "T"):
                if k in cam_entry:
                    raw = cam_entry[k]
                    break
            if raw is None and "R" in cam_entry and "t" in cam_entry:
                raw = {"R": cam_entry["R"], "t": cam_entry["t"]}

    if raw is None:
        raise KeyError(
            f"Missing extrinsics for camera {cam_name!r} relative to {reference!r} "
            f"(expected {pair_key!r} in calib or 'R'/'t' in calib[{cam_name!r}])"
        )

    if isinstance(raw, Mapping):
        R = np.asarray(raw["R"], dtype=np.float64)
        t = np.asarray(raw["t"], dtype=np.float64).reshape(3)
        if R.shape != (3, 3):
            raise ValueError(f"Extrinsic R for {cam_name!r} must be (3, 3), got {R.shape}")
        if not np.isfinite(R).all() or not np.isfinite(t).all():
            raise ValueError(f"Non-finite extrinsics for {cam_name!r}")
        ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
        det_r = float(np.linalg.det(R))
        if ortho_err > 1e-2 or det_r < 0.99:
            raise ValueError(
                f"Invalid rotation matrix for {cam_name!r}: ortho_err={ortho_err:.3e}, det={det_r:.6f}"
            )
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = t
        return T

    T = np.asarray(raw, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Extrinsic matrix for {cam_name!r} must be (4, 4), got {T.shape}")
    if not np.isfinite(T).all():
        raise ValueError(f"Non-finite 4x4 extrinsics for {cam_name!r}")
    if float(np.max(np.abs(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-5:
        raise ValueError(f"Invalid bottom row in 4x4 SE(3) matrix for {cam_name!r}: {T[3, :]}")
    R = T[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_r = float(np.linalg.det(R))
    if ortho_err > 1e-2 or det_r < 0.99:
        raise ValueError(
            f"Invalid rotation block in 4x4 SE(3) for {cam_name!r}: ortho_err={ortho_err:.3e}, det={det_r:.6f}"
        )
    return T


def _resolve_a_img(
    cam_name: str,
    src_size: tuple[int, int],
    transforms: Mapping[str, Any] | None,
    target_size: tuple[int, int],
) -> np.ndarray:
    spec = transforms.get(cam_name) if transforms is not None else None
    if spec is None:
        return pad_resize_affine(src_size[0], src_size[1], target_size=target_size)
    if isinstance(spec, Mapping):
        return compose_image_transform(
            src_size[0],
            src_size[1],
            rot_cw_deg=int(spec.get("rot_cw_deg", 0)),
            crop=spec.get("crop", None),
            target_size=tuple(spec.get("target_size", target_size)),
            apply_pad_resize=bool(spec.get("apply_pad_resize", True)),
        )
    mat = np.asarray(spec, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"Image transform A_img for {cam_name!r} must be (3, 3), got {mat.shape}")
    _check_matrix(f"A_img[{cam_name}]", mat)
    return mat


def _discover_camera_order(
    calib: Mapping[str, Any],
    reference: str,
    camera_order: Sequence[str] | None,
) -> list[str]:
    if camera_order is not None:
        order = [str(c) for c in camera_order]
        if not order or order[0] != reference:
            raise ValueError(
                f"camera_order must start with reference camera {reference!r}, got {order!r}"
            )
        return order

    cameras = [
        k
        for k, v in calib.items()
        if isinstance(v, Mapping) and ("K" in v or "model" in v)
    ]
    if reference not in cameras:
        raise KeyError(f"Reference camera {reference!r} not found in calibration keys {list(calib.keys())}")
    return [reference] + [c for c in cameras if c != reference]


def make_table(
    calib: Mapping[str, Any],
    transforms: Mapping[str, Any] | None = None,
    *,
    reference: str = "A",
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    camera_order: Sequence[str] | None = None,
    max_cond: float = DEFAULT_MAX_COND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FP32 relative projection tables (G, G_inv) of shape [C, 4, 4].

    Index 0 is always the reference camera and is guaranteed to be exact I_4.
    Rejects singular/ill-conditioned matrices, non-finite values, and undeclared or
    non-pinhole lens models.
    """
    order = _discover_camera_order(calib, reference=reference, camera_order=camera_order)
    N = normalization_matrix(target_size=target_size)

    P_list: list[np.ndarray] = []
    for cam_name in order:
        if cam_name not in calib:
            raise KeyError(f"Camera {cam_name!r} missing from calibration")
        K, src_size = _validate_camera_entry(cam_name, calib[cam_name])
        A_img = _resolve_a_img(cam_name, src_size, transforms, target_size)
        _check_matrix(f"A_img[{cam_name}]", A_img, max_cond=max_cond)
        K_eff = N @ A_img @ K
        _check_matrix(f"K_eff[{cam_name}]", K_eff, max_cond=max_cond)
        T_iA = _extract_extrinsics(calib, cam_name, reference)
        P_block = np.eye(4, dtype=np.float64)
        P_block[:3, :3] = K_eff
        P_i = P_block @ T_iA
        _check_matrix(f"P[{cam_name}]", P_i, max_cond=max_cond)
        P_list.append(P_i)

    P_A = P_list[0]
    P_A_inv = np.linalg.inv(P_A)
    _check_matrix(f"inv(P[{reference}])", P_A_inv, max_cond=max_cond)

    G_np = np.zeros((len(order), 4, 4), dtype=np.float64)
    G_inv_np = np.zeros((len(order), 4, 4), dtype=np.float64)
    G_np[0] = np.eye(4, dtype=np.float64)
    G_inv_np[0] = np.eye(4, dtype=np.float64)

    for idx in range(1, len(order)):
        cam_name = order[idx]
        G_i = P_list[idx] @ P_A_inv
        _check_matrix(f"G[{cam_name}]", G_i, max_cond=max_cond)
        G_i_inv = np.linalg.inv(G_i)
        _check_matrix(f"G_inv[{cam_name}]", G_i_inv, max_cond=max_cond)
        G_np[idx] = G_i
        G_inv_np[idx] = G_i_inv

    G = torch.from_numpy(G_np.astype(np.float32))
    G_inv = torch.from_numpy(G_inv_np.astype(np.float32))
    if not (torch.isfinite(G).all() and torch.isfinite(G_inv).all()):
        raise ValueError("Non-finite FP32 PRoPE table after float32 cast")
    return G, G_inv


def make_synthetic_pinhole_calib() -> dict[str, Any]:
    """Reproducible synthetic pinhole calibration fixture specified in Section 4.2.

    Canvas: 448x320, principal point (223.5, 159.5).
      - A: fx=fy=300, R=I, t=[0, 0, 0]
      - L: fx=fy=340, C=[-0.025, 0, 0], Ry(+5 deg), t = -R @ C
      - R: fx=fy=340, C=[+0.025, 0, 0], Ry(-5 deg), t = -R @ C
    """
    cx, cy = 223.5, 159.5

    def _K(f: float) -> list[list[float]]:
        return [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]]

    def _ry(deg: float) -> np.ndarray:
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    R_L = _ry(5.0)
    C_L = np.array([-0.025, 0.0, 0.0], dtype=np.float64)
    t_L = -(R_L @ C_L)

    R_R = _ry(-5.0)
    C_R = np.array([0.025, 0.0, 0.0], dtype=np.float64)
    t_R = -(R_R @ C_R)

    return {
        "synthetic": True,
        "A": {"size": [448, 320], "model": "pinhole", "K": _K(300.0)},
        "L": {"size": [448, 320], "model": "pinhole", "K": _K(340.0)},
        "R": {"size": [448, 320], "model": "pinhole", "K": _K(340.0)},
        "T_LA": {"R": R_L.tolist(), "t": t_L.tolist()},
        "T_RA": {"R": R_R.tolist(), "t": t_R.tolist()},
    }


def make_synthetic_tables(*, swapped: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 (G, G_inv) of shape [3, 4, 4] for synthetic fixture: [0=A(I), 1=L, 2=R] (or swapped)."""
    calib = make_synthetic_pinhole_calib()
    order = ("A", "R", "L") if swapped else ("A", "L", "R")
    return make_table(calib, transforms=None, reference="A", camera_order=order)


def default_camera_ids_for_roles(roles: Sequence[str]) -> list[int]:
    """Infer default geometric camera IDs from role names when explicit camera_ids are absent.

    Legacy 3-view (`head_left`, `cam_wrist_left`, `cam_wrist_right`) -> [0, 0, 0].
    Stereo 4-view (contains both `head_left` and `head_right`) -> head_left=1, head_right=2, others=0.
    """
    has_stereo = "head_left" in roles and "head_right" in roles
    if not has_stereo:
        return [0 for _ in roles]
    ids: list[int] = []
    for role in roles:
        if role == "head_left":
            ids.append(1)
        elif role == "head_right":
            ids.append(2)
        else:
            ids.append(0)
    return ids


def token_camera_ids(
    input_ids: torch.Tensor,
    image_token_id: int,
    image_grid_thw: torch.Tensor,
    roles: Sequence[Sequence[str]],
    merge_size: int = 2,
    *,
    camera_ids: Sequence[Sequence[int]] | None = None,
    role_to_id: Mapping[str, int] | None = None,
) -> torch.Tensor:
    """Assign per-token camera IDs of shape [B, S] using actual image token positions.

    Each image occupies (t * h * w) // (merge_size ** 2) image placeholder tokens in
    exact sample image order; wrist/uncalibrated, text, state, and padding tokens get 0.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, S], got shape {tuple(input_ids.shape)}")
    B, S = input_ids.shape
    if len(roles) != B:
        raise ValueError(f"len(roles)={len(roles)} does not match batch size B={B}")
    if camera_ids is not None and len(camera_ids) != B:
        raise ValueError(f"len(camera_ids)={len(camera_ids)} does not match batch size B={B}")
    if merge_size <= 0:
        raise ValueError(f"merge_size must be positive, got {merge_size}")

    grid = image_grid_thw.detach().cpu()
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(f"Expected image_grid_thw shape [N, 3], got {tuple(grid.shape)}")

    expected_total_images = sum(len(r) for r in roles)
    if grid.shape[0] != expected_total_images:
        raise ValueError(
            f"image_grid_thw has {grid.shape[0]} images, but roles specify {expected_total_images}"
        )

    merge_area = int(merge_size) * int(merge_size)
    out = torch.zeros((B, S), dtype=torch.long, device=input_ids.device)
    ids_cpu = input_ids.detach().cpu()

    img_cursor = 0
    for b in range(B):
        sample_roles = roles[b]
        n_imgs = len(sample_roles)
        if camera_ids is not None:
            sample_cids = [int(c) for c in camera_ids[b]]
            if len(sample_cids) != n_imgs:
                raise ValueError(
                    f"Sample {b}: len(camera_ids)={len(sample_cids)} != len(roles)={n_imgs}"
                )
        elif role_to_id is not None:
            sample_cids = [int(role_to_id.get(r, 0)) for r in sample_roles]
        else:
            sample_cids = default_camera_ids_for_roles(sample_roles)

        counts: list[int] = []
        for j in range(n_imgs):
            t, h, w = [int(v) for v in grid[img_cursor + j].tolist()]
            area = t * h * w
            if area <= 0 or area % merge_area != 0:
                raise ValueError(
                    f"Sample {b} image {j}: grid ({t},{h},{w}) not divisible by merge_size^2={merge_area}"
                )
            counts.append(area // merge_area)
        img_cursor += n_imgs

        img_pos = (ids_cpu[b] == int(image_token_id)).nonzero(as_tuple=False).flatten()
        total_expected_tokens = sum(counts)
        if int(img_pos.numel()) != total_expected_tokens:
            raise ValueError(
                f"Sample {b}: found {int(img_pos.numel())} image tokens in input_ids, "
                f"expected {total_expected_tokens} from image_grid_thw counts={counts}"
            )

        offset = 0
        row_ids = torch.zeros((S,), dtype=torch.long)
        for count, cid in zip(counts, sample_cids):
            if cid < 0:
                raise ValueError(f"Sample {b}: negative camera_id={cid}")
            if cid != 0:
                row_ids[img_pos[offset : offset + count]] = cid
            offset += count
        out[b] = row_ids.to(device=input_ids.device)

    return out


def transform(x: torch.Tensor, matrix: torch.Tensor, dim: int = DEFAULT_GEO_DIM) -> torch.Tensor:
    """Apply block-diagonal 4x4 projective transform to the first `dim` channels of `x`.

    Args:
        x: [B, H, S, D] query/key/value/output tensor.
        matrix: [B, S, 4, 4] per-token 4x4 matrices.
        dim: number of leading head channels to transform (positive multiple of 4, <= D).
    """
    b, h, s, d = x.shape
    if not (0 < dim <= d and dim % 4 == 0):
        raise ValueError(f"Invalid PRoPE dim={dim} for head_dim={d}")
    if matrix.shape != (b, s, 4, 4):
        raise ValueError(f"Expected matrix shape {(b, s, 4, 4)}, got {tuple(matrix.shape)}")
    groups = x[..., :dim].reshape(b, h, s, dim // 4, 4)
    y = torch.einsum("bsij,bhsnj->bhsni", matrix.to(dtype=x.dtype, device=x.device), groups)
    if dim == d:
        return y.flatten(-2)
    return torch.cat([y.flatten(-2), x[..., dim:]], dim=-1)


def gather_token_matrices(
    cam_ids: torch.Tensor,
    G_table: torch.Tensor,
    G_inv_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-token [B, S, 4, 4] FP32 matrices from [C, 4, 4] tables (no per-layer inverse)."""
    if G_table.ndim != 3 or G_table.shape[1:] != (4, 4):
        raise ValueError(f"Expected G_table [C, 4, 4], got {tuple(G_table.shape)}")
    if G_inv_table.shape != G_table.shape:
        raise ValueError(f"G_inv_table shape {tuple(G_inv_table.shape)} != G_table {tuple(G_table.shape)}")
    num_cams = G_table.shape[0]
    if int(cam_ids.max().item()) >= num_cams or int(cam_ids.min().item()) < 0:
        raise ValueError(
            f"cam_ids range [{int(cam_ids.min().item())}, {int(cam_ids.max().item())}] "
            f"out of bounds for table size {num_cams}"
        )
    device = cam_ids.device
    g_tbl = G_table.to(device=device, dtype=torch.float32)
    g_inv_tbl = G_inv_table.to(device=device, dtype=torch.float32)
    return g_tbl[cam_ids], g_inv_tbl[cam_ids]


class PropeTableCache:
    """Cache FP32 (G, G_inv) tables keyed by (calibration_id, transform_signature)."""

    def __init__(self) -> None:
        self._cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        eye = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        self._identity_table = (eye, eye.clone())

    def get_identity(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._identity_table

    def get_or_build(
        self,
        key: Any,
        builder: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        val = builder()
        self._cache[key] = val
        return val


def _resolve_example_table(
    example: Mapping[str, Any],
    prope_cfg: Mapping[str, Any],
    cache: PropeTableCache,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "prope_table" in example and example["prope_table"] is not None:
        G, G_inv = example["prope_table"]
        return G.to(dtype=torch.float32), G_inv.to(dtype=torch.float32)

    calib = example.get("prope_calib") or prope_cfg.get("calib")
    transforms = example.get("prope_transforms")
    calib_id = example.get("calibration_id") or prope_cfg.get("calibration_id")
    reference = str(prope_cfg.get("reference", "A"))
    camera_order = example.get("prope_camera_order")

    if calib is not None:
        tx_key = repr(transforms) if transforms is not None else None
        key = (calib_id or id(calib), reference, tuple(camera_order) if camera_order else None, tx_key)
        return cache.get_or_build(
            key,
            lambda: make_table(calib, transforms=transforms, reference=reference, camera_order=camera_order),
        )

    if calib_id in ("synthetic_pinhole_v1", "synthetic_pinhole_lr"):
        return cache.get_or_build(
            ("builtin", "synthetic_pinhole_v1"),
            lambda: make_synthetic_tables(swapped=False),
        )
    if calib_id in ("synthetic_pinhole_v1_swapped", "synthetic_pinhole_rl"):
        return cache.get_or_build(
            ("builtin", "synthetic_pinhole_v1_swapped"),
            lambda: make_synthetic_tables(swapped=True),
        )

    return cache.get_identity()


def prepare_prope_kwargs(
    prope_cfg: Mapping[str, Any] | None,
    input_ids: torch.Tensor,
    image_token_id: int,
    image_grid_thw: torch.Tensor,
    examples: Sequence[Mapping[str, Any]],
    merge_size: int = 2,
    *,
    force_apply: bool = False,
    table_cache: PropeTableCache | None = None,
) -> dict[str, Any]:
    """Assemble per-token PRoPE kwargs shared by Qwen_MMDiT.forward and predict_action.

    Returns `{}` on CPU-side fast bypass when PRoPE is disabled or all camera_ids are 0
    (unless `force_apply=True` or `prope_cfg['force_apply']` is set).
    """
    cfg = parse_prope_config(prope_cfg)
    if not cfg["enabled"]:
        return {}

    should_force = bool(force_apply or cfg.get("force_apply", False))
    roles_batch: list[list[str]] = []
    cam_ids_batch: list[list[int]] = []
    has_non_identity = False

    for idx, ex in enumerate(examples):
        r = ex.get("image_roles")
        if r is None:
            imgs = ex.get("image") or ()
            r = list(LEGACY_3VIEW_ROLES[: len(imgs)])
        else:
            r = list(r)
        roles_batch.append(r)

        cids = ex.get("camera_ids")
        if cids is None:
            cids = default_camera_ids_for_roles(r)
        else:
            cids = [int(c) for c in cids]
        if len(cids) != len(r):
            raise ValueError(
                f"Example {idx}: len(camera_ids)={len(cids)} != len(image_roles)={len(r)}"
            )
        if any(c != 0 for c in cids):
            has_non_identity = True
        if ex.get("prope_force", False):
            should_force = True
        cam_ids_batch.append(cids)

    if not has_non_identity and not should_force:
        return {}

    cam_ids_tok = token_camera_ids(
        input_ids=input_ids,
        image_token_id=image_token_id,
        image_grid_thw=image_grid_thw,
        roles=roles_batch,
        merge_size=merge_size,
        camera_ids=cam_ids_batch,
    )

    cache = table_cache if table_cache is not None else PropeTableCache()
    tables = [_resolve_example_table(ex, cfg, cache) for ex in examples]
    first_table = tables[0]
    if all(t[0] is first_table[0] and t[1] is first_table[1] for t in tables):
        G_tok, G_inv_tok = gather_token_matrices(cam_ids_tok, first_table[0], first_table[1])
    else:
        B, S = cam_ids_tok.shape
        device = cam_ids_tok.device
        G_tok = torch.empty((B, S, 4, 4), dtype=torch.float32, device=device)
        G_inv_tok = torch.empty((B, S, 4, 4), dtype=torch.float32, device=device)
        for b, (G_b, G_inv_b) in enumerate(tables):
            g_b, gi_b = gather_token_matrices(cam_ids_tok[b : b + 1], G_b, G_inv_b)
            G_tok[b] = g_b[0]
            G_inv_tok[b] = gi_b[0]

    return {
        "prope_g": G_tok,
        "prope_g_inv": G_inv_tok,
        "prope_geo_dim": int(cfg["geo_dim"]),
    }


def _prope_qwen3_text_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    **kwargs,
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    prope_g = kwargs.pop("prope_g", None)
    prope_g_inv = kwargs.pop("prope_g_inv", None)
    prope_geo_dim = kwargs.pop("prope_geo_dim", None)

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    if prope_g is not None:
        if prope_g_inv is None:
            raise ValueError("prope_g_inv must be provided whenever prope_g is passed")
        dim = int(prope_geo_dim) if prope_geo_dim is not None else int(getattr(self, "_prope_geo_dim", DEFAULT_GEO_DIM))
        query_states = transform(query_states, prope_g.transpose(-1, -2), dim=dim)
        key_states = transform(key_states, prope_g_inv, dim=dim)
        value_states = transform(value_states, prope_g_inv, dim=dim)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )

    if prope_g is not None:
        dim = int(prope_geo_dim) if prope_geo_dim is not None else int(getattr(self, "_prope_geo_dim", DEFAULT_GEO_DIM))
        attn_output = transform(attn_output.transpose(1, 2), prope_g, dim=dim).transpose(1, 2)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _find_language_layers(model: Any) -> list[Any]:
    # Support Qwen3VLForConditionalGeneration, Qwen3VLModel, Qwen3VLTextModel, or _QWen3_VL_Interface.
    candidates = [
        ("model", "model", "language_model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok and obj is not None:
            return list(obj)
    raise ValueError(f"Could not locate Qwen3-VL language_model.layers on {type(model).__name__}")


def install_prope(model: Any, cfg: Any) -> bool:
    """Install PRoPE adapter onto Qwen3-VL language decoder self-attention layers only.

    Preserves all parameter names, buffers, and checkpoint keys. When disabled, leaves
    attention untouched.
    """
    parsed = parse_prope_config(cfg)
    if not parsed["enabled"]:
        setattr(model, "_prope_enabled", False)
        setattr(model, "_prope_config", parsed)
        return False

    layers = _find_language_layers(model)
    geo_dim = int(parsed["geo_dim"])
    patched = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        head_dim = int(getattr(attn, "head_dim", 0))
        if head_dim > 0 and geo_dim > head_dim:
            raise ValueError(f"PRoPE geo_dim={geo_dim} exceeds attention head_dim={head_dim}")
        attn._prope_enabled = True
        attn._prope_geo_dim = geo_dim
        if not getattr(attn, "_prope_installed", False):
            attn._prope_orig_forward = attn.forward
            attn.forward = MethodType(_prope_qwen3_text_attention_forward, attn)
            attn._prope_installed = True
        patched += 1

    if patched == 0:
        raise ValueError(f"install_prope found 0 language self_attn modules on {type(model).__name__}")

    setattr(model, "_prope_enabled", True)
    setattr(model, "_prope_config", parsed)
    return True
