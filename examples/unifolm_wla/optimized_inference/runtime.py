"""Compiled current-observation WLA inference with multi-view layout and PRoPE support."""
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoProcessor, Qwen3VLModel
from transformers.initialization import no_init_weights
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

from unifolm_wla.model.modules.vlm.prope import (
    DEFAULT_GEO_DIM,
    LEGACY_3VIEW_ROLES,
    default_camera_ids_for_roles,
    gather_token_matrices,
    parse_prope_config,
    token_camera_ids,
)
from unifolm_wla.model.modules.vlm.root_ray import (
    RootRayResidualEncoder,
    parse_root_ray_config,
)
from .kernels import image_patches
from .optimizations import fuse_text, cache_conditions
from .architecture.action_head import MMDiTFlowmatchingActionHead

STATE_SLOTS = (
    list(range(48, 54)) + list(range(54, 60)) + list(range(32, 35))
    + list(range(0, 7)) + list(range(16, 23)) + list(range(41, 47))
    + list(range(10, 16)) + list(range(26, 32))
)
ROLES = list(LEGACY_3VIEW_ROLES)
PATCHES_PER_VIEW = 560
TOKENS_PER_VIEW = 140


def fixed_vision_attention(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
    n = self.num_views
    total_patches = self.batch_size * n * PATCHES_PER_VIEW
    q, k, v = (
        self.qkv(hidden_states)
        .reshape(total_patches, 3, self.num_heads, self.head_dim)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    q = q.reshape(self.batch_size * n, PATCHES_PER_VIEW, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.reshape(self.batch_size * n, PATCHES_PER_VIEW, self.num_heads, self.head_dim).transpose(1, 2)
    v = v.reshape(self.batch_size * n, PATCHES_PER_VIEW, self.num_heads, self.head_dim).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0, is_causal=False, scale=self.scaling)
    return self.proj(y.transpose(1, 2).reshape(total_patches, self.dim))


class Core(nn.Module):
    def __init__(self, source_model, cfg, batch_size=1, *, roles=None, camera_ids=None, prope_table=None):
        super().__init__()
        self.batch_size = int(batch_size)
        self.state_frames = 1 + int(cfg.datasets.vla_data.get("history_frames", 0))
        self.roles = tuple(roles) if roles is not None else tuple(ROLES)
        self.num_views = len(self.roles)
        self.total_image_tokens = self.num_views * TOKENS_PER_VIEW
        self.camera_ids = (
            [int(c) for c in camera_ids]
            if camera_ids is not None
            else default_camera_ids_for_roles(self.roles)
        )
        if len(self.camera_ids) != self.num_views:
            raise ValueError(f"len(camera_ids)={len(self.camera_ids)} != num_views={self.num_views}")
        self.prope_cfg = parse_prope_config(cfg)
        self.prope_geo_dim = int(self.prope_cfg.get("geo_dim", DEFAULT_GEO_DIM))
        self._prope_table = prope_table
        self.prope_g = None
        self.prope_g_inv = None

        config = AutoConfig.from_pretrained(cfg.framework.qwenvl.base_vlm, local_files_only=True)
        config._attn_implementation = "sdpa"
        config.text_config._attn_implementation = "sdpa"
        config.vision_config._attn_implementation = "sdpa"
        with no_init_weights():
            self.backbone = Qwen3VLModel(config).to(dtype=torch.bfloat16)
        self.projector = nn.Module()
        self.projector.net = nn.Sequential(nn.Linear(120, 2560), nn.SiLU(), nn.Linear(2560, 2560))
        self.root_ray_cfg = parse_root_ray_config(cfg)
        if self.root_ray_cfg["enabled"]:
            self.root_ray_encoder = RootRayResidualEncoder(
                calibration_path=self.root_ray_cfg["calibration_path"],
                vl_hidden_dim=int(config.text_config.hidden_size),
                num_frequencies=self.root_ray_cfg["num_frequencies"],
                hidden_dim=self.root_ray_cfg["hidden_dim"],
                zero_init=self.root_ray_cfg["zero_init"],
                head_role=self.root_ray_cfg["head_role"],
            )
        else:
            self.root_ray_encoder = None
        self.head = MMDiTFlowmatchingActionHead(cfg)
        self.to(device="cuda", dtype=torch.bfloat16)
        weights = source_model.state_dict()
        mapped = {}
        for name, value in weights.items():
            if name.startswith("qwen_vl_interface.model.model."):
                mapped["backbone." + name.removeprefix("qwen_vl_interface.model.model.")] = value
            elif name.startswith("qwen_vl_interface.model.robot_state_projector."):
                mapped["projector." + name.removeprefix("qwen_vl_interface.model.robot_state_projector.")] = value
            elif name.startswith("qwen_vl_interface.model.root_ray_encoder."):
                mapped["root_ray_encoder." + name.removeprefix("qwen_vl_interface.model.root_ray_encoder.")] = value
            elif name.startswith("action_model."):
                mapped["head." + name.removeprefix("action_model.")] = value
            else:
                assert name == "qwen_vl_interface.model.lm_head.weight", name
        self.load_state_dict(mapped, strict=True)
        del mapped, weights
        self.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
        if self.root_ray_encoder is not None:
            self.root_ray_encoder.assert_fp32_geometry_buffers()
        assert self.head.action_horizon == 50 and self.head.num_inference_timesteps == 4
        for block in self.backbone.visual.blocks:
            block.attn.batch_size = self.batch_size
            block.attn.num_views = self.num_views
            block.attn.forward = MethodType(fixed_vision_attention, block.attn)
        statistics = json.loads(Path(cfg.datasets.vla_data.statistics_path).read_text())["full_pipeline"]
        for name, section, key in [
            ("state_offset", "state", "offset"),
            ("state_scale", "state", "scale"),
            ("action_offset", "action", "offset"),
            ("action_scale", "action", "scale"),
        ]:
            self.register_buffer(name, torch.tensor(statistics[section][key], device="cuda", dtype=torch.float32))
        self.register_buffer("state_slots", torch.tensor(STATE_SLOTS, device="cuda"))
        mask = torch.zeros(self.batch_size, self.state_frames, 60, device="cuda")
        mask[:, :, self.state_slots] = 1
        self.register_buffer("state_mask", mask)
        self.register_buffer("body_ids", torch.ones(self.batch_size, device="cuda", dtype=torch.long))
        self.register_buffer("action_mask", torch.ones(self.batch_size, 50, 114, device="cuda"))
        self._init_vision_layout_buffers(self.num_views)
        fuse_text(self)
        for layer in self.backbone.language_model.layers:
            layer.self_attn._prope_geo_dim = self.prope_geo_dim

    def _init_vision_layout_buffers(self, num_views: int):
        self.num_views = int(num_views)
        self.total_image_tokens = self.num_views * TOKENS_PER_VIEW
        for block in self.backbone.visual.blocks:
            block.attn.num_views = self.num_views
        grid = torch.tensor([[1, 20, 28]] * (self.num_views * self.batch_size), device="cuda")
        visual = self.backbone.visual
        self.register_buffer("vision_positions", visual.fast_pos_embed_interpolate(grid))
        rope = visual.rot_pos_emb(grid)
        rope = torch.cat((rope, rope), -1)
        self.register_buffer("vision_cos", rope.cos())
        self.register_buffer("vision_sin", rope.sin())
        self.register_buffer(
            "vision_lengths",
            torch.arange(
                0,
                (self.num_views * self.batch_size + 1) * PATCHES_PER_VIEW,
                PATCHES_PER_VIEW,
                device="cuda",
                dtype=torch.int32,
            ),
        )

    def set_prompt(self, packed, *, roles=None, camera_ids=None, prope_table=None, force_prope=False):
        if roles is not None:
            new_roles = tuple(roles)
            if new_roles != self.roles:
                self.roles = new_roles
                self._init_vision_layout_buffers(len(new_roles))
        if camera_ids is not None:
            self.camera_ids = [int(c) for c in camera_ids]
        elif roles is not None:
            self.camera_ids = default_camera_ids_for_roles(self.roles)
        if len(self.camera_ids) != self.num_views:
            raise ValueError(f"len(camera_ids)={len(self.camera_ids)} != num_views={self.num_views}")
        if prope_table is not None:
            self._prope_table = prope_table

        ids = packed["input_ids"].to("cuda")
        self.ids = ids
        self.image_indices = (ids[0] == self.backbone.config.image_token_id).nonzero().flatten()
        self.state_indices = (ids[0] == packed["state_token_id"]).nonzero().flatten()
        assert len(self.image_indices) == self.total_image_tokens, (
            len(self.image_indices),
            self.total_image_tokens,
        )
        assert len(self.state_indices) == self.state_frames
        self.text_embeddings = self.backbone.get_input_embeddings()(ids).expand(self.batch_size, -1, -1).contiguous()
        position_ids, _ = self.backbone.get_rope_index(
            input_ids=ids,
            mm_token_type_ids=packed["mm_token_type_ids"].to("cuda"),
            image_grid_thw=packed["image_grid_thw"].to("cuda"),
            attention_mask=packed["attention_mask"].to("cuda"),
        )
        self.text_cos, self.text_sin = self.backbone.language_model.rotary_emb(self.text_embeddings, position_ids)

        use_prope = bool(self.prope_cfg.get("enabled", False)) and (
            any(c != 0 for c in self.camera_ids) or bool(force_prope) or bool(self.prope_cfg.get("force_apply", False))
        )
        if use_prope:
            if self._prope_table is None:
                eye = torch.eye(4, dtype=torch.float32).unsqueeze(0)
                g_tbl, g_inv_tbl = eye, eye.clone()
            else:
                g_tbl, g_inv_tbl = self._prope_table
            cam_ids_tok = token_camera_ids(
                input_ids=ids,
                image_token_id=int(self.backbone.config.image_token_id),
                image_grid_thw=packed["image_grid_thw"].to("cuda"),
                roles=[list(self.roles)],
                merge_size=2,
                camera_ids=[list(self.camera_ids)],
            )
            g_single, g_inv_single = gather_token_matrices(cam_ids_tok, g_tbl, g_inv_tbl)
            self.prope_g = g_single.expand(self.batch_size, -1, -1, -1).contiguous()
            self.prope_g_inv = g_inv_single.expand(self.batch_size, -1, -1, -1).contiguous()
        else:
            self.prope_g = None
            self.prope_g_inv = None

        if self.root_ray_encoder is not None:
            head_role = self.root_ray_encoder.head_role
            if head_role not in self.roles:
                raise ValueError(f"Root-Ray head_role {head_role!r} not in active runtime roles {self.roles!r}")
            head_view_idx = self.roles.index(head_role)
            starts = (
                torch.arange(self.batch_size, device="cuda", dtype=torch.long) * self.total_image_tokens
                + head_view_idx * TOKENS_PER_VIEW
            )
            self.register_buffer("root_ray_head_token_starts", starts, persistent=False)
        cache_conditions(self)

    def vision(self, pixels, root_ray_T=None, root_ray_valid=None):
        visual = self.backbone.visual
        hidden = visual.patch_embed(pixels.to(torch.bfloat16)) + self.vision_positions
        features = []
        for i, block in enumerate(visual.blocks):
            hidden = block(
                hidden,
                cu_seqlens=self.vision_lengths,
                position_embeddings=(self.vision_cos, self.vision_sin),
            )
            if i in visual.deepstack_visual_indexes:
                features.append(visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(i)](hidden))
        merged = visual.merger(hidden)
        if self.root_ray_encoder is not None:
            merged = self.root_ray_encoder.inject_merged_features(
                merged, root_ray_T, root_ray_valid, self.root_ray_head_token_starts
            )
        return merged, features

    def text(self, images, deepstack, state, history_valid):
        state47 = ((state - self.state_offset) / self.state_scale) * history_valid[:, :, None]
        state60 = torch.zeros(self.batch_size, self.state_frames, 60, device=state.device).index_copy(
            2, self.state_slots, state47
        )
        state_embedding = self.projector.net(
            torch.cat((state60, self.state_mask * history_valid[:, :, None]), -1).to(torch.bfloat16)
        )
        hidden = self.text_embeddings.index_copy(
            1, self.image_indices, images.reshape(self.batch_size, self.total_image_tokens, -1)
        )
        hidden = hidden.index_copy(1, self.state_indices, state_embedding)
        text = self.backbone.language_model
        prope_kw = (
            {"prope_g": self.prope_g, "prope_g_inv": self.prope_g_inv, "prope_geo_dim": self.prope_geo_dim}
            if self.prope_g is not None
            else {}
        )
        for i, layer in enumerate(text.layers):
            hidden = layer(
                hidden,
                attention_mask=None,
                past_key_values=None,
                position_embeddings=(self.text_cos, self.text_sin),
                use_cache=False,
                **prope_kw,
            )
            if i < len(deepstack):
                hidden = hidden.index_add(
                    1,
                    self.image_indices,
                    deepstack[i].reshape(self.batch_size, self.total_image_tokens, -1).to(hidden.dtype),
                )
        return text.norm(hidden)

    def flow_step(self, actions, context, timestep):
        head = self.head
        encoded = head.action_encoder(torch.cat((actions, self.action_mask), -1), timestep)
        encoded = head._add_action_pos_embed(encoded, actions.device)
        encoded = head._add_embodiment_embed(encoded, self.body_ids)
        result = head.model(encoded, encoder_hidden_states=context, timestep=timestep)
        result = head._add_embodiment_embed_dec(result, self.body_ids)
        velocity = head.action_decoder(result)
        return actions + 0.25 * velocity.float()


class Runtime:
    def __init__(self, source_model, cfg, batch_size=1, *, roles=None, camera_ids=None, prope_table=None):
        torch.set_num_threads(8)
        self.processor = AutoProcessor.from_pretrained(cfg.framework.qwenvl.base_vlm, local_files_only=True)
        self.processor.tokenizer.padding_side = "right"
        self.batch_size = int(batch_size)
        self.state_frames = 1 + int(cfg.datasets.vla_data.get("history_frames", 0))
        self.roles = tuple(roles) if roles is not None else tuple(ROLES)
        self.num_views = len(self.roles)
        self.core = Core(
            source_model,
            cfg,
            self.batch_size,
            roles=self.roles,
            camera_ids=camera_ids,
            prope_table=prope_table,
        )
        self.prompt = None
        self.images = torch.zeros((self.batch_size * self.num_views, 320, 448, 3), device="cuda", dtype=torch.uint8)
        self.state = torch.zeros((self.batch_size, self.state_frames, 47), device="cuda")
        self.history_valid = torch.ones((self.batch_size, self.state_frames), device="cuda")
        self.noise = torch.zeros((self.batch_size, 50, 114), device="cuda")
        self.root_ray_T = torch.eye(3, 4, device="cuda", dtype=torch.float32).unsqueeze(0).repeat(self.batch_size, 1, 1).contiguous()
        self.root_ray_valid = torch.zeros((self.batch_size,), device="cuda", dtype=torch.bool).contiguous()
        self.timesteps = [torch.tensor([i * 250] * self.batch_size, device="cuda") for i in range(4)]
        self.graph = None
        self._captured_layout = None

    @property
    def layout_key(self):
        return (self.roles, tuple(self.core.camera_ids), self.core.prope_g is not None, self.prompt)

    def pack_prompt(self, prompt, *, roles=None):
        from PIL import Image

        active_roles = tuple(roles) if roles is not None else self.roles
        content = []
        for i, role in enumerate(active_roles):
            content.extend(
                [
                    {"type": "text", "text": ("" if i == 0 else "\n") + role + ": "},
                    {"type": "image", "image": Image.new("RGB", (448, 320))},
                ]
            )
        state_tokens = "<|robot_state|>" * self.state_frames
        content.append(
            {
                "type": "text",
                "text": (
                    f"\nTask: {prompt}\nState: <|robot_state_implicit_stats|>{state_tokens}\n"
                    "Control Mode: Arms: MOCAP, LOW BODY: MOCAP"
                ),
            }
        )
        packed = self.processor.apply_chat_template(
            [[{"role": "user", "content": content}]],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            processor_kwargs={"padding": True, "return_tensors": "pt"},
        )
        packed["state_token_id"] = self.processor.tokenizer.convert_tokens_to_ids("<|robot_state|>")
        return packed

    def forward(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.core.root_ray_encoder is not None:
                image_features, deepstack = self.vision(
                    image_patches(self.images), self.root_ray_T, self.root_ray_valid
                )
            else:
                image_features, deepstack = self.vision(image_patches(self.images))
            context = self.text(image_features, deepstack, self.state, self.history_valid)
            actions = self.noise
            for timestep in self.timesteps:
                actions = self.flow_step(actions, context, timestep)
            return actions

    @torch.inference_mode()
    def prepare(self, prompt, compile_model=True, *, roles=None, camera_ids=None, prope_table=None, force_prope=False):
        # Always invalidate any previously captured CUDA Graph when preparing a new prompt or layout.
        self.graph = None
        self._captured_layout = None
        if roles is not None:
            new_roles = tuple(roles)
            if new_roles != self.roles:
                self.roles = new_roles
                self.num_views = len(self.roles)
                self.images = torch.zeros(
                    (self.batch_size * self.num_views, 320, 448, 3), device="cuda", dtype=torch.uint8
                )
        self.core.set_prompt(
            self.pack_prompt(prompt, roles=self.roles),
            roles=self.roles,
            camera_ids=camera_ids,
            prope_table=prope_table,
            force_prope=force_prope,
        )
        self.prompt = prompt
        if compile_model:
            self.vision = torch.compile(self.core.vision, fullgraph=True, mode="max-autotune-no-cudagraphs")
            self.text = torch.compile(self.core.text, fullgraph=True, mode="max-autotune-no-cudagraphs")
            self.flow_step = torch.compile(self.core.flow_step, fullgraph=True, mode="max-autotune-no-cudagraphs")
        else:
            self.vision, self.text, self.flow_step = self.core.vision, self.core.text, self.core.flow_step
        print(
            "PREPARED PROMPT",
            self.core.ids.shape[-1],
            "views",
            self.num_views,
            "prope",
            self.core.prope_g is not None,
            "compile",
            compile_model,
            flush=True,
        )

    @torch.inference_mode()
    def capture(self):
        if self.core.root_ray_encoder is not None:
            self.core.root_ray_encoder.assert_fp32_geometry_buffers()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.output = self.forward()
        self.graph = graph
        self._captured_layout = self.layout_key

    @torch.inference_mode()
    def infer(
        self,
        images,
        state,
        history_valid,
        seed=None,
        initial_noise=None,
        root_ray_T=None,
        root_ray_valid=None,
    ):
        img_t = torch.as_tensor(images, device="cpu").reshape(self.batch_size * self.num_views, 320, 448, 3)
        self.images.copy_(img_t)
        self.state.copy_(torch.as_tensor(state, device="cpu").reshape(self.batch_size, self.state_frames, 47))
        self.history_valid.copy_(torch.as_tensor(history_valid, device="cpu"))
        if self.core.root_ray_encoder is not None:
            if root_ray_T is None or root_ray_valid is None:
                raise ValueError(
                    "Runtime.infer requires explicit root_ray_T and root_ray_valid when framework.root_ray.enabled=True"
                )
            T_cpu = torch.as_tensor(root_ray_T, device="cpu", dtype=torch.float32).reshape(self.batch_size, 3, 4)
            v_cpu = torch.as_tensor(root_ray_valid, device="cpu", dtype=torch.bool).reshape(self.batch_size)
            if not torch.isfinite(T_cpu).all():
                raise ValueError("Non-finite root_ray_T passed to Runtime.infer")
            self.root_ray_T.copy_(T_cpu)
            self.root_ray_valid.copy_(v_cpu)
        if initial_noise is not None:
            self.noise.copy_(torch.as_tensor(initial_noise, device="cuda", dtype=torch.bfloat16))
        else:
            if seed is not None:
                torch.manual_seed(seed)
            self.noise.copy_(torch.randn((self.batch_size, 50, 114), device="cuda", dtype=torch.bfloat16))
        if self.graph is None:
            result = self.forward()
        else:
            if self._captured_layout != self.layout_key:
                raise RuntimeError(
                    f"CUDA Graph layout mismatch: captured={self._captured_layout!r} vs active={self.layout_key!r}. "
                    "Call prepare() and capture() for the new camera layout."
                )
            self.graph.replay()
            result = self.output
        return result.float().cpu().numpy()

    @torch.inference_mode()
    def refresh(self, source_model):
        """Copy live ZeRO-2 replicated weights without replacing captured storage."""
        if self.core.root_ray_encoder is not None:
            src_enc = getattr(getattr(source_model, "qwen_vl_interface", None), "model", None)
            src_enc = getattr(src_enc, "root_ray_encoder", None)
            if src_enc is None or src_enc.calibration_sha256 != self.core.root_ray_encoder.calibration_sha256:
                raise RuntimeError(
                    "Root-Ray calibration_sha256 changed; rebuild Runtime and recapture CUDA Graph."
                )
            self.core.root_ray_encoder.assert_fp32_geometry_buffers()
        source = source_model.state_dict()
        prefixes = {
            "backbone.": "qwen_vl_interface.model.model.",
            "projector.": "qwen_vl_interface.model.robot_state_projector.",
            "root_ray_encoder.": "qwen_vl_interface.model.root_ray_encoder.",
            "head.": "action_model.",
        }
        for name, parameter in self.core.named_parameters():
            prefix = next(p for p in prefixes if name.startswith(p))
            key = prefixes[prefix] + name[len(prefix) :]
            if ".self_attn.qkv." in key:
                value = torch.cat(
                    [source[key.replace(".qkv.", "." + part + ".")] for part in ("q_proj", "k_proj", "v_proj")],
                    dim=0,
                )
            elif ".mlp.gate_up." in key:
                value = torch.cat(
                    [source[key.replace(".gate_up.", "." + part + ".")] for part in ("gate_proj", "up_proj")],
                    dim=0,
                )
            else:
                value = source[key]
            parameter.copy_(value)
        core = self.core
        grid = torch.tensor([[1, 20, 28]] * (self.num_views * self.batch_size), device="cuda")
        core.vision_positions.copy_(core.backbone.visual.fast_pos_embed_interpolate(grid))
        core.text_embeddings.copy_(core.backbone.get_input_embeddings()(core.ids).expand(self.batch_size, -1, -1))
        head = core.head.model
        with torch.autocast("cuda", dtype=torch.bfloat16):
            embs = [head.timestep_encoder(torch.tensor([i * 250], device="cuda")) for i in range(4)]
            for block in head.transformer_blocks:
                block.action_mod_cache.copy_(torch.cat([block.action_mod(e) for e in embs]))
                block.txt_mod_cache.copy_(torch.cat([block.txt_mod(e) for e in embs]))
            head.output_mod_cache.copy_(torch.cat([head.proj_out_1(F.silu(e)) for e in embs]))
