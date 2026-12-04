"""Static three-camera inference with Pre-RoPE history and hard-prefix RTC."""
import json
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoProcessor, Qwen3VLModel
from transformers.initialization import no_init_weights

from unifolm_wla.dataloader.full_pipeline import STATE_SLOTS
from unifolm_wla.image_history import CURRENT_IMAGE_ROLES, USER_PREFIX_LENGTH, image_history_offsets
from unifolm_wla.model.modules.action_model.rtc_training import pack_inference_prefix
from unifolm_wla.model.modules.vlm.QWen3 import ROBOT_STATE_TOKEN, pack_image_history_prompt
from unifolm_wla.model.modules.vlm.history_attention import (
    camera_slot_attention, finish_text_layer, fixed_image_attention, image_history_attention_mask,
    project_text_qkv, rotate_states, suffix_attention,
)

from .architecture.action_head import MMDiTFlowmatchingActionHead
from .kernels import image_patches
from .optimizations import cache_conditions, fuse_text


PATCHES_PER_IMAGE = 560
TOKENS_PER_IMAGE = 140
CAMERA_COUNT = len(CURRENT_IMAGE_ROLES)


class Core(nn.Module):
    def __init__(self, source_model, cfg, batch_size=1, dtype=torch.bfloat16):
        super().__init__()
        self.batch_size = batch_size
        self.dtype = dtype
        self.state_frames = 1 + int(cfg.datasets.vla_data.get("history_frames", 0))
        self.history_count = len(image_history_offsets(cfg.datasets.vla_data))
        config = AutoConfig.from_pretrained(cfg.framework.qwenvl.base_vlm, local_files_only=True)
        config._attn_implementation = "sdpa"
        config.text_config._attn_implementation = "sdpa"
        config.vision_config._attn_implementation = "sdpa"
        with no_init_weights():
            self.backbone = Qwen3VLModel(config).to(dtype=dtype)
        self.projector = nn.Module()
        hidden_size = config.text_config.hidden_size
        projector_width = cfg.framework.robot_state_projector.get("projector_hidden_size") or hidden_size
        self.projector.net = nn.Sequential(
            nn.Linear(120, projector_width), nn.SiLU(), nn.Linear(projector_width, hidden_size),
        )
        self.head = MMDiTFlowmatchingActionHead(cfg)
        self.to(device="cuda", dtype=dtype)
        mapped = {}
        for name, value in source_model.state_dict().items():
            if name.startswith("qwen_vl_interface.model.model."):
                mapped["backbone." + name.removeprefix("qwen_vl_interface.model.model.")] = value
            elif name.startswith("qwen_vl_interface.model.robot_state_projector."):
                mapped["projector." + name.removeprefix("qwen_vl_interface.model.robot_state_projector.")] = value
            elif name.startswith("action_model."):
                mapped["head." + name.removeprefix("action_model.")] = value
            else:
                assert name == "qwen_vl_interface.model.lm_head.weight", name
        self.load_state_dict(mapped, strict=True)
        self.eval().requires_grad_(False)
        assert self.head.action_horizon == 50 and self.head.num_inference_timesteps == 4
        for block in self.backbone.visual.blocks:
            block.attn.fixed_image_history = bool(self.history_count)
            block.attn.forward = MethodType(fixed_image_attention, block.attn)
        statistics = json.loads(Path(cfg.datasets.vla_data.statistics_path).read_text())["full_pipeline"]
        for section in ("state", "action"):
            for key in ("offset", "scale"):
                self.register_buffer(f"{section}_{key}", torch.tensor(statistics[section][key], device="cuda"))
        self.register_buffer("state_slots", torch.tensor(STATE_SLOTS, device="cuda"))
        mask = torch.zeros(batch_size, self.state_frames, 60, device="cuda")
        mask[:, :, self.state_slots] = 1
        self.register_buffer("state_mask", mask)
        self.register_buffer("body_ids", torch.ones(batch_size, device="cuda", dtype=torch.long))
        self.register_buffer("action_mask", torch.ones(batch_size, 50, 114, device="cuda"))
        grid = torch.tensor([[1, 20, 28]] * (CAMERA_COUNT * batch_size), device="cuda")
        self.register_buffer("vision_grid", grid)
        visual = self.backbone.visual
        self.register_buffer("vision_positions", visual.fast_pos_embed_interpolate(grid))
        rope = visual.rot_pos_emb(grid)
        rope = torch.cat((rope, rope), -1)
        self.register_buffer("vision_cos", rope.cos())
        self.register_buffer("vision_sin", rope.sin())
        self.register_buffer("vision_lengths", torch.arange(
            0, (len(grid) + 1) * PATCHES_PER_IMAGE, PATCHES_PER_IMAGE, device="cuda", dtype=torch.int32,
        ))
        if not self.history_count:
            fuse_text(self)

    def set_prompt(self, packed):
        device = self.state_offset.device
        ids = packed["input_ids"].to(device)
        position_ids, _ = self.backbone.get_rope_index(
            input_ids=ids, mm_token_type_ids=packed["mm_token_type_ids"].to(device),
            image_grid_thw=packed["image_grid_thw"].to(device),
            attention_mask=packed["attention_mask"].to(device),
        )
        embeddings = self.backbone.get_input_embeddings()(ids)
        cos, sin = self.backbone.language_model.rotary_emb(embeddings, position_ids)
        self.current_suffix_start = packed.get("current_suffix_start", 0)
        start = self.current_suffix_start
        self.ids = ids[:, start:]
        self.image_indices = (self.ids[0] == self.backbone.config.image_token_id).nonzero().flatten()
        self.state_indices = (self.ids[0] == packed["state_token_id"]).nonzero().flatten()
        assert len(self.image_indices) == TOKENS_PER_IMAGE * CAMERA_COUNT
        assert len(self.state_indices) == self.state_frames
        self.text_embeddings = embeddings[:, start:].expand(self.batch_size, -1, -1).contiguous()
        self.text_cos, self.text_sin = cos[:, start:].contiguous(), sin[:, start:].contiguous()
        if self.history_count:
            self.slot_length = packed["image_history_slot_length"]
            layout = (1, 1, self.history_count, self.slot_length, cos.shape[-1])
            self.slot_cos = cos[:, USER_PREFIX_LENGTH:start].reshape(layout).contiguous()
            self.slot_sin = sin[:, USER_PREFIX_LENGTH:start].reshape(layout).contiguous()
            self.prefix_ids = ids[:, :USER_PREFIX_LENGTH]
            self.prefix_cos = cos[:, None, :USER_PREFIX_LENGTH].contiguous()
            self.prefix_sin = sin[:, None, :USER_PREFIX_LENGTH].contiguous()
            layers = len(self.backbone.language_model.layers)
            heads = self.backbone.config.text_config.num_key_value_heads
            dim = self.backbone.language_model.layers[0].self_attn.head_dim
            opts = dict(device=device, dtype=self.dtype)
            shape = (layers, self.batch_size, heads, self.history_count, self.slot_length, dim)
            self.hist_k_prerope = torch.zeros(shape, **opts)
            self.hist_v = torch.zeros_like(self.hist_k_prerope)
            self.hist_slot_valid = torch.zeros((self.batch_size, self.history_count), device=device, dtype=torch.bool)
            self.out_curr_head_k_prerope = torch.empty((layers, self.batch_size, heads, self.slot_length, dim), **opts)
            self.out_curr_head_v = torch.empty_like(self.out_curr_head_k_prerope)
            self.user_prefix_k = torch.empty((layers, 1, heads, USER_PREFIX_LENGTH, dim), **opts)
            self.user_prefix_v = torch.empty_like(self.user_prefix_k)
            self.refresh_user_prefix()
        cache_conditions(self)

    def refresh_user_prefix(self):
        hidden = self.backbone.get_input_embeddings()(self.prefix_ids)
        for i, layer in enumerate(self.backbone.language_model.layers):
            q, k, v = project_text_qkv(layer.self_attn, layer.input_layernorm(hidden))
            self.user_prefix_k[i].copy_(rotate_states(k, self.prefix_cos, self.prefix_sin))
            self.user_prefix_v[i].copy_(v)
            attended = camera_slot_attention(q, k, v, self.prefix_cos, self.prefix_sin, layer.self_attn.scaling)
            hidden = finish_text_layer(layer, hidden, attended)

    def vision(self, pixels):
        if self.history_count and self.dtype == torch.float32:
            results = [self._vision_group(part) for part in pixels.split(PATCHES_PER_IMAGE)]
            return (torch.cat([features for features, _ in results]),
                    [torch.cat(parts) for parts in zip(*(stack for _, stack in results), strict=True)])
        return self._vision_group(pixels)

    def _vision_group(self, pixels):
        visual = self.backbone.visual
        length = pixels.shape[0]
        hidden = visual.patch_embed(pixels.to(self.dtype)) + self.vision_positions[:length]
        features = []
        for i, block in enumerate(visual.blocks):
            hidden = block(
                hidden, cu_seqlens=self.vision_lengths[:length // PATCHES_PER_IMAGE + 1],
                position_embeddings=(self.vision_cos[:length], self.vision_sin[:length]),
            )
            if i in visual.deepstack_visual_indexes:
                features.append(visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(i)](hidden))
        return visual.merger(hidden), features

    def _add_vision(self, hidden, visual, image_indices):
        return hidden.index_add(
            1, image_indices, visual.reshape(self.batch_size, image_indices.numel(), -1).to(hidden.dtype),
        )

    def text(self, images, deepstack, state, history_valid):
        state47 = ((state - self.state_offset) / self.state_scale) * history_valid[:, :, None]
        state60 = state.new_zeros((self.batch_size, self.state_frames, 60)).index_copy(2, self.state_slots, state47)
        state_embedding = self.projector.net(
            torch.cat((state60, self.state_mask * history_valid[:, :, None]), -1).to(self.dtype),
        )
        hidden = self.text_embeddings.index_copy(
            1, self.image_indices, images.reshape(self.batch_size, -1, self.text_embeddings.shape[-1]),
        )
        hidden = hidden.index_copy(1, self.state_indices, state_embedding)
        text = self.backbone.language_model
        if self.history_count:
            hidden = self._history_text(hidden, deepstack)
        else:
            for i, layer in enumerate(text.layers):
                hidden = layer(hidden, attention_mask=None, past_key_values=None,
                               position_embeddings=(self.text_cos, self.text_sin), use_cache=False)
                if i < len(deepstack):
                    hidden = self._add_vision(hidden, deepstack[i], self.image_indices)
        return text.norm(hidden)

    def _history_text(self, hidden, deepstack):
        slot = self.slot_length
        start = self.current_suffix_start
        mask = image_history_attention_mask(
            start + hidden.shape[1], slot, self.hist_slot_valid, query_start=start + slot,
        )
        cos, sin = self.text_cos[:, None], self.text_sin[:, None]
        for i, layer in enumerate(self.backbone.language_model.layers):
            camera_hidden = hidden[:, :slot].contiguous()
            tail_hidden = hidden[:, slot:].contiguous()
            hq, hk, hv = project_text_qkv(layer.self_attn, layer.input_layernorm(camera_hidden))
            tq, tk, tv = project_text_qkv(layer.self_attn, layer.input_layernorm(tail_hidden))
            self.out_curr_head_k_prerope[i].copy_(hk)
            self.out_curr_head_v[i].copy_(hv)
            camera = camera_slot_attention(
                hq, hk, hv, cos[:, :, :slot], sin[:, :, :slot], layer.self_attn.scaling,
            )
            hist_k = rotate_states(self.hist_k_prerope[i], self.slot_cos, self.slot_sin).flatten(2, 3)
            current_k = rotate_states(torch.cat((hk, tk), dim=2), cos, sin)
            suffix_k = torch.cat((
                self.user_prefix_k[i].expand(self.batch_size, -1, -1, -1), hist_k, current_k,
            ), dim=2)
            suffix_v = torch.cat((
                self.user_prefix_v[i].expand(self.batch_size, -1, -1, -1),
                self.hist_v[i].flatten(2, 3), hv, tv,
            ), dim=2)
            suffix = suffix_attention(
                rotate_states(tq, cos[:, :, slot:], sin[:, :, slot:]),
                suffix_k, suffix_v, mask, layer.self_attn.scaling,
            )
            hidden = torch.cat((
                finish_text_layer(layer, camera_hidden, camera), finish_text_layer(layer, tail_hidden, suffix),
            ), dim=1)
            if i < len(deepstack):
                hidden = self._add_vision(hidden, deepstack[i], self.image_indices)
        return hidden

    def encode_head_kv(self, images, deepstack):
        slot = self.slot_length
        image_indices = self.image_indices[:TOKENS_PER_IMAGE]
        hidden = self.text_embeddings[:, :slot].index_copy(
            1, image_indices, images.reshape(self.batch_size, TOKENS_PER_IMAGE, -1),
        )
        cos, sin = self.text_cos[:, None, :slot], self.text_sin[:, None, :slot]
        keys, values = [], []
        for i, layer in enumerate(self.backbone.language_model.layers):
            q, k, v = project_text_qkv(layer.self_attn, layer.input_layernorm(hidden))
            keys.append(k)
            values.append(v)
            if i + 1 < len(self.backbone.language_model.layers):
                attended = camera_slot_attention(q, k, v, cos, sin, layer.self_attn.scaling)
                hidden = finish_text_layer(layer, hidden, attended)
                if i < len(deepstack):
                    hidden = self._add_vision(hidden, deepstack[i], image_indices)
        return torch.stack(keys), torch.stack(values)

    def flow_step(self, actions, context, timestep, prefix_actions, prefix_mask):
        head = self.head
        text_indices = timestep // 250
        action_indices = torch.where(prefix_mask, 4, text_indices[:, None])
        encoded = head.action_encoder(torch.cat((actions, self.action_mask), -1), action_indices * 250)
        encoded = head._add_action_pos_embed(encoded, actions.device)
        encoded = head._add_embodiment_embed(encoded, self.body_ids)
        result = head.model(encoded, encoder_hidden_states=context, action_indices=action_indices, text_indices=text_indices)
        result = head._add_embodiment_embed_dec(result, self.body_ids)
        velocity = head.action_decoder(result)
        return torch.where(prefix_mask[..., None], prefix_actions, actions + .25 * velocity.float())


class Runtime:
    def __init__(self, source_model, cfg, batch_size=1, *, dtype=torch.bfloat16):
        torch.set_num_threads(8)
        self.processor = AutoProcessor.from_pretrained(cfg.framework.qwenvl.base_vlm, local_files_only=True)
        self.processor.tokenizer.padding_side = "right"
        self.batch_size = batch_size
        self.history_offsets = image_history_offsets(cfg.datasets.vla_data)
        self.state_frames = 1 + int(cfg.datasets.vla_data.get("history_frames", 0))
        self.core = Core(source_model, cfg, batch_size, dtype=dtype)
        self.prompt = None
        self.cache_version = 0
        self.images = torch.zeros((batch_size * CAMERA_COUNT, 320, 448, 3), device="cuda", dtype=torch.uint8)
        self.state = torch.zeros((batch_size, self.state_frames, 47), device="cuda")
        self.history_valid = torch.ones((batch_size, self.state_frames), device="cuda")
        self.noise = torch.zeros((batch_size, 50, 114), device="cuda")
        self.rtc_prefix_actions = torch.zeros_like(self.noise)
        self.rtc_prefix_mask = torch.zeros((batch_size, 50), device="cuda", dtype=torch.bool)
        self.timesteps = [torch.full((batch_size,), i * 250, device="cuda") for i in range(4)]
        self.graph = None

    def pack_prompt(self, prompt):
        from PIL import Image

        state_token_id = self.processor.tokenizer.convert_tokens_to_ids(ROBOT_STATE_TOKEN)
        if len(self.history_offsets):
            packed = pack_image_history_prompt(self.processor, [prompt], ["dual_with_legs"], len(self.history_offsets))
        else:
            content = []
            for i, role in enumerate(CURRENT_IMAGE_ROLES):
                content.extend([
                    {"type": "text", "text": ("" if i == 0 else "\n") + role + ": "},
                    {"type": "image", "image": Image.new("RGB", (448, 320))},
                ])
            state_tokens = ROBOT_STATE_TOKEN * self.state_frames
            content.append({
                "type": "text",
                "text": f"\nTask: {prompt}\nState: <|robot_state_implicit_stats|>{state_tokens}\n"
                        "Control Mode: Arms: MOCAP, LOW BODY: MOCAP",
            })
            packed = self.processor.apply_chat_template(
                [[{"role": "user", "content": content}]], tokenize=True, add_generation_prompt=True,
                return_dict=True, processor_kwargs={"padding": True, "return_tensors": "pt"},
            )
        packed["state_token_id"] = state_token_id
        return packed

    def forward(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.core.dtype == torch.bfloat16):
            image_features, deepstack = self.vision(image_patches(self.images))
            self.context = self.text(image_features, deepstack, self.state, self.history_valid)
            actions = torch.where(self.rtc_prefix_mask[..., None], self.rtc_prefix_actions, self.noise)
            for timestep in self.timesteps:
                actions = self.flow_step(actions, self.context, timestep, self.rtc_prefix_actions, self.rtc_prefix_mask)
            return actions

    @torch.inference_mode()
    def prepare(self, prompt, compile_model=True):
        self.graph = None
        self.core.set_prompt(self.pack_prompt(prompt))
        self.prompt = prompt
        self.cache_version += 1
        if compile_model:
            self.vision = torch.compile(self.core.vision, fullgraph=True, mode="max-autotune-no-cudagraphs")
            self.text = torch.compile(self.core.text, fullgraph=True, mode="max-autotune-no-cudagraphs")
            self.flow_step = torch.compile(self.core.flow_step, fullgraph=True, mode="max-autotune-no-cudagraphs")
        else:
            self.vision, self.text, self.flow_step = self.core.vision, self.core.text, self.core.flow_step
        print("PREPARED PROMPT", self.core.ids.shape[-1], "compile", compile_model, flush=True)

    @torch.inference_mode()
    def capture(self):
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

    @torch.inference_mode()
    def encode_head_kv_only(self, head_image):
        if not len(self.history_offsets) or self.prompt is None:
            raise ValueError("Prepare an image-history prompt before encoding a head frame.")
        image = torch.as_tensor(head_image, device=self.images.device).reshape(self.batch_size, 320, 448, 3)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.core.dtype == torch.bfloat16):
            vision, deepstack = self.core.vision(image_patches(image.contiguous()))
            return self.core.encode_head_kv(vision, deepstack)

    @torch.inference_mode()
    def infer(self, images, state, history_valid, seed=None, *, rtc_prefix_actions=None,
              rtc_prefix_lengths=None, noise=None):
        self.images.copy_(torch.as_tensor(images).reshape_as(self.images))
        self.state.copy_(torch.as_tensor(state).reshape_as(self.state))
        if history_valid is None:
            self.history_valid.fill_(1)
        else:
            self.history_valid.copy_(torch.as_tensor(history_valid).reshape_as(self.history_valid))
        if rtc_prefix_actions is None and (rtc_prefix_lengths is None or isinstance(rtc_prefix_lengths, int) and rtc_prefix_lengths == 0):
            self.rtc_prefix_mask.zero_()
        else:
            if rtc_prefix_lengths is None:
                raise ValueError("RTC prefix lengths are required with prefix actions.")
            prefix_actions, prefix_mask = pack_inference_prefix(
                rtc_prefix_actions, rtc_prefix_lengths, self.noise.shape, self.noise.device, self.noise.dtype,
            )
            self.rtc_prefix_actions.copy_(prefix_actions)
            self.rtc_prefix_mask.copy_(prefix_mask)
        if noise is None:
            generator = None if seed is None else torch.Generator(device=self.noise.device).manual_seed(seed)
            noise = torch.randn(self.noise.shape, device=self.noise.device, dtype=self.core.dtype, generator=generator)
        elif noise.shape != self.noise.shape:
            raise ValueError("Initial noise must match the runtime action chunk shape.")
        self.noise.copy_(torch.as_tensor(noise))
        if self.graph is None:
            result = self.forward()
        else:
            self.graph.replay()
            result = self.output
        return result.float().cpu().numpy()

    @torch.inference_mode()
    def refresh(self, source_model):
        """Copy weights and derived caches into the storage read by the graph."""
        source = source_model.state_dict()
        prefixes = {
            "backbone.": "qwen_vl_interface.model.model.",
            "projector.": "qwen_vl_interface.model.robot_state_projector.",
            "head.": "action_model.",
        }
        for name, parameter in self.core.named_parameters():
            prefix = next(p for p in prefixes if name.startswith(p))
            key = prefixes[prefix] + name[len(prefix):]
            if ".self_attn.qkv." in key:
                value = torch.cat([source[key.replace(".qkv.", "." + part + ".")]
                                   for part in ("q_proj", "k_proj", "v_proj")], dim=0)
            elif ".mlp.gate_up." in key:
                value = torch.cat([source[key.replace(".gate_up.", "." + part + ".")]
                                   for part in ("gate_proj", "up_proj")], dim=0)
            else:
                value = source[key]
            parameter.copy_(value)
        core = self.core
        visual = core.backbone.visual
        core.vision_positions.copy_(visual.fast_pos_embed_interpolate(core.vision_grid))
        core.text_embeddings.copy_(core.backbone.get_input_embeddings()(core.ids).expand(self.batch_size, -1, -1))
        if core.history_count:
            core.refresh_user_prefix()
            core.hist_slot_valid.zero_()
        cache_conditions(core, refresh=True)
        self.cache_version += 1
