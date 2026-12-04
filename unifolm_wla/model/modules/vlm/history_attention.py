"""Causal attention for independent camera slots and the global action suffix."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures, apply_rotary_pos_emb_vision, rotate_half,
)

from unifolm_wla.image_history import USER_PREFIX_LENGTH



def independent_attention(q, k, v, scale, *, causal):
    """Keep independently encoded slots invariant to how many slots share a batch."""
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        from flash_attn import flash_attn_func

        return flash_attn_func(
            q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(),
            dropout_p=0.0, softmax_scale=scale, causal=causal, deterministic=True,
        ).transpose(1, 2)
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), dropout_p=0.0,
            is_causal=causal, scale=scale, enable_gqa=q.shape[1] != k.shape[1],
        )


def fixed_image_attention(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
    """Run the same fixed-grid vision kernel for training, serving and backfill."""
    length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(length, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    shape = (-1, 560, self.num_heads, self.head_dim)
    q, k, v = (x.reshape(shape).transpose(1, 2) for x in (q, k, v))
    if self.fixed_image_history and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        # The CUTLASS path keeps the same BF16 reduction for a lone image and a batch.
        y = torch.ops.aten._scaled_dot_product_efficient_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), None, torch.is_grad_enabled(), scale=self.scaling,
        )[0]
    elif self.fixed_image_history:
        y = independent_attention(q, k, v, self.scaling, causal=False)
    else:
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=self.scaling)
    return self.proj(y.transpose(1, 2).reshape(length, self.dim))



def history_vision_forward(self, hidden_states, grid_thw, **kwargs):
    if hidden_states.dtype != torch.float32:
        return self.packed_vision_forward(hidden_states, grid_thw, **kwargs)
    # FP32 GEMM implementations can change their reduction order with image count.
    outputs = [
        self.packed_vision_forward(pixels, grid_thw[i:i + 1], **kwargs)
        for i, pixels in enumerate(hidden_states.split(560))
    ]
    return BaseModelOutputWithDeepstackFeatures(
        last_hidden_state=torch.cat([x.last_hidden_state for x in outputs]),
        pooler_output=torch.cat([x.pooler_output for x in outputs]),
        deepstack_features=[torch.cat(parts) for parts in zip(*(x.deepstack_features for x in outputs), strict=True)],
    )


def image_history_attention_mask(length, slot_length, history_valid, *, query_start=0, token_valid=None):
    history_count = history_valid.shape[1]
    indices = torch.arange(length, device=history_valid.device)
    groups = torch.where(
        indices < USER_PREFIX_LENGTH,
        0,
        ((indices - USER_PREFIX_LENGTH) // slot_length + 1).clamp(max=history_count + 2),
    )
    query_group = groups[query_start:, None]
    query_is_tail = query_group == history_count + 2
    causal = indices[query_start:, None] >= indices
    local_or_tail = (query_group == groups) | query_is_tail
    key_is_history = (groups >= 1) & (groups <= history_count)
    history_visible = history_valid[:, (groups - 1).clamp(0, history_count - 1)]
    mask = (causal & local_or_tail)[None] & (
        ~query_is_tail | ~key_is_history | history_visible[:, None]
    )
    if token_valid is not None:
        mask &= token_valid[:, None].bool()
    return mask[:, None]


def rotate_states(states, cos, sin):
    return states * cos + rotate_half(states) * sin


def camera_slot_attention(q, k, v, cos, sin, scale):
    """Use one RoPE coordinate system for every independent head-camera slot."""
    return independent_attention(rotate_states(q, cos, sin), rotate_states(k, cos, sin), v, scale, causal=True)


def suffix_attention(q, k, v, mask, scale):
    return F.scaled_dot_product_attention(
        q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=mask.contiguous(),
        dropout_p=0.0, scale=scale, enable_gqa=True,
    )


def project_text_qkv(attn, hidden):
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    return (
        attn.q_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2),
        attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2),
        attn.v_proj(hidden).view(shape).transpose(1, 2),
    )


def finish_text_layer(layer, hidden, attended):
    attended = attended.transpose(1, 2).reshape(*hidden.shape[:-1], -1).contiguous()
    hidden = hidden + layer.self_attn.o_proj(attended)
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


def history_text_layer_forward(
    self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None,
    image_history_slot_length=None, image_history_count=None, **kwargs,
):
    if past_key_values is not None or attention_mask.ndim != 4:
        raise ValueError("Full image-history encoding requires its explicit 4D attention mask.")
    start = USER_PREFIX_LENGTH
    slot_length = image_history_slot_length
    tail = start + (image_history_count + 1) * slot_length
    sizes = (start, *((slot_length,) * (image_history_count + 1)), hidden_states.shape[1] - tail)
    parts = tuple(x.contiguous() for x in hidden_states.split(sizes, dim=1))
    projected = [project_text_qkv(self.self_attn, self.input_layernorm(x)) for x in parts]
    cos, sin = position_embeddings
    q, k, v = projected[0]
    prefix = camera_slot_attention(
        q, k, v, cos[:, None, :start], sin[:, None, :start], self.self_attn.scaling,
    )
    # Training and cached inference project each slot at the same GEMM shape.
    # Use the current slot's coordinates for every independent local attention.
    local_cos, local_sin = cos[:, None, tail-slot_length:tail], sin[:, None, tail-slot_length:tail]
    cameras = [
        camera_slot_attention(q, k, v, local_cos, local_sin, self.self_attn.scaling)
        for q, k, v in projected[1:-1]
    ]
    all_k = torch.cat([p[1] for p in projected], dim=2)
    all_v = torch.cat([p[2] for p in projected], dim=2)
    suffix = suffix_attention(
        rotate_states(projected[-1][0], cos[:, None, tail:], sin[:, None, tail:]),
        rotate_states(all_k, cos[:, None], sin[:, None]), all_v, attention_mask[:, :, tail:],
        self.self_attn.scaling,
    )
    return torch.cat([
        finish_text_layer(self, hidden, attended)
        for hidden, attended in zip(parts, (prefix, *cameras, suffix), strict=True)
    ], dim=1)
