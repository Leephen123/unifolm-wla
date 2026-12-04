from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb


def project_qkv(attn, hidden):
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    q, k, v = attn.qkv(hidden).split(attn.qkv_sizes, dim=-1)
    return (
        attn.q_norm(q.reshape(shape)).transpose(1, 2),
        attn.k_norm(k.reshape(shape)).transpose(1, 2),
        v.reshape(shape).transpose(1, 2),
    )


def attention(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    q, k, v = project_qkv(self, hidden_states)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    y, _ = sdpa_attention_forward(self, q, k, v, attention_mask, dropout=0., scaling=self.scaling, **kwargs)
    return self.o_proj(y.reshape(*hidden_states.shape[:-1], -1)), None


def mlp(self, x):
    gate, up = self.gate_up(x).chunk(2, dim=-1)
    return self.down_proj(self.act_fn(gate) * up)


def combine(parts):
    has_bias = parts[0].bias is not None
    assert all((p.bias is not None) == has_bias for p in parts)
    layer = nn.Linear(
        parts[0].in_features, sum(p.out_features for p in parts), bias=has_bias,
        device=parts[0].weight.device, dtype=parts[0].weight.dtype,
    )
    layer.weight = nn.Parameter(torch.cat([p.weight for p in parts], dim=0), requires_grad=False)
    if has_bias:
        layer.bias = nn.Parameter(torch.cat([p.bias for p in parts]), requires_grad=False)
    return layer


def fuse_text(core):
    for layer in core.backbone.language_model.layers:
        attn = layer.self_attn
        attn.qkv_sizes = [attn.q_proj.out_features, attn.k_proj.out_features, attn.v_proj.out_features]
        attn.qkv = combine([attn.q_proj, attn.k_proj, attn.v_proj])
        del attn.q_proj, attn.k_proj, attn.v_proj
        attn.forward = MethodType(attention, attn)
        dense = layer.mlp
        dense.gate_up = combine([dense.gate_proj, dense.up_proj])
        del dense.gate_proj, dense.up_proj
        dense.forward = MethodType(mlp, dense)


def block_forward(self, hidden, context, action_indices, text_indices, image_rotary_emb):
    am1, am2 = self.action_mod_cache[action_indices].chunk(2, -1)
    tm1, tm2 = self.txt_mod_cache[text_indices].chunk(2, -1)
    a, ag = self._modulate(self.action_norm1(hidden), am1)
    t, tg = self._modulate(self.txt_norm1(context), tm1)
    ao, to = self.attn(
        hidden_states=a, encoder_hidden_states=t, encoder_hidden_states_mask=None,
        attention_mask=None, image_rotary_emb=image_rotary_emb,
    )
    hidden = hidden + ag * ao
    context = context + tg * to
    a, ag = self._modulate(self.action_norm2(hidden), am2)
    t, tg = self._modulate(self.txt_norm2(context), tm2)
    return context + tg * self.txt_mlp(t), hidden + ag * self.action_mlp(a)


def dit_forward(self, hidden_states, encoder_hidden_states, action_indices, text_indices):
    context = self.txt_in(self.txt_norm(encoder_hidden_states.contiguous()))
    for block in self.transformer_blocks:
        context, hidden_states = block(hidden_states, context, action_indices, text_indices, self.cached_rope)
    # The sampler ignores the velocity of fixed prefix steps. Its suffix
    # shares the step's scalar time in both the eager and optimized heads.
    shift, scale = self.output_mod_cache[text_indices].chunk(2, -1)
    hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
    return self.proj_out_2(hidden_states)


@torch.inference_mode()
def cache_conditions(core, *, refresh=False):
    model = core.head.model

    def update(module, name, value):
        if hasattr(module, name):
            getattr(module, name).copy_(value)
        else:
            module.register_buffer(name, value, persistent=False)

    device = core.ids.device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=core.dtype == torch.bfloat16):
        times = [torch.tensor([i * 250], device=device) for i in range(5)]
        embs = [model.timestep_encoder(t) for t in times]
        for block in model.transformer_blocks:
            update(block, "action_mod_cache", torch.cat([block.action_mod(e) for e in embs]))
            update(block, "txt_mod_cache", torch.cat([block.txt_mod(e) for e in embs[:4]]))
            block.forward = MethodType(block_forward, block)
        update(model, "output_mod_cache", torch.cat([model.proj_out_1(F.silu(e)) for e in embs[:4]]))
        if not refresh:
            model.cached_rope = model.rope(core.ids.shape[1], core.head.action_horizon, device)
            model.forward = MethodType(dit_forward, model)
