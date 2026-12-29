"""Kimi K3.1 TP8 single-token decode with FLA NPU MegaRecurrentKda."""

import torch
import torch_npu
import triton
import triton.language as tl

from sglang.srt.model_executor.forward_context import get_attn_backend


@triton.jit
def _apply_replay(state, slots, u, k, decay, HEADS: tl.constexpr, D: tl.constexpr):
    # State layout [slot, head, V, K]. Invalid graph rows own no state.
    pid = tl.program_id(0)
    slot = tl.load(slots + pid // HEADS)
    if slot >= 0:
        offset = slot * HEADS + pid % HEADS
        i = tl.arange(0, D)
        vec = offset * D + i
        update = tl.load(u + vec)
        key = tl.load(k + vec).to(tl.float32)
        gate = tl.load(decay + vec)
        block = state + offset * D * D + i[:, None] * D + i[None, :]
        prev = tl.load(block)
        tl.store(block, prev * gate[None, :] + update[:, None] * key[None, :])


def apply_replay(state, slots, u, k, decay):
    """Commit exactly one token. The MegaKDA op treats checkpoint_state as read-only."""
    _, heads, dim, _ = state.shape
    _apply_replay[(slots.numel() * heads,)](state, slots, u, k, decay, heads, dim)


def _bf16_weight(proj, rows, cols):
    w = proj.weight.detach()
    if w.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 projection, got {w.dtype}")
    if torch_npu.get_npu_format(w) not in (0, 2):
        w = torch_npu.npu_format_cast(w, 2)
    if w.shape == (cols, rows):
        w = w.t()
    if w.shape != (rows, cols):
        raise ValueError(f"Unexpected projection {w.shape}, expected {(rows, cols)}")
    return w.contiguous()


def _prepare(module, backend, state):
    layer = module.attn
    proj = module.fused_qkv_proj
    w = proj.weight.detach()
    scales = proj.weight_scale_inv.detach()
    if (
        w.dtype != torch.float8_e4m3fn
        or w.shape != (7168, 4608)
        or scales.shape != (112, 4608, 2)
        or state.shape[1:] != (12, 128, 128)
        or state.dtype != torch.float32
        or not state.is_contiguous()
        or layer.bias is not None
        or layer.lower_bound is None
    ):
        raise ValueError(
            f"MegaKDA requires K3.1 TP8 MXFP8 and FP32 SSM, got "
            f"{w.shape} {w.dtype} {scales.shape} {state.shape} {state.dtype}"
        )
    if torch_npu.get_npu_format(w) == 29:
        w = torch_npu.npu_format_cast(w, 2)
    packed = torch_npu.npu_format_cast(w.contiguous().unsqueeze(0), 29)
    shape = (state.size(0), 12, 1, 128)
    return dict(
        qkv_projection_weight=packed,
        qkv_projection_weight_scale=scales.contiguous().unsqueeze(0),
        decay_projection_a_weight=_bf16_weight(module.f_a_proj, 128, 7168),
        decay_projection_b_weight=_bf16_weight(module.f_b_proj, 1536, 128),
        beta_projection_weight=_bf16_weight(module.b_proj, 12, 7168),
        output_gate_projection_weight=_bf16_weight(module.g_proj, 1536, 7168),
        output_norm_weight=module.o_norm.weight.detach().float().contiguous(),
        output_projection_weight=_bf16_weight(module.o_proj, 7168, 1536),
        conv1d_weight=backend._get_conv_weights_t(layer, torch.bfloat16),
        replay_u=torch.empty(shape, dtype=torch.float32, device=w.device),
        replay_k=torch.empty(shape, dtype=torch.float16, device=w.device),
        replay_decay=torch.empty(shape, dtype=torch.float32, device=w.device),
        a_log=layer.A_log.detach().reshape(12).float().contiguous(),
        dt_bias=layer.dt_bias.detach().reshape(12, 128).float().contiguous(),
        scale=128**-0.5,
        lower_bound=float(layer.lower_bound),
        rms_norm_eps=float(module.o_norm.eps),
        use_device_metadata=True,
    )


def mega_kda_decode(module, hidden_states, forward_batch):
    from fla_npu.ops.ascendc import npu_mega_recurrent_kda

    backend = get_attn_backend().linear_attn_backend
    layer = module.attn
    cache = backend.state_layer_cache(layer.layer_id)
    state, conv = cache.temporal, cache.conv[0]
    indices = backend.forward_metadata.mamba_cache_indices
    if hidden_states.shape != (indices.numel(), 7168) or conv.shape[1:] != (3, 4608):
        raise ValueError(
            f"MegaKDA expected BSH decode, got {hidden_states.shape}, {conv.shape}"
        )
    if module._mega_args is None:
        module._mega_args = _prepare(module, backend, state)
    slots = indices.to(torch.int32).contiguous()
    out, _, u, k, decay = npu_mega_recurrent_kda(
        hidden_states=hidden_states.contiguous().unsqueeze(1),
        conv_state=conv,
        checkpoint_state=state,
        state_indices=slots,
        conv_num_accepted_tokens=torch.ones_like(slots),
        **module._mega_args,
    )
    apply_replay(state, slots, u, k, decay)
    backend.track_mamba_state_decode(
        forward_batch, conv, state, indices, layer.layer_id
    )
    return out.squeeze(1)
