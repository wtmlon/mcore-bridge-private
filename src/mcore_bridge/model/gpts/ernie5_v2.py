# Copyright (c) ModelScope Contributors. All rights reserved.
"""Ernie5V2 (ERNIE lite): hybrid HCA / MLA attention + mHC + split-feature MoE + multimax lm_head.

Ported from paddlerl ``workers/model_megatron/models/mcore/ernie5_v2`` (megatron-core dev @9c5258f10).
The layer layout comes from HF ``compress_ratios``: ``-2`` marks an MLA layer, ``128`` an HCA layer
(megatron-core DSv4 hybrid attention with a ratio-128 compressor). The MTP inner layer is MLA + MoE.

Constraints: training only, TP == 1 (the VHA postmix mixes across heads), ``apply_rope_fusion=False``
(each attention layer applies its own plain RoPE; GPTModel/MTP hand the layers no rotary table).

Context parallelism follows the reference (paddlefleet ``contiguous_allgather``): every rank owns the
contiguous global rows ``[rank * s, (rank + 1) * s)``. HCA layers use megatron-core's DSv4 THD CP path
(boundary-hidden exchange, fixed-capacity compressor input, global compressed KV); latent-MQA layers
keep local queries and gather the 576-wide latent KV (and the indexer's 128-wide K) to the global
sequence, with per-document row masks built from the global ``cu_seqlens``.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from functools import partial
from megatron.core.models.common.embeddings import RotaryEmbedding, apply_rotary_pos_emb
from megatron.core.optimizer import optimizer as mcore_optimizer
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.moe_utils import apply_router_token_dropping
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.multi_latent_attention import MLASelfAttention, MLASelfAttentionSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules, get_num_layers_to_build
from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules, get_transformer_layer_offset
from typing import List, Optional

from mcore_bridge.bridge import GPTBridge
from mcore_bridge.config import ModelConfig
from mcore_bridge.utils import deep_getattr, get_logger

from ..constant import ModelType
from ..gpt_model import GPTModel
from ..register import ModelLoader, ModelMeta, register_model
from .deepseek_v4 import _patch_YarnRotaryEmbedding

logger = get_logger()

# erniebot clips the LM-head multimax params with their own global norm (HybridParallelClipGrad
# [MULTIMAX-CLIP]) and leaves them out of the logged/backbone grad norm. Megatron supports exactly this
# for params tagged with a registered `grad_norm_group`, so register one for multimax.
MULTIMAX_GRAD_NORM_GROUP = 'multimax'
if MULTIMAX_GRAD_NORM_GROUP not in mcore_optimizer.SEPARATE_GRAD_NORM_GROUPS:
    mcore_optimizer.SEPARATE_GRAD_NORM_GROUPS += (MULTIMAX_GRAD_NORM_GROUP, )

try:  # megatron-core dev branch (DSv4 hybrid attention / CSA compressor / mHC)
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import \
        get_dsv4_hybrid_module_spec_for_backend
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import \
        FineGrainedActivationOffloadingInterface as off_interface
    from megatron.core.transformer.enums import LayerType
    from megatron.core.transformer.experimental_attention_variant import csa as _csa
    from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import \
        DSv4HybridSelfAttention
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from megatron.core.transformer.module import mark_keep_in_fp32
    from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer
    _McoreCompressor = _csa.Compressor
    _McoreCSA = _csa.CompressedSparseAttention
except ImportError:
    DSv4HybridSelfAttention = HyperConnectionModule = HyperConnectionTransformerLayer = _McoreCompressor = object
    _McoreCSA = object
    cp_utils = None

try:  # MLA THD core attention kernel (FA4/CuTe flashmask with native learnable sink)
    from flash_mask_cute_op import flashmask_attention as _flashmask_attention
except ImportError:
    _flashmask_attention = None


@dataclass
class Ernie5V2Config(ModelConfig):
    # Per-layer attention type, 'hca' | 'mla' | 'mla_dense'; length num_layers + #MTP (raw HF compress_ratios
    # order). 'mla_dense' (HF mla_dense_layers) is a plain MLA layer regardless of ernie_hybrid_mla_attention.
    ernie_layer_types: Optional[List[str]] = None
    # MLA layer geometry (HF hybrid_mla_*); the global config keeps the HCA geometry.
    ernie_hybrid_mla_dims: Optional[dict] = None
    ernie_vha_rank: int = 16
    norm_topk_prob: bool = True
    # Numeric contracts matched to the rollout engine (sglang / paddlefleet), see paddlerl provider.py.
    ernie_fp32_pool_compress: bool = True
    ernie_fp32_mhc_mix: bool = True
    ernie_attn_out_bf16_contract: bool = True
    ernie_multimax_compute_in_fp32: bool = True
    # mtp_load_weight_only: freeze the MTP head (the inner transformer layer still trains).
    ernie_mtp_freeze_weight_only: bool = False
    ernie_hidden_act: str = 'silu'
    ernie_situ_beta: float = 1.0
    ernie_situ_linear_beta: Optional[float] = None
    ernie_hca_rope_type: str = 'rope'
    ernie_latent_moe_use_norm: bool = False
    ernie_hybrid_mla_attention: str = 'mha'
    # paddlefleet mqa_latent_rope_adjacent_pairing: latent-MQA q_pe/k_pe pair channels (2k, 2k+1)
    # instead of (k, k+half), keeping the MLA checkpoint's channel-to-frequency map.
    ernie_mqa_rope_adjacent_pairing: bool = False
    ernie_dsa_dims: Optional[dict] = None
    ernie_sigmoid_gate_fusion: bool = False
    # ERNIE SD-MTP: the MTP transformer body reuses the last backbone layer's
    # Parameter objects. MTP-only projection/norm heads remain independent.
    ernie_mtp_shared_last_layer: bool = False
    rotary_scaling_factor: float = 1.0
    original_max_position_embeddings: int = 4096
    # erniebot moe_router_bias_update_rate (noaux_tc): bias += rate * sign(mean - count) after every
    # optimizer step, counts summed over the global batch. 0 keeps the checkpoint's bias static.
    ernie_router_bias_update_rate: float = 0.

    def __post_init__(self):
        # swift's CLI args override the parsed HF config, so the fleet semantics are pinned here:
        # zero dropout, the expert-bias update rate from ernie_router_bias_update_rate (default: static
        # checkpoint bias), in-layer unfused RoPE.
        self.hidden_dropout = 0.
        self.attention_dropout = 0.
        self.moe_router_bias_update_rate = self.ernie_router_bias_update_rate
        self.apply_rope_fusion = False
        if (self.dsa_indexer_loss_coeff or 0.) > 0 and getattr(self, 'experimental_attention_variant_loss_scale_func',
                                                               None) is None:
            if not self.dsa_indexer_use_sparse_loss:
                raise ValueError('Ernie5V2 implements the latent-MQA indexer loss only in its sparse form '
                                 '(paddlefleet _forward_sparse); set dsa_indexer_use_sparse_loss=True.')
            # Megatron only installs its DSA scale hook for experimental_attention_variant == 'dsa';
            # the latent-MQA indexer loss reads the same per-microbatch scale.
            self.experimental_attention_variant_loss_scale_func = _ErnieIndexerLoss.set_loss_scale
        if self.ernie_hidden_act == 'situ':
            self.bias_activation_fusion = False
            self.use_te_activation_func = True
        elif self.ernie_hidden_act != 'silu':
            raise ValueError(f'Unsupported Ernie5V2 activation: {self.ernie_hidden_act}')
        if self.ernie_mqa_rope_adjacent_pairing and not (self.ernie_hybrid_mla_attention == 'mqa_dsa'
                                                         and 'mla' in (self.ernie_layer_types or [])):
            # Same check as paddlefleet: without latent-MQA layers the switch would be a silent no-op.
            raise ValueError('mqa_latent_rope_adjacent_pairing requires hybrid_mla_attention="mqa_dsa" '
                             'and at least one compress_ratios entry equal to -2.')
        super().__post_init__()


class ErnieSiTUActivation(nn.Module):
    """SiTU-GLU, including the optional tanh on the up projection, computed in fp32."""

    def __init__(self, config):
        super().__init__()
        self.beta = config.ernie_situ_beta
        self.linear_beta = config.ernie_situ_linear_beta

    def forward(self, x):
        gate, up = x.float().chunk(2, dim=-1)
        gate = self.beta * torch.tanh(gate / self.beta) * torch.sigmoid(gate)
        if self.linear_beta is not None:
            up = self.linear_beta * torch.tanh(up / self.linear_beta)
        return (gate * up).to(x.dtype)


class ErnieRMSNorm(MegatronModule):
    """PaddleFleet norm contract: fp32 statistics, output in the norm weight dtype."""

    def __init__(self, config, hidden_size, eps=1e-6, **kwargs):
        super().__init__(config=config)
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=config.params_dtype, device=torch.cuda.current_device()))

    def forward(self, x):
        x = x.to(self.weight.dtype)
        return _fp32_pool_rmsnorm(x, self.weight, self.eps).to(self.weight.dtype)


def _ernie_linear(x, weight, bias=None):
    out = torch.matmul(x, weight.T.contiguous())
    return out if bias is None else out + bias


class ErnieNativeLinear(nn.Linear):

    def forward(self, x):
        return _ernie_linear(x, self.weight, self.bias)


class ErnieLatentLinear(MegatronModule):
    """Keep the original fp32 latent projection parameters with bf16 matmul under AMP."""

    def __init__(self, config, in_features, out_features):
        super().__init__(config=config)
        self.weight = mark_keep_in_fp32(
            nn.Parameter(
                torch.empty(out_features, in_features, device=torch.cuda.current_device(), dtype=torch.float32)))
        if config.perform_initialization:
            config.init_method(self.weight)

    def forward(self, x):
        return _ernie_linear(x, self.weight.to(x.dtype)), None


class ErnieMoELayer(MoELayer):

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if config.moe_latent_size:
            self.fc1_latent_proj = ErnieLatentLinear(config, config.hidden_size, config.moe_latent_size)
            self.fc2_latent_proj = ErnieLatentLinear(config, config.moe_latent_size, config.hidden_size)
            if config.ernie_latent_moe_use_norm:
                self.latent_norm = ErnieRMSNorm(config, config.moe_latent_size, config.layernorm_epsilon)
                self.fc2_latent_proj.register_forward_pre_hook(self._normalize_latent)

    def _normalize_latent(self, module, inputs):
        return (self.latent_norm(inputs[0]), *inputs[1:])

    def forward(self, hidden_states, *args, **kwargs):
        if self.config.expert_model_parallel_size != 1 or not self.config.moe_grouped_gemm:
            return super().forward(hidden_states, *args, **kwargs)
        # Match the original single-card MoE path: probabilities scale each
        # expert's DOWN-projection output, with bf16 accumulation in expert order.
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1])
        probs, routes = self.router(x)
        shared = self.shared_experts(hidden_states) if self.shared_experts is not None else None
        if self.config.moe_latent_size:
            x, _ = self.fc1_latent_proj(x)
        output = torch.zeros_like(x)
        output_fp32 = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(self.num_local_experts):
            rows = torch.where(routes[:, expert])[0]
            if rows.numel() == 0:
                continue
            fc1 = getattr(self.experts.linear_fc1, f'weight{expert}')
            fc2 = getattr(self.experts.linear_fc2, f'weight{expert}')
            intermediate = _ernie_linear(x[rows], fc1)
            if self.config.ernie_hidden_act == 'situ':
                intermediate = ErnieSiTUActivation(self.config)(intermediate)
            else:
                gate, up = intermediate.chunk(2, dim=-1)
                intermediate = F.silu(gate) * up
            values = _ernie_linear(intermediate, fc2)
            values = (values.float() * probs[rows, expert, None]).to(output.dtype)
            expert_output = torch.zeros_like(output_fp32)
            expert_output.index_copy_(0, rows, values.float())
            output_fp32 = output_fp32 + expert_output
        output = output_fp32.to(output.dtype)
        if self.config.moe_latent_size:
            output, _ = self.fc2_latent_proj(output)
        output = output.reshape(shape)
        if shared is not None:
            output = output + shared
        return output, None


def apply_multimax(logits, ranges, ts, compute_in_fp32: bool = False):
    """Multimax lm_head correction (HF ``multimax="lm_head"``), eager reference:
    ``x + t0*relu(r0-x) + t1*relu(x-r1) + t2*relu(r2-x)^2 + t3*relu(x-r3)^2``."""
    dtype = torch.float32 if compute_in_fp32 else logits.dtype
    x = logits.to(dtype)
    r = ranges.reshape(-1).to(dtype)
    t = ts.reshape(-1).to(dtype)
    out = (
        x + t[0] * torch.relu(r[0] - x) + t[1] * torch.relu(x - r[1]) + t[2] * torch.relu(r[2] - x).square()
        + t[3] * torch.relu(x - r[3]).square())
    return out.to(logits.dtype)


class _ChunkedMultimax(torch.autograd.Function):
    """``apply_multimax`` over row chunks of the full-vocab logits: only the logits are saved, and the
    backward re-runs the eager formula per chunk under autograd, so the logits grad matches the eager
    graph element by element while the ranges/ts grads are accumulated over chunks in FP32."""
    chunk = 512

    @staticmethod
    def forward(ctx, logits, ranges, ts, compute_in_fp32):
        ctx.save_for_backward(logits, ranges, ts)
        ctx.compute_in_fp32 = compute_in_fp32
        rows = logits.reshape(-1, logits.shape[-1])
        out = torch.empty_like(rows)
        for start in range(0, rows.shape[0], _ChunkedMultimax.chunk):
            end = start + _ChunkedMultimax.chunk
            out[start:end] = apply_multimax(rows[start:end], ranges, ts, compute_in_fp32)
        return out.view_as(logits)

    @staticmethod
    def backward(ctx, grad):
        logits, ranges, ts = ctx.saved_tensors
        rows = logits.reshape(-1, logits.shape[-1])
        grad = grad.reshape(rows.shape)
        r = ranges.detach().float().requires_grad_(True)
        t = ts.detach().float().requires_grad_(True)
        grad_x = torch.empty_like(rows)
        grad_r, grad_t = torch.zeros_like(r), torch.zeros_like(t)
        for start in range(0, rows.shape[0], _ChunkedMultimax.chunk):
            end = start + _ChunkedMultimax.chunk
            with torch.enable_grad():
                x = rows[start:end].detach().requires_grad_(True)
                out = apply_multimax(x, r, t, ctx.compute_in_fp32)
                dx, dr, dt = torch.autograd.grad(out, (x, r, t), grad[start:end])
            grad_x[start:end] = dx
            grad_r += dr
            grad_t += dt
        return grad_x.view_as(logits), grad_r.to(ranges.dtype), grad_t.to(ts.dtype), None


def _seed_zero_sink(sink) -> None:
    # sglang's EB5 load check rejects an all-zero sink; a checkpoint load overwrites this noise.
    if sink is not None and bool((sink == 0).all()):
        with torch.no_grad():
            sink.normal_(mean=0.0, std=0.1)


class VHAPostmix(MegatronModule):
    """Cross-head postmix ``out' = (I + V @ U.T) @ out`` on the head axis (HF ``vha_postmix_{U,V}``)."""

    def __init__(self, config, num_heads: int, rank: int):
        super().__init__(config=config)
        self.num_heads = num_heads
        # V = 0 -> identity postmix
        self.U = mark_keep_in_fp32(nn.Parameter(torch.zeros(num_heads, rank, dtype=torch.float32)))
        self.V = mark_keep_in_fp32(nn.Parameter(torch.zeros(num_heads, rank, dtype=torch.float32)))
        if config.perform_initialization:
            # Keep I + V @ U.T equal to I while allowing V to receive a gradient.
            # Initializing both factors to zero permanently blocks both gradients.
            config.init_method(self.U)

    def forward(self, out):
        """out: [..., num_heads, head_dim]."""
        if self.config.ernie_attn_out_bf16_contract:
            # sglang contract: params rounded to the activation dtype, `I + V@U.T` folded, one GEMM.
            dt = out.dtype
            eye = torch.eye(self.num_heads, device=out.device, dtype=dt)
            mix = torch.addmm(eye, self.V.to(dt), self.U.to(dt).T)
            return torch.matmul(mix, out)
        mix = self.V @ self.U.T
        return (out.float() + torch.einsum('...hd,kh->...kd', out.float(), mix)).to(out.dtype)


class AttentionOutputGate(MegatronModule):
    """``out * sigmoid(gate_proj(gate_src))`` before o_proj (HF ``self_attn.gate_proj``)."""

    def __init__(self, config, out_width: int, gate_in: int):
        super().__init__(config=config)
        self.gate_proj = ErnieNativeLinear(
            gate_in, out_width, bias=False, device=torch.cuda.current_device(), dtype=config.params_dtype)
        config.init_method(self.gate_proj.weight)

    def forward(self, out, gate_src):
        """gate_src may have one fewer leading dim than out (THD: out [t, 1, w], gate_src [t, gate_in])."""
        gate_logits = self.gate_proj(gate_src)
        if gate_logits.ndim == out.ndim - 1:
            gate_logits = gate_logits.unsqueeze(-2)
        if getattr(self.config, 'ernie_sigmoid_gate_fusion', False):
            # sglang contract: fp32 sigmoid and multiply, one final rounding.
            return (out.float() * torch.sigmoid(gate_logits.float())).to(out.dtype)
        return out * torch.sigmoid(gate_logits)


def _fp32_pool_rmsnorm(x, weight, eps: float):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


class ErnieCompressor(_McoreCompressor):
    """CSA compressor whose pooling chain (APE -> softmax -> weighted sum -> norm) runs in fp32 with one
    final rounding, matching the paddlefleet r128 kernel (paddlerl patches/mcore_ernie_lite/csa.patch)."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self._fp32_pool = config.ernie_fp32_pool_compress

    def _forward_sbhd(self, x):
        if not self._fp32_pool:
            return super()._forward_sbhd(x)
        sq = x.size(0)
        ratio = self.compress_ratio
        if sq < ratio:
            return None
        with _csa.get_fp8_disabled_context(self.config):
            kv, _ = self.linear_wkv(x)
            score, _ = self.linear_wgate(x)
        n_compressed = sq // ratio
        cutoff = n_compressed * ratio
        kv = kv[:cutoff].view(n_compressed, ratio, kv.shape[1], -1)
        score = score[:cutoff].view(n_compressed, ratio, score.shape[1], -1) + self.ape.view(1, ratio, 1, -1)
        if self.overlap:
            kv = self._overlap_transform(kv, fill_value=0)
            score = self._overlap_transform(score, fill_value=float('-inf'))
        weights = torch.softmax(score, dim=1, dtype=torch.float32)
        kv = (kv.float() * weights).sum(dim=1)
        kv = self.norm(kv.to(x.dtype))
        kv = _csa._apply_rope(
            kv,
            self.head_dim - self.qk_pos_emb_head_dim,
            self.qk_pos_emb_head_dim,
            self.rotary_pos_emb,
            self.config,
            n_compressed,
            ratio=ratio,
            cp_group=self.pg_collection.cp,
        )
        if self.rotate:
            kv = _csa.rotate_activation(kv)
        return kv.to(x.dtype)

    def _forward_thd(self, x, cu_seqlens, max_seqlen_q=None, compressed_group_ids=None, fixed_total_comp=None):
        if not self._fp32_pool:
            return super()._forward_thd(x, cu_seqlens, max_seqlen_q, compressed_group_ids, fixed_total_comp)
        ratio = self.compress_ratio
        device, dtype = x.device, x.dtype
        # CP: ``x`` is already the fixed-capacity group layout of cp_utils.prepare_cp_compressor_input,
        # i.e. rows are ``[g * ratio, (g + 1) * ratio)`` and each group carries its position id.
        pre_grouped = compressed_group_ids is not None
        if pre_grouped:
            cu_seqlens_compressed = None
            total_comp = compressed_group_ids.shape[0]
        else:
            seg_compressed_lens = (cu_seqlens[1:] - cu_seqlens[:-1]) // ratio
            cu_seqlens_compressed = torch.cat([
                torch.zeros(1, dtype=cu_seqlens.dtype, device=device),
                seg_compressed_lens.cumsum(0).to(cu_seqlens.dtype),
            ])
            total_comp = (
                int(fixed_total_comp) if fixed_total_comp is not None else int(cu_seqlens_compressed[-1].item()))
        if total_comp == 0:
            return None, cu_seqlens_compressed

        kv, _ = self.linear_wkv(x)  # (total, 1, coff * head_dim)
        score, _ = self.linear_wgate(x)
        if pre_grouped:
            kv_grouped = kv.reshape(total_comp, ratio, 1, -1)
            score_grouped = score.reshape(total_comp, ratio, 1, -1)
            if self.overlap:
                is_first = compressed_group_ids[:total_comp] == 0
                kv_grouped = self._overlap_transform_thd(kv_grouped, is_first, fill_value=0)
                score_grouped = self._overlap_transform_thd(score_grouped, is_first, fill_value=float('-inf'))
            score_grouped = score_grouped + self.ape.view(1, ratio, 1, -1)
            weights = torch.softmax(score_grouped, dim=1, dtype=torch.float32)
            compressed = (kv_grouped.float() * weights).sum(dim=1)
        else:
            compressed = _csa.maybe_compress_thd_fused(
                kv,
                score,
                self.ape,
                cu_seqlens,
                cu_seqlens_compressed,
                total_comp,
                ratio=ratio,
                head_dim=self.head_dim,
                coff=self.coff,
                enabled=self.use_fused_compressor,
            )
            if compressed is None:
                # (total_comp, ratio) gather index; rows past the true compressed count read row 0 (tail padding).
                row_idx = torch.arange(total_comp, device=device, dtype=cu_seqlens_compressed.dtype)
                batch_ids = _csa.batch_of_row(cu_seqlens_compressed, total_q=total_comp)
                valid_comp = row_idx < cu_seqlens_compressed[-1]
                local_pos = row_idx - cu_seqlens_compressed[batch_ids]
                local_pos = torch.where(valid_comp, local_pos, torch.zeros_like(local_pos))
                base = cu_seqlens[batch_ids].unsqueeze(1) + local_pos.unsqueeze(1) * ratio
                base = torch.where(valid_comp.unsqueeze(1), base, torch.zeros_like(base))
                gather_idx = base + torch.arange(ratio, device=device, dtype=base.dtype).unsqueeze(0)
                kv_grouped = kv[gather_idx]
                score_grouped = score[gather_idx] + self.ape.view(1, ratio, 1, -1)
                if self.overlap:
                    is_first = local_pos == 0
                    kv_grouped = self._overlap_transform_thd(kv_grouped, is_first, fill_value=0)
                    score_grouped = self._overlap_transform_thd(score_grouped, is_first, fill_value=float('-inf'))
                weights = torch.softmax(score_grouped, dim=1, dtype=torch.float32)
                compressed = (kv_grouped.float() * weights).sum(dim=1)
        compressed = self.norm(compressed.to(dtype))
        if pre_grouped:
            # RoPE position of a compressed block is its group id times the ratio (same convention as
            # megatron-core's CP compressor branch).
            position_ids = compressed_group_ids[:total_comp].clamp_min(0) * ratio
            rope = self.rotary_pos_emb(int(max_seqlen_q), packed_seq=True)
            rotary_pos_emb = rope[0] if isinstance(rope, tuple) else rope
            compressed = _csa._apply_unfused_rope(
                compressed,
                torch.index_select(rotary_pos_emb, 0, position_ids.long()),
                self.head_dim - self.qk_pos_emb_head_dim,
                self.qk_pos_emb_head_dim,
                self.config,
                None,
                self.pg_collection.cp,
            )
        else:
            compressed = _csa._apply_rope(
                compressed,
                self.head_dim - self.qk_pos_emb_head_dim,
                self.qk_pos_emb_head_dim,
                self.rotary_pos_emb,
                self.config,
                rotary_seq_len=0,
                ratio=ratio,
                cp_group=self.pg_collection.cp,
                cu_seqlens=cu_seqlens_compressed,
                max_seqlen_rope=(max_seqlen_q // ratio) * ratio if max_seqlen_q is not None else None,
            )
        if self.rotate:
            compressed = _csa.rotate_activation(compressed)
        return compressed.to(dtype), cu_seqlens_compressed


class ErnieCompressedSparseAttention(_McoreCSA):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # HCA (csa_dense_mode, no indexer) always runs Megatron's fused sparse attention -- FlashMLA
        # flash_mla_sparse_fwd forward + cuDNN DSA backward, the same pair as the reference
        # csa_sparse_attn(backend='cudnn') -- on the SBHD, THD and THD-CP paths alike.
        # With no indexer the flag only selects the attention kernel.
        if self.indexer is None:
            self.use_fused_kernels = True


def _fp32_h_post_bda(h_res, original_residual, h_post, x, bias):
    s, b, n, channels = original_residual.shape
    residual = original_residual.float()
    mixed = torch.bmm(h_res.view(s * b, n, n).transpose(1, 2), residual.reshape(s * b, n,
                                                                                channels)).view(s, b, n, channels)
    x_expanded = h_post.unsqueeze(-1) * x.float().unsqueeze(2)
    if bias is not None:
        bias_expanded = h_post.unsqueeze(-1) * bias.float().view(1, 1, 1, channels)
        return (x_expanded + bias_expanded + mixed).to(original_residual.dtype)
    return (x_expanded + mixed).to(original_residual.dtype)


def _ernie_sinkhorn(logits, iterations, eps):
    matrix = logits.softmax(dim=-1) + eps
    matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    return matrix


class ErnieHyperConnectionModule(HyperConnectionModule):
    """mHC with ``ernie_fp32_mhc_mix``: h_pre/h_post/h_res stay fp32 through the mixes, one rounding per
    mix output (sglang mHC contract; paddlerl patches/mcore_ernie_lite/hyper_connection.patch)."""

    def __init__(self, config, layer_number: int):
        super().__init__(config, layer_number)
        self._fp32_mix = config.ernie_fp32_mhc_mix and not config.use_fused_mhc
        if self._fp32_mix:
            self._h_post_bda_op = _fp32_h_post_bda
            self._sinkhorn_op = _ernie_sinkhorn
        # ponytail: apply_h_res (dropout > 0 path) is not fp32-patched; Ernie5V2Config pins dropout to 0.

    def compute_mappings(self, x):
        if not self._fp32_mix:
            return super().compute_mappings(x)
        s, b, _ = x.shape
        # Keep the original eager fp32 operation boundaries, including the
        # projection layout and the two multiplies before adding the bias.
        proj = torch.matmul(x.float(), self.mapping_proj.weight.float().T.contiguous())
        r = 1.0 / (x.float().norm(dim=-1, keepdim=True) / x.shape[-1]**0.5 + self.norm_eps)
        alpha = torch.cat(
            [self.alpha_pre.expand(self.n),
             self.alpha_post.expand(self.n),
             self.alpha_res.expand(self.n * self.n)])
        h = r * proj * alpha + self.bias
        h_pre = h[..., :self.n].sigmoid() + self.compute_h_eps
        h_post = h[..., self.n:2 * self.n].sigmoid() * 2
        h_res = h[..., 2 * self.n:]
        h_res = self._sinkhorn_op(h_res.view(s, b, self.n, self.n), self.sinkhorn_iterations, self.sinkhorn_eps)
        return h_pre, h_post, h_res  # fp32, no cast to the activation dtype

    def aggregate(self, x, h_pre):
        if self._fp32_mix:
            streams = x.view(*x.shape[:-1], self.n, -1)
            return (streams * h_pre.unsqueeze(-1)).sum(dim=-2)
        return super().aggregate(x, h_pre).to(x.dtype)


class ErnieHyperConnectionTransformerLayer(HyperConnectionTransformerLayer):

    def _forward_post_mlp_with_fused_hyper_connection(self, *args, **kwargs):
        output = super()._forward_post_mlp_with_fused_hyper_connection(*args, **kwargs)
        # Mirror the non-fused path: the offload interface keeps `self.tensor` alive, pinning the last
        # micro-batch's recompute graph across the update (~10GB/rank).
        # (paddlerl patches/mcore_ernie_lite/transformer_layer_mhc_norm_manager_leak.patch)
        self.mlp_norm_manager = None
        return output


def _patch_dynamic_compile() -> None:
    """Recompile the CSA/DSv4 ``@torch.compile`` helpers with ``dynamic=True``: packed batches change shape
    every step and the static versions recompile per bucket (paddlerl csa_dynamic_compile.patch)."""
    from megatron.core.transformer.experimental_attention_variant import deepseek_v4_hybrid_attention
    from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
    for module, name in ((deepseek_v4_hybrid_attention, '_q_rms_norm'), (cp_utils, '_build_cp_indexer_layout')):
        fn = getattr(module, name)
        orig = getattr(fn, '_torchdynamo_orig_callable', None)
        if orig is None or getattr(fn, '_ernie_dynamic', False):
            continue
        new_fn = torch.compile(orig, dynamic=True)
        new_fn._ernie_dynamic = True
        setattr(module, name, new_fn)


def _check_attention_inputs(rotary_pos_emb, attention_bias, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin,
                            inference_context, inference_params):
    assert not rotary_pos_emb, 'Ernie5V2 attention applies RoPE in-layer; no rotary table may be passed in.'
    assert attention_bias is None, 'Attention bias is not supported.'
    assert rotary_pos_cos is None and rotary_pos_sin is None and not rotary_pos_cos_sin, 'Flash decoding unsupported.'
    assert inference_context is None and inference_params is None, 'Inference is not supported.'


class ErnieHCAAttention(DSv4HybridSelfAttention):
    """HCA layer (compress_ratio 128): DSv4 hybrid attention with plain RoPE (theta = compress_rope_theta,
    no YaRN) and the Ernie output chain: inverse RoPE -> VHA postmix -> grouped o -> sigmoid gate -> o_proj."""

    def __init__(self, config, submodules, layer_number, **kwargs):
        super().__init__(config=config, submodules=submodules, layer_number=layer_number, **kwargs)
        if self._dsv4_uses_yarn_rope and config.ernie_hca_rope_type == 'rope':
            self.rotary_pos_emb = RotaryEmbedding(
                self.config.qk_pos_emb_head_dim,
                rotary_percent=self.config.rotary_percent,
                rotary_base=self._dsv4_rope_base,
                cp_group=self.pg_collection.cp,
            )
            self._dsv4_uses_yarn_rope = False
            compressor = getattr(self.core_attention, 'compressor', None)
            if compressor is not None:  # captured the YaRN rope at build time
                compressor.rotary_pos_emb = self.rotary_pos_emb
        # mcore-bridge GPTModel deletes per-layer rope for MLA models; Ernie5V2GPTModel restores it from here.
        self._ernie_rope = (self.rotary_pos_emb, )
        _seed_zero_sink(self.core_attention.attn_sink)
        self.vha = VHAPostmix(config, num_heads=self.config.num_attention_heads, rank=config.ernie_vha_rank)
        self.output_gate = AttentionOutputGate(
            config, out_width=self.config.o_groups * self.config.o_lora_rank, gate_in=self.config.q_lora_rank)

    def get_query_key_value_tensors(self,
                                    hidden_states,
                                    key_value_states=None,
                                    position_ids=None,
                                    packed_seq_params=None,
                                    boundary_hidden=None):
        if packed_seq_params is not None:
            return super().get_query_key_value_tensors(
                hidden_states, key_value_states, position_ids, packed_seq_params, boundary_hidden=boundary_hidden)
        q, _ = self.linear_q_down_proj(hidden_states)
        q = self.q_layernorm(q)
        query, _ = self.linear_q_up_proj(q)
        query = query.view(*query.shape[:-1], self.num_attention_heads_per_partition, self.config.v_head_dim)
        # Preserve every bf16 rounding boundary from PaddleFleet's eager query norm.
        query = query * torch.rsqrt(query.square().mean(-1, keepdim=True) + self.config.layernorm_epsilon)
        key, _ = self.linear_kv_proj(hidden_states)
        key = self.kv_layernorm(key).unsqueeze(-2)
        freqs = self.rotary_pos_emb(hidden_states.shape[0])
        if isinstance(freqs, tuple):
            freqs = freqs[0]
        dim = self.config.qk_pos_emb_head_dim

        def rotate(x):
            content, x = x[..., :-dim], x[..., -dim:]
            x = torch.cat([x[..., 0::2], x[..., 1::2]], dim=-1)
            a, b = x.chunk(2, dim=-1)
            x = x * freqs.cos().to(x.dtype) + torch.cat([-b, a], dim=-1) * freqs.sin().to(x.dtype)
            a, b = x.chunk(2, dim=-1)
            return torch.cat([content, torch.stack([a, b], dim=-1).flatten(-2)], dim=-1)

        query, key = rotate(query), rotate(key)
        return query, key, key, q, hidden_states

    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ):
        _check_attention_inputs(rotary_pos_emb, attention_bias, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin,
                                inference_context, inference_params)
        # DSv4 THD CP plumbing: this rank owns the contiguous rows [rank * s, (rank + 1) * s); the
        # compressor needs the left boundary window and the core attention needs its projected KV.
        orig_cp_group = self.pg_collection.cp
        cp_group = orig_cp_group
        if packed_seq_params is not None and packed_seq_params.local_cp_size is not None:
            assert packed_seq_params.cp_group is not None, 'cp_group must be set in dynamic-cp mode'
            cp_group = packed_seq_params.cp_group
        cp_size = cp_group.size()
        qkv_format = packed_seq_params.qkv_format if packed_seq_params is not None else None
        if cp_size > 1 and qkv_format != 'thd':
            raise ValueError('Ernie5V2 HCA with CP requires qkv_format="thd".')
        use_thd_cp = cp_size > 1 and qkv_format == 'thd'
        if use_thd_cp and packed_seq_params.cp_partition_mode != 'contiguous':
            raise ValueError('Ernie5V2 HCA THD CP requires a contiguous CP partition.')
        self.pg_collection.cp = cp_group
        boundary_hidden = None
        if use_thd_cp:
            boundary_hidden = cp_utils.exchange_cp_boundary_hidden(hidden_states, self._dsv4_compress_ratio,
                                                                   self.config.csa_window_size, cp_group)

        qkv = self.get_query_key_value_tensors(
            hidden_states, key_value_states, position_ids, packed_seq_params, boundary_hidden=boundary_hidden)
        if use_thd_cp:
            query, key, value, q_compressed, _, boundary_kv = qkv
        else:
            query, key, value, q_compressed, _ = qkv
            boundary_kv = None
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()

        core_attn_manager = off_interface(self.offload_core_attention and self.training, query, 'core_attn')
        with core_attn_manager as query:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                x=hidden_states,
                qr=q_compressed,
                boundary_hidden=boundary_hidden,
                boundary_kv=boundary_kv)
        forced_released_tensors = [query, key, value]
        if boundary_kv is not None:
            forced_released_tensors.append(boundary_kv)
        core_attn_out = core_attn_manager.group_offload(core_attn_out, forced_released_tensors=forced_released_tensors)

        packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        if packed_seq:
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)  # (t, np, hn) -> (t, 1, np*hn)
        if self.recompute_up_proj:
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        # inverse RoPE on the last qk_pos_emb_head_dim of each head
        seq_len = core_attn_out.size(0)
        pos_dim = self.config.qk_pos_emb_head_dim
        core_attn_out = core_attn_out.view(seq_len, core_attn_out.size(1), self.num_attention_heads_per_partition, -1)
        if packed_seq:
            cu_seqlens_kv = packed_seq_params.cu_seqlens_kv_padded
            if cu_seqlens_kv is None:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
            rope_seqlen = max_seqlen = packed_seq_params.max_seqlen_kv
        else:
            cu_seqlens_kv, rope_seqlen, max_seqlen = None, seq_len, None
        freqs = self.rotary_pos_emb(rope_seqlen, packed_seq=packed_seq)
        if self._dsv4_uses_yarn_rope:
            freqs, _ = freqs
        if use_thd_cp:
            # Each rank's rows are a contiguous global slice, so the inverse rotation must use the
            # global position of every row inside its packed document.
            global_start = cp_group.rank() * core_attn_out.shape[0]
            core_attn_out = cp_utils.apply_thd_cp_local_rope_unfused(
                core_attn_out,
                freqs,
                core_attn_out.size(-1) - pos_dim,
                pos_dim,
                cu_seqlens_kv,
                global_start,
                self.config,
                inverse=True,
            )
        else:
            content_part, rot_part = torch.split(core_attn_out, [core_attn_out.size(-1) - pos_dim, pos_dim], dim=-1)
            rot_part = apply_rotary_pos_emb(
                rot_part.squeeze(1) if packed_seq else rot_part,
                freqs,
                self.config,
                cu_seqlens=cu_seqlens_kv,
                mscale=1.0,  # DSv4 RoPE is a pure rotation
                cp_group=self.pg_collection.cp,
                mla_rotary_interleaved=True,
                inverse=True,
                mla_output_remove_interleaving=True,
                max_seqlen=max_seqlen,
            )
            if packed_seq:
                rot_part = rot_part.unsqueeze(1)
            core_attn_out = torch.cat([content_part, rot_part], dim=-1)

        core_attn_out = self.vha(core_attn_out)
        # grouped output projection
        core_attn_out = core_attn_out.view(seq_len, core_attn_out.size(1), self.o_local_groups, -1)
        wo_a_weight = self.linear_o_group_proj.view(self.o_local_groups, self.config.o_lora_rank, -1)
        core_attn_out = torch.einsum('...gd,grd->...gr', core_attn_out, wo_a_weight)
        core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2], -1)
        core_attn_out = self.output_gate(core_attn_out, gate_src=q_compressed)  # gate source: q_layernorm out

        attn_proj_manager = off_interface(self.offload_attn_proj, core_attn_out, 'attn_proj')
        with attn_proj_manager as core_attn_out:
            output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])
        self.pg_collection.cp = orig_cp_group
        return output, bias


class ErnieMLACoreAttention(DotProductAttention):
    """Local DotProductAttention for the MLA layers (TE flash serves neither head_dim 256 nor a learnable
    sink). Packed THD goes through the flashmask kernel: one dense call, doc-causal mask from cu_seqlens."""

    def __init__(self,
                 config,
                 layer_number,
                 attn_mask_type,
                 attention_type,
                 attention_dropout=None,
                 softmax_scale=None,
                 k_channels=None,
                 v_channels=None,
                 num_splits=None,
                 cp_comm_type=None,
                 pg_collection=None):
        # config.kv_channels is the global HCA head dim (512); the MLA value head is v_channels (256).
        if v_channels is not None and config.kv_channels != v_channels:
            config = copy.copy(config)
            config.kv_channels = v_channels
        super().__init__(
            config=config,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type=attention_type,
            attention_dropout=attention_dropout,
            softmax_scale=softmax_scale,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
        )
        if self.config.softmax_type == 'learnable' and self.softmax_offset is not None:
            # The checkpoint stores the sink in fp32; a bf16 parameter would quantize it on round trip.
            self.softmax_offset = mark_keep_in_fp32(nn.Parameter(self.softmax_offset.detach().float()))
            _seed_zero_sink(self.softmax_offset)

    def forward(self,
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=None,
                attention_bias=None,
                packed_seq_params=None):
        if packed_seq_params is None:
            return super().forward(query, key, value, attention_mask, attn_mask_type, attention_bias, packed_seq_params)
        if _flashmask_attention is None or query.dtype != torch.bfloat16:
            raise RuntimeError('Ernie5V2 THD MLA attention requires bf16 inputs and '
                               '`flash_mask_cute_op.flashmask_attention`.')
        assert self.attn_mask_type == AttnMaskType.causal, f'THD MLA only supports causal, got {self.attn_mask_type}'
        cu = [int(x) for x in packed_seq_params.cu_seqlens_q.tolist()]
        # [t, h, d] (or [t, 1, h, d]) -> [1, t, h, d]
        q4, k4, v4 = (x.unsqueeze(0) if x.dim() == 3 else x.transpose(0, 1) for x in (query, key, value))
        off = self.softmax_offset
        if off is None:
            off = torch.zeros(q4.shape[2], dtype=torch.float32, device=q4.device)
        # kernel contract: sink [H] bf16 (`.to` keeps the fp32 parameter's grad path)
        sink = off.to(torch.bfloat16)
        out = _flashmask_attention(q4, k4, v4, sink, self.softmax_scale, True, False, cu_seqlens=cu)[0]
        return out.transpose(0, 1)  # [t, 1, h, dv]

    def forward_varlen(self, query, key, value, cu_q, cu_k, max_q, max_k):
        """[t_q, h, d] queries vs [t_k, h, d] keys, doc-causal (bottom-right aligned) varlen FA3 + sink."""
        sink = self.softmax_offset
        if sink is None:
            sink = torch.full((query.shape[1], ), float('-inf'), dtype=torch.float32, device=query.device)
        return _ErnieFlashDenseSink.apply(query, key, value, sink, cu_q, cu_k, max_q, max_k, self.softmax_scale)


class _ErnieFlashDenseSink(torch.autograd.Function):
    """Varlen causal FA3 with a learnable per-head sink logit (one extra softmax column with no value).

    forward: ``out = o * (1 - p_sink)``, ``p_sink = sigmoid(sink - lse)``; backward: FA3 backward fed the
    final ``out`` and the sink-inclusive ``lse_full = logaddexp(lse, sink)`` (so dS uses the sink-normalised
    probabilities), plus the analytic ``d_sink = -sum(p_sink * sum_dv(out * dO))``.
    """

    @staticmethod
    def forward(ctx, query, key, value, sink, cu_q, cu_k, max_q, max_k, scale):
        from flash_attn_interface import _flash_attn_forward
        o, lse, *_ = _flash_attn_forward(
            query,
            key,
            value,
            None,
            None,
            None,
            None,
            cu_q,
            cu_k,
            None,
            None,
            None,
            max_q,
            max_k,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1)
        sink_f = sink.float()
        lse_full = torch.logaddexp(lse, sink_f[:, None])  # [h, t_q]
        out = (o.float() * torch.exp(lse - lse_full).t().unsqueeze(-1)).to(o.dtype)
        ctx.save_for_backward(query, key, value, out, lse_full.contiguous(), sink_f, cu_q, cu_k)
        ctx.max_q, ctx.max_k, ctx.scale, ctx.sink_dtype = max_q, max_k, scale, sink.dtype
        return out

    @staticmethod
    def backward(ctx, grad):
        from flash_attn_interface import _flash_attn_backward
        query, key, value, out, lse_full, sink, cu_q, cu_k = ctx.saved_tensors
        grad = grad.contiguous()
        dq, dk, dv = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
        _flash_attn_backward(grad, query, key, value, out, lse_full, cu_q, cu_k, None, None, ctx.max_q, ctx.max_k, dq,
                             dk, dv, ctx.scale, True, -1, -1, 0.0, False, 0)
        delta = (out.float() * grad.float()).sum(-1)  # [t_q, h]
        grad_sink = -(torch.exp(sink[:, None] - lse_full) * delta.t()).sum(-1)
        return dq, dk, dv, grad_sink.to(ctx.sink_dtype), None, None, None, None, None


class ErnieMLAAttention(MLASelfAttention):
    """MLA layer (compress_ratio -2) with per-layer geometry from ``ernie_hybrid_mla_dims`` (the global config
    keeps the HCA geometry), plain RoPE (rope_theta, mscale 1), learnable softmax offset, and the output chain
    attn -> VHA postmix -> sigmoid gate (source: q_a_layernorm out) -> o_proj."""

    def __init__(self, config, submodules, layer_number, **kwargs):
        super().__init__(
            config=self._build_layer_config(config), submodules=submodules, layer_number=layer_number, **kwargs)
        dims = config.ernie_hybrid_mla_dims
        self._ernie_rope = (self.rotary_pos_emb, )
        self.vha = VHAPostmix(self.config, num_heads=dims['num_heads'], rank=config.ernie_vha_rank)
        self.output_gate = AttentionOutputGate(
            self.config, out_width=dims['num_heads'] * dims['v_head_dim'], gate_in=dims['q_lora_rank'])

    @staticmethod
    def _build_layer_config(config):
        dims = config.ernie_hybrid_mla_dims
        cfg = copy.copy(config)
        cfg.q_lora_rank = dims['q_lora_rank']
        cfg.kv_lora_rank = dims['kv_lora_rank']
        cfg.qk_head_dim = dims['qk_nope_head_dim']
        cfg.qk_pos_emb_head_dim = dims['qk_rope_head_dim']
        cfg.v_head_dim = dims['v_head_dim']
        cfg.num_attention_heads = dims['num_heads']
        cfg.num_query_groups = dims['num_heads']  # expanded MLA KV is MHA
        cfg.rope_type = 'rope'
        cfg.rotary_base = dims['rope_theta']
        # mscale 1 -> softmax_scale = 1 / sqrt(qk_nope + qk_rope)
        cfg.rotary_scaling_factor = 1.0
        cfg.mscale = 1.0
        cfg.mscale_all_dim = 0.0
        cfg.softmax_type = 'learnable'  # HF self_attn.core_attention.softmax_offset
        cfg.apply_rope_fusion = False
        return cfg

    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ):
        _check_attention_inputs(rotary_pos_emb, attention_bias, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin,
                                inference_context, inference_params)
        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            return self._forward_thd(hidden_states, packed_seq_params)
        # q_compressed is the q_a_layernorm output (the gate source)
        query, key, value, q_compressed, _ = self.get_query_key_value_tensors(hidden_states, key_value_states,
                                                                              position_ids, packed_seq_params)
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()

        core_attn_manager = off_interface(self.offload_core_attention and self.training, query, 'core_attn')
        with core_attn_manager as query:
            core_attn_out = self._run_core_attention(
                query, key, value, attention_mask, packed_seq_params=packed_seq_params)
        core_attn_out = core_attn_manager.group_offload(core_attn_out, forced_released_tensors=[query, key, value])

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)  # (t, np, hn) -> (t, 1, np*hn)
        if self.recompute_up_proj:
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        s, b = core_attn_out.shape[:2]
        n_heads = self.num_attention_heads_per_partition
        core_attn_out = self.vha(core_attn_out.view(s, b, n_heads, -1)).view(s, b, n_heads * self.config.v_head_dim)
        core_attn_out = self.output_gate(core_attn_out, gate_src=q_compressed)

        attn_proj_manager = off_interface(self.offload_attn_proj, core_attn_out, 'attn_proj')
        with attn_proj_manager as core_attn_out:
            output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])
        return output, bias

    def _forward_thd(self, hidden_states, packed_seq_params):
        """THD path under the contiguous CP layout (reference ``contiguous_allgather``): per-document plain RoPE
        on the adjacent-paired rope dims (paddlefleet ``fused_apply_mla_rope_for_q/kv``: deinterleave, then
        rotate_half), local queries against the CP-gathered K/V, varlen doc-causal FA3 with the sink."""
        cfg = self.config
        s, b = hidden_states.shape[:2]
        assert b == 1, f'THD expects batch 1, got {b}'
        device = hidden_states.device
        cp_group = packed_seq_params.cp_group
        if cp_group is None:
            from megatron.core import parallel_state
            cp_group = parallel_state.get_context_parallel_group()
        cp_size, cp_rank = cp_group.size(), cp_group.rank()
        if cp_size > 1 and packed_seq_params.cp_partition_mode != 'contiguous':
            raise ValueError('Ernie5V2 MLA THD CP requires a contiguous CP partition.')
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        bounds = cu.long()
        global_start = cp_rank * s
        rows = torch.arange(global_start, global_start + s, device=device)
        doc_ids = torch.bucketize(rows, bounds[1:], right=True).clamp_max(bounds.shape[0] - 2)
        positions = (rows - bounds[doc_ids])[:, None].expand(s, b)

        n, dv = self.num_attention_heads_per_partition, cfg.v_head_dim
        nope, rope = cfg.qk_head_dim, cfg.qk_pos_emb_head_dim
        q_compressed, kv_combined = self._qkv_down_projection(hidden_states)
        kv_compressed, k_pe = torch.split(kv_combined, [cfg.kv_lora_rank, rope], dim=-1)
        q_compressed = self.q_layernorm(q_compressed)
        q, _ = self.linear_q_up_proj(q_compressed)
        kv, _ = self.linear_kv_up_proj(self.kv_layernorm(kv_compressed))
        q_nope, q_pe = torch.split(q.view(s, b, n, self.q_head_dim), [nope, rope], dim=-1)
        k_nope, value = torch.split(kv.view(s, b, n, nope + dv), [nope, dv], dim=-1)
        theta = cfg.ernie_hybrid_mla_dims['rope_theta']
        q_pe = _ernie_half_rope(_ernie_deinterleave(q_pe), positions, theta, rope)
        k_pe = _ernie_half_rope(_ernie_deinterleave(k_pe).unsqueeze(-2), positions, theta, rope)
        query = torch.cat([q_nope, q_pe], dim=-1)
        key = torch.cat([k_nope, k_pe.expand(-1, -1, n, -1)], dim=-1)
        value = value.contiguous()
        if cp_size > 1:  # all-gather backward = reduce-scatter
            key = gather_from_sequence_parallel_region(key, group=cp_group)
            value = gather_from_sequence_parallel_region(value, group=cp_group)

        # Varlen segments: each document overlapping the local rows [g0, g1) attends to its own global
        # prefix [doc_start, min(doc_end, g1)); the documents are adjacent, so K/V is one contiguous slice.
        g0, g1 = global_start, global_start + s
        cu_q, cu_k, k_lo = [0], [0], None
        for start, end in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            lo, hi = max(start, g0), min(end, g1)
            if lo >= hi:
                continue
            k_lo = start if k_lo is None else k_lo
            cu_q.append(cu_q[-1] + hi - lo)
            cu_k.append(hi - k_lo)
        assert cu_q[-1] == s, f'cu_seqlens {bounds.tolist()} do not cover the local rows [{g0}, {g1})'
        max_q = max(e - a for a, e in zip(cu_q[:-1], cu_q[1:]))
        max_k = max(e - a for a, e in zip(cu_k[:-1], cu_k[1:]))
        cu_q, cu_k = (torch.tensor(x, dtype=torch.int32, device=device) for x in (cu_q, cu_k))
        out = self.core_attention.forward_varlen(
            query.view(s, n, -1), key[k_lo:g1].flatten(0, 1), value[k_lo:g1].flatten(0, 1), cu_q, cu_k, max_q, max_k)

        out = self.vha(out.view(s, b, n, dv)).view(s, b, n * dv)
        out = self.output_gate(out, gate_src=q_compressed)
        return self.linear_proj(out)


class ErnieSplitFeatureTopKRouter(TopKRouter):
    """Split-feature router: ``score = sigmoid(W x) + sigmoid(W1 x)`` (fp32); noaux_tc selection with the
    expert bias (selection only) -> normalize top-k -> per-expert learnable scale (init 2.5).
    HF: ``block_sparse_moe.gate.{weight, weight_1, routed_scaling_factor_param}``, ``e_score_correction_bias``."""

    def __init__(self, config, **kwargs):
        assert config.moe_router_score_function == 'sigmoid', 'Ernie5V2 routing requires sigmoid scores.'
        assert config.moe_router_num_groups is None, 'Ernie5V2 uses no group-limited routing.'
        # The parent's aux-loss path re-applies the score function on top of the pre-computed scores.
        assert config.moe_aux_loss_coeff == 0., 'Ernie5V2 uses noaux_tc balancing; moe_aux_loss_coeff must be 0.'
        super().__init__(config=config, **kwargs)
        device = torch.cuda.current_device()
        self.weight_1 = mark_keep_in_fp32(
            nn.Parameter(torch.empty(config.num_moe_experts, config.hidden_size, dtype=torch.float32, device=device)))
        if config.perform_initialization:
            config.init_method(self.weight_1)
        self.weight = mark_keep_in_fp32(self.weight)
        self.weight.data = self.weight.data.to(torch.float32)
        self.routed_scaling_factor_param = mark_keep_in_fp32(
            nn.Parameter(
                torch.full((config.num_moe_experts, ),
                           config.moe_router_topk_scaling_factor,
                           dtype=torch.float32,
                           device=device)))
        # finalize_model_grads skips the expert-bias update for frozen routers
        self.frozen_expert_bias = config.moe_router_bias_update_rate == 0.
        if self.expert_bias is not None:
            # Float16Module casts unmarked buffers to bf16 and the bridge copies the checkpoint into
            # ``.data`` before the first forward restores fp32, so the fp32 bias (|b| ~ 10-20 in the
            # released checkpoint) would be rounded by up to ~0.06 and flip the noaux_tc selection.
            mark_keep_in_fp32(self.expert_bias)

    def gating(self, input):
        """Returns the sigmoid-sum *scores* (not logits) consumed by ``routing``."""
        x = input.float()
        return torch.sigmoid(F.linear(x, self.weight)) + torch.sigmoid(F.linear(x, self.weight_1))

    def routing(self, logits, padding_mask=None, input_ids=None, packed_seq_params=None, **kwargs):
        scores = logits.view(-1, self.config.num_moe_experts).float()
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(-1)
        scores = self.apply_z_loss(scores, padding_mask=padding_mask)
        if self.expert_bias is not None:
            # noaux_tc: the bias affects selection only, never the gating value
            _, top_indices = torch.topk(scores + self.expert_bias.float(), k=self.topk, dim=1)
            probs = torch.gather(scores, dim=1, index=top_indices)
        else:
            probs, top_indices = torch.topk(scores, k=self.topk, dim=1)
        if self.config.norm_topk_prob and self.topk > 1:
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20)
        probs = probs * self.routed_scaling_factor_param.float()[top_indices]
        routing_probs = torch.zeros_like(scores).scatter(1, top_indices, probs)
        routing_map = torch.zeros_like(scores, dtype=torch.bool).scatter(1, top_indices, True)
        if not self.frozen_expert_bias:
            # Counts only under grad, so activation recompute does not count a token twice.
            self._apply_expert_bias(routing_map, padding_mask=padding_mask)
        if self.config.moe_expert_capacity_factor is not None:
            routing_probs, routing_map = apply_router_token_dropping(
                routing_probs,
                routing_map,
                router_topk=self.topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                drop_policy=self.config.moe_token_drop_policy,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            )
        return routing_probs, routing_map


def _ernie_half_rope(x, positions, theta, rotary_dim):
    inv = 1.0 / (theta**(torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim))
    angles = positions.float()[..., None] * inv
    angles = torch.cat([angles, angles], dim=-1).unsqueeze(-2)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


def _ernie_deinterleave(x):
    # paddlefleet mqa_latent_rope_adjacent_pairing: gather (0::2 | 1::2) before rotate_half and keep the
    # halved output layout. q and k share the permutation, so q.k is the (2k, 2k+1)-paired rotation.
    return torch.cat([x[..., 0::2], x[..., 1::2]], dim=-1)


class ErnieIndexerLayerNorm(nn.LayerNorm):

    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(),
                            self.eps).to(x.dtype)


class ErnieDSAIndexer(MegatronModule):

    def __init__(self, config):
        super().__init__(config=config)
        dims = config.ernie_dsa_dims
        self.n_heads, self.head_dim = dims['num_heads'], dims['head_dim']
        self.rope_dim = config.ernie_hybrid_mla_dims['qk_rope_head_dim']
        self.wq_b = ErnieNativeLinear(
            config.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            device=torch.cuda.current_device(),
            dtype=config.params_dtype)
        self.wk = ErnieNativeLinear(
            config.hidden_size,
            self.head_dim,
            bias=False,
            device=torch.cuda.current_device(),
            dtype=config.params_dtype)
        self.weights_proj = ErnieNativeLinear(
            config.hidden_size, self.n_heads, bias=False, device=torch.cuda.current_device(), dtype=config.params_dtype)
        self.k_norm = ErnieIndexerLayerNorm(
            self.head_dim, eps=config.layernorm_epsilon, device=torch.cuda.current_device(), dtype=torch.float32)
        for param in self.k_norm.parameters():
            mark_keep_in_fp32(param)
        if config.perform_initialization:
            for module in (self.wq_b, self.wk, self.weights_proj):
                config.init_method(module.weight)

    @staticmethod
    def _hadamard(x):
        dtype, shape = x.dtype, x.shape
        x = x.float()
        width = 1
        while width < shape[-1]:
            y = x.reshape(*shape[:-1], -1, 2, width)
            a, b = y.unbind(-2)
            x = torch.stack([a + b, a - b], dim=-2).reshape(shape)
            width *= 2
        return (x / shape[-1]**0.5).to(dtype)

    def projections(self, hidden, q_latent, positions, k_positions=None, cp_group=None):
        """Query / key / weights of the indexer.

        Under CP ``hidden`` / ``q_latent`` are this rank's query rows, while the key must cover the
        global sequence: the 128-wide projection is all-gathered before ``k_norm`` / RoPE / Hadamard,
        all of which act per token (same contract as paddlefleet's ``forward_before_topk``).
        """
        s, b = hidden.shape[:2]
        q = self.wq_b(q_latent).view(s, b, self.n_heads, self.head_dim)
        k = self.wk(hidden)
        if cp_group is not None and cp_group.size() > 1:
            k = gather_from_sequence_parallel_region(k, group=cp_group)
        k = self.k_norm(k).unsqueeze(-2)
        if k_positions is None:
            k_positions = positions

        def rotate(t, pos):
            return torch.cat([
                _ernie_half_rope(t[..., :self.rope_dim], pos, self.config.rotary_base, self.rope_dim), t[...,
                                                                                                         self.rope_dim:]
            ],
                             dim=-1)

        q, k = self._hadamard(rotate(q, positions)), self._hadamard(rotate(k, k_positions)).squeeze(-2)
        # AMP keeps both scaling operations in BF16 in the original indexer.
        weights = self.weights_proj(hidden) * self.n_heads**-0.5
        weights = weights * self.head_dim**-0.5
        return q, k, weights

    def scores(self, q, k, weights, q_offset=0):
        """``q_offset`` is the global column id of ``q[0]``: the cuDNN kernel masks columns past each
        row's causal limit itself, so a query slice that does not start at column 0 must say where."""
        # MQALatentAttention undoes the indexer's pre-baked scale in BF16;
        # the score kernel applies the same scale after the head reduction.
        weights = weights * self.head_dim**0.5
        if q.is_cuda and q.dtype == torch.bfloat16 and self.head_dim == 128 and self.n_heads in (32, 64):
            from cudnn.deepseek_sparse_attention.indexer_forward import indexer_forward_wrapper
            offsets = None
            if q_offset:
                offsets = torch.full((q.shape[1], ), int(q_offset), dtype=torch.int32, device=q.device)
            return indexer_forward_wrapper(
                q.transpose(0, 1).contiguous(),
                k.transpose(0, 1).unsqueeze(2).contiguous(),
                weights.transpose(0, 1).contiguous(),
                ratio=1,
                sm_scale=self.head_dim**-0.5,
                q_causal_offsets=offsets)['scores']
        scores = torch.einsum('sbhd,tbd->bsht', q.float(), k.float()).relu()
        return (scores * weights.float().permute(1, 0, 2).unsqueeze(-1)).sum(-2) * self.head_dim**-0.5

    def forward(self, hidden, q_latent, positions):
        return self.scores(*self.projections(hidden, q_latent, positions))


class _ErnieFlashMQA(torch.autograd.Function):
    """Absorbed-MQA sparse attention (d_qk 576, d_v 512): FlashMLA forward + cuDNN DSA backward.

    Mirrors paddlefleet ``_MQASparseAttention`` with ``mqa_sparse_attn_backward_backend='cudnn'`` and
    ``dsa_sink_grad_fusion``: the backward gets the sink-inclusive LSE with a neutralised sink (so the
    sink is counted exactly once), and d_sink is the analytic ``-sum(p_sink * sum_dv(out * dO))``.
    """
    backward_chunk = 512  # query-row chunk of the CP indexer scoring in ErnieMQACoreAttention

    @staticmethod
    def forward(ctx, query, kv, sink, indices, scale, value_dim, indexer_topk=0):
        """``indexer_topk > 0`` also returns FlashMLA's per-head LSE over the first ``indexer_topk``
        columns of ``indices`` (no sink, no window) as ``[batch, sq, heads]`` float32."""
        from flash_mla import flash_mla_sparse_fwd
        sq, batch, heads, dim = query.shape
        count = indices.shape[-1]
        offsets = torch.arange(batch, device=indices.device)[:, None, None] * kv.shape[0]
        global_indices = torch.where(indices >= 0, indices + offsets, indices).reshape(batch * sq, count)
        alignment = 128 if torch.cuda.get_device_capability()[0] < 10 else 64
        if count % alignment:
            global_indices = F.pad(global_indices, (0, alignment - count % alignment), value=-1)
        global_indices = global_indices.int().contiguous()
        q_flat = query.permute(1, 0, 2, 3).reshape(batch * sq, heads, dim).contiguous()
        kv_flat = kv.transpose(0, 1).reshape(-1, dim).contiguous()
        sink_f = sink.float().contiguous()
        output, _, lse, *lse_indexer = flash_mla_sparse_fwd(
            q_flat,
            kv_flat.unsqueeze(1),
            global_indices.unsqueeze(1),
            scale,
            d_v=value_dim,
            attn_sink=sink_f,
            indexer_topk=indexer_topk)
        ctx.save_for_backward(q_flat, kv_flat, sink_f, global_indices, output, lse)
        ctx.scale, ctx.shape, ctx.sink_dtype = scale, (sq, batch, kv.shape[0]), sink.dtype
        output = output.view(batch, sq, heads, value_dim).permute(1, 0, 2, 3).contiguous()
        if not indexer_topk:
            return output
        lse_indexer = lse_indexer[0].view(batch, sq, heads)
        ctx.mark_non_differentiable(lse_indexer)
        return output, lse_indexer

    @staticmethod
    def backward(ctx, grad, *_):
        from cudnn import DSA
        q_flat, kv_flat, sink, global_indices, output, lse = ctx.saved_tensors
        sq, batch, skv = ctx.shape
        heads, value_dim = output.shape[1:]
        dout = grad.permute(1, 0, 2, 3).reshape(batch * sq, heads, value_dim).contiguous()
        lse_full = torch.logaddexp(lse, sink[None])
        result = DSA.sparse_attention_backward_wrapper(
            q_flat,
            kv_flat,
            output,
            dout,
            lse_full.contiguous(),
            torch.full_like(sink, -1e30),
            global_indices,
            softmax_scale=ctx.scale)
        grad_q = result['dq'].view(batch, sq, heads, -1).permute(1, 0, 2, 3)
        grad_kv = result['dkv'].view(batch, skv, -1).transpose(0, 1)
        delta = (output.float() * dout.float()).sum(-1)
        grad_sink = -(torch.exp(sink[None] - lse_full) * delta).sum(0)
        return grad_q, grad_kv, grad_sink.to(ctx.sink_dtype), None, None, None, None


class _ErnieIndexerLoss(torch.autograd.Function):
    """Identity on the attention output that adds the sparse indexer KL gradient on backward.

    Mirrors paddlefleet ``TileLangCSAIndexerLossAutoScaler`` with the cuDNN backend: the KL target and
    the indexer softmax over the selected top-k slots are fixed in the forward, and the backward runs
    cuDNN ``indexer_backward_wrapper`` with ``grad_scale = coeff / valid_rows`` (the global row count,
    so CP ranks sum to the row's gradient). The pipeline schedule's per-microbatch scale (``cp /
    num_microbatches`` without per-token loss) reaches the kernel as ``grad_loss``.
    """
    loss_scale = None

    @staticmethod
    def set_loss_scale(scale):
        _ErnieIndexerLoss.loss_scale = scale

    @staticmethod
    def forward(ctx, output, index_q, weights, index_k, target, probs, topk_indices, loss_coeff):
        ctx.save_for_backward(index_q.detach(), weights.detach(), index_k.detach(), target, probs, topk_indices)
        ctx.loss_coeff = loss_coeff
        return output

    @staticmethod
    def backward(ctx, grad_output):
        from cudnn.deepseek_sparse_attention.indexer_backward import indexer_backward_wrapper
        index_q, weights, index_k, target, probs, topk_indices = ctx.saved_tensors
        scale = _ErnieIndexerLoss.loss_scale
        if scale is None:
            scale = torch.ones((), dtype=torch.float32, device=index_q.device)
        else:
            scale = torch.as_tensor(scale, dtype=torch.float32, device=index_q.device).reshape(())
        index_k_bf = index_k.to(torch.bfloat16).contiguous()
        result = indexer_backward_wrapper(
            index_q.to(torch.bfloat16).contiguous(),
            weights.to(torch.bfloat16).contiguous(),
            index_k_bf,
            target.clone(),  # consumed in place
            probs.clone(),
            topk_indices,
            grad_loss=scale,
            sm_scale=index_q.shape[-1]**-0.5,
            loss_coeff=ctx.loss_coeff,
            block_I=128,
            # Pre-zeroed fp32 buffer: the kernel only accumulates dK with fp32 atomics.
            d_index_k=torch.zeros(index_k_bf.shape, dtype=torch.float32, device=index_k.device))
        return (grad_output, result['d_index_q'].to(index_q.dtype), result['d_weights'].to(weights.dtype),
                result['d_index_k'].to(index_k.dtype), None, None, None, None)


class ErnieMQACoreAttention(MegatronModule):

    def __init__(self, config):
        super().__init__(config=config)
        self.softmax_offset = nn.Parameter(
            torch.zeros(config.num_attention_heads, device=torch.cuda.current_device(), dtype=config.params_dtype))
        self.indexer = ErnieDSAIndexer(config)
        # Indexer-loss tracker slot (1-indexed); set by ErnieMQAAttention. None skips the logging.
        self.loss_layer_number = None

    def forward(self, query, key, hidden, q_latent, positions, attention_mask=None):
        dims = self.config.ernie_hybrid_mla_dims
        length, batch = query.shape[:2]
        rows = torch.arange(length, device=query.device)
        index_logits = self.indexer(hidden, q_latent, positions)
        remote = rows[None, :] <= rows[:, None] - self.config.csa_window_size
        if attention_mask is not None:
            remote = remote[None] & ~attention_mask[:, 0]
        index_logits = index_logits.masked_fill(~remote, float('-inf'))
        budget = self.config.ernie_dsa_dims['topk']
        chosen = torch.topk(index_logits, min(budget, length), dim=-1).indices
        valid = torch.isfinite(torch.gather(index_logits, -1, chosen))
        chosen = torch.where(valid, chosen, -1)
        if chosen.shape[-1] < budget:
            chosen = F.pad(chosen, (0, budget - chosen.shape[-1]), value=-1)
        window_size = self.config.csa_window_size
        window_start = torch.clamp(rows - window_size + 1, min=0)
        window = window_start[:, None] + torch.arange(window_size, device=query.device)[None]
        window = torch.where(window <= rows[:, None], window, -1).expand(batch, -1, -1)
        indices = torch.cat([chosen, window], dim=-1).int()
        scale = (dims['qk_nope_head_dim'] + dims['qk_rope_head_dim'])**-0.5
        return _ErnieFlashMQA.apply(query, key, self.softmax_offset, indices, scale, dims['kv_lora_rank'], 0)

    def forward_cp(self, query, key, hidden, q_latent, positions, k_positions, cu_seqlens, cp_group, global_start):
        """THD / context-parallel path: local queries against the globally gathered latent KV.

        Same candidate set as the single-rank path (all causal columns of the query's document,
        minus the last ``csa_window_size`` which are force-selected as the local window), but every
        column id is a row of the global sequence. Scores are built in query-row chunks so the
        ``[rows, s_global]`` map never materializes at once.
        """
        dims = self.config.ernie_hybrid_mla_dims
        device = query.device
        l_local = query.shape[0]
        s_global = key.shape[0]
        budget = self.config.ernie_dsa_dims['topk']
        window_size = self.config.csa_window_size
        bounds = cu_seqlens.long()
        rows = torch.arange(global_start, global_start + l_local, device=device)
        cols = torch.arange(s_global, device=device)
        doc_ids = torch.bucketize(rows, bounds[1:], right=True).clamp_max(bounds.shape[0] - 2)
        doc_start = bounds[doc_ids]
        coeff = self.config.dsa_indexer_loss_coeff or 0.
        # paddlefleet _forward_sparse: the KL loss runs on the grad-enabled pass only (the recompute
        # under full recompute), and the indexer sees detached activations, so its gradient reaches
        # the indexer parameters alone.
        need_loss = (
            self.training and coeff > 0 and torch.is_grad_enabled() and self.config.dsa_indexer_use_sparse_loss)
        if need_loss:
            hidden, q_latent = hidden.detach(), q_latent.detach()
        q_idx, k_idx, w_idx = self.indexer.projections(
            hidden, q_latent, positions, k_positions=k_positions, cp_group=cp_group)
        chunk = _ErnieFlashMQA.backward_chunk
        chosen, chosen_scores = [], []
        for start in range(0, l_local, chunk):
            end = min(start + chunk, l_local)
            logits = self.indexer.scores(q_idx[start:end], k_idx, w_idx[start:end], q_offset=global_start + start)
            remote = (cols[None, :] <= rows[start:end, None] - window_size) & (
                cols[None, :] >= doc_start[start:end, None])
            logits = logits.masked_fill(~remote.unsqueeze(0), float('-inf'))
            picked_scores, picked = torch.topk(logits, min(budget, s_global), dim=-1)
            valid = torch.isfinite(picked_scores)
            picked = torch.where(valid, picked, -1)
            if picked.shape[-1] < budget:
                picked = F.pad(picked, (0, budget - picked.shape[-1]), value=-1)
                picked_scores = F.pad(picked_scores, (0, budget - picked_scores.shape[-1]), value=float('-inf'))
            chosen.append(picked)
            if need_loss:
                chosen_scores.append(picked_scores)
        chosen = torch.cat(chosen, dim=1)
        window_start = torch.clamp(rows - window_size + 1, min=0).maximum(doc_start)
        window = window_start[:, None] + torch.arange(window_size, device=device)[None]
        window = torch.where(window <= rows[:, None], window, -1)[None].expand(chosen.shape[0], -1, -1)
        indices = torch.cat([chosen, window], dim=-1).int()
        scale = (dims['qk_nope_head_dim'] + dims['qk_rope_head_dim'])**-0.5
        if not need_loss:
            return _ErnieFlashMQA.apply(query, key, self.softmax_offset, indices, scale, dims['kv_lora_rank'], 0)
        # ``[top-k, window]`` order: FlashMLA's lse_indexer covers exactly the first ``budget`` columns.
        out, lse_indexer = _ErnieFlashMQA.apply(query, key, self.softmax_offset, indices, scale, dims['kv_lora_rank'],
                                                budget)
        return self._indexer_loss(out, query, key, lse_indexer, chosen, torch.cat(chosen_scores, dim=1), q_idx, k_idx,
                                  w_idx, scale, s_global, cp_group, coeff)

    def _indexer_loss(self, out, query, key, lse_indexer, chosen, chosen_scores, q_idx, k_idx, w_idx, scale, s_global,
                      cp_group, coeff):
        """paddlefleet ``_forward_sparse`` loss tail (cuDNN target): KL(target || indexer softmax) over
        the selected top-k slots, summed per row and divided by the global row count."""
        from cudnn.deepseek_sparse_attention.score_recompute import sparse_attn_score_recompute_wrapper
        batch, l_local = chosen.shape[:2]
        topk_indices = chosen.int().contiguous()
        eps = 1e-10
        with torch.no_grad():
            valid = topk_indices >= 0
            probs = torch.softmax(torch.where(valid, chosen_scores.float(), -1e30), dim=-1)
            probs = torch.where(valid, probs, 0.)
            target = sparse_attn_score_recompute_wrapper(
                query.detach().permute(1, 0, 2, 3).contiguous(),
                key.detach().transpose(0, 1).contiguous(),
                lse_indexer.float().contiguous(), topk_indices, scale)['target']
            target = torch.where(valid, target, 0.)
            target = target / target.sum(-1, keepdim=True).clamp(min=eps)
            kl = target * (torch.log(target + eps) - torch.log(probs + eps))
            # Every row is valid (no padding inside a packed row), so the global row count is
            # batch * s_global; erniebot's pad-token mask is all ones on the same data.
            valid_rows = float(batch * s_global)
            loss = kl.sum() / valid_rows * coeff
        from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossLoggingHelper
        num_layers = self.config.num_layers + (self.config.mtp_num_layers or 0)
        DSAIndexerLossLoggingHelper.save_loss_to_tracker(loss, self.loss_layer_number, num_layers, avg_group=cp_group)
        # The cuDNN backward applies ``loss_coeff / (B * Sq_local)``; rescale it to the global rows.
        loss_coeff = coeff * batch * l_local / valid_rows
        weights = w_idx * self.indexer.head_dim**0.5
        return _ErnieIndexerLoss.apply(out, q_idx.transpose(0, 1), weights.transpose(0, 1), k_idx.transpose(0, 1),
                                       target, probs, topk_indices, loss_coeff)

    def _unfused_reference(self, query, key, hidden, q_latent, positions, attention_mask=None):
        logits = torch.einsum('sbhd,tbd->bhst', query.float(), key.float())
        dims = self.config.ernie_hybrid_mla_dims
        logits = logits / (dims['qk_nope_head_dim'] + dims['qk_rope_head_dim'])**0.5
        length = query.shape[0]
        causal = torch.arange(length, device=query.device)
        allowed = causal[None, :] <= causal[:, None]
        index_logits = self.indexer(hidden, q_latent, positions)
        index_logits = index_logits.masked_fill(~allowed, float('-inf'))
        count = min(self.config.ernie_dsa_dims['topk'], length)
        chosen = torch.topk(index_logits, count, dim=-1).indices
        selected = torch.zeros_like(index_logits, dtype=torch.bool).scatter(-1, chosen, True)
        window = causal[:, None] - causal[None, :] < self.config.csa_window_size
        selected = (selected | window) & allowed
        logits = logits.masked_fill(~selected[:, None], float('-inf'))
        if attention_mask is not None:
            logits = logits.masked_fill(attention_mask, float('-inf'))
        sink = self.softmax_offset.float()[None, :, None, None].expand(logits.shape[0], -1, length, 1)
        probs = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1].to(query.dtype)
        value = key[..., :dims['kv_lora_rank']]
        return torch.einsum('bhst,tbd->sbhd', probs, value)


class ErnieMQAAttention(MegatronModule):
    """ERNIE-5.5 latent MQA: absorb K before attention and de-absorb V afterwards."""

    def __init__(self, config, submodules, layer_number, **kwargs):
        config = ErnieMLAAttention._build_layer_config(config)
        super().__init__(config=config)
        self.layer_number = layer_number
        self.dims = dims = config.ernie_hybrid_mla_dims
        self.num_attention_heads_per_partition = dims['num_heads']
        device = torch.cuda.current_device()

        def linear(a, b):
            module = ErnieNativeLinear(a, b, bias=False, device=device, dtype=config.params_dtype)
            if config.perform_initialization:
                config.init_method(module.weight)
            return module

        self.linear_q_down_proj = linear(config.hidden_size, dims['q_lora_rank'])
        self.linear_q_up_proj = linear(dims['q_lora_rank'], dims['num_heads'] *
                                       (dims['qk_nope_head_dim'] + dims['qk_rope_head_dim']))
        self.linear_kv_down_proj = linear(config.hidden_size, dims['kv_lora_rank'] + dims['qk_rope_head_dim'])
        self.q_layernorm = ErnieRMSNorm(config, dims['q_lora_rank'], config.layernorm_epsilon)
        self.kv_layernorm = ErnieRMSNorm(config, dims['kv_lora_rank'], config.layernorm_epsilon)
        self.k_b_proj = nn.Parameter(
            torch.empty(
                dims['num_heads'] * dims['kv_lora_rank'],
                dims['qk_nope_head_dim'],
                device=device,
                dtype=config.params_dtype))
        self.v_b_proj = nn.Parameter(
            torch.empty(
                dims['num_heads'] * dims['v_head_dim'], dims['kv_lora_rank'], device=device, dtype=config.params_dtype))
        if config.perform_initialization:
            config.init_method(self.k_b_proj)
            config.init_method(self.v_b_proj)
        self.core_attention = ErnieMQACoreAttention(config)
        # The MTP inner layer is numbered 1 inside its own block; give its indexer loss the slot after
        # the decoder (paddlefleet logs it as layer num_hidden_layers + 1).
        self.core_attention.loss_layer_number = config.num_layers + 1 if kwargs.get('is_mtp_layer') else layer_number
        self.vha = VHAPostmix(config, dims['num_heads'], config.ernie_vha_rank)
        self.output_gate = AttentionOutputGate(config, dims['num_heads'] * dims['v_head_dim'], dims['q_lora_rank'])
        self.linear_proj = linear(dims['num_heads'] * dims['v_head_dim'], config.hidden_size)
        self.rotary_pos_emb = None
        self._ernie_rope = (None, )

    def forward(self, hidden_states, attention_mask, packed_seq_params=None, position_ids=None, **kwargs):
        if packed_seq_params is not None:
            return self._forward_thd(hidden_states, packed_seq_params)
        dims = self.dims
        s, b = hidden_states.shape[:2]
        positions = torch.arange(s, device=hidden_states.device)[:, None].expand(s, b)
        q_latent = self.q_layernorm(self.linear_q_down_proj(hidden_states))
        q = self.linear_q_up_proj(q_latent).view(s, b, dims['num_heads'], -1)
        q_nope, q_pe = q.split([dims['qk_nope_head_dim'], dims['qk_rope_head_dim']], dim=-1)
        kv, k_pe = self.linear_kv_down_proj(hidden_states).split([dims['kv_lora_rank'], dims['qk_rope_head_dim']],
                                                                 dim=-1)
        kv = self.kv_layernorm(kv)
        if self.config.ernie_mqa_rope_adjacent_pairing:
            q_pe, k_pe = _ernie_deinterleave(q_pe), _ernie_deinterleave(k_pe)
        q_pe = _ernie_half_rope(q_pe, positions, dims['rope_theta'], dims['qk_rope_head_dim'])
        k_pe = _ernie_half_rope(k_pe.unsqueeze(-2), positions, dims['rope_theta'], dims['qk_rope_head_dim'])
        from .ernie_grouped_matmul import ernie_grouped_matmul
        q_nope = ernie_grouped_matmul(
            q_nope, self.k_b_proj.view(dims['num_heads'], dims['kv_lora_rank'], dims['qk_nope_head_dim']))
        query, key = torch.cat([q_nope, q_pe], -1), torch.cat([kv, k_pe.squeeze(-2)], -1)
        out = self.core_attention(query, key, hidden_states, q_latent, positions, attention_mask)
        out = ernie_grouped_matmul(out, self.v_b_proj.view(dims['num_heads'], dims['v_head_dim'], dims['kv_lora_rank']))
        out = self.vha(out).flatten(-2)
        out = self.output_gate(out, q_latent)
        return self.linear_proj(out), None

    def _forward_thd(self, hidden_states, packed_seq_params):
        """THD path: per-document positions, global latent KV under CP, local output rows."""
        dims = self.dims
        device = hidden_states.device
        cp_group = packed_seq_params.cp_group
        if cp_group is None:
            from megatron.core import parallel_state
            cp_group = parallel_state.get_context_parallel_group()
        cp_size, cp_rank = cp_group.size(), cp_group.rank()
        if cp_size > 1 and packed_seq_params.cp_partition_mode != 'contiguous':
            raise ValueError('Ernie5V2 latent MQA THD CP requires a contiguous CP partition.')
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        bounds = cu.long()
        s, b = hidden_states.shape[:2]
        global_start = cp_rank * s
        rows = torch.arange(global_start, global_start + s, device=device)
        n_docs = bounds.shape[0] - 1
        doc_ids = torch.bucketize(rows, bounds[1:], right=True).clamp_max(n_docs - 1)
        positions = (rows - bounds[doc_ids])[:, None].expand(s, b)
        q_latent = self.q_layernorm(self.linear_q_down_proj(hidden_states))
        q = self.linear_q_up_proj(q_latent).view(s, b, dims['num_heads'], -1)
        q_nope, q_pe = q.split([dims['qk_nope_head_dim'], dims['qk_rope_head_dim']], dim=-1)
        kv, k_pe = self.linear_kv_down_proj(hidden_states).split([dims['kv_lora_rank'], dims['qk_rope_head_dim']],
                                                                 dim=-1)
        kv = self.kv_layernorm(kv)
        if self.config.ernie_mqa_rope_adjacent_pairing:
            q_pe, k_pe = _ernie_deinterleave(q_pe), _ernie_deinterleave(k_pe)
        q_pe = _ernie_half_rope(q_pe, positions, dims['rope_theta'], dims['qk_rope_head_dim'])
        k_pe = _ernie_half_rope(k_pe.unsqueeze(-2), positions, dims['rope_theta'], dims['qk_rope_head_dim'])
        from .ernie_grouped_matmul import ernie_grouped_matmul
        q_nope = ernie_grouped_matmul(
            q_nope, self.k_b_proj.view(dims['num_heads'], dims['kv_lora_rank'], dims['qk_nope_head_dim']))
        query, key = torch.cat([q_nope, q_pe], -1), torch.cat([kv, k_pe.squeeze(-2)], -1)
        if cp_size > 1:
            # Gather the post-RoPE 576-wide latent KV (all-gather backward = reduce-scatter).
            key = gather_from_sequence_parallel_region(key, group=cp_group)
        g_rows = torch.arange(key.shape[0], device=device)
        g_doc = torch.bucketize(g_rows, bounds[1:], right=True).clamp_max(n_docs - 1)
        valid = (g_rows >= bounds[g_doc]) & (g_rows < bounds[g_doc + 1])
        g_positions = torch.where(valid, g_rows - bounds[g_doc], torch.zeros_like(g_rows))
        g_positions = g_positions[:, None].expand(key.shape[0], b)
        out = self.core_attention.forward_cp(query, key, hidden_states, q_latent, positions, g_positions, cu, cp_group,
                                             global_start)
        out = ernie_grouped_matmul(out, self.v_b_proj.view(dims['num_heads'], dims['v_head_dim'], dims['kv_lora_rank']))
        out = self.vha(out).flatten(-2)
        out = self.output_gate(out, q_latent)
        return self.linear_proj(out), None


def _get_backend(config):
    # Linear modules come from the TE backend (TELinear / TEColumnParallelLinear / TERowParallelLinear);
    # only the norm and the activation follow the ERNIE contract.
    from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider

    class ErnieSpecProvider(TESpecProvider):

        def layer_norm(self, rms_norm=False, for_qk=False, **kwargs):
            if rms_norm:
                return ErnieRMSNorm
            return super().layer_norm(rms_norm=rms_norm, for_qk=for_qk, **kwargs)

        def activation_func(self):
            if config.ernie_hidden_act == 'situ':
                return ErnieSiTUActivation
            return super().activation_func()

    return ErnieSpecProvider()


def _build_shared_experts(*, config, pg_collection, gate: bool = False, submodules, name=None):
    # Ernie5V2's shared expert is not gated (moe_shared_expert_gate stays False).
    return SharedExpertMLP(config=config, submodules=submodules, gate=gate, pg_collection=pg_collection, name=name)


def get_ernie5v2_layer_spec(config, attention_type: str, is_moe: bool) -> ModuleSpec:
    """TransformerLayer spec of one Ernie5V2 layer slot (attention_type: 'hca' | 'mla' | 'mla_dense')."""
    backend = _get_backend(config)
    qk_norm = backend.layer_norm(rms_norm=True, for_qk=True)
    if attention_type == 'hca':
        attention = get_dsv4_hybrid_module_spec_for_backend(config, backend)
        attention.module = ErnieHCAAttention
        attention.submodules.core_attention.module = ErnieCompressedSparseAttention
        core_attention = attention.submodules.core_attention.submodules
        core_attention.indexer = None  # csa_dense_mode, index_topk=-1
        core_attention.compressor.module = ErnieCompressor
    elif attention_type in ('mla', 'mla_dense'):
        # 'mla_dense' (HF mla_dense_layers): plain MLA (mha) attention even when the MLA layers are latent MQA
        is_mqa = attention_type == 'mla' and config.ernie_hybrid_mla_attention == 'mqa_dsa'
        attention = ModuleSpec(
            module=ErnieMQAAttention if is_mqa else ErnieMLAAttention,
            params={'attn_mask_type': AttnMaskType.causal},
            submodules=MLASelfAttentionSubmodules(
                linear_q_down_proj=backend.linear(),
                linear_q_up_proj=backend.column_parallel_linear(),
                linear_kv_down_proj=backend.linear(),
                linear_kv_up_proj=backend.column_parallel_linear(),
                linear_q_proj=None,
                core_attention=ModuleSpec(module=ErnieMLACoreAttention, params={}),
                linear_proj=backend.row_parallel_linear(),
                q_layernorm=qk_norm,
                kv_layernorm=qk_norm,
            ),
            metainfo={'fuse_input_layernorm': False},
        )
    else:
        raise ValueError(f'Unknown Ernie5V2 attention layer type: {attention_type!r}')

    if is_moe:
        mlp = partial(
            ErnieMoELayer,
            submodules=MoESubmodules(
                experts=backend.grouped_mlp_modules(bool(config.moe_grouped_gemm)),
                shared_experts=partial(
                    _build_shared_experts,
                    submodules=MLPSubmodules(
                        linear_fc1=backend.column_parallel_linear(),
                        linear_fc2=backend.row_parallel_linear(),
                        activation_func=backend.activation_func(),
                    )),
                router=ErnieSplitFeatureTopKRouter,
            ))
    else:  # dense layers (first_k_dense_replace); fc1 never fuses the pre-MLP layernorm
        mlp = partial(
            MLP.as_mlp_submodule,
            submodules=MLPSubmodules(
                linear_fc1=backend.column_parallel_linear(),
                linear_fc2=backend.row_parallel_linear(),
                activation_func=backend.activation_func(),
            ))
    return ModuleSpec(
        module=ErnieHyperConnectionTransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=backend.layer_norm(rms_norm=True, for_qk=False),
            self_attention=attention,
            self_attn_bda=get_bias_dropout_add,
            self_attention_hyper_connection=ErnieHyperConnectionModule,
            pre_mlp_layernorm=backend.layer_norm(rms_norm=True, for_qk=False),
            mlp=mlp,
            mlp_bda=get_bias_dropout_add,
            mlp_hyper_connection=ErnieHyperConnectionModule,
        ),
    )


def get_ernie5v2_decoder_block_spec(config, vp_stage: Optional[int] = None) -> TransformerBlockSubmodules:
    if config.pipeline_model_parallel_layout is not None:
        layer_ids = config.pipeline_model_parallel_layout.get_layer_id_list(
            layer_type=LayerType.decoder, vp_stage=vp_stage)
    else:
        offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
        num_layers = get_num_layers_to_build(config, vp_stage=vp_stage)
        layer_ids = range(offset, offset + num_layers)
    return TransformerBlockSubmodules(
        layer_specs=[
            get_ernie5v2_layer_spec(config, config.ernie_layer_types[i], bool(config.moe_layer_freq[i]))
            for i in layer_ids
        ],
        layer_norm=_get_backend(config).layer_norm(rms_norm=True, for_qk=False),
    )


# MTP head params frozen by mtp_load_weight_only (HF: model.layers.{N}.{enorm,hnorm,e_proj,h_proj,hc_head_*,
# shared_head.norm}); the inner transformer layer keeps training.
_MTP_WEIGHT_ONLY_FREEZE = ('enorm.weight', 'hnorm.weight', 'e_proj.weight', 'h_proj.weight', 'hc_head_fn',
                           'hc_head_base', 'hc_head_scale', 'final_layernorm.weight')


class Ernie5V2GPTModel(GPTModel):

    @staticmethod
    def _share_parameter(module, name, parameter):
        owner = module
        parts = name.split('.')
        for part in parts[:-1]:
            owner = owner._modules[part]
        leaf = parts[-1]
        if leaf not in owner._parameters:
            raise RuntimeError(f'Cannot share Ernie SD-MTP parameter {name!r}: target is not a Parameter.')
        owner._parameters[leaf] = parameter

    def _share_mtp_last_layer_parameters(self):
        """Alias each MTP transformer body's Parameters to the final backbone layer.

        ERNIE's ``mtp_shared_last_layer`` shares the transformer body, including
        attention, mHC, router and experts. MTP-specific embedding/projection/
        final-norm heads and buffers stay owned by the MTP layer.
        """
        if getattr(self, 'mtp', None) is None or not self.mtp.layers:
            raise RuntimeError('Ernie SD-MTP sharing requested, but no MTP layer was built.')
        if not self.decoder.layers or self.decoder.layers[-1].layer_number != self.config.num_layers:
            # Megatron places MTP on the last pipeline stage, so the pivot must be there too.
            raise RuntimeError('Ernie SD-MTP requires the final backbone layer on the same pipeline stage as MTP.')
        source = self.decoder.layers[-1]
        source_parameters = dict(source.named_parameters())
        if not source_parameters:
            raise RuntimeError('Ernie SD-MTP sharing found no final backbone parameters.')
        for depth, mtp_layer in enumerate(self.mtp.layers):
            target = mtp_layer.transformer_layer
            target_parameters = dict(target.named_parameters())
            missing = sorted(set(source_parameters) - set(target_parameters))
            extra = sorted(set(target_parameters) - set(source_parameters))
            if missing or extra:
                raise RuntimeError(f'Ernie SD-MTP layer {depth} does not match the final backbone layer: '
                                   f'missing={missing[:8]}, extra={extra[:8]}')
            for name, parameter in source_parameters.items():
                if tuple(parameter.shape) != tuple(target_parameters[name].shape):
                    raise RuntimeError(f'Ernie SD-MTP parameter shape mismatch at {name}: '
                                       f'{tuple(parameter.shape)} vs {tuple(target_parameters[name].shape)}')
                self._share_parameter(target, name, parameter)

    def _init_mla_softmax_scale(self, config):
        # Generic GPTModel installs the DeepSeek dummy factor 40 before this
        # hook. ERNIE HCA actually uses YaRN, so restore the source configuration.
        config.rotary_scaling_factor = getattr(config.hf_config, 'rotary_scaling_factor', 1.0)
        config.mscale = 1.0
        config.mscale_all_dim = 0.0

    def _preprocess(self, *args, **kwargs):
        result = super()._preprocess(*args, **kwargs)
        if self.config.enable_hyper_connections and result[0] is not None:
            result = (result[0].float(), *result[1:])
        return result

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if self.config.ernie_mtp_shared_last_layer and self.config.mtp_num_layers:
            self._share_mtp_last_layer_parameters()
        for layer in self.decoder.layers:  # undo GPTModel's MLA "save memory" rope deletion
            layer.self_attention.rotary_pos_emb = layer.self_attention._ernie_rope[0]
        if self.post_process:
            # HF model.lm_head.multimax_{ranges,ts}, applied after lm_head on main and MTP logits
            for name in ('multimax_ranges', 'multimax_ts'):
                param = nn.Parameter(torch.zeros(4, dtype=config.params_dtype, device=torch.cuda.current_device()))
                # Like erniebot's need_clip="multimax": own grad norm and clip coefficient, outside the main norm.
                param.grad_norm_group = MULTIMAX_GRAD_NORM_GROUP
                self.output_layer.register_parameter(name, param)
        if config.ernie_mtp_freeze_weight_only and getattr(self, 'mtp', None) is not None:
            for layer in self.mtp.layers:
                for key in _MTP_WEIGHT_ONLY_FREEZE:
                    param = deep_getattr(layer, key)
                    if param is not None:
                        param.requires_grad = False

    def _set_inv_freq(self):
        pass  # the model-level rotary table is unused

    def _get_rotary_pos_emb(self, *args, **kwargs):
        # Each attention layer applies its own RoPE. An empty dict (not None) passes through GPTModel/MTP,
        # which only re-index dict items.
        return {}, None, None

    def _forward_output_layer(self, hidden_states, *args, **kwargs):
        logits = super()._forward_output_layer(hidden_states, *args, **kwargs)
        output_layer = self.output_layer
        args = (logits, output_layer.multimax_ranges, output_layer.multimax_ts,
                self.config.ernie_multimax_compute_in_fp32)
        if not torch.is_grad_enabled():
            return apply_multimax(*args)
        # Autograd would keep several full-vocab FP32 temporaries for the trainable ranges/ts.
        return _ChunkedMultimax.apply(*args)


class Ernie5V2Loader(ModelLoader):
    model_cls = Ernie5V2GPTModel

    def get_transformer_layer_spec(self, vp_stage: Optional[int] = None):
        return get_ernie5v2_decoder_block_spec(self.config, vp_stage)

    def get_mtp_block_spec(self, transformer_layer_spec, vp_stage: Optional[int] = None):
        # The MTP inner layer is a dedicated MLA + MoE layer, not a copy of the decoder tail.
        return super().get_mtp_block_spec(get_ernie5v2_layer_spec(self.config, 'mla', True), vp_stage=vp_stage)

    def build_model(self, *args, **kwargs):
        assert DSv4HybridSelfAttention is not object, ('Ernie5V2 requires the Megatron-Core dev branch: '
                                                       '`pip install git+https://github.com/NVIDIA/Megatron-LM@dev`')
        _patch_dynamic_compile()
        # the parent DSv4 attention builds a (discarded) YaRN rope that needs these attrs
        with _patch_YarnRotaryEmbedding(self.config):
            return super().build_model(*args, **kwargs)


# (megatron key, HF key) under `self_attn.`; HCA layers use the megatron names verbatim.
_ATTN_COMMON_KEYS = [('linear_proj.weight', 'o_proj.weight'), ('output_gate.gate_proj.weight', 'gate_proj.weight'),
                     ('vha.U', 'vha_postmix_U'), ('vha.V', 'vha_postmix_V')]
_HCA_KEYS = [(k, k) for k in [
    'linear_q_down_proj.weight', 'linear_q_up_proj.weight', 'linear_kv_proj.weight', 'linear_o_group_proj',
    'q_layernorm.weight', 'kv_layernorm.weight', 'core_attention.attn_sink', 'core_attention.compressor.ape',
    'core_attention.compressor.linear_wkv.weight', 'core_attention.compressor.linear_wgate.weight',
    'core_attention.compressor.norm.weight'
]]
_MLA_KEYS = [('linear_q_down_proj.weight', 'q_a_proj.weight'), ('linear_q_up_proj.weight', 'q_b_proj.weight'),
             ('linear_kv_down_proj.weight', 'kv_a_proj_with_mqa.weight'),
             ('linear_kv_up_proj.weight', 'kv_b_proj.weight'), ('q_layernorm.weight', 'q_a_layernorm.weight'),
             ('kv_layernorm.weight', 'kv_a_layernorm.weight'),
             ('core_attention.softmax_offset', 'core_attention.softmax_offset')]
_W_TO_HF = {'.w1.': '.gate_proj.', '.w3.': '.up_proj.', '.w2.': '.down_proj.'}


def _rename_keys(state_dict, mapping):
    res = {}
    for k, v in state_dict.items():
        for old, new in mapping.items():
            k = k.replace(old, new)
        res[k] = v
    return res


class Ernie5V2Bridge(GPTBridge):
    """HF layout (paddlerl mapping.py): ``model.layers.{i}.{self_attn,mlp,block_sparse_moe}``; the MTP layer
    sits at ``model.layers.{num_layers}`` with its attention/MoE flat and only the mHC params under
    ``transformer_layer.``. HF stores ``hc_head_fn`` and ``mapping_proj.weight`` transposed."""
    hf_expert_bias_key = 'e_score_correction_bias'

    @staticmethod
    def split_mqa_kv(weight, dims):
        heads, rank = dims['num_heads'], dims['kv_lora_rank']
        kdim, vdim = dims['qk_nope_head_dim'], dims['v_head_dim']
        weight = weight.reshape(heads, kdim + vdim, rank)
        return (weight[:, :kdim].transpose(1, 2).reshape(heads * rank,
                                                         kdim).contiguous(), weight[:,
                                                                                    kdim:].reshape(heads * vdim,
                                                                                                   rank).contiguous())

    @staticmethod
    def join_mqa_kv(key, value, dims):
        heads, rank = dims['num_heads'], dims['kv_lora_rank']
        key = key.reshape(heads, rank, dims['qk_nope_head_dim']).transpose(1, 2)
        value = value.reshape(heads, dims['v_head_dim'], rank)
        return torch.cat([key, value], dim=1).reshape(-1, rank).contiguous()

    def _set_raw_state(self, mg_module, mg_key, hf_state_dict, hf_key, to_mcore, transpose=False):
        """``_set_state_dict`` without its LoRA / vocab-padding handling (it pads any 'output_layer.*'
        tensor to the vocab size), optionally transposing between the HF and megatron layouts."""
        if self._peft_format:
            return
        if to_mcore:
            tensor = hf_state_dict[hf_key].load()
            self._set_weight(deep_getattr(mg_module, mg_key), tensor.t() if transpose else tensor, mg_key)
        else:
            param = deep_getattr(mg_module, mg_key)
            tensor, _ = self._get_weight(None if param is None else param.data, mg_key)
            if tensor is not None:
                hf_state_dict[hf_key] = tensor.t().contiguous() if transpose else tensor

    def _set_mla_attn_state(self, mg_attn, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        layer_type = self.config.ernie_layer_types[self.config.num_layers if layer_idx < 0 else layer_idx]
        is_mqa = layer_type == 'mla' and self.config.ernie_hybrid_mla_attention == 'mqa_dsa'
        attention_keys = _HCA_KEYS if layer_type == 'hca' else _MLA_KEYS
        if is_mqa:
            attention_keys = [(k, v) for k, v in attention_keys if k != 'linear_kv_up_proj.weight']
            attention_keys += [
                (f'core_attention.indexer.{key}', f'core_attention.indexer.{key}')
                for key in ['wq_b.weight', 'wk.weight', 'k_norm.weight', 'k_norm.bias', 'weights_proj.weight']
            ]
        for mg_key, hf_key in _ATTN_COMMON_KEYS + attention_keys:
            self._set_state_dict(mg_attn, mg_key, hf_state_dict, hf_key, to_mcore)
        if is_mqa and not self._peft_format:
            dims = self.config.ernie_hybrid_mla_dims
            if to_mcore:
                key, value = self.split_mqa_kv(hf_state_dict['kv_b_proj.weight'].load(), dims)
                self._set_weight(deep_getattr(mg_attn, 'k_b_proj'), key, 'k_b_proj')
                self._set_weight(deep_getattr(mg_attn, 'v_b_proj'), value, 'v_b_proj')
            else:
                key, _ = self._get_weight(None if mg_attn is None else mg_attn.k_b_proj.data, 'k_b_proj')
                value, _ = self._get_weight(None if mg_attn is None else mg_attn.v_b_proj.data, 'v_b_proj')
                if key is not None:
                    hf_state_dict['kv_b_proj.weight'] = self.join_mqa_kv(key, value, dims)
        if to_mcore:
            return {}
        return self._add_prefix(hf_state_dict, hf_prefix)

    def _set_layer_mlp(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool, is_mtp: bool = False):
        mg_mlp = None if mg_layer is None else mg_layer.mlp
        if is_mtp or self.config.moe_layer_freq[layer_idx]:
            hf_state_dict.update(
                self._set_moe_state(mg_mlp, hf_state_dict, 'block_sparse_moe.', layer_idx, to_mcore, is_mtp=is_mtp))
            if self.config.moe_latent_size:
                for key in ['fc1_latent_proj.weight', 'fc2_latent_proj.weight']:
                    self._set_state_dict(mg_mlp, key, hf_state_dict, f'block_sparse_moe.{key}', to_mcore)
                if self.config.ernie_latent_moe_use_norm:
                    self._set_state_dict(mg_mlp, 'latent_norm.weight', hf_state_dict,
                                         'block_sparse_moe.latent_norm.weight', to_mcore)
        else:
            hf_state_dict.update(self._set_mlp_state(mg_mlp, hf_state_dict, 'mlp.', layer_idx, to_mcore))
        self._set_state_dict(mg_layer, 'pre_mlp_layernorm.weight', hf_state_dict, self.hf_post_attention_layernorm_key,
                             to_mcore)
        return hf_state_dict

    def _set_moe_state(self, mg_mlp, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool, is_mtp=False):
        # experts / shared_experts use w1 (gate), w3 (up), w2 (down)
        if to_mcore:
            hf_state_dict = _rename_keys(hf_state_dict, _W_TO_HF)
        hf_state_dict = super()._set_moe_state(mg_mlp, hf_state_dict, hf_prefix, layer_idx, to_mcore, is_mtp)
        if not to_mcore:
            hf_state_dict = _rename_keys(hf_state_dict, {v: k for k, v in _W_TO_HF.items()})
        return hf_state_dict

    def _set_router(self, mg_mlp, hf_state_dict, to_mcore, **kwargs):
        super()._set_router(mg_mlp, hf_state_dict, to_mcore, **kwargs)
        for key in ['weight_1', 'routed_scaling_factor_param']:
            self._set_state_dict(mg_mlp, f'router.{key}', hf_state_dict, f'gate.{key}', to_mcore)

    def _set_hyper_connection(self, mg_layer, hf_state_dict, layer_idx, to_mcore):
        prefix = 'transformer_layer.' if layer_idx < 0 else ''  # MTP
        for key in ['self_attention_hyper_connection', 'mlp_hyper_connection']:
            hyper_connection = None if mg_layer is None else getattr(mg_layer, key)
            hf_prefix = f'{prefix}{key}.'
            self._set_raw_state(
                hyper_connection,
                'mapping_proj.weight',
                hf_state_dict,
                f'{hf_prefix}mapping_proj.weight',
                to_mcore,
                transpose=True)
            for param_key in ['bias', 'alpha_pre', 'alpha_post', 'alpha_res']:
                self._set_state_dict(hyper_connection, param_key, hf_state_dict, f'{hf_prefix}{param_key}', to_mcore)

    def _set_hc_head(self, mg_module, mg_prefix, hf_state_dict, hf_prefix, to_mcore):
        self._set_raw_state(
            mg_module, f'{mg_prefix}hc_head_fn', hf_state_dict, f'{hf_prefix}hc_head_fn', to_mcore, transpose=True)
        for key in ['hc_head_base', 'hc_head_scale']:
            self._set_state_dict(mg_module, f'{mg_prefix}{key}', hf_state_dict, f'{hf_prefix}{key}', to_mcore)

    def _set_final_layernorm(self, lm_model, hf_state_dict, to_mcore):
        super()._set_final_layernorm(lm_model, hf_state_dict, to_mcore)
        self._set_hc_head(lm_model, 'decoder.', hf_state_dict, 'model.mhc_contract.', to_mcore)
        for key in ['multimax_ranges', 'multimax_ts']:
            self._set_raw_state(lm_model, f'output_layer.{key}', hf_state_dict, f'model.lm_head.{key}', to_mcore)

    def _convert_mtp_extra(self, mtp_layer, hf_state_dict, to_mcore, origin_hf_state_dict):
        for key in ['enorm.weight', 'hnorm.weight', 'e_proj.weight', 'h_proj.weight']:
            self._set_state_dict(mtp_layer, key, hf_state_dict, key, to_mcore)
        self._set_state_dict(mtp_layer, 'final_layernorm.weight', hf_state_dict, self.hf_mtp_final_layernorm_key,
                             to_mcore)
        self._set_hc_head(mtp_layer, '', hf_state_dict, '', to_mcore)

    def _convert_mtp_router_bias(self, mtp_layer, hf_state_dict, to_mcore):
        # Sharing aliases Parameters only: the noaux_tc expert bias is a buffer, and the reference
        # loads the MTP router's own copy from the MTP layer (it differs from the last layer's).
        if self.config.moe_router_enable_expert_bias:
            self._set_state_dict(mtp_layer, 'transformer_layer.mlp.router.expert_bias', hf_state_dict,
                                 f'block_sparse_moe.{self.hf_expert_bias_key}', to_mcore)

    def _convert_mtp_layer(self, lm_model, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        if not self.config.ernie_mtp_shared_last_layer:
            return super()._convert_mtp_layer(lm_model, hf_state_dict, hf_prefix, layer_idx, to_mcore)
        # SD-MTP loads only the MTP head and router bias buffer; the body Parameters are
        # aliases of the last backbone layer, which loads them.
        mtp_layer = lm_model.mtp.layers[layer_idx] if hasattr(lm_model, 'mtp') else None
        hf_layer_idx = layer_idx + self.config.num_layers if self.hf_mtp_prefix == self.hf_layers_prefix else layer_idx
        hf_prefix = f'{hf_prefix}{hf_layer_idx}.'
        if not to_mcore:
            res = {}
            self._convert_mtp_extra(mtp_layer, res, to_mcore, {})
            self._convert_mtp_router_bias(mtp_layer, res, to_mcore)
            return self._add_prefix(res, hf_prefix)
        mtp_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        if mtp_state_dict:
            self._convert_mtp_extra(mtp_layer, mtp_state_dict, to_mcore, hf_state_dict)
            self._convert_mtp_router_bias(mtp_layer, mtp_state_dict, to_mcore)
        elif not self._peft_format:
            logger.info(f'MTP Layer {mtp_layer.layer_number} head weights not found, '
                        'they will be randomly initialized.')
            shared = {id(p) for p in mtp_layer.transformer_layer.parameters()}
            for param in mtp_layer.parameters():
                if param.ndim == 2 and id(param) not in shared:
                    mtp_layer.config.init_method(param.data)
        return {}


register_model(
    ModelMeta(
        ModelType.ernie5_v2,
        ['ernie5_v2'],
        bridge_cls=Ernie5V2Bridge,
        loader=Ernie5V2Loader,
        config_cls=Ernie5V2Config,
    ))
