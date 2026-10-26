# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Torch adapter of PaddleFleet's grouped_matmul_fusion forward kernel.

The absorbed MQA projections use this BF16 tensor-core reduction order in
the reference implementation. Backward differentiates the same grouped GEMM.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_matmul_fwd(X,
                        W,
                        Y,
                        M,
                        N: tl.constexpr,
                        K: tl.constexpr,
                        xg,
                        xm,
                        xk,
                        wg,
                        wn,
                        wk,
                        yg,
                        ym,
                        yn,
                        BLOCK_M: tl.constexpr = 128,
                        BLOCK_N: tl.constexpr = 128,
                        BLOCK_K: tl.constexpr = 64):
    group = tl.program_id(0)
    tile = tl.program_id(1)
    row = (tile // tl.cdiv(N, BLOCK_N)) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = (tile % tl.cdiv(N, BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(0, K, BLOCK_K):
        k = start + reduction
        x = tl.load(
            X + group * xg + row[:, None] * xm + k[None, :] * xk, (row[:, None] < M) & (k[None, :] < K), other=0.)
        w = tl.load(
            W + group * wg + col[:, None] * wn + k[None, :] * wk, (col[:, None] < N) & (k[None, :] < K), other=0.)
        acc += tl.dot(x, tl.trans(w))
    tl.store(Y + group * yg + row[:, None] * ym + col[None, :] * yn, acc, (row[:, None] < M) & (col[None, :] < N))


class _ErnieGroupedMatmul(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, w):
        shape = x.shape
        flat = x.reshape(-1, *shape[-2:])
        groups, outputs, inputs = w.shape
        result = torch.empty((*flat.shape[:-1], outputs), device=x.device, dtype=x.dtype)
        grid = (groups, triton.cdiv(flat.shape[0], 128) * triton.cdiv(outputs, 128))
        _grouped_matmul_fwd[grid](flat, w, result, flat.shape[0], outputs, inputs, flat.stride(1), flat.stride(0),
                                  flat.stride(2), *w.stride(), result.stride(1), result.stride(0), result.stride(2))
        ctx.save_for_backward(x, w)
        return result.reshape(*shape[:-1], outputs)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dx = torch.einsum('...gr,grd->...gd', grad, w) if ctx.needs_input_grad[0] else None
        dw = torch.einsum('mgr,mgd->grd', grad.reshape(-1, *grad.shape[-2:]), x.reshape(
            -1, *x.shape[-2:])) if ctx.needs_input_grad[1] else None
        return dx, dw


def ernie_grouped_matmul(x, w):
    if x.shape[-2:] != (w.shape[0], w.shape[2]):
        raise ValueError(f'Expected [..., {w.shape[0]}, {w.shape[2]}], got {x.shape}')
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        return _ErnieGroupedMatmul.apply(x, w)
    return torch.einsum('...gd,grd->...gr', x, w)
