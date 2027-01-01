"""SLA block pooling utilities (Apache-2.0, SLA Team)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def compress_kernel(
    X,
    XM,
    L: tl.constexpr,
    D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    idx_l = tl.program_id(0)
    idx_bh = tl.program_id(1)

    offs_l = idx_l * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, D)

    x_offset = idx_bh * L * D
    xm_offset = idx_bh * ((L + BLOCK_L - 1) // BLOCK_L) * D
    x = tl.load(
        X + x_offset + offs_l[:, None] * D + offs_d[None, :],
        mask=offs_l[:, None] < L,
        other=0.0,
    )

    nx = tl.minimum(BLOCK_L, L - idx_l * BLOCK_L)
    x_mean = tl.sum(x.to(tl.float32), axis=0) / nx
    tl.store(XM + xm_offset + idx_l * D + offs_d, x_mean.to(XM.dtype.element_ty))


def mean_pool(x: torch.Tensor, blk: int) -> torch.Tensor:
    assert x.is_contiguous()
    b, h, seq_len, d = x.shape
    l_blocks = (seq_len + blk - 1) // blk
    x_mean = torch.empty((b, h, l_blocks, d), device=x.device, dtype=x.dtype)
    grid = (l_blocks, b * h)
    compress_kernel[grid](x, x_mean, seq_len, d, blk)
    return x_mean


def get_block_map(
    q: torch.Tensor,
    k: torch.Tensor,
    topk_ratio: float,
    BLKQ: int = 128,
    BLKK: int = 64,
    return_sparse_map: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, int]:
    # Exploit linearity of mean: mean_pool(k - k_mean) == mean_pool(k) - k_mean (avoids full [B,H,L,D] copy!)
    k_mean = torch.mean(k, dim=-2, keepdim=True)
    pooled_q = mean_pool(q, BLKQ)
    pooled_k = mean_pool(k, BLKK) - k_mean
    pooled_score = pooled_q @ pooled_k.transpose(-1, -2)

    k_blocks = pooled_score.shape[-1]
    topk = max(1, min(k_blocks, int(topk_ratio * k_blocks)))
    lut = torch.topk(pooled_score, topk, dim=-1, sorted=False).indices

    if not return_sparse_map:
        return None, lut, topk
    sparse_map = torch.zeros_like(pooled_score, dtype=torch.int8)
    sparse_map.scatter_(-1, lut, 1)
    return sparse_map, lut, topk
