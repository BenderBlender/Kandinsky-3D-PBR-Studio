"""SparseLinearAttention module for UltraTex FLUX.2 inference."""

from __future__ import annotations

import torch
import torch.nn as nn

from .kernel import sla_attention_forward
from .utils import get_block_map


class SparseLinearAttention(nn.Module):
    def __init__(
        self,
        head_dim: int = 128,
        topk: float = 0.20,
        BLKQ: int = 128,
        BLKK: int = 64,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.topk = float(topk)
        self.BLKQ = int(BLKQ)
        self.BLKK = int(BLKK)
        self.dtype = torch.bfloat16 if use_bf16 else torch.float16

    @torch.no_grad()
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        orig_dtype = q.dtype
        q_c = q if (q.dtype == self.dtype and q.is_contiguous()) else q.contiguous().to(self.dtype)
        k_c = k if (k.dtype == self.dtype and k.is_contiguous()) else k.contiguous().to(self.dtype)
        v_c = v if (v.dtype == self.dtype and v.is_contiguous()) else v.contiguous().to(self.dtype)
        _sparse_map, lut, real_topk = get_block_map(
            q_c, k_c, topk_ratio=self.topk, BLKQ=self.BLKQ, BLKK=self.BLKK, return_sparse_map=False
        )
        out = sla_attention_forward(q_c, k_c, v_c, lut, real_topk, self.BLKQ, self.BLKK)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)
