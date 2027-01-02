"""Pure PyTorch fallback for ``nvdiffrast.torch.texture`` used by unbake / unbake_gn.

Implements bilinear and trilinear mipmapped sampling with wrap/clamp/zero boundary
handling so CuMesh normal unbaking runs cleanly on Windows without nvdiffrast.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def _pad_wrap_2d(tex_nchw: torch.Tensor) -> torch.Tensor:
    if tex_nchw.shape[-2] == 1 and tex_nchw.shape[-1] == 1:
        return tex_nchw.repeat(1, 1, 3, 3)
    return F.pad(tex_nchw, (1, 1, 1, 1), mode="circular")


def _sample_level(
    tex_nchw: torch.Tensor,
    uv_flat: torch.Tensor,
    *,
    sample_mode: str,
    boundary_mode: str,
) -> torch.Tensor:
    """Sample ``tex_nchw`` [B, C, H, W] at ``uv_flat`` [B, Q, 2] -> [B, Q, C]."""
    _, _, h, w = tex_nchw.shape
    if boundary_mode == "wrap":
        uv_w = torch.remainder(uv_flat, 1.0)
        tex_p = _pad_wrap_2d(tex_nchw)
        gx = 2.0 * (uv_w[..., 0] * float(w) + 1.0) / float(w + 2) - 1.0
        gy = 2.0 * (uv_w[..., 1] * float(h) + 1.0) / float(h + 2) - 1.0
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(2)  # [B, Q, 1, 2]
        pad_mode = "border"
    elif boundary_mode == "zero":
        grid = (uv_flat * 2.0 - 1.0).unsqueeze(2)
        tex_p = tex_nchw
        pad_mode = "zeros"
    else:
        # clamp / cube fallback
        grid = (uv_flat.clamp(0.0, 1.0) * 2.0 - 1.0).unsqueeze(2)
        tex_p = tex_nchw
        pad_mode = "border"

    sampled = F.grid_sample(
        tex_p,
        grid.to(dtype=tex_p.dtype),
        mode=sample_mode,
        padding_mode=pad_mode,
        align_corners=False,
    )
    return sampled.squeeze(3).permute(0, 2, 1).contiguous()


def texture(
    tex: torch.Tensor,
    uv: torch.Tensor,
    uv_da: Optional[torch.Tensor] = None,
    mip_level_bias: Optional[torch.Tensor] = None,
    mip=None,
    filter_mode: str = "linear-mipmap-linear",
    boundary_mode: str = "wrap",
    max_mip_level: Optional[int] = None,
) -> torch.Tensor:
    """Drop-in PyTorch-CUDA equivalent of ``nvdiffrast.torch.texture`` for 2D textures.

    Args:
        tex: ``[B, H, W, C]`` float tensor.
        uv: ``[B, Hq, Wq, 2]`` float tensor.
        uv_da: optional ``[B, Hq, Wq, 4]`` ``[du1, dv1, du2, dv2]`` derivatives.
        filter_mode: ``'nearest'``, ``'linear'``, ``'linear-mipmap-nearest'``,
            or ``'linear-mipmap-linear'``.
        boundary_mode: ``'wrap'``, ``'clamp'``, or ``'zero'``.
        max_mip_level: optional maximum mip level index (>= 0).

    Returns:
        ``[B, Hq, Wq, C]`` sampled tensor matching ``tex.dtype``.
    """
    del mip
    if tex.ndim != 4 or uv.ndim != 4 or uv.shape[-1] != 2:
        raise ValueError(f"Expected tex [B,H,W,C] and uv [B,Hq,Wq,2], got {tuple(tex.shape)} / {tuple(uv.shape)}")
    b, h0, w0, c = tex.shape
    _, hq, wq, _ = uv.shape
    q = hq * wq
    if q == 0:
        return tex.new_empty((b, hq, wq, c))

    fm = str(filter_mode or "linear-mipmap-linear").lower()
    bm = str(boundary_mode or "wrap").lower()
    sample_mode = "nearest" if fm.startswith("nearest") else "bilinear"
    use_mipmap = ("mipmap" in fm) and (uv_da is not None)
    trilinear = use_mipmap and fm.endswith("linear")

    tex_nchw = tex.permute(0, 3, 1, 2).contiguous()
    uv_flat = uv.reshape(b, q, 2)

    if not use_mipmap:
        out_flat = _sample_level(tex_nchw, uv_flat, sample_mode=sample_mode, boundary_mode=bm)
        return out_flat.view(b, hq, wq, c)

    # Build mip pyramid up to max_mip_level
    max_possible = 0
    hh, ww = h0, w0
    while hh >= 2 and ww >= 2:
        max_possible += 1
        hh //= 2
        ww //= 2
    cap = max_possible if max_mip_level is None else max(0, min(int(max_mip_level), max_possible))

    mips = [tex_nchw]
    cur = tex_nchw
    for _ in range(cap):
        if cur.shape[-2] < 2 or cur.shape[-1] < 2:
            break
        cur = F.avg_pool2d(cur, kernel_size=2, stride=2, ceil_mode=False)
        mips.append(cur)
    max_level = len(mips) - 1

    da_flat = uv_da.reshape(b, q, 4).float()
    d1_sq = (da_flat[..., 0] * float(w0)) ** 2 + (da_flat[..., 1] * float(h0)) ** 2
    d2_sq = (da_flat[..., 2] * float(w0)) ** 2 + (da_flat[..., 3] * float(h0)) ** 2
    rho_sq = torch.maximum(d1_sq, d2_sq).clamp_min(1.0)
    lod = 0.5 * torch.log2(rho_sq)
    if mip_level_bias is not None:
        lod = lod + mip_level_bias.reshape(b, q).float()
    lod = lod.clamp(0.0, float(max_level))

    if max_level == 0:
        out_flat = _sample_level(mips[0], uv_flat, sample_mode=sample_mode, boundary_mode=bm)
        return out_flat.view(b, hq, wq, c)

    if not trilinear:
        lvl_idx = torch.round(lod).long().clamp(0, max_level)
        out_flat = tex.new_zeros((b, q, c))
        for lvl in range(max_level + 1):
            mask = lvl_idx == lvl
            if not torch.any(mask):
                continue
            for bi in range(b):
                idx = mask[bi].nonzero(as_tuple=False).reshape(-1)
                if idx.numel() == 0:
                    continue
                vals = _sample_level(
                    mips[lvl][bi : bi + 1],
                    uv_flat[bi : bi + 1, idx],
                    sample_mode=sample_mode,
                    boundary_mode=bm,
                )
                out_flat[bi, idx] = vals[0]
        return out_flat.view(b, hq, wq, c)

    lo = torch.floor(lod).long().clamp(0, max_level)
    hi = torch.minimum(lo + 1, torch.full_like(lo, max_level))
    frac = (lod - lo.float()).to(dtype=tex.dtype)

    out_flat = tex.new_zeros((b, q, c))
    for lvl in range(max_level + 1):
        m_lo = lo == lvl
        m_hi = (hi == lvl) & (hi != lo)
        m_any = m_lo | m_hi
        if not torch.any(m_any):
            continue
        for bi in range(b):
            idx_lo = m_lo[bi].nonzero(as_tuple=False).reshape(-1)
            idx_hi = m_hi[bi].nonzero(as_tuple=False).reshape(-1)
            if idx_lo.numel() > 0:
                vals_lo = _sample_level(
                    mips[lvl][bi : bi + 1],
                    uv_flat[bi : bi + 1, idx_lo],
                    sample_mode=sample_mode,
                    boundary_mode=bm,
                )[0]
                w_lo = torch.where(hi[bi, idx_lo] == lo[bi, idx_lo], torch.ones_like(frac[bi, idx_lo]), 1.0 - frac[bi, idx_lo])
                out_flat[bi, idx_lo] += vals_lo * w_lo.unsqueeze(-1)
            if idx_hi.numel() > 0:
                vals_hi = _sample_level(
                    mips[lvl][bi : bi + 1],
                    uv_flat[bi : bi + 1, idx_hi],
                    sample_mode=sample_mode,
                    boundary_mode=bm,
                )[0]
                out_flat[bi, idx_hi] += vals_hi * frac[bi, idx_hi].unsqueeze(-1)
    return out_flat.view(b, hq, wq, c)
