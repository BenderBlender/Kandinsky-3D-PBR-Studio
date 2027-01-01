"""Pure PyTorch FLUX.2-Klein-Base-9B (Scaled FP8 + Dynamic PEFT LoRA + Chunked MLP) & AutoEncoder.

Zero ComfyUI runtime dependency, zero WSL dependency.
- Stores 9B DiT linear weights natively in `torch.float8_e4m3fn` (~9.12 GB VRAM) with per-tensor
  `weight_scale` dequantization inside `ScaledFP8LoRALinear.forward()` so peak weight VRAM stays ~9.6 GB.
- Dynamically attaches/detaches PEFT LoRAs (`ultratex_flux2.safetensors` for Albedo,
  `ultratex_flux2_mr.safetensors` for Roughness/Metallic) in < 5 ms without reloading the 9B backbone.
- Chunks large SingleStream (`linear1`, `linear2`) and DoubleStream (`img_mlp`) token matmuls
  (`token_chunk = 4096`) so 1536px / 2048px multi-view sampling fits comfortably on 24 GB RTX 4090.
- Uses Triton SLA (`SparseLinearAttention`, top-k 0.20) when available with automatic FlashAttention
  (`F.scaled_dot_product_attention`) fallback.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file as load_safetensors

log = logging.getLogger("UltraTexStandalone")


# ==============================================================================
# 1. SCALED FP8 + DYNAMIC PEFT LORA LINEAR LAYER
# ==============================================================================

class ScaledFP8LoRALinear(nn.Module):
    """Memory-efficient Linear layer supporting `float8_e4m3fn * weight_scale` + dynamic PEFT LoRA."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.bfloat16), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.weight_scale: torch.Tensor | None = None
        self.lora_A: torch.Tensor | None = None
        self.lora_B: torch.Tensor | None = None
        self.lora_scale: float = 1.0

    def load_fp8_or_bf16(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            self.weight = nn.Parameter(weight.detach(), requires_grad=False)
            if weight_scale is not None:
                self.weight_scale = weight_scale.detach().to(dtype=torch.float32)
            else:
                self.weight_scale = None
        else:
            w_bf16 = weight.detach().to(dtype=torch.bfloat16)
            if weight_scale is not None:
                w_bf16 = (weight.detach().to(torch.float32) * weight_scale.to(torch.float32)).to(torch.bfloat16)
            self.weight = nn.Parameter(w_bf16, requires_grad=False)
            self.weight_scale = None

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().to(dtype=torch.bfloat16), requires_grad=False)
        else:
            self.bias = None

    def set_lora(
        self,
        lora_down: torch.Tensor | None,
        lora_up: torch.Tensor | None,
        scale: float = 1.0,
    ) -> None:
        if lora_down is None or lora_up is None:
            self.lora_A = None
            self.lora_B = None
            self.lora_scale = 1.0
            return
        dev = self.weight.device
        self.lora_A = lora_down.detach().to(device=dev, dtype=torch.bfloat16)
        self.lora_B = lora_up.detach().to(device=dev, dtype=torch.bfloat16)
        self.lora_scale = float(scale)

    def clear_lora(self) -> None:
        self.lora_A = None
        self.lora_B = None
        self.lora_scale = 1.0

    def _dequant_weight(self, target_dtype: torch.dtype) -> torch.Tensor:
        w = self.weight
        if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            w_out = w.to(dtype=target_dtype)
            if self.weight_scale is not None:
                w_out.mul_(self.weight_scale.to(device=w.device, dtype=target_dtype))
            return w_out
        return w.to(dtype=target_dtype) if w.dtype != target_dtype else w

    def _bias_for(self, target_dtype: torch.dtype) -> torch.Tensor | None:
        return self.bias.to(dtype=target_dtype) if self.bias is not None else None

    def forward_with_weight(
        self,
        x: torch.Tensor,
        w_eff: torch.Tensor,
        b_eff: torch.Tensor | None,
    ) -> torch.Tensor:
        out = F.linear(x, w_eff, b_eff)
        if self.lora_A is not None and self.lora_B is not None and self.lora_scale != 0.0:
            dt = x.dtype
            la = self.lora_A.to(device=x.device, dtype=dt)
            lb = self.lora_B.to(device=x.device, dtype=dt)
            out = out + F.linear(F.linear(x, la), lb) * self.lora_scale
        return out

    def forward_chunked(self, x: torch.Tensor, token_chunk: int = 4096) -> torch.Tensor:
        dt = x.dtype
        w_eff = self._dequant_weight(dt)
        b_eff = self._bias_for(dt)
        try:
            if token_chunk <= 0 or x.ndim != 3 or x.shape[1] <= token_chunk:
                return self.forward_with_weight(x, w_eff, b_eff)
            b, n, _ = x.shape
            out = torch.empty((b, n, self.out_features), dtype=dt, device=x.device)
            for s in range(0, n, token_chunk):
                e = min(n, s + token_chunk)
                out[:, s:e] = self.forward_with_weight(x[:, s:e], w_eff, b_eff)
            return out
        finally:
            del w_eff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        w_eff = self._dequant_weight(dt)
        b_eff = self._bias_for(dt)
        try:
            return self.forward_with_weight(x, w_eff, b_eff)
        finally:
            del w_eff


# ==============================================================================
# 2. SPARSE / SDPA ATTENTION DISPATCHER
# ==============================================================================

_SLA_CACHE: dict[float, Any] = {}
_SLA_TESTED_OK: bool | None = None


def get_sla_or_none(topk: float = 0.20) -> Any | None:
    """Return validated Triton `SparseLinearAttention` on CUDA, or `None` for SDPA fallback."""
    global _SLA_TESTED_OK
    if not torch.cuda.is_available() or topk <= 0.0 or topk >= 0.999:
        return None
    if _SLA_TESTED_OK is False:
        return None
    key = round(float(topk), 4)
    if key in _SLA_CACHE:
        return _SLA_CACHE[key]
    try:
        from .sparse_attention import SparseLinearAttention

        inst = SparseLinearAttention(head_dim=128, topk=key, BLKQ=128, BLKK=64, use_bf16=True)
        if _SLA_TESTED_OK is None:
            q_test = torch.randn(1, 2, 1024, 128, device="cuda", dtype=torch.bfloat16)
            out_test = inst(q_test, q_test, q_test)
            if not torch.isfinite(out_test).all():
                raise RuntimeError("Non-finite output from SLA Triton self-test")
            del q_test, out_test
            _SLA_TESTED_OK = True
            log.info("UltraTex: Triton SparseLinearAttention (SLA top-k %.2f) verified on %s", key, torch.cuda.get_device_name())
        _SLA_CACHE[key] = inst
        return inst
    except Exception as exc:
        _SLA_TESTED_OK = False
        log.warning("UltraTex: Triton SLA unavailable (%s: %s); falling back to PyTorch Flash/SDPA attention", type(exc).__name__, exc)
        return None


def flux2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sla_module: Any | None = None,
) -> torch.Tensor:
    """Run SLA sparse attention (when `L >= 1024` and equal lengths) or PyTorch SDPA."""
    if (
        sla_module is not None
        and q.is_cuda
        and q.ndim == 4
        and q.shape[-1] == 128
        and q.shape[2] == k.shape[2] >= 1024
    ):
        out = sla_module(q, k, v)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    return rearrange(out, "b h n d -> b n (h d)")


# ==============================================================================
# 3. FLUX.2 KLEIN BASE 9B ARCHITECTURE (WITH CHUNKED TOKEN EXECUTION)
# ==============================================================================

@dataclass
class Klein9BParams:
    in_channels: int = 128
    context_in_dim: int = 12288
    hidden_size: int = 4096
    num_heads: int = 32
    depth: int = 8
    depth_single_blocks: int = 24
    axes_dim: list[int] = field(default_factory=lambda: [32, 32, 32, 32])
    theta: int = 2000
    mlp_ratio: float = 3.0
    use_guidance_embed: bool = False


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000, time_factor: float = 1000.0) -> torch.Tensor:
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, device=t.device, dtype=torch.float32) / half
    )
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        emb = emb.to(t.dtype)
    return emb


def rope(pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
    scale = torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / float(dim)
    omega = 1.0 / (float(theta) ** scale)
    out = torch.einsum("...n,d->...nd", pos.float(), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2).float()


def apply_rope_inplace(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
    token_chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked in-place RoPE keeping float32 scratch <= ~256 MB even at L=70k+."""
    step = int(token_chunk) if token_chunk > 0 else 4096
    seq_len = int(xq.shape[2])
    if xk.shape[2] == seq_len:
        for s in range(0, seq_len, step):
            e = min(seq_len, s + step)
            pe_s = freqs_cis[:, :, s:e]
            for t in (xq, xk):
                sub = t[:, :, s:e].float().reshape(*t.shape[:2], e - s, -1, 1, 2)
                rot = pe_s[..., 0] * sub[..., 0] + pe_s[..., 1] * sub[..., 1]
                t[:, :, s:e] = rot.reshape(*t.shape[:2], e - s, t.shape[-1]).type_as(t)
                del sub, rot
    else:
        for t in (xq, xk):
            t_len = int(t.shape[2])
            for s in range(0, t_len, step):
                e = min(t_len, s + step)
                pe_s = freqs_cis[:, :, s:e]
                sub = t[:, :, s:e].float().reshape(*t.shape[:2], e - s, -1, 1, 2)
                rot = pe_s[..., 0] * sub[..., 0] + pe_s[..., 1] * sub[..., 1]
                t[:, :, s:e] = rot.reshape(*t.shape[:2], e - s, t.shape[-1]).type_as(t)
                del sub, rot
    return xq, xk


def apply_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
    token_chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    return apply_rope_inplace(xq.clone(), xk.clone(), freqs_cis, token_chunk=token_chunk)


class EmbedND(nn.Module):
    def __init__(self, dim: int, theta: int, axes_dim: list[int]) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(len(self.axes_dim))], dim=-3)
        return emb.unsqueeze(1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            x,
            (self.scale.shape[0],),
            self.scale.to(device=x.device, dtype=x.dtype),
            eps=1e-6,
        )


class QKNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.query_norm(q), self.key_norm(k)


class SiLUActivation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return self.gate_fn(x1) * x2


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, disable_bias: bool = True) -> None:
        super().__init__()
        self.in_layer = ScaledFP8LoRALinear(in_dim, hidden_dim, bias=not disable_bias)
        self.silu = nn.SiLU()
        self.out_layer = ScaledFP8LoRALinear(hidden_dim, hidden_dim, bias=not disable_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool, disable_bias: bool = True) -> None:
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = ScaledFP8LoRALinear(dim, self.multiplier * dim, bias=not disable_bias)

    def forward(self, vec: torch.Tensor):
        out = self.lin(F.silu(vec))
        if out.ndim == 2:
            out = out[:, None, :]
        chunks = out.chunk(self.multiplier, dim=-1)
        return chunks[:3], (chunks[3:] if self.is_double else None)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = ScaledFP8LoRALinear(dim, dim * 3, bias=False)
        self.norm = QKNorm(head_dim)
        self.proj = ScaledFP8LoRALinear(dim, dim, bias=False)


class DoubleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.num_heads = num_heads
        self.hidden_size = hidden_size

        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = SelfAttention(hidden_size, num_heads)
        self.img_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            ScaledFP8LoRALinear(hidden_size, mlp_hidden * 2, bias=False),
            SiLUActivation(),
            ScaledFP8LoRALinear(mlp_hidden, hidden_size, bias=False),
        )

        self.txt_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_attn = SelfAttention(hidden_size, num_heads)
        self.txt_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_mlp = nn.Sequential(
            ScaledFP8LoRALinear(hidden_size, mlp_hidden * 2, bias=False),
            SiLUActivation(),
            ScaledFP8LoRALinear(mlp_hidden, hidden_size, bias=False),
        )

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        pe: torch.Tensor,
        pe_ctx: torch.Tensor,
        mod_img,
        mod_txt,
        *,
        sla_module: Any | None = None,
        token_chunk: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (im1_shift, im1_scale, im1_gate), (im2_shift, im2_scale, im2_gate) = mod_img
        (tm1_shift, tm1_scale, tm1_gate), (tm2_shift, tm2_scale, tm2_gate) = mod_txt

        b, n_img, _ = img.shape
        n_txt = txt.shape[1]
        head_dim = self.hidden_size // self.num_heads
        step = int(token_chunk) if token_chunk > 0 else n_img

        q = torch.empty((b, self.num_heads, n_txt + n_img, head_dim), dtype=img.dtype, device=img.device)
        k = torch.empty_like(q)
        v = torch.empty_like(q)

        txt_m = (1.0 + tm1_scale) * self.txt_norm1(txt) + tm1_shift
        txt_qkv = self.txt_attn.qkv(txt_m)
        del txt_m
        tq, tk, tv = rearrange(txt_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        del txt_qkv
        tq, tk = self.txt_attn.norm(tq, tk)
        q[:, :, :n_txt] = tq
        k[:, :, :n_txt] = tk
        v[:, :, :n_txt] = tv
        del tq, tk, tv

        # Dequantize img_attn.qkv once and write normalized Q/K/V directly into pre-allocated buffers.
        w_qkv = self.img_attn.qkv._dequant_weight(img.dtype)
        b_qkv = self.img_attn.qkv._bias_for(img.dtype)
        try:
            for s in range(0, n_img, step):
                e = min(n_img, s + step)
                img_m = (1.0 + im1_scale) * self.img_norm1(img[:, s:e]) + im1_shift
                out_qkv = self.img_attn.qkv.forward_with_weight(img_m, w_qkv, b_qkv)
                del img_m
                iq, ik, iv = out_qkv.view(b, e - s, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
                del out_qkv
                iq, ik = self.img_attn.norm(iq, ik)
                q[:, :, n_txt + s : n_txt + e] = iq
                k[:, :, n_txt + s : n_txt + e] = ik
                v[:, :, n_txt + s : n_txt + e] = iv
                del iq, ik, iv
        finally:
            del w_qkv

        pe_full = torch.cat((pe_ctx, pe), dim=2)
        apply_rope_inplace(q, k, pe_full, token_chunk=token_chunk)
        del pe_full

        attn = flux2_attention(q, k, v, sla_module=sla_module)
        del q, k, v

        txt_attn, img_attn = attn[:, :n_txt], attn[:, n_txt:]
        img = img + im1_gate * self.img_attn.proj.forward_chunked(img_attn, token_chunk)
        del img_attn

        # Chunked img_mlp with weights dequantized once outside the loop.
        mlp_fc1: ScaledFP8LoRALinear = self.img_mlp[0]  # type: ignore[assignment]
        mlp_act: nn.Module = self.img_mlp[1]
        mlp_fc2: ScaledFP8LoRALinear = self.img_mlp[2]  # type: ignore[assignment]
        w_fc1 = mlp_fc1._dequant_weight(img.dtype)
        b_fc1 = mlp_fc1._bias_for(img.dtype)
        w_fc2 = mlp_fc2._dequant_weight(img.dtype)
        b_fc2 = mlp_fc2._bias_for(img.dtype)
        try:
            for s in range(0, n_img, step):
                e = min(n_img, s + step)
                sub = (1.0 + im2_scale) * self.img_norm2(img[:, s:e]) + im2_shift
                h1 = mlp_act(mlp_fc1.forward_with_weight(sub, w_fc1, b_fc1))
                del sub
                img[:, s:e] = img[:, s:e] + im2_gate * mlp_fc2.forward_with_weight(h1, w_fc2, b_fc2)
                del h1
        finally:
            del w_fc1, w_fc2

        txt = txt + tm1_gate * self.txt_attn.proj(txt_attn)
        del txt_attn, attn
        txt = txt + tm2_gate * self.txt_mlp((1.0 + tm2_scale) * self.txt_norm2(txt) + tm2_shift)
        return img, txt


class SingleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = ScaledFP8LoRALinear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim * 2, bias=False)
        self.linear2 = ScaledFP8LoRALinear(hidden_size + self.mlp_hidden_dim, hidden_size, bias=False)
        self.norm = QKNorm(head_dim)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp_act = SiLUActivation()

    def forward(
        self,
        x: torch.Tensor,
        pe: torch.Tensor,
        mod: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        sla_module: Any | None = None,
        token_chunk: int = 4096,
    ) -> torch.Tensor:
        mod_shift, mod_scale, mod_gate = mod
        b, n, hs = x.shape
        head_dim = hs // self.num_heads
        step = int(token_chunk) if token_chunk > 0 else n

        q = torch.empty((b, self.num_heads, n, head_dim), dtype=x.dtype, device=x.device)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        mlp_buf = torch.empty((b, n, self.mlp_hidden_dim), dtype=x.dtype, device=x.device)

        w1 = self.linear1._dequant_weight(x.dtype)
        b1 = self.linear1._bias_for(x.dtype)
        try:
            for s in range(0, n, step):
                e = min(n, s + step)
                xm = (1.0 + mod_scale) * self.pre_norm(x[:, s:e]) + mod_shift
                out1 = self.linear1.forward_with_weight(xm, w1, b1)
                del xm
                iq, ik, iv = out1[..., : 3 * hs].view(b, e - s, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
                iq, ik = self.norm(iq, ik)
                q[:, :, s:e] = iq
                k[:, :, s:e] = ik
                v[:, :, s:e] = iv
                mlp_buf[:, s:e] = self.mlp_act(out1[..., 3 * hs :])
                del out1, iq, ik, iv
        finally:
            del w1

        apply_rope_inplace(q, k, pe, token_chunk=token_chunk)
        attn = flux2_attention(q, k, v, sla_module=sla_module)
        del q, k, v

        w2 = self.linear2._dequant_weight(x.dtype)
        b2 = self.linear2._bias_for(x.dtype)
        try:
            for s in range(0, n, step):
                e = min(n, s + step)
                out2 = self.linear2.forward_with_weight(torch.cat((attn[:, s:e], mlp_buf[:, s:e]), dim=-1), w2, b2)
                x[:, s:e] = x[:, s:e] + mod_gate * out2
                del out2
        finally:
            del w2
        del attn, mlp_buf
        return x


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = ScaledFP8LoRALinear(hidden_size, out_channels, bias=False)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            ScaledFP8LoRALinear(hidden_size, 2 * hidden_size, bias=False),
        )

    def forward(self, x: torch.Tensor, vec: torch.Tensor, token_chunk: int = 4096) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        if shift.ndim == 2:
            shift = shift[:, None, :]
            scale = scale[:, None, :]
        w_eff = self.linear._dequant_weight(x.dtype)
        b_eff = self.linear._bias_for(x.dtype)
        try:
            if token_chunk <= 0 or x.shape[1] <= token_chunk:
                return self.linear.forward_with_weight((1.0 + scale) * self.norm_final(x) + shift, w_eff, b_eff)
            b, n, _ = x.shape
            out = torch.empty((b, n, self.linear.out_features), dtype=x.dtype, device=x.device)
            for s in range(0, n, token_chunk):
                e = min(n, s + token_chunk)
                sub = (1.0 + scale) * self.norm_final(x[:, s:e]) + shift
                out[:, s:e] = self.linear.forward_with_weight(sub, w_eff, b_eff)
            return out
        finally:
            del w_eff


class Flux2Klein9B(nn.Module):
    """Standalone FLUX.2-Klein-Base-9B DiT matching `flux-2-klein-base-9b-fp8.safetensors`."""

    def __init__(self, params: Klein9BParams | None = None) -> None:
        super().__init__()
        params = params or Klein9BParams()
        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = params.in_channels
        self.hidden_size = params.hidden_size
        self.num_heads = params.num_heads
        pe_dim = params.hidden_size // params.num_heads

        self.pe_embedder = EmbedND(dim=pe_dim, theta=params.theta, axes_dim=params.axes_dim)
        self.img_in = ScaledFP8LoRALinear(self.in_channels, self.hidden_size, bias=False)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size, disable_bias=True)
        self.txt_in = ScaledFP8LoRALinear(params.context_in_dim, self.hidden_size, bias=False)

        self.double_blocks = nn.ModuleList(
            [DoubleStreamBlock(self.hidden_size, self.num_heads, params.mlp_ratio) for _ in range(params.depth)]
        )
        self.single_blocks = nn.ModuleList(
            [SingleStreamBlock(self.hidden_size, self.num_heads, params.mlp_ratio) for _ in range(params.depth_single_blocks)]
        )

        self.double_stream_modulation_img = Modulation(self.hidden_size, double=True, disable_bias=True)
        self.double_stream_modulation_txt = Modulation(self.hidden_size, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(self.hidden_size, double=False, disable_bias=True)
        self.final_layer = LastLayer(self.hidden_size, self.out_channels)
        self._stream_single_blocks = False

    def set_single_blocks_streaming(self, enabled: bool, device: torch.device | str = "cuda") -> None:
        """Keep `single_blocks` on CPU and stream one block at a time when free VRAM is tight."""
        target = bool(enabled)
        if target == self._stream_single_blocks:
            return
        self._stream_single_blocks = target
        dst = "cpu" if target else device
        for blk in self.single_blocks:
            blk.to(dst)
        if target and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_fp8_safetensors(self, sft_path: str | Path, device: torch.device | str = "cpu") -> None:
        """Load all 417 tensors from `flux-2-klein-base-9b-fp8.safetensors` without bloating FP8 to BF16."""
        sd = load_safetensors(str(sft_path), device=str(device))
        modules_dict = dict(self.named_modules())
        params_dict = dict(self.named_parameters())

        loaded_linear = 0
        loaded_norm = 0
        for mod_name, mod in modules_dict.items():
            if isinstance(mod, ScaledFP8LoRALinear):
                w_key = f"{mod_name}.weight"
                if w_key not in sd:
                    raise KeyError(f"Missing FLUX.2 weight key: {w_key}")
                ws_key = f"{mod_name}.weight_scale"
                b_key = f"{mod_name}.bias"
                mod.load_fp8_or_bf16(sd[w_key], sd.get(ws_key), sd.get(b_key))
                loaded_linear += 1

        for p_name in list(params_dict.keys()):
            if p_name.endswith(".scale") and p_name in sd:
                parent_name, attr = p_name.rsplit(".", 1)
                parent_mod = modules_dict[parent_name]
                setattr(
                    parent_mod,
                    attr,
                    nn.Parameter(sd[p_name].detach().to(dtype=torch.bfloat16), requires_grad=False),
                )
                loaded_norm += 1

        del sd
        log.info("UltraTex FLUX.2 Klein 9B loaded: %d linear layers (FP8), %d RMSNorm scales", loaded_linear, loaded_norm)

    def apply_peft_lora_dict(self, lora_sd: dict[str, torch.Tensor] | None, strength: float = 1.0) -> int:
        """Attach or clear PEFT LoRA (`base_model.model.<mod>.lora_{A,B}.default.weight`)."""
        modules_dict = dict(self.named_modules())
        for mod in modules_dict.values():
            if isinstance(mod, ScaledFP8LoRALinear):
                mod.clear_lora()
        if not lora_sd or strength == 0.0:
            return 0

        prefix = "base_model.model."
        patched = 0
        for key, down in lora_sd.items():
            if ".lora_A." not in key:
                continue
            mod_path = key[len(prefix) :].split(".lora_A.")[0] if key.startswith(prefix) else key.split(".lora_A.")[0]
            up_key = key.replace(".lora_A.", ".lora_B.")
            up = lora_sd.get(up_key)
            if up is None:
                continue
            target_mod = modules_dict.get(mod_path)
            if isinstance(target_mod, ScaledFP8LoRALinear):
                target_mod.set_lora(down, up, scale=strength)
                patched += 1
        return patched

    def forward(
        self,
        x: torch.Tensor,
        x_ids: torch.Tensor,
        timesteps: torch.Tensor,
        ctx: torch.Tensor,
        ctx_ids: torch.Tensor,
        *,
        sla_module: Any | None = None,
        token_chunk: int = 4096,
    ) -> torch.Tensor:
        n_txt = ctx.shape[1]
        t_emb = timestep_embedding(timesteps, 256)
        vec = self.time_in(t_emb)

        db_mod_img = self.double_stream_modulation_img(vec)
        db_mod_txt = self.double_stream_modulation_txt(vec)
        sb_mod, _ = self.single_stream_modulation(vec)

        img = self.img_in.forward_chunked(x, token_chunk)
        txt = self.txt_in(ctx)

        pe_x = self.pe_embedder(x_ids)
        pe_ctx = self.pe_embedder(ctx_ids)

        for block in self.double_blocks:
            img, txt = block(
                img,
                txt,
                pe_x,
                pe_ctx,
                db_mod_img,
                db_mod_txt,
                sla_module=sla_module,
                token_chunk=token_chunk,
            )

        seq = torch.cat((txt, img), dim=1)
        del txt, img
        pe = torch.cat((pe_ctx, pe_x), dim=2)
        del pe_ctx, pe_x

        for block in self.single_blocks:
            if self._stream_single_blocks:
                block.to(seq.device)
                seq = block(seq, pe, sb_mod, sla_module=sla_module, token_chunk=token_chunk)
                block.to("cpu")
            else:
                seq = block(seq, pe, sb_mod, sla_module=sla_module, token_chunk=token_chunk)
        del pe

        img_out = seq[:, n_txt:, ...]
        del seq
        return self.final_layer(img_out, vec, token_chunk=token_chunk)


# ==============================================================================
# 4. FLUX.2 AUTOENCODER + ULTRATEX FOREGROUND-AWARE DECODER
# ==============================================================================

def _swish(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


class _VAEAttnBlock(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)
        self.q = nn.Conv2d(in_channels, in_channels, 1)
        self.k = nn.Conv2d(in_channels, in_channels, 1)
        self.v = nn.Conv2d(in_channels, in_channels, 1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        b, c, h, w = q.shape
        q = rearrange(q, "b c h w -> b 1 (h w) c").contiguous()
        k = rearrange(k, "b c h w -> b 1 (h w) c").contiguous()
        v = rearrange(v, "b c h w -> b 1 (h w) c").contiguous()
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "b 1 (h w) c -> b c h w", h=h, w=w, c=c, b=b)
        return x + self.proj_out(out)


class _VAEResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(_swish(self.norm1(x)))
        h = self.conv2(_swish(self.norm2(h)))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class _VAEDownsample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0))


class _VAEUpsample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class _VAEEncoder(nn.Module):
    def __init__(self, ch: int = 128, ch_mult: tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2, z_channels: int = 32) -> None:
        super().__init__()
        self.quant_conv = nn.Conv2d(2 * z_channels, 2 * z_channels, 1)
        self.conv_in = nn.Conv2d(3, ch, 3, 1, 1)
        in_ch_mult = (1,) + ch_mult
        self.down = nn.ModuleList()
        block_in = ch
        for i_level in range(len(ch_mult)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(num_res_blocks):
                block.append(_VAEResnetBlock(block_in, block_out))
                block_in = block_out
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != len(ch_mult) - 1:
                down.downsample = _VAEDownsample(block_in)
            self.down.append(down)
        self.mid = nn.Module()
        self.mid.block_1 = _VAEResnetBlock(block_in, block_in)
        self.mid.attn_1 = _VAEAttnBlock(block_in)
        self.mid.block_2 = _VAEResnetBlock(block_in, block_in)
        self.norm_out = nn.GroupNorm(32, block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, 2 * z_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for i_level, down in enumerate(self.down):
            for blk in down.block:
                h = blk(h)
            if i_level != len(self.down) - 1:
                h = down.downsample(h)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        h = self.conv_out(_swish(self.norm_out(h)))
        return self.quant_conv(h)


class _VAEDecoder(nn.Module):
    def __init__(self, ch: int = 128, ch_mult: tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2, z_channels: int = 32) -> None:
        super().__init__()
        self.post_quant_conv = nn.Conv2d(z_channels, z_channels, 1)
        block_in = ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(z_channels, block_in, 3, 1, 1)
        self.mid = nn.Module()
        self.mid.block_1 = _VAEResnetBlock(block_in, block_in)
        self.mid.attn_1 = _VAEAttnBlock(block_in)
        self.mid.block_2 = _VAEResnetBlock(block_in, block_in)
        self.up = nn.ModuleList()
        for i_level in reversed(range(len(ch_mult))):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(num_res_blocks + 1):
                block.append(_VAEResnetBlock(block_in, block_out))
                block_in = block_out
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = _VAEUpsample(block_in)
            self.up.insert(0, up)
        self.norm_out = nn.GroupNorm(32, block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, 3, 3, 1, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(self.post_quant_conv(z))
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        for i_level in reversed(range(len(self.up))):
            for blk in self.up[i_level].block:
                h = blk(h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)
        return self.conv_out(_swish(self.norm_out(h)))


class Flux2AutoEncoder(nn.Module):
    """FLUX.2 AutoEncoder (`flux2-vae.safetensors`) + UltraTex `ultratex_flux2_decoder.pt`."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _VAEEncoder()
        self.decoder = _VAEDecoder()
        self.bn_eps = 1e-4
        self.bn = nn.BatchNorm2d(128, eps=self.bn_eps, momentum=0.1, affine=False, track_running_stats=True)

    @staticmethod
    def _convert_diffusers_vae_key(k: str, v: torch.Tensor) -> tuple[str, torch.Tensor]:
        """Convert Diffusers `flux2-vae.safetensors` keys/shapes into BFL `Flux2AutoEncoder` format."""
        import re

        if k.startswith("quant_conv."):
            return f"encoder.{k}", v
        if k.startswith("post_quant_conv."):
            return f"decoder.{k}", v

        nk = k
        nk = nk.replace(".conv_norm_out.", ".norm_out.")
        nk = nk.replace(".conv_shortcut.", ".nin_shortcut.")
        nk = nk.replace(".mid_block.resnets.0.", ".mid.block_1.")
        nk = nk.replace(".mid_block.resnets.1.", ".mid.block_2.")
        nk = nk.replace(".mid_block.attentions.0.group_norm.", ".mid.attn_1.norm.")
        for proj_src, proj_dst in (("to_q", "q"), ("to_k", "k"), ("to_v", "v"), ("to_out.0", "proj_out")):
            token = f".mid_block.attentions.0.{proj_src}."
            if token in nk:
                nk = nk.replace(token, f".mid.attn_1.{proj_dst}.")
                if nk.endswith(".weight") and v.ndim == 2:
                    v = v.unsqueeze(-1).unsqueeze(-1)
                return nk, v

        m_down = re.match(r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", nk)
        if m_down:
            return f"encoder.down.{m_down.group(1)}.block.{m_down.group(2)}.{m_down.group(3)}", v
        m_ds = re.match(r"^encoder\.down_blocks\.(\d+)\.downsamplers\.0\.(.+)$", nk)
        if m_ds:
            return f"encoder.down.{m_ds.group(1)}.downsample.{m_ds.group(2)}", v

        m_up = re.match(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", nk)
        if m_up:
            bfl_idx = 3 - int(m_up.group(1))
            return f"decoder.up.{bfl_idx}.block.{m_up.group(2)}.{m_up.group(3)}", v
        m_us = re.match(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.(.+)$", nk)
        if m_us:
            bfl_idx = 3 - int(m_us.group(1))
            return f"decoder.up.{bfl_idx}.upsample.{m_us.group(2)}", v

        return nk, v

    def load_weights(self, vae_sft_path: str | Path, fg_decoder_pt_path: str | Path) -> None:
        raw_sd = load_safetensors(str(vae_sft_path), device="cpu")
        remapped: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            nk, nv = self._convert_diffusers_vae_key(k, v)
            remapped[nk] = nv
        self.load_state_dict(remapped, strict=True)

        dec_sd = torch.load(str(fg_decoder_pt_path), map_location="cpu", weights_only=True)
        self.decoder.load_state_dict(dec_sd, strict=True)
        self.eval()
        log.info("UltraTex FLUX.2 VAE + Foreground Decoder loaded cleanly (strict=True)")

    @torch.no_grad()
    def encode_tile_uint8(self, tile_rgb_u8: torch.Tensor | Any, device: torch.device) -> torch.Tensor:
        """Encode `[H, W, 3]` uint8 or `[1, 3, H, W]` float `[-1, 1]` into `[1, 128, H//16, W//16]`."""
        if not torch.is_tensor(tile_rgb_u8):
            t = torch.from_numpy(tile_rgb_u8).permute(2, 0, 1)[None].to(device=device, dtype=torch.float32)
            x = (t / 127.5) - 1.0
        elif tile_rgb_u8.ndim == 3:
            x = (tile_rgb_u8.permute(2, 0, 1)[None].to(device=device, dtype=torch.float32) / 127.5) - 1.0
        else:
            x = tile_rgb_u8.to(device=device, dtype=torch.float32)
        vae_dtype = next(self.encoder.parameters()).dtype
        moments = self.encoder(x.to(dtype=vae_dtype)).float()
        mean = torch.chunk(moments, 2, dim=1)[0]
        z = rearrange(mean, "b c (i pi) (j pj) -> b (c pi pj) i j", pi=2, pj=2)
        self.bn.eval()
        r_mean = self.bn.running_mean.to(device=z.device, dtype=torch.float32).view(1, -1, 1, 1)
        r_var = self.bn.running_var.to(device=z.device, dtype=torch.float32).view(1, -1, 1, 1)
        return (z - r_mean) / torch.sqrt(r_var + self.bn_eps)

    @torch.no_grad()
    def decode_tile(self, z_tile: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Decode `[1, 128, h, w]` normalized latent into `[H, W, 3]` float32 `[0, 1]`."""
        z = z_tile.to(device=device, dtype=torch.float32)
        r_mean = self.bn.running_mean.to(device=device, dtype=torch.float32).view(1, -1, 1, 1)
        r_var = self.bn.running_var.to(device=device, dtype=torch.float32).view(1, -1, 1, 1)
        z = z * torch.sqrt(r_var + self.bn_eps) + r_mean
        z_unpatch = rearrange(z, "b (c pi pj) i j -> b c (i pi) (j pj)", pi=2, pj=2)
        vae_dtype = next(self.decoder.parameters()).dtype
        dec = self.decoder(z_unpatch.to(dtype=vae_dtype)).float().clamp(-1.0, 1.0)
        return ((dec[0].permute(1, 2, 0) + 1.0) * 0.5).cpu()
