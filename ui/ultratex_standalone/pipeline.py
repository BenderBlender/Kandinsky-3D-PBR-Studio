"""Standalone Native Windows UltraTex FLUX.2 Pipeline & GPU 4K Hybrid Baker.

Executes end-to-end inside Kandinsky3D Studio without WSL or UniForge3D server dependencies:
  1. Smart UV unwrap (reuses cached `uv_prepared.glb` or `_prepare_mesh_uv_smart` with xatlas / Blender SmartUV).
  2. Pure-CUDA TexVerse G-buffer preparation + FFT IoU reference placement (`1 side` or `4 sides` turnaround).
  3. FLUX.2-Klein-Base-9B (FP8 ~9.1 GB) + Foreground VAE + dynamic PEFT LoRA (`albedo` & `mr`),
     Background Token Dropping, chunked MLPs (`token_chunk=4096`), and Triton SLA sparse attention.
  4. Optional 2nd pass `+45 deg` rotated rig (`el=15 deg`) with `Δcos` 'пурпур' RePaint mask (`denoise=0.60`).
  5. Segmented CIE Lab `bottom_tone` ("Сторож низа") arbitrated by side views.
  6. CUDA GPU 4K Hybrid Baker (`IoU >= 0.97` silhouette gate, `12px` white-rim cleanup, `facing^7 + first_wins=2.0`)
     + optional 4-sides soft front-dominant merge (`front_own=0.22`) + optional Source Color Match ("Цвет с исходника").
"""

from __future__ import annotations

import gc
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import trimesh
from einops import rearrange
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from scipy import ndimage

from ui.config import MODELS_DIR, TMP_DIR
from ui.highpoly_pbr import (
    compute_position_welded_normals,
    compute_uv_chart_ids_edge_connected,
    dilate_rgb_gutters_chart_safe,
    export_pbr_glb_with_normals_and_tangents,
    fast_rasterize_uv_surface,
)
from ui.supertex_enhancer import (
    apply_source_color_match,
    bake_multiview_frequency_hybrid_gpu,
    cure_bottom_view_lab_by_side_arbiter,
    srgb_to_lab,
)

from .flux2_backbone import Flux2AutoEncoder, Flux2Klein9B, get_sla_or_none
from .texverse_gbuffer import (
    GRID_ORDER,
    VIEW_NAMES,
    UltraTexPrepData,
    build_ultratex_prep,
    make_camera_layers_from_prep,
    render_atlas_to_rig_views_cuda,
    rotate_ultratex_prep,
    view_matrix,
)

REQUIRED_ULTRATEX_FILES = (
    "flux-2-klein-base-9b-fp8.safetensors",
    "flux2-vae.safetensors",
    "ultratex_flux2.safetensors",
    "ultratex_flux2_mr.safetensors",
    "ultratex_flux2_decoder.pt",
    "ultratex-empty-flux2.pt",
)


def resolve_ultratex_weights_dir(custom_dir: str | Path | None = None) -> Path:
    """Resolve and validate the local `models/UltraTex-FLUX2` directory."""
    cand = Path(custom_dir) if custom_dir else (MODELS_DIR / "UltraTex-FLUX2")
    missing = [f for f in REQUIRED_ULTRATEX_FILES if not (cand / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Не найдены локальные веса UltraTex FLUX.2 в {cand}: {', '.join(missing)}"
        )
    return cand


def uno_schedule(num_steps: int, image_seq_len: int, base_shift: float = 0.5, max_shift: float = 1.15) -> list[float]:
    t = torch.linspace(1.0, 0.0, int(num_steps) + 1, dtype=torch.float64)
    slope = (max_shift - base_shift) / (4096.0 - 256.0)
    mu = slope * float(image_seq_len) + (base_shift - slope * 256.0)
    shifted = []
    for val in t.tolist():
        if val >= 1.0 - 1e-9:
            shifted.append(1.0)
        elif val <= 1e-9:
            shifted.append(0.0)
        else:
            shifted.append(float(math.exp(mu) / (math.exp(mu) + ((1.0 / val) - 1.0))))
    return shifted


def _small_dilated_token_mask(rgba: np.ndarray, token_res: int) -> np.ndarray:
    """`alpha > 0` at `R // 16`, dilated with a `2x2` kernel matching `FluxPairedDatasetV2`."""
    pil_a = Image.fromarray(rgba).resize((token_res, token_res), Image.Resampling.BILINEAR).getchannel("A")
    m = np.asarray(pil_a, dtype=np.uint8) > 0
    d = m.copy()
    d[1:, :] |= m[:-1, :]
    d[:, 1:] |= m[:, :-1]
    d[1:, 1:] |= m[:-1, :-1]
    return d


def _paste_rgba_on_white(rgba: np.ndarray, size: int) -> np.ndarray:
    pil = Image.fromarray(rgba).resize((size, size), Image.Resampling.BILINEAR)
    bg = Image.new("RGB", (size, size), (255, 255, 255))
    bg.paste(pil, mask=pil.getchannel("A"))
    return np.asarray(bg, dtype=np.uint8)


def _assemble_2x3_grid(tiles: list[Any] | np.ndarray) -> np.ndarray:
    return np.concatenate(
        [np.concatenate([tiles[v] for v in row], axis=1) for row in GRID_ORDER],
        axis=0,
    )


def _compute_bottom_side_arbiter_ring(
    prep: UltraTexPrepData,
    albedo_views_01: np.ndarray,
    uv_pos_norm: np.ndarray,
    uv_nrm_norm: np.ndarray,
) -> np.ndarray:
    """Project 4 horizontal side views' CIE Lab `L*` onto Bottom view (`view 5`) pixels (`ring_l`)."""
    R = int(albedo_views_01.shape[1])
    dep5 = (
        prep.depths[5]
        if prep.depths.shape[1] == R
        else np.asarray(
            Image.fromarray(prep.depths[5]).resize((R, R), Image.Resampling.NEAREST), dtype=np.float32
        )
    )
    mask5 = (
        prep.masks[5]
        if prep.masks.shape[1] == R
        else (
            np.asarray(Image.fromarray(prep.normal_rgba[5, ..., 3]).resize((R, R), Image.Resampling.NEAREST)) > 127
        )
    )

    def _proj_view(v_i: int):
        mv = view_matrix(v_i, prep.rig)
        cp = uv_pos_norm @ mv[:3, :3].T + mv[:3, 3]
        z = -cp[:, 2]
        f_px = (6400.0 / 4096.0) * float(R)
        u = 0.5 * R + f_px * cp[:, 0] / np.maximum(z, 1e-5)
        v = 0.5 * R - f_px * cp[:, 1] / np.maximum(z, 1e-5)
        ui = np.clip(np.floor(u).astype(np.int32), 0, R - 1)
        vi = np.clip(np.floor(v).astype(np.int32), 0, R - 1)
        dep_v = (
            prep.depths[v_i]
            if prep.depths.shape[1] == R
            else np.asarray(
                Image.fromarray(prep.depths[v_i]).resize((R, R), Image.Resampling.NEAREST), dtype=np.float32
            )
        )
        m_v = (
            prep.masks[v_i]
            if prep.masks.shape[1] == R
            else (
                np.asarray(Image.fromarray(prep.normal_rgba[v_i, ..., 3]).resize((R, R), Image.Resampling.NEAREST))
                > 127
            )
        )
        cam_c = np.linalg.inv(mv)[:3, 3]
        to_c = cam_c[None, :] - uv_pos_norm
        to_c /= np.maximum(np.linalg.norm(to_c, axis=-1, keepdims=True), 1e-8)
        cos = (uv_nrm_norm * to_c).sum(axis=-1)
        ok = (u >= 0) & (u < R) & (v >= 0) & (v < R) & m_v[vi, ui] & (np.abs(z - dep_v[vi, ui]) < 0.01) & (cos > 0.32)
        return ui, vi, ok, cos

    u5, v5, ok5, _ = _proj_view(5)
    acc = np.zeros((len(uv_pos_norm), 3), dtype=np.float32)
    wsum = np.zeros(len(uv_pos_norm), dtype=np.float32)
    for s_i in range(4):
        ui, vi, ok, cos = _proj_view(s_i)
        col = albedo_views_01[s_i][vi, ui, :3]
        w = np.where(ok, np.clip(cos, 0.0, 1.0) ** 2, 0.0)
        acc += w[:, None] * col
        wsum += w

    both = ok5 & (wsum > 1e-4)
    ring = np.full((R, R), np.nan, dtype=np.float32)
    if np.any(both):
        l_vals = srgb_to_lab(acc[both] / wsum[both, None])[:, 0]
        cnt = np.zeros((R, R), dtype=np.float32)
        l_acc = np.zeros((R, R), dtype=np.float32)
        np.add.at(l_acc, (v5[both], u5[both]), l_vals)
        np.add.at(cnt, (v5[both], u5[both]), 1.0)
        have = (cnt > 0) & mask5
        ring[have] = l_acc[have] / cnt[have]
        if have.any() and (~have).any():
            dist, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
            near = (~have) & mask5 & (dist <= 3.0)
            ring[near] = ring[iy[near], ix[near]]
    return ring


class UltraTexStandaloneEngine:
    """Resident manager & sampler for standalone FLUX.2-Klein-Base-9B FP8 UltraTex on RTX 4090."""

    MIN_FREE_VRAM_GB = 12.2

    def __init__(self) -> None:
        self.dit: Flux2Klein9B | None = None
        self.vae: Flux2AutoEncoder | None = None
        self.lora_albedo_sd: dict[str, torch.Tensor] | None = None
        self.lora_mr_sd: dict[str, torch.Tensor] | None = None
        self.empty_ctx: torch.Tensor | None = None
        self.weights_dir: Path | None = None
        self.active_lora: str = ""

    def is_loaded(self) -> bool:
        return self.dit is not None and self.vae is not None

    def unload(self) -> None:
        self.active_lora = ""
        if self.dit is not None:
            del self.dit
            self.dit = None
        if self.vae is not None:
            del self.vae
            self.vae = None
        self.lora_albedo_sd = None
        self.lora_mr_sd = None
        self.empty_ctx = None
        self.weights_dir = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def offload_to_cpu(self) -> None:
        if self.dit is not None:
            self.dit.to("cpu")
        if self.vae is not None:
            self.vae.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_loaded(
        self,
        weights_dir: str | Path | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> None:
        wdir = resolve_ultratex_weights_dir(weights_dir)
        if self.is_loaded() and self.weights_dir == wdir:
            dit_dev = next(self.dit.parameters()).device
            if dit_dev.type != "cuda":
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                free_gb = free_bytes / (1024**3)
                if free_gb < self.MIN_FREE_VRAM_GB:
                    raise RuntimeError(
                        f"Недостаточно свободной VRAM для возврата UltraTex FLUX.2: свободно {free_gb:.1f} ГБ "
                        f"из {total_bytes / (1024**3):.1f} ГБ (требуется >= {self.MIN_FREE_VRAM_GB:.1f} ГБ)."
                    )
                if on_stage:
                    on_stage("Возврат UltraTex FLUX.2 (FP8) из RAM на GPU...")
                self.dit.to("cuda")
            return

        self.unload()
        if not torch.cuda.is_available():
            raise RuntimeError("UltraTex FLUX.2 требует NVIDIA CUDA GPU (RTX 4090).")

        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
        total_gb = total_bytes / (1024**3)
        if free_gb < self.MIN_FREE_VRAM_GB:
            raise RuntimeError(
                f"Недостаточно свободной VRAM для UltraTex FLUX.2: свободно {free_gb:.1f} ГБ из {total_gb:.1f} ГБ "
                f"(требуется >= {self.MIN_FREE_VRAM_GB:.1f} ГБ, чтобы не уйти в системный своп)."
            )

        if on_stage:
            on_stage("Загрузка UltraTex FLUX.2-Klein-Base-9B (FP8) и Foreground VAE...")

        emp = torch.load(wdir / "ultratex-empty-flux2.pt", map_location="cpu", weights_only=True)
        ctx_tensor = emp["conditioning"][0][0].detach().to(dtype=torch.bfloat16)
        if ctx_tensor.ndim == 2:
            ctx_tensor = ctx_tensor[None]

        vae = Flux2AutoEncoder()
        vae.load_weights(wdir / "flux2-vae.safetensors", wdir / "ultratex_flux2_decoder.pt")
        vae.to(dtype=torch.bfloat16)  # Halves 1536/2048px decode activations; bn math stays float32 inside encode/decode!

        dit = Flux2Klein9B()
        dit.load_fp8_safetensors(wdir / "flux-2-klein-base-9b-fp8.safetensors", device="cpu")
        dit.eval().to("cuda")

        self.lora_albedo_sd = load_safetensors(str(wdir / "ultratex_flux2.safetensors"), device="cpu")
        self.lora_mr_sd = load_safetensors(str(wdir / "ultratex_flux2_mr.safetensors"), device="cpu")
        self.dit = dit
        self.vae = vae
        self.empty_ctx = ctx_tensor
        self.weights_dir = wdir
        self.active_lora = ""

    def _activate_lora(self, kind: str, strength: float = 1.0) -> None:
        assert self.dit is not None
        tag = f"{kind}:{strength:.4f}"
        if self.active_lora == tag:
            return
        if kind == "albedo":
            self.dit.apply_peft_lora_dict(self.lora_albedo_sd, strength=strength)
        elif kind == "mr":
            self.dit.apply_peft_lora_dict(self.lora_mr_sd, strength=strength)
        else:
            self.dit.apply_peft_lora_dict(None, strength=0.0)
        self.active_lora = tag

    def _make_2d_ids(self, h: int, w: int, t_val: float, device: torch.device) -> torch.Tensor:
        ids = torch.zeros((h, w, 4), device=device, dtype=torch.float32)
        ids[..., 0] = float(t_val)
        ids[..., 1] = torch.arange(h, device=device, dtype=torch.float32)[:, None]
        ids[..., 2] = torch.arange(w, device=device, dtype=torch.float32)[None, :]
        return ids.reshape(1, h * w, 4)

    @torch.no_grad()
    def sample_six_views(
        self,
        prep: UltraTexPrepData,
        *,
        task: str = "albedo",          # "albedo" | "mr"
        resolution: int = 1536,
        steps: int = 22,
        seed: int = 42,
        lora_strength: float = 1.0,
        image_cfg: float = 1.0,
        sparse_topk: float = 0.20,
        token_chunk: int = 4096,
        init_views_u8: np.ndarray | None = None,
        denoise: float = 1.0,
        keep_mask: np.ndarray | None = None,
        on_step: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run UltraTex FLUX.2 multi-view diffusion -> `(views_01 [6,R,R,3] float32, masks [6,R,R] bool)`."""
        assert self.dit is not None and self.vae is not None and self.empty_ctx is not None
        device = torch.device("cuda")
        R = int(resolution)
        if R % 16 != 0:
            raise ValueError(f"UltraTex resolution must be divisible by 16, got {R}")
        s = R // 16

        # 1. Build 6-view normal tiles, reference tile, and 2x2-dilated foreground token masks
        normal_tiles = [_paste_rgba_on_white(prep.normal_rgba[v], R) for v in range(6)]
        ref_tile = _paste_rgba_on_white(prep.reference_rgba, R)
        masks_small = [_small_dilated_token_mask(prep.normal_rgba[v], s) for v in range(6)]
        masks_full = np.stack(
            [
                np.asarray(Image.fromarray(prep.normal_rgba[v, ..., 3]).resize((R, R), Image.Resampling.NEAREST)) > 0
                for v in range(6)
            ],
            axis=0,
        )
        mask_target = _assemble_2x3_grid(masks_small).astype(bool)  # (2s, 3s)
        mask_ref = _small_dilated_token_mask(prep.reference_rgba, s).astype(bool)  # (s, s)

        # 2. Offload single_blocks (~6.2 GB) to CPU while VAE runs on CUDA so 1536/2048px never spikes VRAM!
        self.dit.set_single_blocks_streaming(True)
        torch.cuda.empty_cache()
        self.vae.to(device=device, dtype=torch.bfloat16)
        try:
            norm_lats = [self.vae.encode_tile_uint8(t, device) for t in normal_tiles]
            ref_lat = self.vae.encode_tile_uint8(ref_tile, device)  # [1, 128, s, s]
            bg_tile_lat = self.vae.encode_tile_uint8(np.zeros((R, R, 3), dtype=np.uint8), device)
            init_lats = None
            if init_views_u8 is not None:
                init_lats = [
                    self.vae.encode_tile_uint8(
                        np.asarray(Image.fromarray(init_views_u8[v]).resize((R, R), Image.Resampling.BILINEAR), dtype=np.uint8),
                        device,
                    )
                    for v in range(6)
                ]
        finally:
            self.vae.to("cpu")
            torch.cuda.empty_cache()

        def _tiles_to_2x3_lat(tile_list: list[torch.Tensor]) -> torch.Tensor:
            rows = [torch.cat([tile_list[v] for v in row], dim=-1) for row in GRID_ORDER]
            return torch.cat(rows, dim=-2)  # [1, 128, 2s, 3s]

        normal_grid_lat = _tiles_to_2x3_lat(norm_lats)
        bg_grid_lat = bg_tile_lat.repeat(1, 1, 2, 3)
        th, tw = 2 * s, 3 * s

        norm_tok = rearrange(normal_grid_lat, "b c h w -> b (h w) c")
        ref_tok = rearrange(ref_lat, "b c h w -> b (h w) c")
        bg_tok = rearrange(bg_grid_lat, "b c h w -> b (h w) c")
        del norm_lats, normal_grid_lat, ref_lat, bg_tile_lat, bg_grid_lat

        # 3. Foreground token pruning (t=0 target, t=10 normal atlas, t=20 reference image)
        tgt_idx = torch.from_numpy(np.flatnonzero(mask_target.reshape(-1))).to(device=device, dtype=torch.int64)
        norm_idx = tgt_idx
        ref_idx = torch.from_numpy(np.flatnonzero(mask_ref.reshape(-1))).to(device=device, dtype=torch.int64)
        if len(tgt_idx) == 0 or len(ref_idx) == 0:
            raise ValueError("UltraTex: пустая маска силуэта меша или референса после обрезки")

        n_fg = int(len(tgt_idx))
        n_norm = int(len(norm_idx))

        target_ids_all = self._make_2d_ids(th, tw, 0.0, device)
        norm_ids_all = self._make_2d_ids(th, tw, 10.0, device)
        ref_ids_all = self._make_2d_ids(s, s, 20.0, device)

        refs_d = torch.cat([norm_tok[:, norm_idx], ref_tok[:, ref_idx]], dim=1).to(dtype=torch.bfloat16)
        refs_ids = torch.cat([norm_ids_all[:, norm_idx], ref_ids_all[:, ref_idx]], dim=1)
        x_ids = torch.cat([target_ids_all[:, tgt_idx], refs_ids], dim=1)
        use_img_cfg = abs(float(image_cfg) - 1.0) > 1e-3
        x_ids_uncond = torch.cat([target_ids_all[:, tgt_idx], refs_ids[:, :n_norm]], dim=1) if use_img_cfg else None

        ctx_d = self.empty_ctx.to(device=device, dtype=torch.bfloat16)
        ctx_ids = torch.zeros((1, ctx_d.shape[1], 4), device=device, dtype=torch.float32)
        ctx_ids[0, :, 3] = torch.arange(ctx_d.shape[1], device=device, dtype=torch.float32)

        # 4. Initial noise + UNO schedule + optional SDEdit/RePaint
        gen = torch.Generator("cpu").manual_seed(int(seed))
        x = torch.randn((1, th * tw, 128), generator=gen, dtype=torch.float32).to(device)
        noise_init = x.clone() if (init_lats is not None and keep_mask is not None) else None

        # Use capped 1536 schedule at 2048 so bottom view does not over-darken from extreme high-noise shift (P-164)
        sched_r = min(R, 1536)
        sched_len = ((sched_r * 3) // 8) * ((sched_r * 2) // 8) // 256
        timesteps = uno_schedule(steps, sched_len)

        start_step = 0
        x0_init_tok = None
        keep_fg = None
        if init_lats is not None:
            x0_init_tok = rearrange(_tiles_to_2x3_lat(init_lats), "b c h w -> b (h w) c")
            del init_lats
            if denoise < 0.999:
                start_step = next((i for i, tv in enumerate(timesteps[:-1]) if tv <= float(denoise)), max(0, len(timesteps) - 2))
                t0_val = timesteps[start_step]
                x = (1.0 - t0_val) * x0_init_tok + t0_val * x
            if keep_mask is not None:
                km_small = [
                    np.asarray(
                        Image.fromarray(np.clip(keep_mask[v] * 255.0, 0, 255).astype(np.uint8)).resize(
                            (s, s), Image.Resampling.BOX
                        ),
                        dtype=np.float32,
                    )
                    / 255.0
                    for v in range(6)
                ]
                keep_all = torch.from_numpy(_assemble_2x3_grid(km_small).reshape(-1)).to(device=device, dtype=torch.float32)
                keep_fg = keep_all[tgt_idx][None, :, None]

        # 5. Activate PEFT LoRA (`albedo` or `mr`) and check live VRAM headroom before step 0
        self._activate_lora(task, strength=lora_strength)
        sla_mod = get_sla_or_none(sparse_topk)

        free_b, total_b = torch.cuda.mem_get_info()
        total_tok = int(x_ids.shape[1] + ctx_d.shape[1])
        est_act_gb = (total_tok * 4096 * 2 * 9.0) / (1024**3)
        try:
            vram_frac = float(os.environ.get("KANDINSKY3D_VRAM_FRACTION", "0.80"))
        except ValueError:
            vram_frac = 0.80
        cap_gb = (total_b / (1024**3)) * vram_frac if (0.30 <= vram_frac < 0.99) else (total_b / (1024**3) - 2.4)
        usable_free_gb = min(free_b / (1024**3) - 2.4, cap_gb - torch.cuda.memory_allocated() / (1024**3))
        if self.dit._stream_single_blocks:
            sb_gb = sum(p.numel() * p.element_size() for p in self.dit.single_blocks.parameters()) / (1024**3)
            usable_free_gb -= sb_gb
        stream_blocks = usable_free_gb < est_act_gb
        self.dit.set_single_blocks_streaming(stream_blocks, device=device)

        total_eff = max(1, int(steps) - start_step)
        done_eff = 0
        for i, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):
            if i < start_step:
                continue
            x_fg = x[:, tgt_idx]
            inp = torch.cat([x_fg.to(torch.bfloat16), refs_d], dim=1)
            t_vec = torch.full((1,), float(t_curr), device=device, dtype=torch.bfloat16)
            pred = self.dit(
                inp,
                x_ids,
                t_vec,
                ctx_d,
                ctx_ids,
                sla_module=sla_mod,
                token_chunk=int(token_chunk),
            )[:, :n_fg].float()

            if use_img_cfg and x_ids_uncond is not None:
                inp_u = torch.cat([x_fg.to(torch.bfloat16), refs_d[:, :n_norm]], dim=1)
                pred_u = self.dit(
                    inp_u,
                    x_ids_uncond,
                    t_vec,
                    ctx_d,
                    ctx_ids,
                    sla_module=sla_mod,
                    token_chunk=int(token_chunk),
                )[:, :n_fg].float()
                pred = pred_u + float(image_cfg) * (pred - pred_u)

            x_next = x_fg + float(t_prev - t_curr) * pred
            if keep_fg is not None and x0_init_tok is not None and noise_init is not None:
                known = (1.0 - float(t_prev)) * x0_init_tok[:, tgt_idx] + float(t_prev) * noise_init[:, tgt_idx]
                x_next = keep_fg * known + (1.0 - keep_fg) * x_next
            x[:, tgt_idx] = x_next

            # Drain the CUDA queue once per step so Windows WDDM desktop frames never lag behind a multi-step backlog.
            torch.cuda.synchronize()
            done_eff += 1
            if on_step:
                on_step(done_eff, total_eff)

        # 6. Scatter foreground back into black-background latent & tile-by-tile VAE decode
        out_tok = bg_tok.clone()
        out_tok[:, tgt_idx] = x[:, tgt_idx]
        grid_lat = rearrange(out_tok, "b (h w) c -> b c h w", h=th, w=tw)
        del x, out_tok, refs_d, ctx_d, noise_init, x0_init_tok
        torch.cuda.empty_cache()

        tiles_lat: list[torch.Tensor] = [torch.empty(0)] * 6
        for r_i, row in enumerate(GRID_ORDER):
            for c_i, v_idx in enumerate(row):
                tiles_lat[v_idx] = grid_lat[:, :, r_i * s : (r_i + 1) * s, c_i * s : (c_i + 1) * s].clone()
        del grid_lat

        views_out = np.ones((6, R, R, 3), dtype=np.float32)
        # Offload single_blocks (~6.2 GB) to CPU so 1536/2048px bfloat16 VAE decode stays ~6 GB total!
        self.dit.set_single_blocks_streaming(True)
        torch.cuda.empty_cache()
        self.vae.to(device=device, dtype=torch.bfloat16)
        try:
            for v_idx in range(6):
                dec_01 = self.vae.decode_tile(tiles_lat[v_idx], device).numpy()
                m_f = masks_full[v_idx][..., None].astype(np.float32)
                views_out[v_idx] = dec_01 * m_f + (1.0 - m_f)
        finally:
            self.vae.to("cpu")
            torch.cuda.empty_cache()

        return views_out, masks_full


def _save_views_contact_sheet(views_01: np.ndarray, dst: Path) -> None:
    """Save `(6, R, R, 3)` views in `3 rows x 2 cols` Studio contact-sheet order (`0..5`)."""
    u8 = np.clip(np.round(views_01 * 255.0), 0, 255).astype(np.uint8)
    # Downscale huge sheets (>1024 per tile) slightly ONLY if > 2048 so PNG write stays fast; keep full up to 2048
    rows = [np.concatenate([u8[i], u8[i + 1]], axis=1) for i in (0, 2, 4)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0), mode="RGB").save(dst)


def run_ultratex_job(
    *,
    engine: UltraTexStandaloneEngine,
    uv_mesh: trimesh.Trimesh,
    uv_report: dict[str, Any],
    reference_rgba_list: list[Image.Image],   # length 1 (front) or 4 (front, right, back, left)
    params: dict[str, Any],
    d_input: Path,
    d_tex: Path,
    emit_cb: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Run full standalone UltraTex FLUX.2 + GPU 4K Hybrid + optional Source Color Match on `uv_mesh`."""
    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    artifacts: dict[str, Any] = {}

    resolution = int(params.get("ultratex_resolution", 1536))
    uv_res = int(params.get("uv_resolution", 4096))
    steps = int(params.get("num_inference_steps", 22))
    mr_steps = int(params.get("mr_inference_steps", max(12, round(steps * 0.72))))
    seed = int(params.get("seed", 42))
    lora_strength = float(params.get("ultratex_lora_strength", 1.0))
    image_cfg = float(params.get("ultratex_image_cfg", 1.0))
    generate_pbr_mr = bool(params.get("ultratex_pbr_mr", True))
    second_pass_45 = bool(params.get("ultratex_second_pass_45", True))
    second_pass_el = float(params.get("ultratex_second_pass_elevation", 15.0))
    second_pass_denoise = float(params.get("ultratex_second_pass_denoise", 0.60))
    use_bottom_cure = bool(params.get("bottom_cure", True))
    use_hybrid_4k = bool(params.get("ultratex_hybrid_4k", True))
    want_upscale_2x = bool(params.get("ultratex_upscale_2x", False))
    first_wins = float(params.get("hybrid_first_wins", 2.0))
    group_sharpness = float(params.get("hybrid_group_sharpness", 7.0))
    white_rim_px = float(params.get("white_rim_px", 12.0))
    use_source_color = bool(params.get("source_color_match", False))
    source_color_strength = float(params.get("source_color_strength", 0.90))
    source_color_flow = float(params.get("source_color_flow", 0.005))
    sparse_topk = float(params.get("ultratex_sparse_topk", 0.20))
    token_chunk = int(params.get("ultratex_token_chunk", 4096))
    front_own = float(params.get("ultratex_front_own", 0.22))

    sides = 4 if len(reference_rgba_list) >= 4 else 1
    # Azimuths in glTF Y-up: 0=front (+Z), 90=right (+X), 180=back (-Z), 270=left (-X)
    side_azimuths = (0.0, 90.0, 180.0, 270.0) if sides == 4 else (0.0,)

    v_orig = np.asarray(uv_mesh.vertices, dtype=np.float32)
    f_orig = np.asarray(uv_mesh.faces, dtype=np.int64)
    uv_orig = np.asarray(uv_mesh.visual.uv, dtype=np.float32)
    n_orig = compute_position_welded_normals(v_orig, f_orig)
    chart_ids, _ = compute_uv_chart_ids_edge_connected(f_orig)

    # 1. Prepare TexVerse G-buffers for 1 or 4 sides BEFORE loading FLUX.2 DiT
    t0 = time.perf_counter()
    emit_cb({"type": "stage", "stage": "ultratex_prep", "message": f"Подготовка G-буфера TexVerse ({resolution}px, сторон: {sides})..."})
    preps: list[UltraTexPrepData] = []
    for k_side, az in enumerate(side_azimuths):
        if abs(az) < 1e-6:
            v_side, n_side = v_orig, n_orig
        else:
            a_rad = math.radians(-az)
            rot = np.array(
                [[math.cos(a_rad), 0.0, math.sin(a_rad)], [0.0, 1.0, 0.0], [-math.sin(a_rad), 0.0, math.cos(a_rad)]],
                dtype=np.float32,
            )
            v_side = v_orig @ rot.T
            n_side = n_orig @ rot.T
        ref_arr = np.asarray(reference_rgba_list[k_side].convert("RGBA"), dtype=np.uint8)
        prep_k = build_ultratex_prep(
            vertices=v_side,
            normals=n_side,
            faces=f_orig,
            uvs=uv_orig,
            reference_rgba=ref_arr,
            render_size=resolution,
            alignment="fit_iou",
        )
        preps.append(prep_k)

    Image.fromarray(preps[0].reference_rgba, mode="RGBA").save(d_input / "aligned_input.png")
    artifacts["aligned_input"] = str(d_input / "aligned_input.png")
    norm_preview_01 = preps[0].normal_rgba[..., :3].astype(np.float32) / 255.0
    _save_views_contact_sheet(norm_preview_01, d_tex / "blender_conditioning_sheet.png")
    artifacts["blender_conditioning_sheet"] = str(d_tex / "blender_conditioning_sheet.png")
    timings["gbuffer_prep"] = round(time.perf_counter() - t0, 2)

    # Rasterize intermediate UV surface (<= 4096) for Pass-1 -> Pass-2 RePaint and Bottom Cure arbiter!
    inter_res = min(int(uv_res), 4096)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uv_surf_inter, uv_rast_inter = fast_rasterize_uv_surface(
        preps[0].uvs, preps[0].faces, preps[0].vertices, preps[0].normals, inter_res, device
    )
    timings["uv_raster_inter"] = round(time.perf_counter() - t0, 2)

    # 2. Load FLUX.2-Klein-Base-9B FP8 + Foreground VAE
    t0 = time.perf_counter()
    engine.ensure_loaded(
        on_stage=lambda msg: emit_cb({"type": "stage", "stage": "load_ultratex", "message": msg})
    )
    timings["load_model"] = round(time.perf_counter() - t0, 2)

    # 3. Sample Albedo (+ optional 2nd pass +45 deg with Δcos 'пурпур' mask) & MR LoRA
    #    Keep generated views on CPU RAM first, THEN offload FLUX.2 DiT to CPU BEFORE 8K bake / 2x AI boost!
    t_diff = time.perf_counter()
    side_runs: list[dict[str, Any]] = []
    all_iou_gates: list[dict[str, Any]] = []
    bottom_cure_info: dict[str, Any] = {"applied": False}

    for k_side, (prep_k, az) in enumerate(zip(preps, side_azimuths)):
        side_lbl = "" if sides == 1 else f" [Сторона {k_side + 1}/{sides}]"
        emit_cb({
            "type": "stage",
            "stage": "ultratex_albedo",
            "message": f"UltraTex FLUX.2 · Albedo {resolution}px ({steps} шагов){side_lbl}...",
        })
        alb_views_1, _ = engine.sample_six_views(
            prep_k,
            task="albedo",
            resolution=resolution,
            steps=steps,
            seed=seed + k_side * 100,
            lora_strength=lora_strength,
            image_cfg=image_cfg,
            sparse_topk=sparse_topk,
            token_chunk=token_chunk,
            on_step=lambda st, tot: emit_cb({"type": "progress", "stage": "ultratex_albedo", "step": st, "total": tot}),
        )

        # Optional CIE Lab Bottom-View Cure ("Сторож низа") arbitrated by the 4 horizontal side views
        if use_bottom_cure:
            ring_l = _compute_bottom_side_arbiter_ring(
                prep_k, alb_views_1, uv_surf_inter["position_flat"], uv_surf_inter["normal_flat"]
            )
            cured_bot, bc_info = cure_bottom_view_lab_by_side_arbiter(
                alb_views_1[5], prep_k.masks[5], ring_l, seed=seed
            )
            alb_views_1[5] = cured_bot
            if k_side == 0:
                bottom_cure_info = bc_info

        mr_views_1: np.ndarray | None = None
        if generate_pbr_mr and k_side == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mr_res = min(resolution, 1024)
            emit_cb({
                "type": "stage",
                "stage": "ultratex_mr",
                "message": f"UltraTex FLUX.2 · PBR Roughness/Metallic {mr_res}px ({mr_steps} шагов)...",
            })
            mr_views_1, _ = engine.sample_six_views(
                prep_k,
                task="mr",
                resolution=mr_res,
                steps=mr_steps,
                seed=seed,
                lora_strength=lora_strength,
                image_cfg=1.0,
                sparse_topk=sparse_topk,
                token_chunk=token_chunk,
                on_step=lambda st, tot: emit_cb({"type": "progress", "stage": "ultratex_mr", "step": st, "total": tot}),
            )

        if k_side == 0:
            _save_views_contact_sheet(alb_views_1, d_tex / "albedo_sheet.png")
            artifacts["albedo_sheet"] = str(d_tex / "albedo_sheet.png")
            if mr_views_1 is not None:
                _save_views_contact_sheet(mr_views_1, d_tex / "material_sheet.png")
                artifacts["material_sheet"] = str(d_tex / "material_sheet.png")
            artifacts["has_sheets"] = True

        if abs(az) < 1e-6:
            uv_pos_inter, uv_nrm_inter = uv_surf_inter["position_flat"], uv_surf_inter["normal_flat"]
        else:
            a_rad = math.radians(-az)
            rot = np.array(
                [[math.cos(a_rad), 0.0, math.sin(a_rad)], [0.0, 1.0, 0.0], [-math.sin(a_rad), 0.0, math.cos(a_rad)]],
                dtype=np.float32,
            )
            uv_pos_inter = uv_surf_inter["position_flat"] @ rot.T
            uv_nrm_inter = uv_surf_inter["normal_flat"] @ rot.T

        prep_rot = None
        alb_views_2 = None
        if second_pass_45 and (sides == 1 or k_side == 0):
            # Temporarily offload single_blocks during intermediate Pass-1 bake so VRAM stays calm
            assert engine.dit is not None
            engine.dit.single_blocks.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                layers_inter_1, gates_inter = make_camera_layers_from_prep(
                    prep_k,
                    alb_views_1,
                    None,
                    pack_mr=False,
                    front_boost=1.35 if sides == 1 else 1.55,
                )
                all_iou_gates.extend(gates_inter)
                pass1_atlas_rgb, pass1_obs, _ = bake_multiview_frequency_hybrid_gpu(
                    uv_positions=uv_pos_inter,
                    uv_normals=uv_nrm_inter,
                    uv_valid_mask=uv_surf_inter["valid"],
                    uv_face_id_img=uv_surf_inter["face_id_img"],
                    chart_per_face=chart_ids,
                    layers=layers_inter_1,
                    uv_resolution=inter_res,
                    device=device,
                    group_sharpness=group_sharpness,
                    first_wins=first_wins,
                    white_rim_px_at_1024=white_rim_px,
                )
                prep_rot = rotate_ultratex_prep(prep_k, azimuth_deg=45.0, elevation_deg=second_pass_el, per_view=True)
                init_2, keep_2 = render_atlas_to_rig_views_cuda(
                    prep_rot,
                    pass1_atlas_rgb[..., :3].astype(np.float32) / 255.0,
                    pass1_obs,
                    resolution,
                    first_pass_layers=layers_inter_1,
                    dcos=0.18,
                    feather=0.10,
                )
            finally:
                engine.dit.single_blocks.to("cuda")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            emit_cb({
                "type": "stage",
                "stage": "ultratex_pass2",
                "message": f"UltraTex · 2-й проход +45°/+15° (Δcos-маска «пурпур», denoise {second_pass_denoise:.2f})...",
            })
            alb_views_2, _ = engine.sample_six_views(
                prep_rot,
                task="albedo",
                resolution=resolution,
                steps=steps,
                seed=seed + 777,
                lora_strength=lora_strength,
                image_cfg=1.0,
                sparse_topk=sparse_topk,
                token_chunk=token_chunk,
                init_views_u8=init_2,
                denoise=second_pass_denoise,
                keep_mask=keep_2,
                on_step=lambda st, tot: emit_cb({"type": "progress", "stage": "ultratex_pass2", "step": st, "total": tot}),
            )
            if k_side == 0:
                _save_views_contact_sheet(alb_views_2, d_tex / "albedo_sheet_pass2.png")
                artifacts["albedo_sheet_pass2"] = str(d_tex / "albedo_sheet_pass2.png")

        side_runs.append({
            "prep_k": prep_k,
            "az": az,
            "alb_views_1": alb_views_1,
            "mr_views_1": mr_views_1,
            "prep_rot": prep_rot,
            "alb_views_2": alb_views_2,
        })

    timings["ultratex_diffusion"] = round(time.perf_counter() - t_diff, 2)

    # Free ALL ~14 GB FLUX.2 VRAM before optional 2x AI Detail Boost and final 4K/8K Hybrid Bake!
    emit_cb({"type": "stage", "stage": "ultratex_offload", "message": "Выгрузка FLUX.2 из VRAM перед финальным запеканием..."})
    if int(uv_res) >= 6144:
        engine.unload()
    else:
        engine.offload_to_cpu()
    del uv_surf_inter

    # Optional 2x AI Detail Boost (4x-UltraSharp downsampled cleanly to 2x native view size!)
    upscale_elapsed = 0.0
    if want_upscale_2x:
        from ui.supertex_enhancer import upscale_rgb_ultrasharp

        t_up = time.perf_counter()
        tgt_sr = min(4096, resolution * 2)
        scale_f = float(tgt_sr) / float(max(resolution, 1))
        emit_cb({
            "type": "stage",
            "stage": "ultratex_sr_2x",
            "message": f"UltraTex 2× AI Detail Boost ({resolution}px → {tgt_sr}px) перед {uv_res // 1024}K запеканием...",
        })
        for sr_i, srun in enumerate(side_runs):
            srun["alb_views_1"] = np.stack([
                upscale_rgb_ultrasharp(srun["alb_views_1"][vi], target_scale=scale_f, device=device)
                for vi in range(len(srun["alb_views_1"]))
            ])
            if srun["alb_views_2"] is not None:
                # Only horizontal views [0..3] from Pass-2 enter the final bake; keep uniform array shape!
                up_h = [
                    upscale_rgb_ultrasharp(srun["alb_views_2"][vi], target_scale=scale_f, device=device)
                    for vi in (0, 1, 2, 3)
                ]
                uh, uw = up_h[0].shape[:2]
                up2_arr = np.zeros((len(srun["alb_views_2"]), uh, uw, 3), dtype=np.float32)
                for vi, arr_v in zip((0, 1, 2, 3), up_h):
                    up2_arr[vi] = arr_v
                srun["alb_views_2"] = up2_arr
        upscale_elapsed = round(time.perf_counter() - t_up, 2)
        timings["ultratex_sr_2x"] = upscale_elapsed

    # Final UV surface rasterization at native `uv_res` (4096 or 8192)
    t_b0 = time.perf_counter()
    emit_cb({"type": "stage", "stage": "ultratex_raster_final", "message": f"UV-растеризация {uv_res}×{uv_res}..."})
    uv_surf, uv_rast_stats = fast_rasterize_uv_surface(
        preps[0].uvs, preps[0].faces, preps[0].vertices, preps[0].normals, int(uv_res), device
    )
    timings["uv_raster"] = round(time.perf_counter() - t_b0, 2)

    # Final Chunked 4K/8K Hybrid Bake (RGB from Pass-1 + Pass-2; MR strictly from Pass-1 0-deg cameras!)
    t_bake = time.perf_counter()
    side_baked_albedos: list[np.ndarray] = []
    front_baked_mr: np.ndarray | None = None
    front_observed_mask: np.ndarray | None = None
    primary_bake_diag: dict[str, Any] = {}
    first_front_layer = None
    all_iou_gates = []

    for k_side, srun in enumerate(side_runs):
        prep_k = srun["prep_k"]
        az = srun["az"]
        alb_views_1 = srun["alb_views_1"]
        mr_views_1 = srun["mr_views_1"]
        prep_rot = srun["prep_rot"]
        alb_views_2 = srun["alb_views_2"]
        side_lbl = "" if sides == 1 else f" [Сторона {k_side + 1}/{sides}]"

        if abs(az) < 1e-6:
            uv_pos_k, uv_nrm_k = uv_surf["position_flat"], uv_surf["normal_flat"]
        else:
            a_rad = math.radians(-az)
            rot = np.array(
                [[math.cos(a_rad), 0.0, math.sin(a_rad)], [0.0, 1.0, 0.0], [-math.sin(a_rad), 0.0, math.cos(a_rad)]],
                dtype=np.float32,
            )
            uv_pos_k = uv_surf["position_flat"] @ rot.T
            uv_nrm_k = uv_surf["normal_flat"] @ rot.T

        if prep_rot is not None and alb_views_2 is not None:
            # Separate pure Pass-1 MR bake (never projected through +45° rotated cameras!)
            if k_side == 0:
                if mr_views_1 is not None:
                    layers_mr, _ = make_camera_layers_from_prep(
                        prep_k,
                        np.zeros((6, mr_views_1.shape[1], mr_views_1.shape[2], 3), dtype=np.float32),
                        mr_views_1,
                        pack_mr=True,
                        front_boost=1.35 if sides == 1 else 1.55,
                    )
                    # Bake ONLY 2 channels [Rough, Metal] at native uv_res!
                    mr_only_layers = [
                        type(ly)(
                            image=ly.image[..., 3:5],
                            mask=ly.mask,
                            depth=ly.depth,
                            world_to_camera=ly.world_to_camera,
                            is_perspective=ly.is_perspective,
                            focal_over_size=ly.focal_over_size,
                            camera_pos_world=ly.camera_pos_world,
                            weight=ly.weight,
                            max_angle_deg=ly.max_angle_deg,
                            name=f"mr_{ly.name}",
                        )
                        for ly in layers_mr
                    ]
                    emit_cb({"type": "stage", "stage": "ultratex_bake_mr", "message": f"CUDA {uv_res // 1024}K запекание Roughness/Metallic..."})
                    mr_baked_2ch, _, _ = bake_multiview_frequency_hybrid_gpu(
                        uv_positions=uv_pos_k,
                        uv_normals=uv_nrm_k,
                        uv_valid_mask=uv_surf["valid"],
                        uv_face_id_img=uv_surf["face_id_img"],
                        chart_per_face=chart_ids,
                        layers=mr_only_layers,
                        uv_resolution=int(uv_res),
                        device=device,
                        group_sharpness=4.0,
                        first_wins=1.0,
                        white_rim_px_at_1024=0.0,
                        chunk_texels=262_144 if int(uv_res) >= 8192 else 524_288,
                    )
                    front_baked_mr = mr_baked_2ch
                else:
                    front_baked_mr = np.dstack([
                        np.full((int(uv_res), int(uv_res)), 140, dtype=np.uint8),
                        np.zeros((int(uv_res), int(uv_res)), dtype=np.uint8),
                    ])

            layers_k_rgb, gates_1 = make_camera_layers_from_prep(
                prep_k,
                alb_views_1,
                None,
                pack_mr=False,
                front_boost=1.35 if sides == 1 else 1.55,
            )
            layers_rot_rgb, gates_2 = make_camera_layers_from_prep(
                prep_rot,
                alb_views_2,
                None,
                pack_mr=False,
                view_indices=[0, 1, 2, 3],
                base_weight=0.88,
                front_boost=1.0,
            )
            all_iou_gates.extend(gates_1)
            all_iou_gates.extend(gates_2)
            layers_k = layers_k_rgb + layers_rot_rgb
            if k_side == 0:
                first_front_layer = layers_k_rgb[0]
        else:
            layers_k, gates_1 = make_camera_layers_from_prep(
                prep_k,
                alb_views_1,
                mr_views_1,
                pack_mr=True,
                front_boost=1.35 if sides == 1 else 1.55,
            )
            all_iou_gates.extend(gates_1)
            if k_side == 0:
                first_front_layer = layers_k[0]

        worst_iou = min((g["iou"] for g in all_iou_gates), default=1.0)
        if use_hybrid_4k and worst_iou < 0.97:
            raise RuntimeError(
                f"Камеры UltraTex не прошли силуэтный гейт {uv_res // 1024}K Hybrid (min IoU {worst_iou:.3f} < 0.97)."
            )

        emit_cb({
            "type": "stage",
            "stage": "ultratex_bake",
            "message": f"CUDA GPU {uv_res // 1024}K Hybrid запекание ({len(layers_k)} ракурсов -> {uv_res}×{uv_res} UV){side_lbl}...",
        })
        baked_k, obs_k, bake_diag_k = bake_multiview_frequency_hybrid_gpu(
            uv_positions=uv_pos_k,
            uv_normals=uv_nrm_k,
            uv_valid_mask=uv_surf["valid"],
            uv_face_id_img=uv_surf["face_id_img"],
            chart_per_face=chart_ids,
            layers=layers_k,
            uv_resolution=int(uv_res),
            device=device,
            group_sharpness=group_sharpness if use_hybrid_4k else 4.0,
            first_wins=first_wins if use_hybrid_4k else 1.0,
            white_rim_px_at_1024=white_rim_px,
            chunk_texels=262_144 if int(uv_res) >= 8192 else 524_288,
        )
        side_baked_albedos.append(baked_k[..., :3])
        if k_side == 0:
            if front_baked_mr is None:
                front_baked_mr = baked_k[..., 3:5]
            front_observed_mask = obs_k
            primary_bake_diag = bake_diag_k

    timings["ultratex_bake"] = round(time.perf_counter() - t_bake, 2)
    timings["ultratex_diffusion_and_bake"] = round(
        timings["ultratex_diffusion"] + upscale_elapsed + timings["uv_raster"] + timings["ultratex_bake"], 2
    )

    # 4. Merge 4 turnaround sides with soft front dominance (`front_own = 0.22`) if `sides == 4`
    if sides == 4 and len(side_baked_albedos) == 4:
        valid_uv = uv_surf["valid"]
        flat_idx = uv_surf["flat_idx"]
        nrm_cov = uv_surf["normal_flat"]  # in canonical glTF frame (+Z = front)
        dirs = np.array(
            [[math.sin(math.radians(a)), 0.0, math.cos(math.radians(a))] for a in side_azimuths],
            dtype=np.float32,
        )
        w = np.clip(nrm_cov @ dirs.T, 0.0, None) ** 4 + 1e-4
        w /= w.sum(axis=1, keepdims=True)
        if front_own > 0.0:
            own = np.clip((nrm_cov @ dirs[0] - (front_own - 0.15)) / 0.30, 0.0, 1.0)[:, None]
            w = w * (1.0 - own)
            w[:, 0:1] += own
        merged_flat = sum(
            w[:, idx_s : idx_s + 1] * side_baked_albedos[idx_s].reshape(-1, 3)[flat_idx].astype(np.float32)
            for idx_s in range(4)
        )
        albedo_np = side_baked_albedos[0].copy()
        albedo_np.reshape(-1, 3)[flat_idx] = np.clip(np.round(merged_flat), 0, 255).astype(np.uint8)
        albedo_np = dilate_rgb_gutters_chart_safe(albedo_np, valid_uv, margin_px=8)
    else:
        albedo_np = side_baked_albedos[0]

    # 5. Optional Source Color Match ("Цвет с исходника") over front view + side palette harmony!
    source_color_stats: dict[str, Any] = {"applied": False}
    if use_source_color and first_front_layer is not None:
        t_sc = time.perf_counter()
        emit_cb({
            "type": "stage",
            "stage": "source_color",
            "message": "«Цвет с исходника»: перенос High-Res пикселей арта с проверкой контуров...",
        })
        albedo_np, source_color_stats = apply_source_color_match(
            albedo_atlas_u8=albedo_np,
            source_rgba_pil=reference_rgba_list[0],
            front_layer=first_front_layer,
            mesh_vertices=preps[0].vertices,
            mesh_faces=preps[0].faces,
            uv_positions=uv_surf["position_flat"],
            uv_normals=uv_surf["normal_flat"],
            uv_valid_mask=uv_surf["valid"],
            uv_face_ids_flat=uv_surf["face_id_flat"],
            uv_bary_flat=uv_surf["bary_flat"],
            mesh_uvs=preps[0].uvs,
            strength=source_color_strength,
            optical_flow_max=source_color_flow,
            device=device,
        )
        timings["source_color_match"] = round(time.perf_counter() - t_sc, 2)

    # 6. Export `baked_albedo.png`, `baked_mr.png`, `baked_roughness.png`, `baked_metallic.png`, and `textured_mesh.glb`
    assert front_baked_mr is not None and front_observed_mask is not None
    mr_np = np.zeros((uv_res, uv_res, 3), dtype=np.uint8)
    mr_np[..., 1] = front_baked_mr[..., 0]  # glTF G = Roughness
    mr_np[..., 2] = front_baked_mr[..., 1]  # glTF B = Metallic
    mr_np = dilate_rgb_gutters_chart_safe(mr_np, uv_surf["valid"], margin_px=8)

    albedo_img = Image.fromarray(albedo_np, mode="RGB")
    mr_img = Image.fromarray(mr_np, mode="RGB")
    albedo_img.save(d_tex / "baked_albedo.png")
    mr_img.save(d_tex / "baked_mr.png")
    Image.fromarray(mr_np[..., 1], mode="L").save(d_tex / "baked_roughness.png")
    Image.fromarray(mr_np[..., 2], mode="L").save(d_tex / "baked_metallic.png")

    obs_mask_path = d_tex / "def_observed_mask.png"
    Image.fromarray(front_observed_mask.astype(np.uint8) * 255, mode="L").save(obs_mask_path)

    out_glb = d_tex / "textured_mesh.glb"
    export_pbr_glb_with_normals_and_tangents(
        out_path=out_glb,
        vertices=v_orig,
        faces=f_orig,
        uv_trimesh=uv_orig,
        normals=n_orig,
        albedo_img=albedo_img,
        mr_img=mr_img,
        normal_img=None,
        tangents=None,
    )

    artifacts.update({
        "textured_glb": str(out_glb),
        "primary_mesh": str(out_glb),
        "baked_albedo": str(d_tex / "baked_albedo.png"),
        "baked_mr": str(d_tex / "baked_mr.png"),
        "baked_roughness": str(d_tex / "baked_roughness.png"),
        "baked_metallic": str(d_tex / "baked_metallic.png"),
        "def_observed_mask": str(obs_mask_path),
    })

    val = dict(uv_report.get("validation") or {})
    worst_iou = min((g["iou"] for g in all_iou_gates), default=1.0)
    tex_stats: dict[str, Any] = {
        "engine": "ultratex_flux2",
        "ultratex_resolution": resolution,
        "sides": sides,
        "second_pass_45": second_pass_45,
        "hybrid_4k": use_hybrid_4k,
        "hybrid_min_silhouette_iou": round(worst_iou, 4),
        "uv_valid": bool(val.get("valid", True)),
        "uv_coverage_pct": round(float(uv_rast_stats["occupancy_fraction"]) * 100.0, 2),
        "covered_texels": int(primary_bake_diag["covered_texels"]),
        "observed_texels": int(primary_bake_diag["observed_texels"]),
        "observed_texels_pct": float(primary_bake_diag["observed_texels_pct"]),
        "per_view_accepted": primary_bake_diag["per_view_accepted"],
        "reference_fit_iou": preps[0].fit_stats.get("iou", 0.0),
        "bottom_cure": bottom_cure_info,
        "source_color": source_color_stats,
    }
    timings["total_ultratex"] = round(time.perf_counter() - t_all, 2)
    return {
        "timings": timings,
        "artifacts": artifacts,
        "tex_stats": tex_stats,
        "iou_gates": all_iou_gates,
    }
