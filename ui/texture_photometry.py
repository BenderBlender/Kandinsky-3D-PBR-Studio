"""Non-projective SH9 de-lit photometric calibration & physical PBR material regularization.

Zero 2D pixel projection, zero optical flow, zero spatial blending -> 0% risk of texture doubling!
Ported & adapted from UniForge3D (`bake_views.sh9`, `projector_bake.delight_view`) + GPT-6.3-Astra v4.2 audit.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import PchipInterpolator


def _smoothstep(a: float, b: float, x: np.ndarray | float) -> np.ndarray | float:
    denom = max(float(b - a), 1e-6)
    t = np.clip((x - float(a)) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(rgb_lin: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb_lin, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055).astype(np.float32)


def rec709_srgb_luma_255(rgb_01: np.ndarray) -> np.ndarray:
    """Rec.709 encoded sRGB luma in `[0, 255]` matching pixel-level diagnostics."""
    return (
        0.2126 * rgb_01[..., 0]
        + 0.7152 * rgb_01[..., 1]
        + 0.0722 * rgb_01[..., 2]
    ).astype(np.float32) * 255.0


def _rgb01_to_hsv_deg(rgb_01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized `[H, W, 3]` float32 `[0, 1]` -> `(Hue_deg [0, 360), Sat [0, 1], Val [0, 1])`."""
    r = rgb_01[..., 0]
    g = rgb_01[..., 1]
    b = rgb_01[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn
    sat = np.where(mx > 1e-5, diff / np.maximum(mx, 1e-5), 0.0).astype(np.float32)
    hue = np.zeros_like(mx, dtype=np.float32)
    nz = diff > 1e-5
    safe_d = np.where(nz, diff, 1.0)
    mr = nz & (mx == r)
    mg = nz & (mx == g) & (~mr)
    mb = nz & (~mr) & (~mg)
    hue = np.where(mr, ((g - b) / safe_d) % 6.0, hue)
    hue = np.where(mg, ((b - r) / safe_d) + 2.0, hue)
    hue = np.where(mb, ((r - g) / safe_d) + 4.0, hue)
    hue = (hue * 60.0) % 360.0
    return hue.astype(np.float32), sat, mx.astype(np.float32)


def sh9_basis(normals: np.ndarray) -> np.ndarray:
    """9 real 2nd-order Spherical Harmonics basis functions matching `bake_views.sh9`."""
    n = np.asarray(normals, dtype=np.float32)
    nx = n[..., 0]
    ny = n[..., 1]
    nz = n[..., 2]
    return np.stack(
        [
            np.ones_like(nx),
            nx,
            ny,
            nz,
            nx * ny,
            nx * nz,
            ny * nz,
            nx * nx - ny * ny,
            3.0 * nz * nz - 1.0,
        ],
        axis=-1,
    )


def _decode_normal_map(normal_map: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(normal_map, dtype=np.float32)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    h_t, w_t = target_hw
    if arr.shape[0] != h_t or arr.shape[1] != w_t:
        arr = cv2.resize(arr, (w_t, h_t), interpolation=cv2.INTER_LINEAR)
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0
    if arr.size and float(arr.min()) >= -1e-4:
        arr = arr * 2.0 - 1.0
    n_len = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(n_len, 1e-6)).astype(np.float32)


def estimate_delit_reference_luma(
    ref_rgb_01: np.ndarray,
    front_normals_world: np.ndarray,
    valid_mask: np.ndarray,
    *,
    ridge_lambda: float = 1e-2,
    lit_percentile: float = 78.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate pure intrinsic de-lit pigment luma `[0, 255]` from a shaded 2D front reference using SH9.

    Normalizes the fitted shading field `S` to the well-lit `78th` percentile so directional shadows
    (`S < 1`) are lifted to intrinsic pigment level without inflating highlights or baking shadows!
    """
    y_raw = rec709_srgb_luma_255(ref_rgb_01)
    n_unit = _decode_normal_map(front_normals_world, ref_rgb_01.shape[:2])
    ok = valid_mask & (y_raw >= 10.0) & (y_raw <= 242.0) & (np.linalg.norm(n_unit, axis=-1) > 0.5)
    if int(ok.sum()) < 500:
        return y_raw, {"sh9_applied": False, "reason": "insufficient_valid_pixels"}

    pts_b = sh9_basis(n_unit[ok]).astype(np.float64)
    t_log = np.log(np.maximum(y_raw[ok].astype(np.float64), 8.0))
    eye = np.eye(9, dtype=np.float64) * float(ridge_lambda)
    eye[0, 0] = 0.0  # Do not shrink constant DC term

    # 2-iteration robust IRLS fit rejecting albedo color outliers
    b_cur, t_cur = pts_b, t_log
    coeffs = np.zeros(9, dtype=np.float64)
    for _ in range(2):
        lhs = b_cur.T @ b_cur + eye
        rhs = b_cur.T @ t_cur
        try:
            coeffs = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            coeffs = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        resid = t_cur - b_cur @ coeffs
        med = float(np.median(resid))
        std = float(np.std(resid)) + 1e-6
        keep = np.abs(resid - med) <= 2.0 * std
        if int(keep.sum()) < 250:
            break
        b_cur, t_cur = b_cur[keep], t_cur[keep]

    sh_all = sh9_basis(n_unit) @ coeffs.astype(np.float32)
    sh_ref = float(np.percentile(sh_all[ok], lit_percentile))
    s_field = np.exp(np.clip(sh_all - sh_ref, np.log(0.55), np.log(1.75))).astype(np.float32)
    ref_delit = np.clip(ref_rgb_01 / np.maximum(s_field[..., None], 1e-4), 0.0, 1.0)
    y_delit = rec709_srgb_luma_255(ref_delit)

    p05, p95 = np.percentile(s_field[ok], [5.0, 95.0])
    stats = {
        "sh9_applied": True,
        "shading_contrast_ratio": round(float(p95 / max(p05, 1e-4)), 3),
        "raw_luma_p50": round(float(np.percentile(y_raw[ok], 50.0)), 2),
        "delit_luma_p50": round(float(np.percentile(y_delit[ok], 50.0)), 2),
        "raw_luma_p90": round(float(np.percentile(y_raw[ok], 90.0)), 2),
        "delit_luma_p90": round(float(np.percentile(y_delit[ok], 90.0)), 2),
    }
    return y_delit, stats


def _fit_reference_mask_to_front(
    ref_rgba_u8: np.ndarray,
    front_fg_mask: np.ndarray,
    target_size: int,
) -> tuple[np.ndarray, float]:
    """Align cropped `ref_rgba_u8` onto `front_fg_mask` strictly to compute statistics mask `Ω`."""
    alpha = ref_rgba_u8[..., 3]
    ys, xs = np.nonzero(alpha > 16)
    if len(xs) == 0 or not np.any(front_fg_mask):
        im = Image.fromarray(ref_rgba_u8).resize((target_size, target_size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8), 0.0

    crop_pil = Image.fromarray(ref_rgba_u8).crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    fy, fx = np.nonzero(front_fg_mask)
    k_to_tgt = float(target_size) / float(front_fg_mask.shape[0])
    bx0, bx1 = fx.min() * k_to_tgt, (fx.max() + 1) * k_to_tgt
    by0, by1 = fy.min() * k_to_tgt, (fy.max() + 1) * k_to_tgt
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    s_bbox = min(bw / crop_pil.width, bh / crop_pil.height)

    n_fft = min(512, front_fg_mask.shape[0])
    sil_s = (
        np.asarray(
            Image.fromarray(front_fg_mask.astype(np.uint8) * 255).resize((n_fft, n_fft), Image.Resampling.BILINEAR)
        )
        > 127
    )
    a_f = sil_s.astype(np.float32)
    fa = np.fft.rfft2(a_f, s=(2 * n_fft, 2 * n_fft))
    ref_a = crop_pil.getchannel("A")
    k_fft = float(n_fft) / float(target_size)

    best: tuple[float, float, int, int] | None = None
    for mult in np.arange(0.90, 1.125, 0.02):
        s_try = s_bbox * float(mult)
        w_s = int(round(crop_pil.width * s_try * k_fft))
        h_s = int(round(crop_pil.height * s_try * k_fft))
        if w_s < 4 or h_s < 4 or w_s >= n_fft or h_s >= n_fft:
            continue
        m_s = np.asarray(ref_a.resize((w_s, h_s), Image.Resampling.BILINEAR)) > 24
        b_f = np.zeros((n_fft, n_fft), dtype=np.float32)
        b_f[:h_s, :w_s] = m_s
        inter = np.fft.irfft2(fa * np.conj(np.fft.rfft2(b_f, s=(2 * n_fft, 2 * n_fft))), s=(2 * n_fft, 2 * n_fft))[
            : n_fft - h_s + 1, : n_fft - w_s + 1
        ]
        iou_map = inter / np.maximum(a_f.sum() + m_s.sum() - inter, 1.0)
        by_i, bx_i = np.unravel_index(int(np.argmax(iou_map)), iou_map.shape)
        iou_val = float(iou_map[by_i, bx_i])
        if best is None or iou_val > best[0]:
            best = (iou_val, float(mult), int(bx_i), int(by_i))

    if best is None:
        s_out = s_bbox
        px0 = int(round(bx0 + (bw - crop_pil.width * s_out) * 0.5))
        py0 = int(round(by0 + (bh - crop_pil.height * s_out) * 0.5))
        iou_best = 0.0
    else:
        iou_best, mult_best, bx_fft, by_fft = best
        s_out = s_bbox * mult_best
        px0 = int(round(bx_fft / k_fft))
        py0 = int(round(by_fft / k_fft))

    out_w = max(1, min(target_size, int(round(crop_pil.width * s_out))))
    out_h = max(1, min(target_size, int(round(crop_pil.height * s_out))))
    resized = crop_pil.resize((out_w, out_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    canvas.paste(resized, (max(0, min(target_size - out_w, px0)), max(0, min(target_size - out_h, py0))))
    return np.asarray(canvas, dtype=np.uint8), iou_best


def _apply_luma_lut_preserve_chroma(rgb_01: np.ndarray, y_target_255: np.ndarray) -> np.ndarray:
    """Scale Linear RGB per pixel by scalar `k` so Rec.709 sRGB Luma matches `y_target_255` without hue shift."""
    c_lin = srgb_to_linear(rgb_01)
    y_cur = rec709_srgb_luma_255(rgb_01)
    y_tgt = np.clip(y_target_255.astype(np.float32), 0.0, 255.0)
    # Only evaluate bisection where meaningful luminance change is requested
    need = (np.abs(y_tgt - y_cur) > 0.25) & (y_cur > 0.5)
    if not np.any(need):
        return np.clip(rgb_01, 0.0, 1.0).astype(np.float32)

    out = rgb_01.astype(np.float32).copy()
    c_n = c_lin[need]
    yt_n = y_tgt[need]
    yc_n = y_cur[need]

    # Bracket [lo, hi] for vectorized 6-step bisection matching Y'(sRGB(k * c_lin)) == y_tgt
    k_init = np.power(np.maximum(yt_n, 0.1) / np.maximum(yc_n, 0.1), 2.2)
    is_darken = yt_n < yc_n
    lo = np.where(is_darken, 0.0, 1.0).astype(np.float32)
    hi = np.where(is_darken, 1.0, np.maximum(k_init * 1.45, 2.5)).astype(np.float32)
    for _ in range(6):
        mid = 0.5 * (lo + hi)
        srgb_m = linear_to_srgb(c_n * mid[:, None])
        ym = 255.0 * (0.2126 * srgb_m[:, 0] + 0.7152 * srgb_m[:, 1] + 0.0722 * srgb_m[:, 2])
        too_high = ym > yt_n
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)

    k_fin = 0.5 * (lo + hi)
    out[need] = linear_to_srgb(c_n * k_fin[:, None])
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _gentle_sh9_view_delight(
    view_rgb_01: np.ndarray,
    normal_map: np.ndarray,
    fg_mask: np.ndarray,
    strength: float,
) -> tuple[np.ndarray, float]:
    """Gently flatten strong normal-correlated shading baked into a generated view while keeping median luma."""
    y_v = rec709_srgb_luma_255(view_rgb_01)
    n_unit = _decode_normal_map(normal_map, view_rgb_01.shape[:2])
    ok = fg_mask & (y_v >= 12.0) & (y_v <= 242.0) & (np.linalg.norm(n_unit, axis=-1) > 0.5)
    if int(ok.sum()) < 500:
        return view_rgb_01, 1.0

    b_ok = sh9_basis(n_unit[ok]).astype(np.float64)
    t_ok = np.log(np.maximum(y_v[ok].astype(np.float64), 8.0))
    eye = np.eye(9, dtype=np.float64) * 1e-2
    eye[0, 0] = 0.0
    b_cur, t_cur = b_ok, t_ok
    coeffs = np.zeros(9, dtype=np.float64)
    for _ in range(2):
        lhs = b_cur.T @ b_cur + eye
        rhs = b_cur.T @ t_cur
        try:
            coeffs = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            coeffs = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        resid = t_cur - b_cur @ coeffs
        keep = np.abs(resid - float(np.median(resid))) <= 2.0 * (float(np.std(resid)) + 1e-6)
        if int(keep.sum()) < 250:
            break
        b_cur, t_cur = b_cur[keep], t_cur[keep]

    sh_all = sh9_basis(n_unit) @ coeffs.astype(np.float32)
    sh_med = float(np.median(sh_all[ok]))
    s_raw = np.exp(np.clip(sh_all - sh_med, np.log(0.60), np.log(1.65))).astype(np.float32)
    p05, p95 = np.percentile(s_raw[ok], [5.0, 95.0])
    contrast = float(p95 / max(p05, 1e-4))
    if contrast <= 1.32:
        return view_rgb_01, contrast

    s_eff = np.clip(np.power(s_raw, float(strength)), 0.86, 1.16)
    c_lin = srgb_to_linear(view_rgb_01)
    corrected = linear_to_srgb(c_lin / np.power(s_eff[..., None], 2.2))
    out = np.where(fg_mask[..., None], corrected, view_rgb_01)
    return np.clip(out, 0.0, 1.0).astype(np.float32), contrast


def calibrate_multiview_albedo_photometry(
    albedo_views: list[np.ndarray],
    view_fg_masks: list[np.ndarray],
    reference_rgba: np.ndarray,
    *,
    front_view_idx: int = 3,
    front_normal_map: np.ndarray | None = None,
    view_normal_maps: list[np.ndarray] | None = None,
    strength: float = 0.88,
    delight_views_strength: float = 0.25,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Non-projective global 1D PCHIP luma calibration anchored to SH9 de-lit reference pigment.

    - Zero 2D pixel projection, zero optical flow, zero spatial blending -> 0% risk of doubling.
    - Leaves well-exposed models (e.g. Orc Head) completely untouched (`gate == 0`).
    - Protects dark shadow floor (no baked 2D shadows!) and neutral white teeth/highlights.
    - Applies the exact same 1D tonal curve to ALL views so inter-view seams stay 100% consistent.
    """
    if not albedo_views or strength <= 1e-4:
        return albedo_views, {"applied": False, "gate": 0.0, "reason": "disabled"}

    f_idx = max(0, min(len(albedo_views) - 1, int(front_view_idx)))
    front_rgb = np.clip(np.asarray(albedo_views[f_idx][..., :3], dtype=np.float32), 0.0, 1.0)
    h, w = front_rgb.shape[:2]
    front_fg = np.asarray(view_fg_masks[f_idx], dtype=bool)
    if front_fg.shape != (h, w):
        front_fg = cv2.resize(front_fg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    ref_arr = np.asarray(reference_rgba, dtype=np.uint8)
    if ref_arr.ndim != 3 or ref_arr.shape[2] < 3:
        return albedo_views, {"applied": False, "gate": 0.0, "reason": "invalid_reference"}
    if ref_arr.shape[2] == 3:
        alpha = np.full(ref_arr.shape[:2] + (1,), 255, dtype=np.uint8)
        ref_arr = np.concatenate([ref_arr, alpha], axis=-1)

    # 1. Optional gentle SH9 view de-lighting BEFORE measuring/applying global tonal curve
    working_views: list[np.ndarray] = [
        np.clip(np.asarray(v[..., :3], dtype=np.float32), 0.0, 1.0) for v in albedo_views
    ]
    delight_contrasts: list[float] = []
    if delight_views_strength > 1e-4 and view_normal_maps is not None and len(view_normal_maps) == len(working_views):
        for i in range(len(working_views)):
            fg_i = np.asarray(view_fg_masks[i], dtype=bool)
            if fg_i.shape != working_views[i].shape[:2]:
                fg_i = cv2.resize(
                    fg_i.astype(np.uint8),
                    (working_views[i].shape[1], working_views[i].shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
            delit_i, c_ratio = _gentle_sh9_view_delight(
                working_views[i], view_normal_maps[i], fg_i, float(delight_views_strength)
            )
            working_views[i] = delit_i
            delight_contrasts.append(round(c_ratio, 3))
        front_rgb = working_views[f_idx]

    # 2. Align reference mask solely to build eroded interior mask Ω (never projects pixels!)
    aligned_ref_u8, fit_iou = _fit_reference_mask_to_front(ref_arr, front_fg, h)
    ref_alpha_mask = aligned_ref_u8[..., 3] > 180
    r_erode = max(3, int(round(h / 160.0)))
    struct = np.ones((2 * r_erode + 1, 2 * r_erode + 1), dtype=bool)

    y_gen_front = rec709_srgb_luma_255(front_rgb)
    ref_rgb_01 = aligned_ref_u8[..., :3].astype(np.float32) / 255.0

    sh9_info: dict[str, Any] = {"sh9_applied": False}
    if front_normal_map is not None:
        omega_sh = ndimage.binary_erosion(front_fg & ref_alpha_mask, structure=struct)
        if int(omega_sh.sum()) >= 500 and fit_iou >= 0.55:
            y_ref_intrinsic, sh9_info = estimate_delit_reference_luma(ref_rgb_01, front_normal_map, omega_sh)
            omega_gen = omega_sh
            omega_ref = omega_sh
        else:
            omega_gen = ndimage.binary_erosion(front_fg, structure=struct)
            omega_ref = ndimage.binary_erosion(ref_alpha_mask, structure=struct)
            y_ref_intrinsic = rec709_srgb_luma_255(ref_rgb_01)
    else:
        omega = ndimage.binary_erosion(front_fg & ref_alpha_mask, structure=struct)
        if int(omega.sum()) >= 500 and fit_iou >= 0.55:
            omega_gen = omega
            omega_ref = omega
        else:
            omega_gen = ndimage.binary_erosion(front_fg, structure=struct)
            omega_ref = ndimage.binary_erosion(ref_alpha_mask, structure=struct)
        y_ref_intrinsic = rec709_srgb_luma_255(ref_rgb_01)

    if int(omega_gen.sum()) < 200 or int(omega_ref.sum()) < 200:
        return working_views, {"applied": False, "gate": 0.0, "reason": "empty_omega", "fit_iou": round(fit_iou, 4)}

    quantiles = np.array([0.05, 0.15, 0.30, 0.50, 0.70, 0.90, 0.98], dtype=np.float32)
    q_gen = np.percentile(y_gen_front[omega_gen], quantiles * 100.0).astype(np.float64)
    q_ref = np.percentile(y_ref_intrinsic[omega_ref], quantiles * 100.0).astype(np.float64)

    # 3. Self-gating overexposure check (Orc Head -> ~0.0 untouched; Orange Zombie -> ~0.88)
    d50 = float(q_gen[3] / max(q_ref[3], 12.0)) - 1.0
    d90 = float(q_gen[5] / max(q_ref[5], 20.0)) - 1.0
    gate = float(strength) * float(_smoothstep(0.08, 0.28, d50)) * float(
        _smoothstep(0.01, 0.15, max(d90, d50 * 0.45))
    )

    stats: dict[str, Any] = {
        "applied": bool(gate >= 1e-3),
        "gate": round(gate, 4),
        "fit_iou": round(fit_iou, 4),
        "d50": round(d50, 4),
        "d90": round(d90, 4),
        "gen_luma_before_p50_p90_p98": [round(float(q_gen[3]), 1), round(float(q_gen[5]), 1), round(float(q_gen[6]), 1)],
        "ref_intrinsic_p50_p90_p98": [round(float(q_ref[3]), 1), round(float(q_ref[5]), 1), round(float(q_ref[6]), 1)],
        "sh9": sh9_info,
        "delight_contrasts": delight_contrasts,
    }
    if gate < 1e-3:
        return working_views, stats

    # 4. Shadow-safe monotonic PCHIP 1D curve (never bake dark shadows into lower quantiles!)
    q_target = q_ref.copy()
    q_target[0] = max(q_ref[0], q_gen[0] * 0.88)
    q_target[1] = max(q_ref[1], q_gen[1] * 0.88)
    for k_q in range(2, len(q_target)):
        q_target[k_q] = min(q_gen[k_q], q_ref[k_q])

    raw_x = [0.0] + [float(v) for v in q_gen] + [255.0]
    raw_y = [0.0] + [float(v) for v in q_target] + [min(255.0, float(q_target[-1] + (255.0 - q_gen[-1])))]

    # Group nearly-equal x quantiles (< 1.0 luma) using their median target so flat/clustered midtones
    # are calibrated to q_target (not stuck on shadow-clamped q_target[0]), and enforce slope dy >= 0.28 * dx.
    grouped_x: list[float] = [raw_x[0]]
    grouped_ys: list[list[float]] = [[raw_y[0]]]
    for xk, yk in zip(raw_x[1:], raw_y[1:]):
        if xk - grouped_x[-1] < 1.0:
            grouped_ys[-1].append(yk)
        else:
            grouped_x.append(xk)
            grouped_ys.append([yk])

    xs_clean = [grouped_x[0]]
    ys_clean = [float(np.median(grouped_ys[0]))]
    for xk, y_bucket in zip(grouped_x[1:], grouped_ys[1:]):
        yk = float(np.median(y_bucket))
        dx = xk - xs_clean[-1]
        y_safe = max(yk, ys_clean[-1] + 0.28 * dx)
        xs_clean.append(xk)
        ys_clean.append(min(255.0, y_safe))
    if xs_clean[-1] < 254.5:
        dx = 255.0 - xs_clean[-1]
        xs_clean.append(255.0)
        ys_clean.append(min(255.0, max(raw_y[-1], ys_clean[-1] + 0.28 * dx)))

    pchip = PchipInterpolator(np.array(xs_clean), np.array(ys_clean))
    lut_y = np.arange(256, dtype=np.float64)
    lut_mapped = np.clip(pchip(lut_y), 0.0, 255.0)
    lut_eff = ((1.0 - gate) * lut_y + gate * lut_mapped).astype(np.float32)

    # 5. Apply exact same 1D LUT to ALL views in Linear RGB with neutral white/teeth protection
    calibrated: list[np.ndarray] = []
    for i, rgb_i in enumerate(working_views):
        y_i = rec709_srgb_luma_255(rgb_i)
        _, sat_i, _ = _rgb01_to_hsv_deg(rgb_i)
        y_lut = np.interp(y_i, lut_y.astype(np.float32), lut_eff)
        w_white = _smoothstep(182.0, 238.0, y_i) * (1.0 - _smoothstep(0.10, 0.26, sat_i))
        y_tgt = (1.0 - w_white) * y_lut + w_white * y_i
        rgb_out = _apply_luma_lut_preserve_chroma(rgb_i, y_tgt)
        calibrated.append(rgb_out)

    y_after = rec709_srgb_luma_255(calibrated[f_idx])[omega_gen]
    stats["gen_luma_after_p50_p90_p98"] = [
        round(float(np.percentile(y_after, 50.0)), 1),
        round(float(np.percentile(y_after, 90.0)), 1),
        round(float(np.percentile(y_after, 98.0)), 1),
    ]
    return calibrated, stats


def regularize_kandinsky_pbr_materials(
    albedo_views: list[np.ndarray],
    material_views: list[np.ndarray],
    view_fg_masks: list[np.ndarray],
    *,
    strength: float = 1.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Physical dielectric/conductor PBR regularizer for Kandinsky3D-tex (`ch0=Metallic, ch1=Roughness`).

    - Eliminates CogView4's "copper foil" metallic hallucination on saturated orange fabric / purple hair
      and non-physical rough mid-metallic organic skin haze.
    - Preserves neutral iron/steel/gunmetal (e.g. Orc Head jawplate & monocle) and compact brass/gold hardware
      (e.g. buckles, springs, rivets < 4.5% foreground area).
    """
    if not albedo_views or not material_views or strength <= 1e-4:
        return material_views, {"applied": False}

    # Global foreground metallic ratio across horizontal views (0..3 in Kandinsky)
    n_horiz = min(4, len(material_views))
    met_hits = 0
    fg_tot = 0
    for i in range(n_horiz):
        mat_i = np.asarray(material_views[i], dtype=np.float32)
        fg_i = np.asarray(view_fg_masks[i], dtype=bool)
        if fg_i.shape != mat_i.shape[:2]:
            fg_i = cv2.resize(fg_i.astype(np.uint8), (mat_i.shape[1], mat_i.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if np.any(fg_i):
            met_hits += int((mat_i[..., 0][fg_i] > 0.50).sum())
            fg_tot += int(fg_i.sum())

    f_met_before = float(met_hits) / float(max(fg_tot, 1))
    a_global = float(_smoothstep(0.28, 0.58, f_met_before))

    out_mats: list[np.ndarray] = []
    met_hits_after = 0
    cloth_lifted_px = 0
    protected_metal_px = 0

    for i, mat_raw in enumerate(material_views):
        mat_i = np.clip(np.asarray(mat_raw, dtype=np.float32), 0.0, 1.0).copy()
        rgb_i = np.clip(np.asarray(albedo_views[i][..., :3], dtype=np.float32), 0.0, 1.0)
        h, w = mat_i.shape[:2]
        if rgb_i.shape[:2] != (h, w):
            rgb_i = cv2.resize(rgb_i, (w, h), interpolation=cv2.INTER_LINEAR)
        fg_i = np.asarray(view_fg_masks[i], dtype=bool)
        if fg_i.shape != (h, w):
            fg_i = cv2.resize(fg_i.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        fg_area = max(int(fg_i.sum()), 1)

        m_ch = mat_i[..., 0]
        r_ch = mat_i[..., 1]
        hue_deg, sat, _ = _rgb01_to_hsv_deg(rgb_i)

        # 1. Protected True Metal Mask `Z_metal`:
        #    (a) Neutral/low-saturation steel/iron/chrome/gunmetal (Orc jawplate, monocle, rivets)
        z_neutral = (1.0 - _smoothstep(0.20, 0.34, sat)) * _smoothstep(0.52, 0.75, m_ch)
        #    (b) Compact brass/gold hardware (buckles, springs, studs: Hue 28..60°, area < 4.5% of view foreground)
        cand_brass = fg_i & (hue_deg >= 28.0) & (hue_deg <= 60.0) & (sat >= 0.22) & (sat <= 0.72) & (m_ch > 0.55)
        z_hardware = np.zeros_like(m_ch, dtype=np.float32)
        if np.any(cand_brass):
            n_lbl, lbl = cv2.connectedComponents(cand_brass.astype(np.uint8), connectivity=8)
            if n_lbl > 1:
                counts = np.bincount(lbl.ravel())
                max_hw_area = max(16, int(0.045 * fg_area))
                keep_lbl = (counts > 0) & (counts <= max_hw_area)
                keep_lbl[0] = False
                z_hardware = keep_lbl[lbl].astype(np.float32)
        z_metal = np.clip(np.maximum(z_neutral, z_hardware), 0.0, 1.0)
        protected_metal_px += int((fg_i & (z_metal > 0.5)).sum())

        # 2. Dielectric Anomaly Masks:
        #    (a) Saturated non-brass cloth / hair (orange/red Hue < 26° or green/purple Hue > 62°)
        is_orange_or_gp = np.maximum(1.0 - _smoothstep(22.0, 34.0, hue_deg), _smoothstep(60.0, 78.0, hue_deg))
        d_chroma = _smoothstep(0.42, 0.62, sat) * is_orange_or_gp

        #    (b) Non-physical rough mid-metallic organic skin haze (e.g. Zombie face M~0.61, R~0.83)
        d_mid_skin = _smoothstep(0.50, 0.72, r_ch) * (1.0 - _smoothstep(0.72, 0.90, m_ch)) * _smoothstep(0.22, 0.38, sat)

        #    (c) Global metallic flood guard on large connected components (> 8% of fg, saturated)
        d_flood = np.zeros_like(m_ch, dtype=np.float32)
        if a_global > 0.05:
            cand_flood = fg_i & (m_ch > 0.45) & (sat > 0.32) & ((hue_deg <= 32.0) | ((hue_deg >= 55.0) & (hue_deg <= 125.0)))
            if np.any(cand_flood):
                n_lbl_f, lbl_f = cv2.connectedComponents(cand_flood.astype(np.uint8), connectivity=8)
                if n_lbl_f > 1:
                    counts_f = np.bincount(lbl_f.ravel())
                    large_mask = counts_f >= max(64, int(0.08 * fg_area))
                    large_mask[0] = False
                    d_flood = a_global * large_mask[lbl_f].astype(np.float32) * _smoothstep(0.32, 0.50, sat)

        d_eff = float(strength) * np.clip(np.maximum(np.maximum(d_chroma, d_mid_skin), d_flood), 0.0, 1.0) * (1.0 - z_metal)

        m_out = m_ch * (1.0 - d_eff)

        # Lift mirror-gloss false metal cloth (`R < 0.58`) into natural woven fabric roughness (`0.58..0.88`)
        d_cloth = (
            float(strength)
            * np.maximum(d_chroma, d_flood)
            * (1.0 - z_metal)
            * _smoothstep(0.45, 0.78, m_ch)
            * (1.0 - _smoothstep(0.50, 0.65, r_ch))
        )
        r_cloth = np.clip(0.68 + 0.35 * (r_ch - 0.50), 0.58, 0.88)
        r_out = (1.0 - d_cloth) * r_ch + d_cloth * r_cloth
        cloth_lifted_px += int((fg_i & (d_cloth > 0.3)).sum())

        mat_i[..., 0] = np.clip(m_out, 0.0, 1.0)
        mat_i[..., 1] = np.clip(r_out, 0.04, 1.0)
        out_mats.append(mat_i)
        if i < n_horiz and np.any(fg_i):
            met_hits_after += int((mat_i[..., 0][fg_i] > 0.50).sum())

    f_met_after = float(met_hits_after) / float(max(fg_tot, 1))
    stats = {
        "applied": bool(abs(f_met_before - f_met_after) > 0.002 or cloth_lifted_px > 0),
        "global_anomaly_factor": round(a_global, 4),
        "metallic_gt50_before_pct": round(100.0 * f_met_before, 2),
        "metallic_gt50_after_pct": round(100.0 * f_met_after, 2),
        "cloth_roughness_lifted_px": cloth_lifted_px,
        "protected_metal_px": protected_metal_px,
    }
    return out_mats, stats
