"""SuperTex 4K & Multi-View Hybrid Enhancer for Kandinsky3D Studio.

Implements completely standalone, pure-PyTorch/CUDA + NumPy/SciPy/OpenCV texture upgrades:
1. 4x-UltraSharp RRDBNet tiled GPU super-resolution (512..768px -> 2048px+ per view) +
   normal-guided joint edge-preserving material sheet upsampling.
2. 12px@1024 inner white-rim silhouette cleanup + Voronoi foreground dilation (prevents
   light halo fringes on ears, sleeves, horns, and boots).
3. Segmented CIE Lab bottom-view dark-drop cure ("Сторож низа") arbitrated by side views.
4. Two-band frequency-separated CUDA GPU 4K UV projection ("4K Hybrid" / SuperTex DEF):
   smooth facing^power low-frequency tone blending + crisp `first_wins` high-frequency
   micro-detail transfer + far-side-only depth-jump fade + silhouette IoU gate.
5. Source Color Match ("Цвет с исходника"): FFT silhouette alignment + IoU gate +
   UV-footprint box prefiltering + inner depth-edge `contour_check` (anti-doubling) +
   optional OpenCV DIS optical-flow micro-registration + welded-mesh Graph-Laplacian
   local palette harmonization for side/back views.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.cluster.vq import kmeans2
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from ui.config import MODELS_DIR


# ==============================================================================
# 1. PURE PYTORCH 4x-ULTRASHARP (RRDBNet, 23 blocks) TILED GPU UPSCALER
# ==============================================================================

class _ResidualDenseBlock5C(nn.Module):
    """ESRGAN 5-conv Residual Dense Block matching `RDB{1..3}.conv{1..5}.0` keys."""

    def __init__(self, nf: int = 64, gc_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(nf, gc_ch, 3, 1, 1))
        self.conv2 = nn.Sequential(nn.Conv2d(nf + gc_ch, gc_ch, 3, 1, 1))
        self.conv3 = nn.Sequential(nn.Conv2d(nf + 2 * gc_ch, gc_ch, 3, 1, 1))
        self.conv4 = nn.Sequential(nn.Conv2d(nf + 3 * gc_ch, gc_ch, 3, 1, 1))
        self.conv5 = nn.Sequential(nn.Conv2d(nf + 4 * gc_ch, nf, 3, 1, 1))
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    """Residual-in-Residual Dense Block matching `model.1.sub.{i}.RDB{1..3}` keys."""

    def __init__(self, nf: int = 64, gc_ch: int = 32) -> None:
        super().__init__()
        self.RDB1 = _ResidualDenseBlock5C(nf, gc_ch)
        self.RDB2 = _ResidualDenseBlock5C(nf, gc_ch)
        self.RDB3 = _ResidualDenseBlock5C(nf, gc_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


class _ShortcutBlock(nn.Module):
    """Wraps sequential trunk + shortcut addition matching `model.1.sub.*` keys."""

    def __init__(self, submodule: nn.Module) -> None:
        super().__init__()
        self.sub = submodule

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.sub(x)


class RRDBNet4x(nn.Module):
    """Old-arch ESRGAN 4x network matching `4x-UltraSharp.pth` (`model.0..10`, 702 keys)."""

    def __init__(self, in_nc: int = 3, out_nc: int = 3, nf: int = 64, nb: int = 23, gc_ch: int = 32) -> None:
        super().__init__()
        rb_blocks = [_RRDB(nf, gc_ch) for _ in range(nb)]
        trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        sub_seq = nn.Sequential(*rb_blocks, trunk_conv)

        self.model = nn.Sequential(
            nn.Conv2d(in_nc, nf, 3, 1, 1),          # model.0
            _ShortcutBlock(sub_seq),                 # model.1 (.sub.0..22, .sub.23)
            nn.Upsample(scale_factor=2, mode="nearest"),  # model.2
            nn.Conv2d(nf, nf, 3, 1, 1),             # model.3
            nn.LeakyReLU(0.2, inplace=True),        # model.4
            nn.Upsample(scale_factor=2, mode="nearest"),  # model.5
            nn.Conv2d(nf, nf, 3, 1, 1),             # model.6
            nn.LeakyReLU(0.2, inplace=True),        # model.7
            nn.Conv2d(nf, nf, 3, 1, 1),             # model.8
            nn.LeakyReLU(0.2, inplace=True),        # model.9
            nn.Conv2d(nf, out_nc, 3, 1, 1),         # model.10
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def resolve_ultrasharp_weights(custom_path: str | Path | None = None) -> Path:
    """Locate local `4x-UltraSharp.pth` inside workspace `models/upscale/`."""
    candidates = []
    if custom_path:
        candidates.append(Path(custom_path))
    candidates.extend([
        MODELS_DIR / "upscale" / "4x-UltraSharp.pth",
        MODELS_DIR / "upscale_models" / "4x-UltraSharp.pth",
    ])
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Веса апскейлера 4x-UltraSharp.pth не найдены в {MODELS_DIR / 'upscale'}."
    )


@torch.no_grad()
def upscale_rgb_ultrasharp(
    img_rgb: np.ndarray,
    *,
    target_scale: float = 4.0,
    weights_path: str | Path | None = None,
    tile_size: int = 384,
    tile_overlap: int = 32,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Upscale an RGB float32 `[0, 1]` or uint8 `[0, 255]` image via 4x-UltraSharp with feathered tiling.

    Unloads the 64 MB RRDBNet immediately after completion so peak VRAM overhead is < 0.7 GB.
    Returns float32 `[0, 1]` if input was float, or uint8 `[0, 255]` if input was uint8.
    """
    is_uint8 = img_rgb.dtype == np.uint8
    arr = img_rgb.astype(np.float32) / 255.0 if is_uint8 else np.clip(img_rgb.astype(np.float32), 0.0, 1.0)
    h, w, ch = arr.shape
    if ch != 3:
        raise ValueError(f"Expected 3-channel RGB array, got shape {arr.shape}")
    if target_scale <= 1.001:
        return img_rgb.copy()

    w_path = resolve_ultrasharp_weights(weights_path)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_half = dev.type == "cuda"
    dtype = torch.float16 if use_half else torch.float32

    net = RRDBNet4x()
    sd = torch.load(w_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        if "params_ema" in sd:
            sd = sd["params_ema"]
        elif "params" in sd:
            sd = sd["params"]
        elif "state_dict" in sd:
            sd = sd["state_dict"]
    net.load_state_dict(sd, strict=True)
    net.eval().to(device=dev, dtype=dtype)

    scale = 4
    out_h, out_w = h * scale, w * scale
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    w_acc = np.zeros((out_h, out_w, 1), dtype=np.float32)

    step = max(64, tile_size - tile_overlap * 2)
    ys = list(range(0, max(1, h - tile_size + 1), step))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))
    ys = sorted(set(ys))
    xs = sorted(set(xs))

    try:
        for y0 in ys:
            y1 = min(h, y0 + tile_size)
            for x0 in xs:
                x1 = min(w, x0 + tile_size)
                patch = arr[y0:y1, x0:x1]
                ph, pw = patch.shape[:2]
                # Pad small patches cleanly with reflect mode
                pad_b = max(0, 16 - ph)
                pad_r = max(0, 16 - pw)
                if pad_b or pad_r:
                    patch_in = np.pad(patch, ((0, pad_b), (0, pad_r), (0, 0)), mode="reflect")
                else:
                    patch_in = patch

                inp = torch.from_numpy(patch_in).permute(2, 0, 1)[None].to(device=dev, dtype=dtype)
                sr = net(inp)[0, :, : ph * scale, : pw * scale].float().clamp(0.0, 1.0)
                sr_np = sr.permute(1, 2, 0).cpu().numpy()

                # Smooth cosine feather weight on interior tile borders
                wy = np.ones(ph * scale, dtype=np.float32)
                wx = np.ones(pw * scale, dtype=np.float32)
                ov = tile_overlap * scale
                if ov > 0:
                    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ov, dtype=np.float32))
                    if y0 > 0 and len(wy) > ov:
                        wy[:ov] = ramp
                    if y1 < h and len(wy) > ov:
                        wy[-ov:] = np.minimum(wy[-ov:], ramp[::-1])
                    if x0 > 0 and len(wx) > ov:
                        wx[:ov] = ramp
                    if x1 < w and len(wx) > ov:
                        wx[-ov:] = np.minimum(wx[-ov:], ramp[::-1])
                w2d = (wy[:, None] * wx[None, :])[..., None]

                oy0, oy1 = y0 * scale, y1 * scale
                ox0, ox1 = x0 * scale, x1 * scale
                acc[oy0:oy1, ox0:ox1] += sr_np * w2d
                w_acc[oy0:oy1, ox0:ox1] += w2d
    finally:
        del net, sd
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    full_4x = np.clip(acc / np.maximum(w_acc, 1e-6), 0.0, 1.0)
    final_h = max(1, int(round(h * target_scale)))
    final_w = max(1, int(round(w * target_scale)))
    if (final_h, final_w) != (out_h, out_w):
        pil_4x = Image.fromarray(np.clip(np.round(full_4x * 255.0), 0, 255).astype(np.uint8), mode="RGB")
        pil_out = pil_4x.resize((final_w, final_h), Image.Resampling.LANCZOS)
        if is_uint8:
            return np.asarray(pil_out, dtype=np.uint8)
        return np.asarray(pil_out, dtype=np.float32) / 255.0

    if is_uint8:
        return np.clip(np.round(full_4x * 255.0), 0, 255).astype(np.uint8)
    return full_4x


def upscale_material_view_guided(
    mat_view: np.ndarray,
    normal_guide: np.ndarray | None,
    target_size: int,
) -> np.ndarray:
    """Upscale a `[H, W, C]` Roughness/Metallic map to `(target_size, target_size)` guided by normal edges.

    Avoids hallucinating artificial high-frequency noise into PBR scalar channels while sharpening
    material transitions cleanly along geometric normal creases.
    """
    arr = np.asarray(mat_view, dtype=np.float32)
    is_u8 = mat_view.dtype == np.uint8
    if is_u8:
        arr = arr / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    h, w, ch = arr.shape
    if h == target_size and w == target_size:
        return mat_view.copy()

    up = cv2.resize(arr, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    if up.ndim == 2:
        up = up[..., None]
    up = np.clip(up, 0.0, 1.0)

    if normal_guide is not None:
        ng = np.asarray(normal_guide, dtype=np.float32)
        if ng.max() > 1.5:
            ng = ng / 255.0
        if ng.min() < 0.0:
            ng = ng * 0.5 + 0.5
        if ng.shape[:2] != (target_size, target_size):
            ng = cv2.resize(ng[..., :3], (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        else:
            ng = ng[..., :3]
        # Edge-aware shock-free refinement: bilateral smoothing within flat normal regions + crisp crease preservation
        gx = cv2.Sobel(ng, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ng, cv2.CV_32F, 0, 1, ksize=3)
        crease = np.clip(np.linalg.norm(gx, axis=-1) + np.linalg.norm(gy, axis=-1), 0.0, 1.0)
        for c_i in range(ch):
            plane = up[..., c_i]
            filt = cv2.bilateralFilter(plane, d=5, sigmaColor=0.06, sigmaSpace=3.0)
            # Slightly sharpen along geometric normal creases
            blur = cv2.GaussianBlur(filt, (0, 0), 1.4)
            sharp = np.clip(filt + 0.35 * crease * (filt - blur), 0.0, 1.0)
            up[..., c_i] = sharp

    if is_u8:
        out_u8 = np.clip(np.round(up * 255.0), 0, 255).astype(np.uint8)
        return out_u8[..., 0] if mat_view.ndim == 2 else out_u8
    return up[..., 0] if mat_view.ndim == 2 else up


# ==============================================================================
# 2. WHITE-RIM SILHOUETTE CLEANUP & VORONOI FOREGROUND EXTENSION
# ==============================================================================

def clean_view_white_rim_and_dilate(
    view_rgb: np.ndarray,
    fg_mask: np.ndarray,
    *,
    white_rim_px_at_1024: float = 12.0,
    white_threshold: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Strip near-white halo pixels inside the silhouette rim and Voronoi-extend valid colors outward.

    Prevents both CogView4 and UltraTex FLUX.2 from baking white/light outline fringes onto
    sleeves, ears, tusks, boots, and armor silhouettes when the generated contour sits 1-5px
    inside the true 3D mesh silhouette.

    Args:
        view_rgb: `[H, W, C]` float32 in `[0, 1]` (RGB or RGB+MR).
        fg_mask: `[H, W]` bool mask of true 3D mesh coverage in this view.

    Returns:
        `(cleaned_extended_view, valid_fg_mask)` where background & stripped rim pixels
        carry the nearest valid interior foreground color (safe for bilinear sampling).
    """
    arr = np.asarray(view_rgb, dtype=np.float32)
    mask = np.asarray(fg_mask, dtype=bool)
    if not mask.any():
        return arr.copy(), mask.copy()

    h = arr.shape[0]
    if white_rim_px_at_1024 > 0.0 and arr.shape[-1] >= 3:
        rim_px = float(white_rim_px_at_1024) * float(h) / 1024.0
        dist_in = ndimage.distance_transform_edt(mask)
        rgb3 = arr[..., :3]
        is_near_white = (rgb3 > float(white_threshold)).all(axis=-1)
        rim_drop = mask & (dist_in <= rim_px) & is_near_white
        valid = mask & (~rim_drop)
        # Safety guard: never drop everything on tiny or pure-white meshes!
        if valid.sum() < max(32, int(0.15 * mask.sum())):
            valid = mask.copy()
    else:
        valid = mask.copy()

    if valid.all():
        return arr.copy(), valid
    _, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    extended = arr[iy, ix].copy()
    return extended, valid


# ==============================================================================
# 3. SEGMENTED CIE LAB BOTTOM-VIEW DARK-DROP CURE ("СТОРОЖ НИЗА")
# ==============================================================================

_SRGB_TO_XYZ = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]],
    dtype=np.float32,
)
_XYZ_TO_SRGB = np.linalg.inv(_SRGB_TO_XYZ).astype(np.float32)
_D65_WHITE = np.array([0.9505, 1.0, 1.089], dtype=np.float32)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (lin @ _SRGB_TO_XYZ.T) / _D65_WHITE
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0.0)), 7.787 * xyz + 16.0 / 116.0)
    return np.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def lab_to_srgb(lab_arr: np.ndarray) -> np.ndarray:
    fy = (lab_arr[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab_arr[..., 1] / 500.0, fy, fy - lab_arr[..., 2] / 200.0], axis=-1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787) * _D65_WHITE
    lin = np.clip(xyz @ _XYZ_TO_SRGB.T, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def _masked_gaussian(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    m_f = mask.astype(np.float32)
    w = ndimage.gaussian_filter(m_f, sigma)
    chans = [ndimage.gaussian_filter(arr[..., c] * m_f, sigma) for c in range(arr.shape[-1])]
    return np.stack(chans, axis=-1) / np.maximum(w, 1e-4)[..., None]


def cure_bottom_view_lab_by_side_arbiter(
    bottom_rgb: np.ndarray,
    bottom_mask: np.ndarray,
    ring_l: np.ndarray | None,
    *,
    k_clusters: int = 10,
    min_lift_l: float = 4.0,
    tol_l: float = 3.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cure unnatural dark/black collapse in the Bottom view (`view 5`) using side-view luminance `ring_l`.

    Segments the bottom view in CIE Lab space so lifts never bleed across material boundaries.
    Only lifts segments whose side-visible pixels (`ring_l`) prove the same material on the sides
    is significantly lighter (`median(ring_l - L_bottom) >= min_lift_l`). Never darkens anything.
    """
    rgb = np.clip(np.asarray(bottom_rgb[..., :3], dtype=np.float32), 0.0, 1.0)
    m = np.asarray(bottom_mask, dtype=bool)
    if ring_l is None or int(m.sum()) < 256 or not np.isfinite(ring_l[m]).any():
        return rgb.copy(), {"applied": False, "lifted_segments": 0}

    lab_img = srgb_to_lab(rgb)
    feat_img = _masked_gaussian(lab_img, m, 3.0)
    feats = feat_img[m]
    rng = np.random.default_rng(seed)
    sub = feats[rng.choice(len(feats), min(50_000, len(feats)), replace=False)].astype(np.float64)
    k_eff = min(k_clusters, max(2, len(sub) // 64))
    try:
        cent, _ = kmeans2(sub, k_eff, minit="++", rng=rng)
    except TypeError:
        cent, _ = kmeans2(sub, k_eff, minit="++", seed=seed)

    cls_map = np.full(m.shape, -1, dtype=np.int32)
    cls_map[m] = ((feats[:, None, :] - cent[None, :, :]) ** 2).sum(axis=-1).argmin(axis=1)
    comp = np.zeros(m.shape, dtype=np.int32)
    n_lbl = 0
    for c_i in range(k_eff):
        lbl, nn = ndimage.label(cls_map == c_i, structure=np.ones((3, 3), dtype=np.int32))
        comp[lbl > 0] = lbl[lbl > 0] + n_lbl
        n_lbl += nn

    sizes = np.bincount(comp.ravel(), minlength=n_lbl + 1)
    sizes[0] = 0
    keep = (sizes >= max(32, int(0.0015 * m.sum())))[comp] & m
    if (~keep & m).any() and keep.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~keep, return_indices=True)
        comp = np.where(m, comp[iy, ix], 0)

    out_lab = lab_img.copy()
    lifted = 0
    seg_ids = [int(i) for i in np.unique(comp[m]) if i > 0]
    min_ring_px = max(40, int(0.0004 * m.sum()))

    for seg_id in seg_ids:
        cm = comp == seg_id
        rp = cm & np.isfinite(ring_l)
        if int(rp.sum()) < min_ring_px:
            continue
        med_l = float(np.median(lab_img[cm, 0]))
        med_ring_diff = float(np.median(ring_l[rp] - lab_img[rp, 0]))
        if med_ring_diff < min_lift_l:
            continue
        # Lift L* smoothly inside this segment only (capped so L* never blows out to white)
        lift = min(med_ring_diff + tol_l * 0.5, max(0.0, 78.0 - med_l))
        if lift < 1.5:
            continue
        # Smooth intra-segment low-frequency lift
        local_diff = np.zeros(m.shape, dtype=np.float32)
        local_diff[cm] = lift
        objs = ndimage.find_objects(cm.astype(np.int32))
        if objs and objs[0] is not None:
            sl = objs[0]
            pad = 24
            sy = slice(max(0, sl[0].start - pad), min(m.shape[0], sl[0].stop + pad))
            sx = slice(max(0, sl[1].start - pad), min(m.shape[1], sl[1].stop + pad))
            sub_cm = comp[sy, sx] == seg_id
            w_s = ndimage.gaussian_filter(sub_cm.astype(np.float32), 8.0)
            l_s = ndimage.gaussian_filter(local_diff[sy, sx] * sub_cm, 8.0) / np.maximum(w_s, 1e-4)
            out_lab[sy, sx, 0][sub_cm] = np.clip(out_lab[sy, sx, 0][sub_cm] + l_s[sub_cm], 0.0, 96.0)
            lifted += 1

    if lifted == 0:
        return rgb.copy(), {"applied": False, "lifted_segments": 0}

    cured = lab_to_srgb(out_lab)
    out_rgb = rgb.copy()
    out_rgb[m] = cured[m]
    return out_rgb, {"applied": True, "lifted_segments": lifted, "total_segments": len(seg_ids)}


# ==============================================================================
# 4. TWO-BAND FREQUENCY-SEPARATED CUDA GPU 4K MULTI-VIEW BAKER ("4K HYBRID")
# ==============================================================================

@dataclass
class CameraViewLayer:
    """One camera view (orthographic or perspective) for 4K multi-view UV baking."""

    image: np.ndarray              # [H, W, C] float32 in [0, 1] (C = 3 for RGB or 5 for RGB+R+M)
    mask: np.ndarray               # [H, W] bool foreground silhouette
    depth: np.ndarray              # [H, W] float32 positive camera-space depth (smaller = closer to camera!)
    world_to_camera: np.ndarray    # [3, 4] or [4, 4] float32 matrix mapping mesh space -> camera space
    is_perspective: bool           # True: pinhole `focal_over_size`; False: Kandinsky ortho `[-0.5, 0.5]`
    focal_over_size: float = 6400.0 / 4096.0  # Used when is_perspective=True (TexVerse FoV ~35.5 deg)
    ortho_scale: float = 2.0       # Used when is_perspective=False (`grid = 2 * cam_xy` for ortho_scale=1.0)
    camera_pos_world: np.ndarray | None = None
    view_dir_world: np.ndarray | None = None  # Unit vector pointing FROM surface TO camera (ortho)
    weight: float = 1.0
    max_angle_deg: float = 68.0
    name: str = "view"


def far_side_depth_fade_mask(
    depth: np.ndarray,
    fg_mask: np.ndarray,
    fade_px: float = 10.0,
    jump_rel: float = 0.010,
) -> np.ndarray:
    """Compute depth-discontinuity fade on occlusion jumps (P-144 + near-side 3px guard).

    Far occluded background surfaces behind a jump fade smoothly over `fade_px`, while near surfaces
    get a tight `3px@1024` rim safety guard so boundary texels on protruding tusks/monocles never
    sample across the depth jump from oblique cameras.
    """
    m = np.asarray(fg_mask, dtype=bool)
    if not m.any() or fade_px <= 0.5:
        return m.astype(np.float32)

    d = np.asarray(depth, dtype=np.float32)
    fg_d = d[m]
    d_span = max(float(np.percentile(fg_d, 98) - np.percentile(fg_d, 2)), 1e-4)
    jump_thr = jump_rel * d_span

    # Mark pixels sitting on either side of an internal depth discontinuity
    far_edge = np.zeros(m.shape, dtype=bool)
    near_edge = np.zeros(m.shape, dtype=bool)
    for sl_a, sl_b in (
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
    ):
        both = m[sl_a] & m[sl_b]
        diff = d[sl_a] - d[sl_b]  # > 0 means sl_a is farther from camera than sl_b
        a_far = both & (diff > jump_thr)
        b_far = both & ((-diff) > jump_thr)
        far_edge[sl_a] |= a_far
        near_edge[sl_b] |= a_far
        far_edge[sl_b] |= b_far
        near_edge[sl_a] |= b_far

    # Outer silhouette feather to prevent sub-pixel raster jitter
    sil_dist = ndimage.distance_transform_edt(m)
    sil_ramp = np.clip(sil_dist / 2.5, 0.0, 1.0)

    if not far_edge.any():
        return (sil_ramp * m).astype(np.float32)

    far_dist = ndimage.distance_transform_edt(~far_edge)
    rad = max(2, int(round(fade_px)))
    local_near = ndimage.minimum_filter(np.where(m, d, np.inf), size=min(15, 2 * rad + 1))
    is_behind = m & ((d - local_near) > jump_thr)
    far_ramp = np.where(is_behind, np.clip(far_dist / float(fade_px), 0.02, 1.0), 1.0)

    near_guard_px = max(1.0, 3.0 * (float(fade_px) / 10.0))
    near_dist = ndimage.distance_transform_edt(~near_edge)
    near_ramp = np.where(~is_behind, np.clip(near_dist / near_guard_px, 0.05, 1.0), 1.0)
    return (far_ramp * near_ramp * sil_ramp * m).astype(np.float32)


def _rasterize_ortho_depth_cuda(
    vertices: np.ndarray,
    faces: np.ndarray,
    w2c_4x4: np.ndarray,
    size: int,
    device: torch.device,
    ortho_scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact high-res orthographic Z-buffer depth + foreground mask on CUDA (`scatter_reduce_ amin`)."""
    S = int(size)
    v_t = torch.as_tensor(vertices, device=device, dtype=torch.float32)
    f_t = torch.as_tensor(faces, device=device, dtype=torch.int64)
    w2c = torch.as_tensor(w2c_4x4[:3, :4], device=device, dtype=torch.float32)

    cam_p = v_t @ w2c[:, :3].T + w2c[:, 3]
    z_v = -cam_p[:, 2]
    # Matches grid_x = ortho_scale * cam_x in [-1, 1], grid_y = -ortho_scale * cam_y in [-1, 1]
    sx = (ortho_scale * cam_p[:, 0] * 0.5 + 0.5) * float(S) - 0.5
    sy = (-ortho_scale * cam_p[:, 1] * 0.5 + 0.5) * float(S) - 0.5

    tx = sx[f_t]
    ty = sy[f_t]
    tz = z_v[f_t]
    den = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
    valid_f = torch.abs(den) > 1e-8
    xmin = torch.clamp(torch.ceil(tx.min(dim=1).values).to(torch.int64), 0, S - 1)
    xmax = torch.clamp(torch.floor(tx.max(dim=1).values).to(torch.int64), 0, S - 1)
    ymin = torch.clamp(torch.ceil(ty.min(dim=1).values).to(torch.int64), 0, S - 1)
    ymax = torch.clamp(torch.floor(ty.max(dim=1).values).to(torch.int64), 0, S - 1)
    out_of = (
        (tx.max(dim=1).values < -0.5) | (tx.min(dim=1).values > S - 0.5)
        | (ty.max(dim=1).values < -0.5) | (ty.min(dim=1).values > S - 0.5)
    )
    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    act = valid_f & (~out_of) & (bw > 0) & (bh > 0)

    INF_Z = 1e9
    zbuf = torch.full((S * S,), INF_Z, device=device, dtype=torch.float32)
    MAX_BOX = 32
    small_idx = torch.nonzero(act & (bw <= MAX_BOX) & (bh <= MAX_BOX), as_tuple=True)[0]
    large_idx = torch.nonzero(act & ((bw > MAX_BOX) | (bh > MAX_BOX)), as_tuple=True)[0]

    gy = torch.arange(MAX_BOX, device=device, dtype=torch.float32)[:, None]
    gx = torch.arange(MAX_BOX, device=device, dtype=torch.float32)[None, :]
    chunk = 14_000
    with torch.no_grad():
        for st in range(0, len(small_idx), chunk):
            fi = small_idx[st : st + chunk]
            x0 = xmin[fi][:, None, None]
            y0 = ymin[fi][:, None, None]
            bw_b = bw[fi][:, None, None]
            bh_b = bh[fi][:, None, None]
            xx = x0.to(torch.float32) + gx[None, :, :]
            yy = y0.to(torch.float32) + gy[None, :, :]
            in_b = (gx[None, :, :] < bw_b) & (gy[None, :, :] < bh_b)

            den_b = den[fi][:, None, None]
            tx0, tx1, tx2 = tx[fi, 0][:, None, None], tx[fi, 1][:, None, None], tx[fi, 2][:, None, None]
            ty0, ty1, ty2 = ty[fi, 0][:, None, None], ty[fi, 1][:, None, None], ty[fi, 2][:, None, None]
            w0 = ((ty1 - ty2) * (xx - tx2) + (tx2 - tx1) * (yy - ty2)) / den_b
            w1 = ((ty2 - ty0) * (xx - tx2) + (tx0 - tx2) * (yy - ty2)) / den_b
            w2 = 1.0 - w0 - w1
            ins = in_b & (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            ci, ly, lx = torch.nonzero(ins, as_tuple=True)
            if len(ci) > 0:
                pix = (y0[ci, 0, 0] + ly.to(torch.int64)) * S + (x0[ci, 0, 0] + lx.to(torch.int64))
                hf = fi[ci]
                zh = w0[ci, ly, lx] * tz[hf, 0] + w1[ci, ly, lx] * tz[hf, 1] + w2[ci, ly, lx] * tz[hf, 2]
                zbuf.scatter_reduce_(0, pix, zh, reduce="amin", include_self=True)

        if len(large_idx) > 0:
            for fi_s in large_idx.tolist():
                x0_i, x1_i = int(xmin[fi_s].item()), int(xmax[fi_s].item())
                y0_i, y1_i = int(ymin[fi_s].item()), int(ymax[fi_s].item())
                yy_l, xx_l = torch.meshgrid(
                    torch.arange(y0_i, y1_i + 1, device=device, dtype=torch.float32),
                    torch.arange(x0_i, x1_i + 1, device=device, dtype=torch.float32),
                    indexing="ij",
                )
                den_s = den[fi_s]
                w0 = ((ty[fi_s, 1] - ty[fi_s, 2]) * (xx_l - tx[fi_s, 2]) + (tx[fi_s, 2] - tx[fi_s, 1]) * (yy_l - ty[fi_s, 2])) / den_s
                w1 = ((ty[fi_s, 2] - ty[fi_s, 0]) * (xx_l - tx[fi_s, 2]) + (tx[fi_s, 0] - tx[fi_s, 2]) * (yy_l - ty[fi_s, 2])) / den_s
                w2 = 1.0 - w0 - w1
                ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                if torch.any(ins):
                    ly_l, lx_l = torch.nonzero(ins, as_tuple=True)
                    pix = (y0_i + ly_l) * S + (x0_i + lx_l)
                    zh = w0[ly_l, lx_l] * tz[fi_s, 0] + w1[ly_l, lx_l] * tz[fi_s, 1] + w2[ly_l, lx_l] * tz[fi_s, 2]
                    zbuf.scatter_reduce_(0, pix, zh, reduce="amin", include_self=True)

    fg_t = zbuf < (INF_Z * 0.5)
    dep_t = torch.where(fg_t, zbuf, torch.zeros_like(zbuf))
    return dep_t.view(S, S).cpu().numpy().astype(np.float32), fg_t.view(S, S).cpu().numpy()


def bake_multiview_frequency_hybrid_gpu(
    *,
    uv_positions: np.ndarray,      # [N_cov, 3] float32 mesh positions in camera world frame
    uv_normals: np.ndarray,        # [N_cov, 3] float32 unit normals in camera world frame
    uv_valid_mask: np.ndarray,     # [Res, Res] bool covered texels
    uv_face_id_img: np.ndarray | None,
    chart_per_face: np.ndarray | None,
    layers: list[CameraViewLayer],
    uv_resolution: int,
    device: torch.device | str | None = None,
    group_sharpness: float = 6.5,
    first_wins: float = 2.0,
    detail_sigma_px: float = 4.0,
    depth_eps_rel: float = 0.004,
    far_fade_px_at_1024: float = 10.0,
    white_rim_px_at_1024: float = 12.0,
    base_fallback_atlas: np.ndarray | None = None,
    gutter_margin_px: int = 8,
    chunk_texels: int = 524_288,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Chunked 4K/8K two-band frequency-separated CUDA multi-view baker (UltraTex + projector_bake parity).

    - Masked Gaussian low-band (`low_picture`): prevents bright helmet pixels bleeding into hair under brim.
    - Canonical-first sequential `first_wins` suppression + adaptive single-view HF dominance on view disagreement.
    - Strict discrete Z-test + 2x2 min-depth boundary guard preventing brim leaks onto recessed hair.
    - Bounded GPU chunking (`chunk_texels=524_288`) keeps 8192x8192 VRAM tiny (<1.5 GB)!
    - Normal-weighted `k=24` 3D kNN fill for unseen cavities (hair copies from hair, never helmet metal!).
    """
    from ui.highpoly_pbr import dilate_rgb_gutters_chart_safe

    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cov = len(uv_positions)
    if not layers or n_cov == 0:
        raise ValueError("bake_multiview_frequency_hybrid_gpu requires non-empty layers and covered UV texels")

    n_ch = layers[0].image.shape[-1]
    n_hf = min(3, n_ch)
    bbox_span = float(np.max(uv_positions.max(axis=0) - uv_positions.min(axis=0)))
    depth_tol = max(float(depth_eps_rel) * max(bbox_span, 1.0), 0.0025)

    # Precompute per-camera clean images, masked Gaussian low/high bands & 2x2 min-depth guard ONCE on CPU
    prepared_layers: list[dict[str, Any]] = []
    for layer in layers:
        view_h, view_w = layer.image.shape[:2]
        scale_factor = float(view_h) / 1024.0

        clean_img, valid_fg = clean_view_white_rim_and_dilate(
            layer.image,
            layer.mask,
            white_rim_px_at_1024=white_rim_px_at_1024,
        )
        fade_map = far_side_depth_fade_mask(
            layer.depth,
            valid_fg,
            fade_px=float(far_fade_px_at_1024) * scale_factor,
        )
        # Masked Gaussian low-band (`projector_bake.low_picture`): prevents foreground bleeding across depth jumps
        sig = max(1.2, float(detail_sigma_px) * scale_factor)
        rgb_clean = clean_img[..., :3].astype(np.float32)
        m_w = (valid_fg.astype(np.float32) * np.maximum(fade_map, 0.02))
        m_blur = np.maximum(cv2.GaussianBlur(m_w, (0, 0), sigmaX=sig, sigmaY=sig), 1e-4)
        rgb_low = cv2.GaussianBlur(rgb_clean * m_w[..., None], (0, 0), sigmaX=sig, sigmaY=sig) / m_blur[..., None]
        rgb_low = np.clip(rgb_low, 0.0, 1.0).astype(np.float32)
        rgb_high = (rgb_clean - rgb_low).astype(np.float32)
        if n_ch > 3:
            low_img = np.concatenate([rgb_low, clean_img[..., 3:].astype(np.float32)], axis=-1)
        else:
            low_img = rgb_low

        # 2x2 local front-most depth guard (matches `projector_bake.bake_points` min(2x2))
        dep_f = np.asarray(layer.depth, dtype=np.float32)
        dep_fg_safe = np.where(valid_fg, dep_f, np.inf)
        dep_2x2_min = ndimage.minimum_filter(dep_fg_safe, size=2).astype(np.float32)
        dep_2x2_min = np.where(np.isfinite(dep_2x2_min), dep_2x2_min, dep_f)

        # Keep CPU arrays compact in float16 for large 3K-4K boosted views so RAM stays bounded
        use_f16 = (view_h >= 2048 and len(layers) >= 6) or (uv_resolution >= 8192)
        prepared_layers.append({
            "layer": layer,
            "view_h": view_h,
            "view_w": view_w,
            "low_img": low_img.astype(np.float16 if use_f16 else np.float32),
            "high_img": rgb_high.astype(np.float16 if use_f16 else np.float32),
            "fade_map": fade_map.astype(np.float16 if use_f16 else np.float32),
            "valid_fg": valid_fg,
            "dep_f": dep_f,
            "dep_2x2_min": dep_2x2_min,
        })

    # Stream GPU tensors for <= 2048 views if VRAM comfortably allows; otherwise per-layer-per-chunk upload
    total_layer_bytes = sum(
        p["low_img"].nbytes + p["high_img"].nbytes + p["fade_map"].nbytes + p["dep_f"].nbytes * 2 + p["valid_fg"].nbytes
        for p in prepared_layers
    )
    free_b = torch.cuda.mem_get_info()[0] if dev.type == "cuda" else 0
    keep_layers_on_gpu = (dev.type == "cuda") and (total_layer_bytes < min(int(free_b * 0.45), 3_500_000_000))
    if keep_layers_on_gpu:
        for p in prepared_layers:
            p["gpu_low"] = torch.as_tensor(p["low_img"], device=dev, dtype=torch.float32).permute(2, 0, 1)[None]
            p["gpu_high"] = torch.as_tensor(p["high_img"], device=dev, dtype=torch.float32).permute(2, 0, 1)[None]
            p["gpu_fade"] = torch.as_tensor(p["fade_map"], device=dev, dtype=torch.float32)[None, None]
            p["gpu_dep"] = torch.as_tensor(p["dep_f"], device=dev, dtype=torch.float32)[None, None]
            p["gpu_dep_min"] = torch.as_tensor(p["dep_2x2_min"], device=dev, dtype=torch.float32)[None, None]
            p["gpu_fg"] = torch.as_tensor(p["valid_fg"].astype(np.float32), device=dev, dtype=torch.float32)[None, None]

    seen_np = np.zeros(n_cov, dtype=bool)
    colors_np = np.empty((n_cov, n_ch), dtype=np.float32)
    per_view_accepted = [0] * len(prepared_layers)

    eff_chunk = max(32_768, int(chunk_texels))
    fw_r = float(max(first_wins, 1.0))

    with torch.no_grad():
        for st in range(0, n_cov, eff_chunk):
            en = min(st + eff_chunk, n_cov)
            c_len = en - st
            pos_t = torch.as_tensor(uv_positions[st:en], device=dev, dtype=torch.float32)
            nrm_t = torch.as_tensor(uv_normals[st:en], device=dev, dtype=torch.float32)

            low_acc = torch.zeros((c_len, n_ch), device=dev, dtype=torch.float32)
            low_wsum = torch.zeros(c_len, device=dev, dtype=torch.float32)
            high_acc = torch.zeros((c_len, n_hf), device=dev, dtype=torch.float32)
            high_sq_acc = torch.zeros((c_len, n_hf), device=dev, dtype=torch.float32)
            high_wsum = torch.zeros(c_len, device=dev, dtype=torch.float32)
            best_g = torch.zeros(c_len, device=dev, dtype=torch.float32)
            best_q = torch.zeros(c_len, device=dev, dtype=torch.float32)
            best_high = torch.zeros((c_len, n_hf), device=dev, dtype=torch.float32)

            for li, p in enumerate(prepared_layers):
                layer = p["layer"]
                view_h, view_w = p["view_h"], p["view_w"]

                w2c = torch.as_tensor(layer.world_to_camera[:3, :4], device=dev, dtype=torch.float32)
                cam_pts = pos_t @ w2c[:, :3].T + w2c[:, 3]

                if layer.is_perspective:
                    z_cam = -cam_pts[:, 2]
                    safe_z = torch.clamp(z_cam, min=1e-6)
                    fx = float(layer.focal_over_size) * float(view_w)
                    fy = float(layer.focal_over_size) * float(view_h)
                    u_px = 0.5 * float(view_w) + fx * cam_pts[:, 0] / safe_z
                    v_px = 0.5 * float(view_h) - fy * cam_pts[:, 1] / safe_z
                    grid_x = (u_px / float(view_w)) * 2.0 - 1.0
                    grid_y = (v_px / float(view_h)) * 2.0 - 1.0
                    in_front = z_cam > 1e-4
                else:
                    z_cam = -cam_pts[:, 2]
                    grid_x = float(layer.ortho_scale) * cam_pts[:, 0]
                    grid_y = -float(layer.ortho_scale) * cam_pts[:, 1]
                    in_front = torch.ones_like(z_cam, dtype=torch.bool)

                in_frame = in_front & (grid_x >= -1.0) & (grid_x <= 1.0) & (grid_y >= -1.0) & (grid_y <= 1.0)

                if layer.camera_pos_world is not None and layer.is_perspective:
                    cpos = torch.as_tensor(layer.camera_pos_world, device=dev, dtype=torch.float32)
                    to_cam = F.normalize(cpos[None, :] - pos_t, dim=-1)
                    cos_val = (nrm_t * to_cam).sum(dim=-1)
                elif layer.view_dir_world is not None:
                    vdir = F.normalize(torch.as_tensor(layer.view_dir_world, device=dev, dtype=torch.float32), dim=0)
                    cos_val = (nrm_t * vdir[None, :]).sum(dim=-1)
                else:
                    vdir = F.normalize(w2c[2, :3], dim=0)
                    cos_val = (nrm_t * vdir[None, :]).sum(dim=-1)

                min_cos = float(math.cos(math.radians(min(88.0, max(15.0, layer.max_angle_deg)))))
                grid = torch.stack([grid_x, grid_y], dim=-1).view(1, 1, c_len, 2)

                dep_t = p["gpu_dep"] if keep_layers_on_gpu else torch.as_tensor(p["dep_f"], device=dev, dtype=torch.float32)[None, None]
                dep_min_t = p["gpu_dep_min"] if keep_layers_on_gpu else torch.as_tensor(p["dep_2x2_min"], device=dev, dtype=torch.float32)[None, None]
                fg_t = p["gpu_fg"] if keep_layers_on_gpu else torch.as_tensor(p["valid_fg"].astype(np.float32), device=dev, dtype=torch.float32)[None, None]
                fade_t = p["gpu_fade"] if keep_layers_on_gpu else torch.as_tensor(p["fade_map"], device=dev, dtype=torch.float32)[None, None]

                dep_near = F.grid_sample(dep_t, grid, mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]
                dep_min2 = F.grid_sample(dep_min_t, grid, mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]
                fg_samp = F.grid_sample(fg_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0, 0] > 0.5
                fade_samp = F.grid_sample(fade_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]

                slope_factor = 1.0 / torch.clamp(cos_val, min=0.35, max=1.0)
                tol_here = depth_tol * torch.clamp(slope_factor, min=1.0, max=1.35)
                # Strict discrete Z-check + 2x2 front-most depth check (blocks brim leaks onto recessed hair!)
                depth_ok = (torch.abs(z_cam - dep_near) <= tol_here) & (z_cam <= dep_min2 + tol_here * 1.45)

                valid = in_frame & fg_samp & depth_ok & (cos_val >= min_cos) & (fade_samp > 1e-3)
                n_acc_v = int(valid.sum().item())
                per_view_accepted[li] += n_acc_v
                if n_acc_v == 0:
                    continue

                low_t = p["gpu_low"] if keep_layers_on_gpu else torch.as_tensor(p["low_img"], device=dev, dtype=torch.float32).permute(2, 0, 1)[None]
                high_t = p["gpu_high"] if keep_layers_on_gpu else torch.as_tensor(p["high_img"], device=dev, dtype=torch.float32).permute(2, 0, 1)[None]
                samp_low = F.grid_sample(low_t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
                samp_high = F.grid_sample(high_t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T

                cos_clamped = torch.clamp((cos_val - min_cos) / max(1.0 - min_cos, 1e-4), 0.0, 1.0)
                q_here = torch.where(valid, cos_clamped * fade_samp * float(max(layer.weight, 0.01)), torch.zeros_like(cos_val))
                g_raw = torch.where(valid, (cos_clamped ** float(group_sharpness)) * fade_samp * float(max(layer.weight, 0.01)), torch.zeros_like(cos_val))

                # Canonical-first sequential `first_wins` suppression (`projector_bake.py` lines 421-433)
                if li == 0 or fw_r <= 1.01:
                    w_low = g_raw
                else:
                    ratio_keep = torch.clamp((g_raw / torch.clamp(best_g, min=1e-9) - 1.0) / max(fw_r - 1.0, 1e-6), 0.0, 1.0)
                    w_low = g_raw * ratio_keep
                best_g = torch.maximum(best_g, w_low)

                low_acc += samp_low * w_low[:, None]
                low_wsum += w_low

                hf_exp = float(group_sharpness) * fw_r
                w_high = torch.where(valid, (cos_clamped ** hf_exp) * fade_samp * float(max(layer.weight, 0.01)), torch.zeros_like(cos_val))
                if li > 0 and fw_r > 1.01:
                    w_high = w_high * torch.where(w_low > 1e-8, torch.ones_like(w_high), torch.zeros_like(w_high))
                high_acc += samp_high * w_high[:, None]
                high_sq_acc += (samp_high * samp_high) * w_high[:, None]
                high_wsum += w_high

                is_best = q_here > best_q
                best_q = torch.where(is_best, q_here, best_q)
                best_high = torch.where(is_best[:, None], samp_high, best_high)

            seen_c = low_wsum > 1e-7
            merged_c = torch.zeros((c_len, n_ch), device=dev, dtype=torch.float32)
            if torch.any(seen_c):
                base_low = low_acc[seen_c] / torch.clamp(low_wsum[seen_c, None], min=1e-8)
                hw = torch.clamp(high_wsum[seen_c, None], min=1e-8)
                hf_blend = high_acc[seen_c] / hw
                hf_var = torch.clamp(high_sq_acc[seen_c] / hw - hf_blend * hf_blend, min=0.0).mean(dim=-1, keepdim=True)
                # Adaptive single-view HF dominance: jump toward 0.95 where views disagree on edges/hair!
                base_mix = min(0.80, max(0.0, (fw_r - 1.0) * 0.55)) if fw_r > 1.0 else 0.0
                t_dis = torch.clamp((torch.sqrt(hf_var) - 0.012) / 0.045, 0.0, 1.0)
                win_mix = torch.maximum(torch.full_like(t_dis, base_mix), base_mix + (0.95 - base_mix) * t_dis)
                hf_final = (1.0 - win_mix) * hf_blend + win_mix * best_high[seen_c]
                base_low[:, :n_hf] = torch.clamp(base_low[:, :n_hf] + hf_final, 0.0, 1.0)
                merged_c[seen_c] = torch.clamp(base_low, 0.0, 1.0)

            seen_np[st:en] = seen_c.cpu().numpy()
            colors_np[st:en] = merged_c.cpu().numpy()

    # Release cached GPU camera maps immediately before unseen kNN fill & gutter dilation
    prepared_layers.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Normal-weighted k=24 3D kNN fill for unseen cavities (hair under helmet copies from hair, NOT helmet!)
    unseen_np = ~seen_np
    valid_uv = np.asarray(uv_valid_mask, dtype=bool)
    flat_valid_idx = np.flatnonzero(valid_uv.reshape(-1))

    if np.any(unseen_np):
        if base_fallback_atlas is not None:
            fb = np.asarray(base_fallback_atlas, dtype=np.float32)
            if fb.max() > 1.5:
                fb = fb / 255.0
            if fb.shape[:2] != (uv_resolution, uv_resolution):
                fb = cv2.resize(fb, (uv_resolution, uv_resolution), interpolation=cv2.INTER_LINEAR)
            fb_flat = fb.reshape(-1, fb.shape[-1])[flat_valid_idx]
            use_ch = min(n_ch, fb_flat.shape[-1])
            colors_np[unseen_np, :use_ch] = fb_flat[unseen_np, :use_ch]
            if use_ch < n_ch and np.any(seen_np):
                src_pts = uv_positions[seen_np]
                if len(src_pts) > 500_000:
                    step = max(1, len(src_pts) // 500_000)
                    src_pts = src_pts[::step]
                    src_tail = colors_np[seen_np][::step, use_ch:]
                else:
                    src_tail = colors_np[seen_np, use_ch:]
                tree = cKDTree(src_pts)
                u_pts = uv_positions[unseen_np]
                for ust in range(0, len(u_pts), 65_536):
                    uen = min(ust + 65_536, len(u_pts))
                    _, idx = tree.query(u_pts[ust:uen], k=min(8, len(src_pts)), workers=-1)
                    if idx.ndim == 1:
                        idx = idx[:, None]
                    out_sl = np.flatnonzero(unseen_np)[ust:uen]
                    colors_np[out_sl, use_ch:] = src_tail[idx].mean(axis=1)
        elif np.any(seen_np):
            src_pts = uv_positions[seen_np]
            src_nrms = uv_normals[seen_np]
            src_cols = colors_np[seen_np]
            if len(src_pts) > 500_000:
                step = max(1, len(src_pts) // 500_000)
                src_pts = src_pts[::step]
                src_nrms = src_nrms[::step]
                src_cols = src_cols[::step]
            tree = cKDTree(src_pts)
            k_nn = min(24, len(src_pts))
            u_idx_all = np.flatnonzero(unseen_np)
            for ust in range(0, len(u_idx_all), 65_536):
                uen = min(ust + 65_536, len(u_idx_all))
                u_sl = u_idx_all[ust:uen]
                dists, idx = tree.query(uv_positions[u_sl], k=k_nn, workers=-1)
                if k_nn == 1:
                    dists = dists[:, None]
                    idx = idx[:, None]
                cos_n = np.clip((uv_normals[u_sl][:, None, :] * src_nrms[idx]).sum(axis=-1), 0.02, 1.0)
                w_nn = (cos_n ** 4) / np.maximum(dists * dists, 1e-6)
                w_nn /= np.maximum(w_nn.sum(axis=1, keepdims=True), 1e-8)
                colors_np[u_sl] = (src_cols[idx] * w_nn[..., None]).sum(axis=1)

    # 6. Assemble `[Res, Res, C]` uint8 atlas + tiled chart-safe Voronoi gutter dilation (safe at 8K!)
    atlas = np.zeros((uv_resolution * uv_resolution, n_ch), dtype=np.uint8)
    atlas[flat_valid_idx] = np.clip(np.round(colors_np * 255.0), 0.0, 255.0).astype(np.uint8)
    atlas = atlas.reshape(uv_resolution, uv_resolution, n_ch)

    obs_img = np.zeros(uv_resolution * uv_resolution, dtype=bool)
    obs_img[flat_valid_idx] = seen_np
    obs_img = obs_img.reshape(uv_resolution, uv_resolution)

    if gutter_margin_px > 0 and np.any(valid_uv) and not np.all(valid_uv):
        atlas = dilate_rgb_gutters_chart_safe(
            atlas, valid_uv, uv_face_id_img, chart_per_face, margin_px=int(gutter_margin_px)
        )

    diag = {
        "covered_texels": int(n_cov),
        "observed_texels": int(seen_np.sum()),
        "observed_texels_pct": round(100.0 * float(seen_np.sum()) / max(n_cov, 1), 2),
        "per_view_accepted": per_view_accepted,
        "chunk_texels": eff_chunk,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return atlas, obs_img, diag


# ==============================================================================
# 5. SOURCE COLOR MATCH ("ЦВЕТ С ИСХОДНИКА" — P-183 / P-188 / P-182)
# ==============================================================================

def _fft_fit_rgba_to_silhouette(
    ref_rgba: np.ndarray,
    front_silhouette: np.ndarray,
    target_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Align full-resolution cropped `ref_rgba` onto `front_silhouette` by maximizing mask IoU via 2D FFT."""
    alpha = ref_rgba[..., 3]
    ys, xs = np.nonzero(alpha > 16)
    if len(xs) == 0 or not np.any(front_silhouette):
        pil = Image.fromarray(ref_rgba).resize((target_size, target_size), Image.Resampling.LANCZOS)
        return np.asarray(pil, dtype=np.uint8), {"iou": 0.0, "scale": 1.0, "shift_x_pct": 0.0, "shift_y_pct": 0.0}

    crop_pil = Image.fromarray(ref_rgba).crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    fy, fx = np.nonzero(front_silhouette)
    k_to_target = float(target_size) / float(front_silhouette.shape[0])
    bx0, bx1 = fx.min() * k_to_target, (fx.max() + 1) * k_to_target
    by0, by1 = fy.min() * k_to_target, (fy.max() + 1) * k_to_target
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    s_bbox = min(bw / crop_pil.width, bh / crop_pil.height)

    # Search optimal scale (0.90..1.12 of bbox fit) & translation via 512px FFT cross-correlation
    n_fft = min(512, front_silhouette.shape[0])
    sil_small = (
        np.asarray(
            Image.fromarray(front_silhouette.astype(np.uint8) * 255).resize((n_fft, n_fft), Image.Resampling.BILINEAR)
        )
        > 127
    )
    a_f = sil_small.astype(np.float32)
    fa = np.fft.rfft2(a_f, s=(2 * n_fft, 2 * n_fft))
    ref_a = crop_pil.getchannel("A")
    k_fft = float(n_fft) / float(target_size)

    best: tuple[float, float, int, int] | None = None
    for mult in np.arange(0.90, 1.125, 0.015):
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
        iou_best, mult_best = 0.0, 1.0
    else:
        iou_best, mult_best, bx_fft, by_fft = best
        s_out = s_bbox * mult_best
        px0 = int(round(bx_fft / k_fft))
        py0 = int(round(by_fft / k_fft))

    out_w = max(1, min(target_size, int(round(crop_pil.width * s_out))))
    out_h = max(1, min(target_size, int(round(crop_pil.height * s_out))))
    resized = crop_pil.resize((out_w, out_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    px0 = max(0, min(target_size - out_w, px0))
    py0 = max(0, min(target_size - out_h, py0))
    canvas.paste(resized, (px0, py0))

    cx_bbox = bx0 + (bw - crop_pil.width * s_bbox) * 0.5
    cy_bbox = by0 + (bh - crop_pil.height * s_bbox) * 0.5
    stats = {
        "iou": float(round(iou_best, 4)),
        "scale": float(round(mult_best, 4)),
        "shift_x_pct": float(round(100.0 * (px0 - cx_bbox) / float(target_size), 2)),
        "shift_y_pct": float(round(100.0 * (py0 - cy_bbox) / float(target_size), 2)),
    }
    return np.asarray(canvas, dtype=np.uint8), stats


def _local_laplacian_palette_offset(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    texel_face_ids: np.ndarray,
    texel_bary: np.ndarray,
    own_rgb_255: np.ndarray,
    photo_rgb_255: np.ndarray,
    trust_weight: np.ndarray,
    *,
    trusted_thr: float = 0.82,
    min_trusted_texels: int = 500,
    hold_smooth: float = 0.05,
    outlier_mad: float = 3.0,
) -> np.ndarray | None:
    """Spread `(photo - own)` color palette offset across welded 3D mesh vertices via Graph-Laplacian CG.

    Drops welded self-loops and safely preconditions zero-degree vertices (P-183 Audrey fix: 0 NaNs!).
    """
    mask = trust_weight >= trusted_thr
    if int(mask.sum()) < min_trusted_texels:
        return None

    gap = photo_rgb_255 - own_rgb_255
    typical = np.median(gap[mask], axis=0)
    dev = np.linalg.norm(gap - typical, axis=1)
    limit = max(float(np.median(dev[mask])) * 1.4826 * outlier_mad, 2.0)
    mask = mask & (dev <= limit)
    if int(mask.sum()) < min_trusted_texels // 2:
        return None

    verts = np.asarray(mesh_vertices, dtype=np.float64)
    faces = np.asarray(mesh_faces, dtype=np.int64)
    span = max(float(np.ptp(verts, axis=0).max()), 1e-6)
    _, weld = np.unique(np.round(verts / span * 1e6).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    n_v = int(weld.max()) + 1
    corners = weld[faces]

    total = np.zeros((n_v, 3), dtype=np.float64)
    seen = np.zeros(n_v, dtype=np.float64)
    tf_m = texel_face_ids[mask]
    tb_m = texel_bary[mask]
    gap_m = gap[mask]
    for k in range(3):
        v_id = corners[tf_m, k]
        sh = tb_m[:, k]
        np.add.at(seen, v_id, sh)
        np.add.at(total, v_id, sh[:, None] * gap_m)

    known = seen > 0.5
    if not np.any(known):
        return None
    target = np.zeros((n_v, 3), dtype=np.float64)
    target[known] = total[known] / seen[known][:, None] - typical

    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]], axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]  # Critical P-183 self-loop removal!
    if len(edges) == 0:
        return None
    adj = coo_matrix((np.ones(len(edges), dtype=np.float64), (edges[:, 0], edges[:, 1])), shape=(n_v, n_v))
    adj = ((adj + adj.T) > 0).astype(np.float64)
    hold = known.astype(np.float64) * float(hold_smooth)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    system = (diags(deg + hold) - adj).tocsr()
    diag = system.diagonal()
    precond = diags(1.0 / np.where(diag > 1e-12, diag, 1.0))

    field = np.zeros((n_v, 3), dtype=np.float64)
    for ch_i in range(3):
        sol, _ = cg(system, hold * target[:, ch_i], M=precond, maxiter=1500, rtol=1e-5)
        if not np.isfinite(sol).all():
            return None
        field[:, ch_i] = sol

    offset = typical + (texel_bary[:, :, None] * field[corners[texel_face_ids]]).sum(axis=1)
    return np.clip(offset, -55.0, 55.0)


@torch.no_grad()
def _render_mesh_view_cuda_generic(
    vertices: np.ndarray,
    faces: np.ndarray,
    w2c: np.ndarray,
    size: int,
    *,
    is_perspective: bool = True,
    focal_over_size: float = 1.5625,
    ortho_scale: float = 2.0,
    uvs: np.ndarray | None = None,
    albedo_atlas_01: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> dict[str, np.ndarray]:
    """Generic CUDA Z-buffer mesh view renderer (supports both perspective & ortho, any coordinate frame)."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = int(size)
    v_t = torch.as_tensor(vertices, device=dev, dtype=torch.float32)
    f_t = torch.as_tensor(faces, device=dev, dtype=torch.int64)
    w2c_t = torch.as_tensor(w2c[:3, :4], device=dev, dtype=torch.float32)

    cam_p = v_t @ w2c_t[:, :3].T + w2c_t[:, 3]
    raw_z = -cam_p[:, 2]
    z_off = 0.0 if is_perspective else 10.0
    z_v = raw_z + z_off
    if is_perspective:
        safe_z = torch.clamp(z_v, min=1e-5)
        f_px = float(focal_over_size) * float(S)
        sx = 0.5 * float(S) + f_px * cam_p[:, 0] / safe_z - 0.5
        sy = 0.5 * float(S) - f_px * cam_p[:, 1] / safe_z - 0.5
    else:
        sx = 0.5 * float(S) + (0.5 * float(ortho_scale) * float(S)) * cam_p[:, 0] - 0.5
        sy = 0.5 * float(S) - (0.5 * float(ortho_scale) * float(S)) * cam_p[:, 1] - 0.5

    tx, ty, tz = sx[f_t], sy[f_t], z_v[f_t]
    in_front = (tz > 0.02).all(dim=1)
    den = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
    valid_f = in_front & (torch.abs(den) > 1e-8)

    xmin = torch.clamp(torch.ceil(tx.min(dim=1).values).to(torch.int64), min=0, max=S - 1)
    xmax = torch.clamp(torch.floor(tx.max(dim=1).values).to(torch.int64), min=0, max=S - 1)
    ymin = torch.clamp(torch.ceil(ty.min(dim=1).values).to(torch.int64), min=0, max=S - 1)
    ymax = torch.clamp(torch.floor(ty.max(dim=1).values).to(torch.int64), min=0, max=S - 1)
    out_scr = (
        (tx.max(dim=1).values < -0.5)
        | (tx.min(dim=1).values > S - 0.5)
        | (ty.max(dim=1).values < -0.5)
        | (ty.min(dim=1).values > S - 0.5)
    )
    bw, bh = xmax - xmin + 1, ymax - ymin + 1
    act = valid_f & (~out_scr) & (bw > 0) & (bh > 0)

    INF_KEY = 0x7FFFFFFFFFFFFFFF
    zkey_buf = torch.full((S * S,), INF_KEY, device=dev, dtype=torch.int64)
    MAX_BOX = 32
    small_idx = torch.nonzero(act & (bw <= MAX_BOX) & (bh <= MAX_BOX), as_tuple=True)[0]
    large_idx = torch.nonzero(act & ((bw > MAX_BOX) | (bh > MAX_BOX)), as_tuple=True)[0]
    gy = torch.arange(MAX_BOX, device=dev, dtype=torch.float32)[:, None]
    gx = torch.arange(MAX_BOX, device=dev, dtype=torch.float32)[None, :]

    def _pack(z_vals: torch.Tensor, f_ids: torch.Tensor) -> torch.Tensor:
        z_pos = torch.clamp(z_vals.contiguous(), min=1e-4, max=1e6)
        z_bits = z_pos.view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        return (z_bits << 32) | (f_ids.to(torch.int64) & 0xFFFFFFFF)

    for st in range(0, len(small_idx), 16_000):
        fi = small_idx[st : st + 16_000]
        x0, y0 = xmin[fi][:, None, None], ymin[fi][:, None, None]
        xx = x0.to(torch.float32) + gx[None]
        yy = y0.to(torch.float32) + gy[None]
        in_b = (gx[None] < bw[fi][:, None, None]) & (gy[None] < bh[fi][:, None, None])
        den_b = den[fi][:, None, None]
        tx0, tx1, tx2 = tx[fi, 0][:, None, None], tx[fi, 1][:, None, None], tx[fi, 2][:, None, None]
        ty0, ty1, ty2 = ty[fi, 0][:, None, None], ty[fi, 1][:, None, None], ty[fi, 2][:, None, None]
        w0 = ((ty1 - ty2) * (xx - tx2) + (tx2 - tx1) * (yy - ty2)) / den_b
        w1 = ((ty2 - ty0) * (xx - tx2) + (tx0 - tx2) * (yy - ty2)) / den_b
        w2 = 1.0 - w0 - w1
        ci, ly, lx = torch.nonzero(in_b & (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6), as_tuple=True)
        if len(ci) > 0:
            hit_f = fi[ci]
            pix = (y0[ci, 0, 0] + ly.to(torch.int64)) * S + (x0[ci, 0, 0] + lx.to(torch.int64))
            if is_perspective:
                inv_z = w0[ci, ly, lx] / tz[hit_f, 0] + w1[ci, ly, lx] / tz[hit_f, 1] + w2[ci, ly, lx] / tz[hit_f, 2]
                z_hit = 1.0 / torch.clamp(inv_z, min=1e-6)
            else:
                z_hit = w0[ci, ly, lx] * tz[hit_f, 0] + w1[ci, ly, lx] * tz[hit_f, 1] + w2[ci, ly, lx] * tz[hit_f, 2]
            zkey_buf.scatter_reduce_(0, pix, _pack(z_hit, hit_f), reduce="amin", include_self=True)

    for fi_s in large_idx.tolist():
        x0_i, x1_i = int(xmin[fi_s].item()), int(xmax[fi_s].item())
        y0_i, y1_i = int(ymin[fi_s].item()), int(ymax[fi_s].item())
        yy_l, xx_l = torch.meshgrid(
            torch.arange(y0_i, y1_i + 1, device=dev, dtype=torch.float32),
            torch.arange(x0_i, x1_i + 1, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        den_s = den[fi_s]
        w0 = ((ty[fi_s, 1] - ty[fi_s, 2]) * (xx_l - tx[fi_s, 2]) + (tx[fi_s, 2] - tx[fi_s, 1]) * (yy_l - ty[fi_s, 2])) / den_s
        w1 = ((ty[fi_s, 2] - ty[fi_s, 0]) * (xx_l - tx[fi_s, 2]) + (tx[fi_s, 0] - tx[fi_s, 2]) * (yy_l - ty[fi_s, 2])) / den_s
        w2 = 1.0 - w0 - w1
        ly_l, lx_l = torch.nonzero((w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6), as_tuple=True)
        if len(ly_l) > 0:
            pix = (y0_i + ly_l) * S + (x0_i + lx_l)
            if is_perspective:
                inv_z = w0[ly_l, lx_l] / tz[fi_s, 0] + w1[ly_l, lx_l] / tz[fi_s, 1] + w2[ly_l, lx_l] / tz[fi_s, 2]
                z_hit = 1.0 / torch.clamp(inv_z, min=1e-6)
            else:
                z_hit = w0[ly_l, lx_l] * tz[fi_s, 0] + w1[ly_l, lx_l] * tz[fi_s, 1] + w2[ly_l, lx_l] * tz[fi_s, 2]
            zkey_buf.scatter_reduce_(0, pix, _pack(z_hit, torch.full_like(pix, fi_s)), reduce="amin", include_self=True)

    cov_flat = zkey_buf < INF_KEY
    hit_pix = torch.nonzero(cov_flat, as_tuple=True)[0]
    dep_out = np.zeros(S * S, dtype=np.float32)
    rgb_out = np.ones((S * S, 3), dtype=np.float32) if (uvs is not None and albedo_atlas_01 is not None) else None

    if len(hit_pix) > 0:
        win_f = zkey_buf[hit_pix] & 0xFFFFFFFF
        py_h, px_h = (hit_pix // S).to(torch.float32), (hit_pix % S).to(torch.float32)
        den_h, tx_h, ty_h, tz_h = den[win_f], tx[win_f], ty[win_f], tz[win_f]
        sw0 = ((ty_h[:, 1] - ty_h[:, 2]) * (px_h - tx_h[:, 2]) + (tx_h[:, 2] - tx_h[:, 1]) * (py_h - ty_h[:, 2])) / den_h
        sw1 = ((ty_h[:, 2] - ty_h[:, 0]) * (px_h - tx_h[:, 2]) + (tx_h[:, 0] - tx_h[:, 2]) * (py_h - ty_h[:, 2])) / den_h
        sw2 = 1.0 - sw0 - sw1
        if is_perspective:
            pw0, pw1, pw2 = sw0 / tz_h[:, 0], sw1 / tz_h[:, 1], sw2 / tz_h[:, 2]
            iz = torch.clamp(pw0 + pw1 + pw2, min=1e-7)
            z_ex = 1.0 / iz
            bary = torch.stack([pw0 * z_ex, pw1 * z_ex, pw2 * z_ex], dim=-1)
        else:
            z_ex = sw0 * tz_h[:, 0] + sw1 * tz_h[:, 1] + sw2 * tz_h[:, 2]
            bary = torch.stack([sw0, sw1, sw2], dim=-1)
        hp_np = hit_pix.cpu().numpy()
        dep_out[hp_np] = (z_ex - z_off).cpu().numpy()

        if rgb_out is not None and uvs is not None and albedo_atlas_01 is not None:
            uv_t = torch.as_tensor(uvs, device=dev, dtype=torch.float32)
            uv_h = (uv_t[f_t[win_f]] * bary[:, :, None]).sum(dim=1)
            gx_u = uv_h[:, 0] * 2.0 - 1.0
            gy_u = (1.0 - uv_h[:, 1]) * 2.0 - 1.0
            atl_t = torch.as_tensor(albedo_atlas_01, device=dev, dtype=torch.float32).permute(2, 0, 1)[None]
            grid_u = torch.stack([gx_u, gy_u], dim=-1).view(1, 1, len(hit_pix), 2)
            samp = F.grid_sample(atl_t, grid_u, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
            rgb_out[hp_np] = samp.cpu().numpy()

    out = {"cover": cov_flat.cpu().numpy().reshape(S, S), "depth": dep_out.reshape(S, S)}
    if rgb_out is not None:
        out["rgb"] = np.clip(rgb_out.reshape(S, S, 3), 0.0, 1.0)
    return out


def _make_perturbed_camera(
    base_w2c: np.ndarray,
    center_world: np.ndarray,
    az_deg: float,
    el_deg: float,
    is_persp_base: bool,
    focal_base: float,
    ortho_scale_base: float,
    fov_deg: float | None,
) -> tuple[np.ndarray, bool, float, float, np.ndarray]:
    """Perturb `base_w2c` around `center_world` in camera0 basis (frame-invariant for glTF & Blender)."""
    R0 = np.asarray(base_w2c[:3, :3], dtype=np.float64)
    t0 = np.asarray(base_w2c[:3, 3], dtype=np.float64)
    c0_cam = R0 @ center_world + t0
    d0 = -float(c0_cam[2])

    a, e = math.radians(az_deg), math.radians(el_deg)
    ry = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(e), -math.sin(e)], [0.0, math.sin(e), math.cos(e)]], dtype=np.float64)
    R_new = rx @ ry @ R0

    if fov_deg is None:
        is_p = is_persp_base
        f_new = focal_base
        o_new = ortho_scale_base
        d_new = d0
    elif fov_deg <= 0.1:
        is_p = False
        f_new = focal_base
        o_new = (2.0 * focal_base / max(d0, 1e-4)) if is_persp_base else ortho_scale_base
        d_new = 0.0
    else:
        is_p = True
        f_new = 0.5 / math.tan(math.radians(fov_deg) * 0.5)
        app_scale = (focal_base / max(d0, 1e-4)) if is_persp_base else (0.5 * ortho_scale_base)
        d_new = f_new / max(app_scale, 1e-4)
        o_new = ortho_scale_base

    t_new = np.array([c0_cam[0], c0_cam[1], -d_new], dtype=np.float64) - R_new @ center_world
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R_new.astype(np.float32)
    w2c[:3, 3] = t_new.astype(np.float32)
    cam_pos = (-R_new.T @ t_new).astype(np.float32)
    return w2c, is_p, float(f_new), float(o_new), cam_pos


def _fit_source_camera_3d_cuda(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_uvs: np.ndarray,
    albedo_atlas_01: np.ndarray,
    ref_rgba: np.ndarray,
    front_layer: CameraViewLayer,
    device: torch.device,
) -> dict[str, Any]:
    """Coarse-to-fine 3D `(az, el, fov)` camera fit scoring silhouette IoU + RGB correlation."""
    c_mesh = 0.5 * (mesh_vertices.min(axis=0).astype(np.float64) + mesh_vertices.max(axis=0).astype(np.float64))
    w2c_0 = np.asarray(front_layer.world_to_camera, dtype=np.float64)
    is_p0 = bool(front_layer.is_perspective)
    f0 = float(front_layer.focal_over_size)
    o0 = float(front_layer.ortho_scale)
    s_search = 160

    def _eval(az_d: float, el_d: float, fov_d: float | None):
        w2c, is_p, f_n, o_n, c_pos = _make_perturbed_camera(w2c_0, c_mesh, az_d, el_d, is_p0, f0, o0, fov_d)
        rd = _render_mesh_view_cuda_generic(
            mesh_vertices, mesh_faces, w2c, s_search,
            is_perspective=is_p, focal_over_size=f_n, ortho_scale=o_n,
            uvs=mesh_uvs, albedo_atlas_01=albedo_atlas_01, device=device,
        )
        sil = rd["cover"]
        if sil.sum() < 40:
            return -1.0, 0.0, 0.0, (w2c, is_p, f_n, o_n, c_pos)
        al, st = _fft_fit_rgba_to_silhouette(ref_rgba, sil, s_search)
        ov = sil & (al[..., 3] > 127)
        corr = 0.0
        if int(ov.sum()) >= 60:
            af = rd["rgb"][ov].reshape(-1)
            bf = (al[..., :3].astype(np.float32) / 255.0)[ov].reshape(-1)
            if float(af.std()) > 0.02 and float(bf.std()) > 0.02:
                ac, bc = af - af.mean(), bf - bf.mean()
                corr = float((ac @ bc) / max(float(np.linalg.norm(ac) * np.linalg.norm(bc)), 1e-8))
        sc = float(st["iou"]) + 0.45 * max(0.0, corr)
        return sc, float(st["iou"]), corr, (w2c, is_p, f_n, o_n, c_pos)

    top_candidates: list[tuple[float, float, float]] = []
    for az_d in (-15.0, -7.5, 0.0, 7.5, 15.0):
        for el_d in (-10.0, -2.0, 6.0, 14.0, 22.0):
            sc, _, _, _ = _eval(az_d, el_d, None)
            top_candidates.append((sc, az_d, el_d))
    top_candidates.sort(key=lambda t: t[0], reverse=True)

    best_all = (-1.0, 0.0, 0.0, 0.0, 0.0, None, None)
    for _, az_d, el_d in top_candidates[:2]:
        for fov_d in (0.0, 22.0, 35.5, 48.0):
            sc, iou_v, corr_v, cam_tup = _eval(az_d, el_d, fov_d)
            if sc > best_all[0]:
                best_all = (sc, iou_v, corr_v, az_d, el_d, fov_d, cam_tup)

    _, _, _, b_az, b_el, b_fov, _ = best_all
    for da in (-3.0, 0.0, 3.0):
        for de in (-3.0, 0.0, 3.0):
            if da == 0.0 and de == 0.0:
                continue
            sc, iou_v, corr_v, cam_tup = _eval(b_az + da, b_el + de, b_fov)
            if sc > best_all[0]:
                best_all = (sc, iou_v, corr_v, b_az + da, b_el + de, b_fov, cam_tup)

    sc, iou_v, corr_v, b_az, b_el, b_fov, (w2c, is_p, f_n, o_n, c_pos) = best_all
    return {
        "w2c": w2c,
        "is_perspective": is_p,
        "focal_over_size": f_n,
        "ortho_scale": o_n,
        "camera_pos_world": c_pos,
        "az_offset_deg": round(float(b_az), 2),
        "el_offset_deg": round(float(b_el), 2),
        "fov_deg": 0.0 if (b_fov is not None and b_fov <= 0.1) else (round(float(b_fov), 1) if b_fov is not None else -1.0),
        "coarse_iou": round(float(iou_v), 4),
        "coarse_rgb_corr": round(float(corr_v), 4),
        "score": round(float(sc), 4),
    }


def apply_source_color_match(
    *,
    albedo_atlas_u8: np.ndarray,      # [Res, Res, 3] uint8 current baked Albedo
    source_rgba_pil: Image.Image,     # Original full-res RGBA reference image (1024..4096px)
    front_layer: CameraViewLayer,     # Exact Front Camera layer (depth, mask, w2c, ortho/persp)
    mesh_vertices: np.ndarray,        # [V, 3] mesh vertices
    mesh_faces: np.ndarray,           # [F, 3] mesh faces
    uv_positions: np.ndarray,         # [N_cov, 3] 3D points in `front_layer` world frame
    uv_normals: np.ndarray,           # [N_cov, 3] unit normals in `front_layer` world frame
    uv_valid_mask: np.ndarray,        # [Res, Res] bool
    uv_face_ids_flat: np.ndarray,     # [N_cov] face index per covered texel
    uv_bary_flat: np.ndarray,         # [N_cov, 3] barycentric weights per covered texel
    mesh_uvs: np.ndarray | None = None,
    fit_camera_3d: bool = True,
    min_iou: float = 0.78,
    min_rgb_corr: float = 0.22,
    strength: float = 0.92,
    contour_check: bool = True,
    prefilter: bool = True,
    optical_flow_max: float = 0.005,
    harmony_mode: str = "local",      # "local" | "global" | "off"
    facing_low: float = 0.28,
    facing_high: float = 0.65,
    gutter_margin_px: int = 8,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project real pixels from the high-res 2D reference onto front-facing texels + harmonize sides/back.

    Safeguards against doubling/ghosting on generative 3D meshes:
    1. Optional 3D `(az, el, fov)` camera fitting against the model's silhouette & own baked paint.
    2. Silhouette IoU gate + photometric RGB correlation gate.
    3. UV-footprint box `prefilter` to prevent moiré / sparkle.
    4. Inner depth-edge `contour_check` + CIE Lab local structural disagreement mask vs `own_render`.
    5. Optional clamped DIS `optical_flow_max` + Graph-Laplacian `local` palette harmonization of sides/back.
    """
    t0 = time.perf_counter()
    res = albedo_atlas_u8.shape[0]
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_rgba = np.asarray(source_rgba_pil.convert("RGBA"), dtype=np.uint8)
    ref_max_side = max(ref_rgba.shape[0], ref_rgba.shape[1])
    proj_res = int(np.clip(max(ref_max_side, front_layer.depth.shape[0]), 1024, 2048))

    cam_fit_info: dict[str, Any] | None = None
    eff_w2c = np.asarray(front_layer.world_to_camera, dtype=np.float32)
    eff_is_p = bool(front_layer.is_perspective)
    eff_focal = float(front_layer.focal_over_size)
    eff_ortho = float(front_layer.ortho_scale)
    eff_cpos = front_layer.camera_pos_world

    has_own_render = False
    if mesh_uvs is not None and len(mesh_uvs) == len(mesh_vertices) and len(mesh_faces) > 0:
        albedo_01 = albedo_atlas_u8.astype(np.float32) / 255.0
        if fit_camera_3d:
            cam_fit_info = _fit_source_camera_3d_cuda(
                mesh_vertices, mesh_faces, mesh_uvs, albedo_01, ref_rgba, front_layer, dev
            )
            eff_w2c = cam_fit_info["w2c"]
            eff_is_p = cam_fit_info["is_perspective"]
            eff_focal = cam_fit_info["focal_over_size"]
            eff_ortho = cam_fit_info["ortho_scale"]
            eff_cpos = cam_fit_info["camera_pos_world"]
        rd_hi = _render_mesh_view_cuda_generic(
            mesh_vertices, mesh_faces, eff_w2c, proj_res,
            is_perspective=eff_is_p, focal_over_size=eff_focal, ortho_scale=eff_ortho,
            uvs=mesh_uvs, albedo_atlas_01=albedo_01, device=dev,
        )
        front_sil_hi = rd_hi["cover"]
        front_dep_hi = rd_hi["depth"]
        front_gen_hi = rd_hi["rgb"]
        has_own_render = True
    else:
        front_sil_hi = (
            cv2.resize(front_layer.mask.astype(np.uint8) * 255, (proj_res, proj_res), interpolation=cv2.INTER_NEAREST)
            > 127
        )
        front_dep_hi = cv2.resize(front_layer.depth.astype(np.float32), (proj_res, proj_res), interpolation=cv2.INTER_NEAREST)
        front_gen_hi = cv2.resize(
            np.clip(front_layer.image[..., :3], 0.0, 1.0).astype(np.float32),
            (proj_res, proj_res),
            interpolation=cv2.INTER_LINEAR,
        )

    aligned_rgba, fit_stats = _fft_fit_rgba_to_silhouette(ref_rgba, front_sil_hi, proj_res)
    ov_corr = front_sil_hi & (aligned_rgba[..., 3] > 127)
    rgb_corr = 0.0
    check_corr = False
    if int(ov_corr.sum()) >= 100:
        a_rgb = front_gen_hi[ov_corr].reshape(-1)
        b_rgb = (aligned_rgba[..., :3].astype(np.float32) / 255.0)[ov_corr].reshape(-1)
        a_std = float(a_rgb.std())
        b_std = float(b_rgb.std())
        if a_std > 0.03 and b_std > 0.03:
            check_corr = True
            a_c = a_rgb - a_rgb.mean()
            b_c = b_rgb - b_rgb.mean()
            rgb_corr = float((a_c @ b_c) / max(float(np.linalg.norm(a_c) * np.linalg.norm(b_c)), 1e-8))
    fit_stats["rgb_corr"] = round(float(rgb_corr), 4)
    if fit_stats["iou"] < float(min_iou):
        return albedo_atlas_u8.copy(), {
            "applied": False,
            "reason": f"silhouette_iou_below_gate ({fit_stats['iou']:.3f} < {min_iou})",
            **fit_stats,
        }
    if check_corr and rgb_corr < float(min_rgb_corr):
        return albedo_atlas_u8.copy(), {
            "applied": False,
            "reason": f"rgb_corr_below_gate ({rgb_corr:.3f} < {min_rgb_corr})",
            **fit_stats,
        }

    # Optional Box Prefilter calibrated to median front UV texel footprint (anti-moiré / sparkle)
    photo_rgb = aligned_rgba[..., :3].astype(np.float32)
    photo_alpha = aligned_rgba[..., 3].astype(np.float32) / 255.0
    if prefilter:
        fg_px = max(1, int((photo_alpha > 0.5).sum()))
        # Front view covers ~35% of total 3D surface texels
        front_uv_texels = max(1.0, 0.35 * float(len(uv_positions)))
        px_per_texel = math.sqrt(float(fg_px) / front_uv_texels)
        if px_per_texel > 1.35:
            k_box = min(5, max(2, int(round(px_per_texel))))
            # Foreground-only premultiplied box filter so transparent black background never darkens rims
            pm_rgb = photo_rgb * photo_alpha[..., None]
            pm_blur = cv2.blur(pm_rgb, (k_box, k_box))
            a_blur = cv2.blur(photo_alpha, (k_box, k_box))
            valid_a = a_blur > 1e-3
            photo_rgb = np.where(valid_a[..., None], pm_blur / np.maximum(a_blur[..., None], 1e-3), photo_rgb)

    # Voronoi-extend photo RGB outside alpha>0.5 so bilinear lookups near matte borders never pull black!
    matte_fg = photo_alpha > 0.5
    if matte_fg.any() and not matte_fg.all():
        _, (iy, ix) = ndimage.distance_transform_edt(~matte_fg, return_indices=True)
        photo_rgb = photo_rgb[iy, ix].copy()

    # Optional clamped DIS Optical Flow micro-registration (`flow <= 0.005 * proj_res`)
    flow_applied = False
    if optical_flow_max > 1e-5 and hasattr(cv2, "DISOpticalFlow_create"):
        try:
            gen_gray = cv2.cvtColor(np.clip(np.round(front_gen_hi * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            ref_gray = cv2.cvtColor(np.clip(np.round(photo_rgb), 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            both_m = (front_sil_hi & matte_fg).astype(np.uint8)
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            # Flow from generated model view -> real photo (`remap` samples photo at `x + dx`)
            flow = dis.calc(gen_gray, ref_gray, None)
            max_px = float(optical_flow_max) * float(proj_res)
            flow = cv2.GaussianBlur(flow, (0, 0), sigmaX=6.0, sigmaY=6.0)
            mag = np.linalg.norm(flow, axis=-1, keepdims=True)
            clamp_sc = np.minimum(1.0, max_px / np.maximum(mag, 1e-6))
            flow = flow * clamp_sc * both_m[..., None]
            gy_grid, gx_grid = np.mgrid[0:proj_res, 0:proj_res].astype(np.float32)
            photo_rgb = cv2.remap(
                photo_rgb,
                gx_grid + flow[..., 0],
                gy_grid + flow[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            photo_alpha = cv2.remap(
                photo_alpha,
                gx_grid + flow[..., 0],
                gy_grid + flow[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            flow_applied = True
        except Exception:
            flow_applied = False

    # Build 2D trust mask in front view: silhouette fade + cutout fade + inner depth-edge `contour_check`!
    sil_erode = np.clip(ndimage.distance_transform_edt(front_sil_hi) / (8.0 * proj_res / 1024.0), 0.0, 1.0)
    cut_erode = np.clip(ndimage.distance_transform_edt(photo_alpha > 0.5) / (10.0 * proj_res / 1024.0), 0.0, 1.0)
    trust_2d = sil_erode * cut_erode * np.clip(photo_alpha, 0.0, 1.0)

    if contour_check and front_sil_hi.any():
        fg_d = front_dep_hi[front_sil_hi]
        d_span = max(float(np.percentile(fg_d, 98) - np.percentile(fg_d, 2)), 1e-4)
        jump_thr = 0.02 * d_span
        inner_jump = np.zeros(front_sil_hi.shape, dtype=bool)
        for sl_a, sl_b in (
            ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
            ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
        ):
            both = front_sil_hi[sl_a] & front_sil_hi[sl_b]
            step = both & (np.abs(front_dep_hi[sl_a] - front_dep_hi[sl_b]) > jump_thr)
            inner_jump[sl_a] |= step
            inner_jump[sl_b] |= step

        if inner_jump.any():
            # Check where the 2D artwork has a strong edge near the 3D depth step; unconfirmed 3D jumps fade wider!
            p_gray = cv2.cvtColor(np.clip(photo_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            gx_p = cv2.Sobel(p_gray, cv2.CV_32F, 1, 0, ksize=3)
            gy_p = cv2.Sobel(p_gray, cv2.CV_32F, 0, 1, ksize=3)
            p_edge = np.hypot(gx_p, gy_p) > 28.0
            rad_chk = max(3, int(round(6.0 * proj_res / 1024.0)))
            p_edge_near = ndimage.binary_dilation(p_edge, iterations=rad_chk)
            unconfirmed_jump = inner_jump & (~p_edge_near)
            confirmed_jump = inner_jump & p_edge_near

            fade_rad_wide = max(4.0, 14.0 * proj_res / 1024.0)
            fade_rad_narrow = max(2.0, 6.0 * proj_res / 1024.0)
            if unconfirmed_jump.any():
                d_unc = ndimage.distance_transform_edt(~unconfirmed_jump)
                t_u = np.clip(d_unc / fade_rad_wide, 0.0, 1.0)
                trust_2d *= t_u * t_u * (3.0 - 2.0 * t_u)
            if confirmed_jump.any():
                d_con = ndimage.distance_transform_edt(~confirmed_jump)
                t_c = np.clip(d_con / fade_rad_narrow, 0.0, 1.0)
                trust_2d *= t_c * t_c * (3.0 - 2.0 * t_c)

    # Strict CIE Lab structural disagreement mask vs the model's own baked 3D render:
    # removes any 2D-to-3D misaligned tusk, teeth-on-jawplate, or doubled monocle rim while keeping palette harmony!
    lab_disagree_pct = 0.0
    both_lab = front_sil_hi & (photo_alpha > 0.5)
    if int(both_lab.sum()) >= 200:
        pic_01 = np.clip(photo_rgb / 255.0, 0.0, 1.0).astype(np.float32)
        own_01 = np.clip(front_gen_hi, 0.0, 1.0).astype(np.float32)
        if float(pic_01[both_lab].std()) > 0.03 and float(own_01[both_lab].std()) > 0.03:
            sig_l = max(1.2, 2.0 * float(proj_res) / 1024.0)
            lab_pic = srgb_to_lab(cv2.GaussianBlur(pic_01, (0, 0), sig_l))
            lab_own = srgb_to_lab(cv2.GaussianBlur(own_01, (0, 0), sig_l))
            med_dlab = np.median(lab_pic[both_lab] - lab_own[both_lab], axis=0)
            res_dl = np.abs((lab_pic[..., 0] - lab_own[..., 0]) - med_dlab[0])
            res_dab = np.hypot(
                (lab_pic[..., 1] - lab_own[..., 1]) - med_dlab[1],
                (lab_pic[..., 2] - lab_own[..., 2]) - med_dlab[2],
            )
            disagree = both_lab & ((res_dl > 14.0) | (res_dab > 16.0))
            if disagree.any():
                min_cc = max(8, int(round(16.0 * (float(proj_res) / 1024.0) ** 2)))
                n_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(disagree.astype(np.uint8), connectivity=8)
                keep_cc = np.zeros(n_cc, dtype=bool)
                keep_cc[1:] = st_cc[1:, cv2.CC_STAT_AREA] >= min_cc
                disagree = keep_cc[lab_cc]
            lab_disagree_pct = round(100.0 * float(disagree.sum()) / max(int(both_lab.sum()), 1), 2)
            if disagree.any():
                rad_dis = max(4.0, 10.0 * float(proj_res) / 1024.0)
                agree_mask = np.clip(ndimage.distance_transform_edt(~disagree) / rad_dis, 0.0, 1.0)
                trust_2d *= agree_mask

    # Project all covered 4K UV texels into the fitted camera on GPU
    n_cov = len(uv_positions)
    with torch.no_grad():
        pos_t = torch.as_tensor(uv_positions, device=dev, dtype=torch.float32)
        nrm_t = torch.as_tensor(uv_normals, device=dev, dtype=torch.float32)
        w2c = torch.as_tensor(eff_w2c[:3, :4], device=dev, dtype=torch.float32)
        cam_pts = pos_t @ w2c[:, :3].T + w2c[:, 3]
        z_cam = -cam_pts[:, 2]

        if eff_is_p:
            safe_z = torch.clamp(z_cam, min=1e-6)
            fx = float(eff_focal) * float(proj_res)
            u_px = 0.5 * float(proj_res) + fx * cam_pts[:, 0] / safe_z
            v_px = 0.5 * float(proj_res) - fx * cam_pts[:, 1] / safe_z
            grid_x = (u_px / float(proj_res)) * 2.0 - 1.0
            grid_y = (v_px / float(proj_res)) * 2.0 - 1.0
            cpos = (
                torch.as_tensor(eff_cpos, device=dev, dtype=torch.float32)
                if eff_cpos is not None
                else torch.linalg.inv(
                    torch.cat([w2c, torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=dev)], dim=0)
                )[:3, 3]
            )
            cos_val = (nrm_t * F.normalize(cpos[None, :] - pos_t, dim=-1)).sum(dim=-1)
        else:
            grid_x = float(eff_ortho) * cam_pts[:, 0]
            grid_y = -float(eff_ortho) * cam_pts[:, 1]
            vdir = F.normalize(w2c[2, :3], dim=0)
            cos_val = (nrm_t * vdir[None, :]).sum(dim=-1)

        in_frame = (grid_x >= -1.0) & (grid_x <= 1.0) & (grid_y >= -1.0) & (grid_y <= 1.0)
        grid = torch.stack([grid_x, grid_y], dim=-1).view(1, 1, n_cov, 2)

        dep_t = torch.as_tensor(front_dep_hi, device=dev, dtype=torch.float32)[None, None]
        trust_t = torch.as_tensor(trust_2d.astype(np.float32), device=dev, dtype=torch.float32)[None, None]
        photo_t = torch.as_tensor(photo_rgb, device=dev, dtype=torch.float32).permute(2, 0, 1)[None]

        dep_near = F.grid_sample(dep_t, grid, mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]
        trust_s = F.grid_sample(trust_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]
        photo_s = F.grid_sample(photo_t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T

        bbox_span = max(float(np.ptp(uv_positions, axis=0).max()), 1.0)
        depth_ok = torch.abs(z_cam - dep_near) <= (0.0055 * bbox_span)

        t_face = torch.clamp((cos_val - float(facing_low)) / max(float(facing_high - facing_low), 1e-4), 0.0, 1.0)
        face_smooth = t_face * t_face * (3.0 - 2.0 * t_face)
        w_tex = torch.where(in_frame & depth_ok, face_smooth * trust_s * float(np.clip(strength, 0.0, 1.0)), torch.zeros_like(cos_val))

        w_np = w_tex.cpu().numpy().astype(np.float64)
        photo_np = photo_s.cpu().numpy().astype(np.float64)

    del pos_t, nrm_t, cam_pts, dep_t, trust_t, photo_t, photo_s, w_tex
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    valid_uv = np.asarray(uv_valid_mask, dtype=bool)
    flat_idx = np.flatnonzero(valid_uv.reshape(-1))
    out_f = albedo_atlas_u8.astype(np.float64).copy()
    flat_rgb = out_f.reshape(-1, 3)
    own_cov = flat_rgb[flat_idx].copy()

    # Harmonize side/back generated paint toward the real 2D reference palette before blending!
    harmony_used = "off"
    if harmony_mode == "local":
        loc_off = _local_laplacian_palette_offset(
            mesh_vertices,
            mesh_faces,
            uv_face_ids_flat,
            uv_bary_flat,
            own_cov,
            photo_np,
            w_np,
        )
        if loc_off is not None:
            own_cov = np.clip(own_cov + loc_off, 0.0, 255.0)
            harmony_used = "local_laplacian"
        else:
            harmony_mode = "global"

    if harmony_mode == "global" and harmony_used == "off":
        tr_m = w_np >= 0.80
        if int(tr_m.sum()) >= 400:
            a, b = own_cov[tr_m], photo_np[tr_m]
            sa, sb = a.std(axis=0), b.std(axis=0)
            gain = np.clip(np.where(sa > 1e-4, sb / np.maximum(sa, 1e-4), 1.0), 0.65, 1.45)
            off = np.clip(b.mean(axis=0) - gain * a.mean(axis=0), -45.0, 45.0)
            own_cov = np.clip(own_cov * gain + off, 0.0, 255.0)
            harmony_used = "global_gain_offset"

    blended_cov = own_cov * (1.0 - w_np[:, None]) + photo_np * w_np[:, None]
    flat_rgb[flat_idx] = np.clip(blended_cov, 0.0, 255.0)
    out_u8 = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)

    if gutter_margin_px > 0 and np.any(valid_uv) and not np.all(valid_uv):
        inv_m = (~valid_uv).astype(np.uint8)
        dist_g, lbl_g = cv2.distanceTransformWithLabels(inv_m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        sy, sx = np.nonzero(valid_uv)
        if len(sy) > 0:
            within = (inv_m > 0) & (dist_g <= float(gutter_margin_px)) & (lbl_g > 0) & (lbl_g <= len(sy))
            li = lbl_g[within] - 1
            out_u8[within] = out_u8[sy[li], sx[li]]

    gc.collect()
    cam_fit_json = (
        {k: v for k, v in cam_fit_info.items() if k not in ("w2c", "camera_pos_world")}
        if cam_fit_info is not None
        else None
    )
    return out_u8, {
        "applied": True,
        "proj_resolution": proj_res,
        "prefilter": bool(prefilter),
        "contour_check": bool(contour_check),
        "optical_flow_applied": flow_applied,
        "harmony_used": harmony_used,
        "own_render_used": has_own_render,
        "lab_disagree_pct": lab_disagree_pct,
        "camera_fit_3d": cam_fit_json,
        "front_painted_texels": int((w_np > 0.15).sum()),
        "front_painted_pct": round(100.0 * float((w_np > 0.15).sum()) / max(n_cov, 1), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        **fit_stats,
    }


# ==============================================================================
# 6. KANDINSKY3D-TEX SUPERTEX 4K ORCHESTRATOR (ORTHO 6-VIEW -> 4K UV)
# ==============================================================================

def _compute_kandinsky_ortho_bottom_ring_l(
    b_pos_flat: np.ndarray,
    b_nrm_flat: np.ndarray,
    albedo_views_01: list[np.ndarray],
    w2c_list: list[np.ndarray],
    fg_list: list[np.ndarray],
    dep_list: list[np.ndarray],
) -> np.ndarray:
    """Project horizontal ortho views `0..3` CIE Lab `L*` onto Bottom view (`view 5`) pixels (`ring_l`)."""
    R = int(albedo_views_01[5].shape[0])
    mask5 = fg_list[5]
    dep5 = dep_list[5]

    def _proj_ortho(v_i: int):
        w2c = w2c_list[v_i]
        cp = b_pos_flat @ w2c[:3, :3].T + w2c[:3, 3]
        z_cam = -cp[:, 2]
        # Kandinsky ortho_scale = 1.0 -> cam_xy in [-0.5, 0.5] -> pixel u = (cam_x + 0.5)*R, v = (0.5 - cam_y)*R
        Rv = int(albedo_views_01[v_i].shape[0])
        u = (cp[:, 0] + 0.5) * float(Rv)
        v = (0.5 - cp[:, 1]) * float(Rv)
        ui = np.clip(np.floor(u).astype(np.int32), 0, Rv - 1)
        vi = np.clip(np.floor(v).astype(np.int32), 0, Rv - 1)
        vdir = w2c[2, :3].astype(np.float32)
        vdir /= max(float(np.linalg.norm(vdir)), 1e-8)
        cos = (b_nrm_flat * vdir[None, :]).sum(axis=-1)
        ok = (
            (u >= 0.0)
            & (u < float(Rv))
            & (v >= 0.0)
            & (v < float(Rv))
            & fg_list[v_i][vi, ui]
            & (np.abs(z_cam - dep_list[v_i][vi, ui]) < 0.012)
            & (cos > 0.30)
        )
        return ui, vi, ok, cos

    u5, v5, ok5, _ = _proj_ortho(5)
    acc = np.zeros((len(b_pos_flat), 3), dtype=np.float32)
    wsum = np.zeros(len(b_pos_flat), dtype=np.float32)
    for s_i in range(4):
        ui, vi, ok, cos = _proj_ortho(s_i)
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


def run_kandinsky_supertex_post_and_bake(
    *,
    prepared_mesh: Any,
    albedo_views: list[np.ndarray],
    material_views: list[np.ndarray],
    rendered: list[dict[str, Any]],
    normal_maps: list[np.ndarray],
    uv_res: int,
    params: dict[str, Any],
    source_rgba_pil: Image.Image | None,
    device: torch.device | str,
    emit_cb: Any = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], list[np.ndarray], list[np.ndarray]]:
    """Run SuperTex 4K upgrades (4x UltraSharp, Bottom Cure, 4K Hybrid / DEF, Source Color) for Kandinsky3D-tex.

    Returns:
        `(baked_u8 [Res,Res,5], observed [Res,Res], diagnostics, supertex_stats, albedo_views_out, material_views_out)`
    """
    import kandinsky3d.texture_projection as tp
    from ui.highpoly_pbr import (
        compute_position_welded_normals,
        compute_uv_chart_ids_edge_connected,
        fast_rasterize_uv_surface,
    )
    from ui.texture_photometry import (
        calibrate_multiview_albedo_photometry,
        regularize_kandinsky_pbr_materials,
    )

    dev = torch.device(device)
    want_upscale = bool(params.get("supertex_upscale_4x", False))
    want_bottom_cure = bool(params.get("bottom_cure", False))
    want_photometry = bool(params.get("photometric_calibration", True))
    photometry_strength = float(params.get("photometric_strength", 0.88))
    want_mat_reg = bool(params.get("material_regularization", True))
    mat_reg_strength = float(params.get("material_reg_strength", 1.0))
    want_hybrid_bake = bool(params.get("supertex_hybrid_bake", False))
    want_source_color = bool(params.get("source_color_match", False))
    white_rim_px = float(params.get("white_rim_px", 0.0))
    group_sharpness = float(params.get("hybrid_group_sharpness", 6.5))
    first_wins = float(params.get("hybrid_first_wins", 2.0))
    source_strength = float(params.get("source_color_strength", 0.90))
    source_flow = float(params.get("source_color_flow", 0.005))

    alb_out = [np.clip(np.asarray(v[..., :3], dtype=np.float32), 0.0, 1.0).copy() for v in albedo_views]
    mat_out = [np.clip(np.asarray(m[..., :3], dtype=np.float32), 0.0, 1.0).copy() for m in material_views]
    supertex_stats: dict[str, Any] = {
        "engine": "kandinsky_supertex" if (want_upscale or want_hybrid_bake or want_source_color or want_bottom_cure or want_photometry or want_mat_reg) else "kandinsky_def",
        "upscaled_4x": False,
        "view_resolution": int(alb_out[0].shape[0]),
    }

    # 1. Optional 4x-UltraSharp RRDBNet AI Super-Resolution on all 6 Albedo views + normal-guided Material views
    if want_upscale:
        t_up = time.perf_counter()
        orig_h = int(alb_out[0].shape[0])
        target_view_res = min(2048, max(1536, orig_h * 4))
        scale_f = float(target_view_res) / float(max(orig_h, 1))
        if emit_cb:
            emit_cb({
                "type": "stage",
                "stage": "supertex_upscale",
                "message": f"SuperTex 4× UltraSharp апскейл 6 ракурсов ({orig_h}px → {target_view_res}px)...",
            })
        alb_out = [
            upscale_rgb_ultrasharp(v, target_scale=scale_f, device=dev)
            for v in alb_out
        ]
        mat_out = [
            upscale_material_view_guided(
                m,
                normal_maps[idx] if idx < len(normal_maps) else None,
                target_view_res,
            )
            for idx, m in enumerate(mat_out)
        ]
        supertex_stats["upscaled_4x"] = True
        supertex_stats["view_resolution"] = int(alb_out[0].shape[0])
        supertex_stats["upscale_elapsed_s"] = round(time.perf_counter() - t_up, 2)

    # 2. Compute exact Blender-normalized geometry with POSITION-WELDED normals (U1 fix: zero UV-seam weight jumps!)
    view_res_curr = int(alb_out[0].shape[0])
    for idx_m, m_arr in enumerate(mat_out):
        if int(m_arr.shape[0]) != view_res_curr or int(m_arr.shape[1]) != view_res_curr:
            mat_out[idx_m] = upscale_material_view_guided(
                m_arr,
                normal_maps[idx_m] if idx_m < len(normal_maps) else None,
                view_res_curr,
            )
    b_verts, _, _ = tp.blender_normalized_geometry(prepared_mesh)
    uv_coords = np.asarray(prepared_mesh.visual.uv, dtype=np.float32)
    faces_arr = np.asarray(prepared_mesh.faces, dtype=np.int64)
    b_norms = compute_position_welded_normals(b_verts, faces_arr)
    uv_surf, uv_rast = fast_rasterize_uv_surface(uv_coords, faces_arr, b_verts, b_norms, int(uv_res), dev)

    # Prepare per-view orthographic foreground masks & EXACT high-res CUDA depth maps (U5 fix!)
    w2c_list: list[np.ndarray] = []
    fg_hi_list: list[np.ndarray] = []
    dep_hi_list: list[np.ndarray] = []
    for i in range(6):
        pos_i = np.asarray(rendered[i]["position"], dtype=np.float32)
        fg_i = np.linalg.norm(pos_i, axis=-1) > 1e-6
        w2c_i = np.asarray(rendered[i]["world_to_camera"], dtype=np.float32)
        if view_res_curr > fg_i.shape[0] and dev.type == "cuda":
            dep_hi, fg_hi = _rasterize_ortho_depth_cuda(b_verts, faces_arr, w2c_i, view_res_curr, dev, ortho_scale=2.0)
        else:
            dep_i = -(pos_i @ w2c_i[:3, :3].T + w2c_i[:3, 3])[..., 2]
            if fg_i.shape[0] != view_res_curr or fg_i.shape[1] != view_res_curr:
                fg_hi = cv2.resize(fg_i.astype(np.uint8), (view_res_curr, view_res_curr), interpolation=cv2.INTER_NEAREST) > 0
                dep_hi = cv2.resize(dep_i.astype(np.float32), (view_res_curr, view_res_curr), interpolation=cv2.INTER_NEAREST)
            else:
                fg_hi = fg_i
                dep_hi = dep_i.astype(np.float32)
        w2c_list.append(w2c_i)
        fg_hi_list.append(fg_hi)
        dep_hi_list.append(dep_hi)

    # 3. Optional Bottom-View Dark-Drop Cure ("Сторож низа") arbitrated by side views 0..3
    if want_bottom_cure:
        ring_l = _compute_kandinsky_ortho_bottom_ring_l(
            uv_surf["position_flat"],
            uv_surf["normal_flat"],
            alb_out,
            w2c_list,
            fg_hi_list,
            dep_hi_list,
        )
        cured_bot, bc_stats = cure_bottom_view_lab_by_side_arbiter(
            alb_out[5], fg_hi_list[5], ring_l, seed=int(params.get("seed", 42))
        )
        alb_out[5] = cured_bot
        supertex_stats["bottom_cure"] = bc_stats

    # 3B. SH9 De-Lit Intrinsic Albedo Photometric Calibration (0% doubling! Cures CogView4 overexposure)
    if want_photometry and source_rgba_pil is not None:
        if emit_cb:
            emit_cb({
                "type": "stage",
                "stage": "photometry_calib",
                "message": "SuperTex SH9 De-Lit автокалибровка экспозиции (без переноса пикселей)...",
            })
        ref_arr_ph = np.asarray(source_rgba_pil.convert("RGBA"), dtype=np.uint8)
        alb_out, ph_stats = calibrate_multiview_albedo_photometry(
            alb_out,
            fg_hi_list,
            ref_arr_ph,
            front_view_idx=3,
            front_normal_map=normal_maps[3] if len(normal_maps) > 3 else None,
            view_normal_maps=normal_maps[:6] if len(normal_maps) >= 6 else None,
            strength=photometry_strength,
            delight_views_strength=0.25,
        )
        supertex_stats["photometric_calibration"] = ph_stats

    # 3C. Physical PBR Dielectric/Conductor Regularizer (kills false copper-foil cloth/skin, preserves true metal!)
    if want_mat_reg:
        mat_out, mr_reg_stats = regularize_kandinsky_pbr_materials(
            alb_out,
            mat_out,
            fg_hi_list,
            strength=mat_reg_strength,
        )
        supertex_stats["material_regularization"] = mr_reg_stats

    # Build 6 orthographic CameraViewLayers (used for Hybrid 4K/8K bake and/or Source Color Match)
    view_weights = [float(x) for x in params.get("view_weights", [1.0] * 6)]
    cos_thresholds = [float(x) for x in params.get("cosine_thresholds", [55.0, 55.0, 55.0, 55.0, 95.0, 95.0])]
    ortho_layers: list[CameraViewLayer] = []
    for i in range(6):
        # Kandinsky material_views: ch0 = Metallic, ch1 = Roughness -> pack [R, G, B, Roughness, Metallic]
        img5 = np.concatenate((alb_out[i], mat_out[i][..., 1:2], mat_out[i][..., :1]), axis=-1)
        vdir = w2c_list[i][2, :3].astype(np.float32)
        vdir /= max(float(np.linalg.norm(vdir)), 1e-8)
        ortho_layers.append(
            CameraViewLayer(
                image=img5,
                mask=fg_hi_list[i],
                depth=dep_hi_list[i],
                world_to_camera=w2c_list[i],
                is_perspective=False,
                ortho_scale=2.0,
                view_dir_world=vdir,
                weight=view_weights[i] if i < len(view_weights) else 1.0,
                max_angle_deg=min(86.0, cos_thresholds[i] if i < len(cos_thresholds) else 65.0),
                name=f"ortho_{i}",
            )
        )

    # 4. Bake 6 views -> 4K/8K UV (Canonical-first layer order: Front[3] -> sides/back -> top/bottom! U4 fix)
    canonical_order = [3, 0, 2, 1, 4, 5]
    ordered_layers = [ortho_layers[i] for i in canonical_order]
    if want_hybrid_bake:
        if emit_cb:
            emit_cb({
                "type": "stage",
                "stage": "def_bake",
                "message": f"SuperTex CUDA {uv_res // 1024}K Hybrid запекание ({view_res_curr}px × 6 → {uv_res}×{uv_res} UV)...",
            })
        chart_ids, _ = compute_uv_chart_ids_edge_connected(faces_arr)
        baked, observed, h_diag = bake_multiview_frequency_hybrid_gpu(
            uv_positions=uv_surf["position_flat"],
            uv_normals=uv_surf["normal_flat"],
            uv_valid_mask=uv_surf["valid"],
            uv_face_id_img=uv_surf["face_id_img"],
            chart_per_face=chart_ids,
            layers=ordered_layers,
            uv_resolution=int(uv_res),
            device=dev,
            group_sharpness=group_sharpness,
            first_wins=first_wins,
            white_rim_px_at_1024=white_rim_px if white_rim_px > 0 else 12.0,
        )
        # Remap per_view_accepted back to Kandinsky canonical index order [0..5]
        acc_orig = [0] * 6
        for ord_i, orig_i in enumerate(canonical_order):
            if ord_i < len(h_diag["per_view_accepted"]):
                acc_orig[orig_i] = int(h_diag["per_view_accepted"][ord_i])
        h_diag["per_view_accepted"] = acc_orig

        surf_dict: dict[str, Any] = {
            "valid": uv_surf["valid"],
            "face_id": uv_surf["face_id_img"],
        }
        if int(uv_res) < 6144:
            full_pos_img = np.zeros((int(uv_res) * int(uv_res), 3), dtype=np.float32)
            full_pos_img[uv_surf["flat_idx"]] = uv_surf["position_flat"]
            surf_dict["position"] = full_pos_img.reshape(int(uv_res), int(uv_res), 3)

        diagnostics = {
            "surface": surf_dict,
            "uv_raster": uv_rast,
            "d": {
                "skipped_views": [],
                "rejection": [
                    {"accepted": int(acc), "position_mismatch": 0, "outside_camera": 0}
                    for acc in acc_orig
                ],
            },
            "f2": {},
        }
        supertex_stats["hybrid_bake"] = h_diag
    else:
        views_5ch = []
        for i in range(6):
            img5 = ortho_layers[i].image
            if white_rim_px > 0.0:
                img5, _ = clean_view_white_rim_and_dilate(
                    img5, fg_hi_list[i], white_rim_px_at_1024=white_rim_px
                )
            views_5ch.append(img5)
        baked, observed, diagnostics = tp.run_def(
            prepared_mesh,
            views_5ch,
            rendered,
            int(uv_res),
            dev,
            view_weights,
            conflict_threshold=float(params.get("conflict_threshold", 0.25)),
            owner_factors=tuple(float(x) for x in params.get("owner_factors", [1.0, 1.0, 1.0, 1.0, 0.5, 0.5])),
        )

    # 5. Optional Source Color Match ("Цвет с исходника") on best-matching horizontal view (preferring Front view 0)
    if want_source_color and source_rgba_pil is not None:
        if emit_cb:
            emit_cb({
                "type": "stage",
                "stage": "source_color",
                "message": "«Цвет с исходника»: перенос пикселей 2D-референса + локальная гармонизация палитры...",
            })
        ref_arr = np.asarray(source_rgba_pil.convert("RGBA"), dtype=np.uint8)
        # Kandinsky3D-tex ortho view order: 0=Left(+X), 1=Back(+Y), 2=Right(-X), 3=Front(-Y/glTF +Z).
        # Score silhouette IoU + photometric RGB Pearson correlation so Front art never hits a side cheek!
        best_idx = 3
        best_score = -1e9
        for cand_i in (3, 0, 1, 2):
            al_c, fit_c = _fft_fit_rgba_to_silhouette(ref_arr, ortho_layers[cand_i].mask, 512)
            m_512 = cv2.resize(
                ortho_layers[cand_i].mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST
            ) > 0
            ov_c = m_512 & (al_c[..., 3] > 127)
            corr_c = 0.0
            if int(ov_c.sum()) >= 100:
                v_512 = cv2.resize(
                    np.clip(alb_out[cand_i][..., :3], 0.0, 1.0).astype(np.float32),
                    (512, 512),
                    interpolation=cv2.INTER_LINEAR,
                )
                r_512 = al_c[..., :3].astype(np.float32) / 255.0
                af = v_512[ov_c].reshape(-1)
                bf = r_512[ov_c].reshape(-1)
                if float(af.std()) > 0.02 and float(bf.std()) > 0.02:
                    ac = af - af.mean()
                    bc = bf - bf.mean()
                    corr_c = float((ac @ bc) / max(float(np.linalg.norm(ac) * np.linalg.norm(bc)), 1e-8))
            score_c = float(fit_c["iou"]) + 0.45 * max(0.0, corr_c) + (0.03 if cand_i == 3 else 0.0)
            if score_c > best_score:
                best_score = score_c
                best_idx = cand_i

        matched_rgb, sc_stats = apply_source_color_match(
            albedo_atlas_u8=np.asarray(baked[..., :3], dtype=np.uint8),
            source_rgba_pil=source_rgba_pil,
            front_layer=ortho_layers[best_idx],
            mesh_vertices=b_verts,
            mesh_faces=faces_arr,
            uv_positions=uv_surf["position_flat"],
            uv_normals=uv_surf["normal_flat"],
            uv_valid_mask=uv_surf["valid"],
            uv_face_ids_flat=uv_surf["face_id_flat"],
            uv_bary_flat=uv_surf["bary_flat"],
            mesh_uvs=uv_coords,
            min_iou=0.74,  # Orthographic Kandinsky3D-tex vs perspective 2D reference can sit ~0.77-0.78
            strength=source_strength,
            optical_flow_max=source_flow,
            device=dev,
        )
        sc_stats["matched_view_index"] = int(best_idx)
        baked = baked.copy()
        baked[..., :3] = matched_rgb
        supertex_stats["source_color"] = sc_stats

    return baked, observed, diagnostics, supertex_stats, alb_out, mat_out
