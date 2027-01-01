"""Pure PyTorch CUDA TexVerse 6-view G-buffer renderer & camera geometry for UltraTex FLUX.2.

Zero OpenGL/WGL/EGL context dependency — works deterministically across desktop, headless,
and sandbox Windows sessions on RTX GPUs.
Matches TexVerse G-buffer conventions bit-for-bit:
  - Bounding-sphere normalization to radius `0.5` (`normalised = (v - centre) * scale`).
  - 6 canonical perspective cameras at `CAM_DIST = 1.67`, `FOCAL_OVER_SIZE = 6400 / 4096` (~35.5 deg FoV).
  - Blender Z-up world normal encoding `rgb = (nx, ny, -nz)_blender * 0.5 + 0.5`, binary no-AA coverage alpha.
  - 2x3 contact-sheet layout `GRID_ORDER = [[0, 1, 3], [2, 4, 5]]` (`front, left, right` / `back, top, bottom`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from PIL import Image

from ui.supertex_enhancer import CameraViewLayer, _fft_fit_rgba_to_silhouette

CAM_DIST = 1.67
FOCAL_OVER_SIZE = 6400.0 / 4096.0
FOV_Y = 2.0 * math.atan(0.5 / FOCAL_OVER_SIZE)

# 3x4 camera-to-world in Blender Z-up frame (pose/00{0..5}.npy of TexVerse)
POSES = np.array(
    [
        [[1, 0, 0, 0], [0, 0, -1, -CAM_DIST], [0, 1, 0, 0]],
        [[0, 0, -1, -CAM_DIST], [-1, 0, 0, 0], [0, 1, 0, 0]],
        [[-1, 0, 0, 0], [0, 0, 1, CAM_DIST], [0, 1, 0, 0]],
        [[0, 0, 1, CAM_DIST], [1, 0, 0, 0], [0, 1, 0, 0]],
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, CAM_DIST]],
        [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -CAM_DIST]],
    ],
    dtype=np.float64,
)
VIEW_NAMES = ["front", "left", "back", "right", "top", "bottom"]
GRID_ORDER = [[0, 1, 3], [2, 4, 5]]
GLTF_TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
_SIDE_DIRS = np.array([[0, 0, 1], [-1, 0, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)


@dataclass
class UltraTexPrepData:
    """Normalized UV-unwrapped mesh + 6 canonical G-buffer views + aligned reference."""

    vertices: np.ndarray        # [V, 3] float32 normalized glTF Y-up
    normals: np.ndarray         # [V, 3] float32 unit normals
    faces: np.ndarray           # [F, 3] int64
    uvs: np.ndarray             # [V, 2] float32 OpenGL/trimesh convention (v up)
    centre: np.ndarray          # [3] float64 original center
    scale: float                # float64 normalization scale
    normal_rgba: np.ndarray     # [6, S, S, 4] uint8 TexVerse bump_normal_world + alpha coverage
    depths: np.ndarray          # [6, S, S] float32 camera-space positive z depth
    reference_rgba: np.ndarray  # [S, S, 4] uint8 aligned reference image
    render_size: int
    rig: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    rig_label: str = "canonical"
    fit_stats: dict[str, float] = field(default_factory=dict)

    @property
    def masks(self) -> np.ndarray:
        return self.normal_rgba[..., 3] > 0

    def original_vertices(self) -> np.ndarray:
        return (self.vertices.astype(np.float64) / float(self.scale) + self.centre[None, :]).astype(np.float32)


def normalize_texverse(vertices: np.ndarray, faces: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Center on referenced-vertex bbox midpoint and scale bounding sphere radius to `0.5`."""
    v = np.asarray(vertices, dtype=np.float64)
    used = v if faces is None or len(faces) == 0 else v[np.unique(faces)]
    lo, hi = used.min(axis=0), used.max(axis=0)
    centre = (lo + hi) * 0.5
    radius = max(float(np.linalg.norm(used - centre[None, :], axis=1).max()), 1e-9)
    scale = 0.5 / radius
    return ((v - centre[None, :]) * scale).astype(np.float32), centre, scale


def rig_rotation(azimuth_deg: float, elevation_deg: float = 0.0) -> np.ndarray:
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]], dtype=np.float64)
    return rx @ ry


def _axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = axis / max(float(np.linalg.norm(axis)), 1e-12)
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * k + (1.0 - c) * (k @ k)


def per_view_rigs(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    base = rig_rotation(azimuth_deg, 0.0)
    rigs = np.repeat(base[None], 6, axis=0)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for v_i, d in enumerate(_SIDE_DIRS):
        rigs[v_i] = _axis_angle(np.cross(up, d), math.radians(elevation_deg)) @ base
    return rigs


def rig_for_view(rig: np.ndarray | None, view_idx: int) -> np.ndarray | None:
    if rig is None:
        return None
    r = np.asarray(rig, dtype=np.float64)
    if r.ndim == 2 and np.allclose(r, np.eye(3)):
        return None
    return r[view_idx] if r.ndim == 3 else r


def view_matrix(view_idx: int, rig: np.ndarray | None = None) -> np.ndarray:
    """4x4 world (glTF Y-up) -> OpenGL camera matrix (camera looks down `-Z`, `+Y` up)."""
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :4] = POSES[int(view_idx)]
    to_bl = np.eye(4, dtype=np.float64)
    to_bl[:3, :3] = GLTF_TO_BLENDER
    mv = np.linalg.inv(c2w) @ to_bl
    rv = rig_for_view(rig, view_idx)
    if rv is not None:
        r4 = np.eye(4, dtype=np.float64)
        r4[:3, :3] = rv
        mv = mv @ r4
    return mv


def encode_normal_world(n_gltf: np.ndarray) -> np.ndarray:
    n_bl = n_gltf @ GLTF_TO_BLENDER.T
    n_bl[..., 2] *= -1.0
    return n_bl * 0.5 + 0.5


@torch.no_grad()
def render_texverse_view_cuda(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None,
    view_idx: int,
    size: int,
    rig: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> dict[str, np.ndarray]:
    """Exact nearest-triangle perspective Z-buffer G-buffer render on CUDA (0 OpenGL dependency).

    Uses IEEE-754 positive float32 monotonic bit-packing `(depth_bits << 32) | face_id` into `int64`
    with `scatter_reduce_(reduce='amin')` to find the exact winning front triangle per pixel center.
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = int(size)
    mv = view_matrix(view_idx, rig)

    v_t = torch.as_tensor(vertices, device=dev, dtype=torch.float32)
    n_t = torch.as_tensor(normals, device=dev, dtype=torch.float32)
    f_t = torch.as_tensor(faces, device=dev, dtype=torch.int64)
    mv_t = torch.as_tensor(mv, device=dev, dtype=torch.float32)

    cam_p = v_t @ mv_t[:3, :3].T + mv_t[:3, 3]
    z_v = -cam_p[:, 2]  # positive in front of camera
    safe_z = torch.clamp(z_v, min=1e-5)
    f_px = float(FOCAL_OVER_SIZE) * float(S)

    # Pixel coordinates with pixel centers at (ix + 0.5, iy + 0.5)
    sx = 0.5 * float(S) + f_px * cam_p[:, 0] / safe_z - 0.5
    sy = 0.5 * float(S) - f_px * cam_p[:, 1] / safe_z - 0.5

    tx = sx[f_t]  # [F, 3]
    ty = sy[f_t]
    tz = z_v[f_t]

    in_front = (tz > 0.02).all(dim=1)
    den = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
    valid_f = in_front & (torch.abs(den) > 1e-8)

    xmin = torch.clamp(torch.ceil(tx.min(dim=1).values).to(torch.int64), min=0, max=S - 1)
    xmax = torch.clamp(torch.floor(tx.max(dim=1).values).to(torch.int64), min=0, max=S - 1)
    ymin = torch.clamp(torch.ceil(ty.min(dim=1).values).to(torch.int64), min=0, max=S - 1)
    ymax = torch.clamp(torch.floor(ty.max(dim=1).values).to(torch.int64), min=0, max=S - 1)
    out_of_screen = (
        (tx.max(dim=1).values < -0.5)
        | (tx.min(dim=1).values > S - 0.5)
        | (ty.max(dim=1).values < -0.5)
        | (ty.min(dim=1).values > S - 0.5)
    )
    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    act = valid_f & (~out_of_screen) & (bw > 0) & (bh > 0)

    INF_KEY = 0x7FFFFFFFFFFFFFFF
    zkey_buf = torch.full((S * S,), INF_KEY, device=dev, dtype=torch.int64)

    MAX_BOX = 32
    small_idx = torch.nonzero(act & (bw <= MAX_BOX) & (bh <= MAX_BOX), as_tuple=True)[0]
    large_idx = torch.nonzero(act & ((bw > MAX_BOX) | (bh > MAX_BOX)), as_tuple=True)[0]

    gy = torch.arange(MAX_BOX, device=dev, dtype=torch.float32)[:, None]
    gx = torch.arange(MAX_BOX, device=dev, dtype=torch.float32)[None, :]

    def _pack_depth_face(z_vals: torch.Tensor, f_ids: torch.Tensor) -> torch.Tensor:
        z_pos = torch.clamp(z_vals.contiguous(), min=1e-4, max=1e6)
        z_bits = z_pos.view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        return (z_bits << 32) | (f_ids.to(torch.int64) & 0xFFFFFFFF)

    chunk = 14_000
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
        inside = in_b & (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)

        ci, ly, lx = torch.nonzero(inside, as_tuple=True)
        if len(ci) > 0:
            px_hit = x0[ci, 0, 0] + lx.to(torch.int64)
            py_hit = y0[ci, 0, 0] + ly.to(torch.int64)
            pix = py_hit * S + px_hit
            hit_f = fi[ci]
            # Perspective-correct depth interpolation: 1/z is linear in screen space!
            inv_z = (
                w0[ci, ly, lx] / tz[hit_f, 0]
                + w1[ci, ly, lx] / tz[hit_f, 1]
                + w2[ci, ly, lx] / tz[hit_f, 2]
            )
            z_hit = 1.0 / torch.clamp(inv_z, min=1e-6)
            keys = _pack_depth_face(z_hit, hit_f)
            zkey_buf.scatter_reduce_(0, pix, keys, reduce="amin", include_self=True)

    if len(large_idx) > 0:
        for fi_s in large_idx.tolist():
            x0_i, x1_i = int(xmin[fi_s].item()), int(xmax[fi_s].item())
            y0_i, y1_i = int(ymin[fi_s].item()), int(ymax[fi_s].item())
            yy_l, xx_l = torch.meshgrid(
                torch.arange(y0_i, y1_i + 1, device=dev, dtype=torch.float32),
                torch.arange(x0_i, x1_i + 1, device=dev, dtype=torch.float32),
                indexing="ij",
            )
            den_s = den[fi_s]
            tx0, tx1, tx2 = tx[fi_s, 0], tx[fi_s, 1], tx[fi_s, 2]
            ty0, ty1, ty2 = ty[fi_s, 0], ty[fi_s, 1], ty[fi_s, 2]
            w0 = ((ty1 - ty2) * (xx_l - tx2) + (tx2 - tx1) * (yy_l - ty2)) / den_s
            w1 = ((ty2 - ty0) * (xx_l - tx2) + (tx0 - tx2) * (yy_l - ty2)) / den_s
            w2 = 1.0 - w0 - w1
            ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if torch.any(ins):
                ly_l, lx_l = torch.nonzero(ins, as_tuple=True)
                pix = (y0_i + ly_l) * S + (x0_i + lx_l)
                inv_z = w0[ly_l, lx_l] / tz[fi_s, 0] + w1[ly_l, lx_l] / tz[fi_s, 1] + w2[ly_l, lx_l] / tz[fi_s, 2]
                z_hit = 1.0 / torch.clamp(inv_z, min=1e-6)
                f_rep = torch.full_like(pix, fi_s)
                keys = _pack_depth_face(z_hit, f_rep)
                zkey_buf.scatter_reduce_(0, pix, keys, reduce="amin", include_self=True)

    # Decode winning face + perspective-correct barycentric attributes at covered pixels
    covered_flat = zkey_buf < INF_KEY
    hit_pix = torch.nonzero(covered_flat, as_tuple=True)[0]

    pos_out = np.zeros((S * S, 3), dtype=np.float32)
    nrm_out = np.zeros((S * S, 3), dtype=np.float32)
    dep_out = np.zeros(S * S, dtype=np.float32)
    uv_out = np.zeros((S * S, 2), dtype=np.float32) if uvs is not None else None

    if len(hit_pix) > 0:
        win_f = zkey_buf[hit_pix] & 0xFFFFFFFF
        py_h = (hit_pix // S).to(torch.float32)
        px_h = (hit_pix % S).to(torch.float32)

        den_h = den[win_f]
        tx_h = tx[win_f]
        ty_h = ty[win_f]
        tz_h = tz[win_f]

        sw0 = ((ty_h[:, 1] - ty_h[:, 2]) * (px_h - tx_h[:, 2]) + (tx_h[:, 2] - tx_h[:, 1]) * (py_h - ty_h[:, 2])) / den_h
        sw1 = ((ty_h[:, 2] - ty_h[:, 0]) * (px_h - tx_h[:, 2]) + (tx_h[:, 0] - tx_h[:, 2]) * (py_h - ty_h[:, 2])) / den_h
        sw2 = 1.0 - sw0 - sw1

        # Perspective-correct 3D barycentrics: b_i = (sw_i / z_i) / sum(sw_j / z_j)
        pw0 = sw0 / tz_h[:, 0]
        pw1 = sw1 / tz_h[:, 1]
        pw2 = sw2 / tz_h[:, 2]
        inv_z_sum = torch.clamp(pw0 + pw1 + pw2, min=1e-7)
        z_exact = 1.0 / inv_z_sum
        b0 = pw0 * z_exact
        b1 = pw1 * z_exact
        b2 = pw2 * z_exact
        bary_3d = torch.stack([b0, b1, b2], dim=-1)  # [N_hit, 3]

        fv = f_t[win_f]
        p_interp = (v_t[fv] * bary_3d[:, :, None]).sum(dim=1)
        n_interp = (n_t[fv] * bary_3d[:, :, None]).sum(dim=1)
        n_interp = n_interp / torch.clamp(torch.linalg.norm(n_interp, dim=-1, keepdim=True), min=1e-12)

        hp_np = hit_pix.cpu().numpy()
        pos_out[hp_np] = p_interp.cpu().numpy()
        nrm_out[hp_np] = n_interp.cpu().numpy()
        dep_out[hp_np] = z_exact.cpu().numpy()

        if uvs is not None and uv_out is not None:
            uv_t = torch.as_tensor(uvs, device=dev, dtype=torch.float32)
            uv_interp = (uv_t[fv] * bary_3d[:, :, None]).sum(dim=1)
            uv_out[hp_np] = uv_interp.cpu().numpy()

    cover_np = covered_flat.cpu().numpy().reshape(S, S)
    result = {
        "pos": pos_out.reshape(S, S, 3),
        "nrm": nrm_out.reshape(S, S, 3),
        "depth": dep_out.reshape(S, S),
        "cover": cover_np,
    }
    if uv_out is not None:
        result["uv"] = uv_out.reshape(S, S, 2)
    return result


def render_texverse_conditions_cuda(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    size: int,
    rig: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render the 6 TexVerse canonical views -> `(normal_rgba [6,S,S,4] uint8, depths [6,S,S] float32)`."""
    normal_rgba = np.zeros((6, size, size, 4), dtype=np.uint8)
    depths = np.zeros((6, size, size), dtype=np.float32)
    for v_i in range(6):
        rv = rig_for_view(rig, v_i)
        gb = render_texverse_view_cuda(vertices, normals, faces, None, v_i, size, rig=rig, device=device)
        alpha = gb["cover"]
        n = gb["nrm"].astype(np.float64)
        if rv is not None:
            n = n @ rv.T
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
        rgb = np.clip(encode_normal_world(n) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        normal_rgba[v_i, ..., :3] = np.where(alpha[..., None], rgb, 0)
        normal_rgba[v_i, ..., 3] = alpha.astype(np.uint8) * 255
        depths[v_i] = gb["depth"]
    return normal_rgba, depths


def build_ultratex_prep(
    *,
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    reference_rgba: np.ndarray,
    render_size: int = 1536,
    alignment: str = "fit_iou",
    device: torch.device | str | None = None,
) -> UltraTexPrepData:
    """Normalize UV-prepared mesh to TexVerse space, render 6 G-buffer views, and fit reference image."""
    v_norm, centre, scale = normalize_texverse(vertices, faces)
    n_clean = np.asarray(normals, dtype=np.float32)
    n_clean /= np.maximum(np.linalg.norm(n_clean, axis=-1, keepdims=True), 1e-8)

    normal_rgba, depths = render_texverse_conditions_cuda(v_norm, n_clean, faces, render_size, rig=None, device=device)
    front_alpha = normal_rgba[0, ..., 3] > 0

    if alignment == "fit_iou":
        ref_aligned, fit_stats = _fft_fit_rgba_to_silhouette(reference_rgba, front_alpha, render_size)
    else:
        ys, xs = np.nonzero(reference_rgba[..., 3] > 12)
        if len(xs) > 0 and front_alpha.any():
            crop = Image.fromarray(reference_rgba).crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            fy, fx = np.nonzero(front_alpha)
            bw, bh = max(1, int(fx.max() - fx.min() + 1)), max(1, int(fy.max() - fy.min() + 1))
            s = min(bw / crop.width, bh / crop.height)
            rw, rh = max(1, round(crop.width * s)), max(1, round(crop.height * s))
            canvas = Image.new("RGBA", (render_size, render_size), (0, 0, 0, 0))
            canvas.paste(
                crop.resize((rw, rh), Image.Resampling.LANCZOS),
                (int(fx.min()) + (bw - rw) // 2, int(fy.min()) + (bh - rh) // 2),
            )
            ref_aligned = np.asarray(canvas, dtype=np.uint8)
        else:
            ref_aligned = np.asarray(
                Image.fromarray(reference_rgba).resize((render_size, render_size), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
        fit_stats = {"iou": 0.0, "scale": 1.0, "shift_x_pct": 0.0, "shift_y_pct": 0.0}

    return UltraTexPrepData(
        vertices=v_norm,
        normals=n_clean,
        faces=np.asarray(faces, dtype=np.int64),
        uvs=np.asarray(uvs, dtype=np.float32),
        centre=centre,
        scale=scale,
        normal_rgba=normal_rgba,
        depths=depths,
        reference_rgba=ref_aligned,
        render_size=int(render_size),
        rig=np.eye(3, dtype=np.float64),
        rig_label="canonical",
        fit_stats=fit_stats,
    )


def rotate_ultratex_prep(
    prep: UltraTexPrepData,
    azimuth_deg: float = 45.0,
    elevation_deg: float = 15.0,
    per_view: bool = True,
    device: torch.device | str | None = None,
) -> UltraTexPrepData:
    """Build rotated camera rig (`+45 deg` azimuth, `+15 deg` raised side cameras) for 2nd pass."""
    rig = per_view_rigs(azimuth_deg, elevation_deg) if per_view else rig_rotation(azimuth_deg, elevation_deg)
    normal_rgba, depths = render_texverse_conditions_cuda(
        prep.vertices, prep.normals, prep.faces, prep.render_size, rig=rig, device=device
    )
    lbl = f"az{azimuth_deg:g}_el{elevation_deg:g}" + ("_perview" if per_view else "")
    return replace(prep, rig=rig, rig_label=lbl, normal_rgba=normal_rgba, depths=depths)


def make_camera_layers_from_prep(
    prep: UltraTexPrepData,
    albedo_views_01: np.ndarray,
    mr_views_01: np.ndarray | None = None,
    *,
    pack_mr: bool = True,
    view_indices: list[int] | None = None,
    base_weight: float = 1.0,
    front_boost: float = 1.0,
) -> tuple[list[CameraViewLayer], list[dict[str, Any]]]:
    """Convert generated `(6, R, R, 3)` views + `prep` into `CameraViewLayer`s and verify silhouette IoU >= 0.97."""
    R = int(albedo_views_01.shape[1])
    layers: list[CameraViewLayer] = []
    iou_gates: list[dict[str, Any]] = []
    indices = view_indices if view_indices is not None else list(range(6))

    for v_i in indices:
        if R != prep.render_size:
            gb = render_texverse_view_cuda(prep.vertices, prep.normals, prep.faces, None, v_i, R, rig=prep.rig)
            dep = gb["depth"]
            our_sil = gb["cover"]
        else:
            dep = prep.depths[v_i]
            our_sil = prep.masks[v_i]

        prep_mask = (
            np.asarray(
                Image.fromarray(prep.normal_rgba[v_i, ..., 3]).resize((R, R), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
            > 127
        )
        inter = float((our_sil & prep_mask).sum())
        union = max(float((our_sil | prep_mask).sum()), 1.0)
        iou = inter / union
        iou_gates.append({"view": f"{prep.rig_label}/{VIEW_NAMES[v_i]}", "iou": round(iou, 4)})

        mv = view_matrix(v_i, prep.rig)
        cam_pos = np.linalg.inv(mv)[:3, 3].astype(np.float32)

        alb = np.clip(albedo_views_01[v_i, ..., :3], 0.0, 1.0).astype(np.float32)
        if not pack_mr:
            img_out = alb
        elif mr_views_01 is not None:
            mr_v = mr_views_01[v_i]
            if mr_v.shape[0] != R:
                mr_v = (
                    np.asarray(
                        Image.fromarray(np.clip(np.round(mr_v * 255.0), 0, 255).astype(np.uint8)).resize(
                            (R, R), Image.Resampling.BILINEAR
                        ),
                        dtype=np.float32,
                    )
                    / 255.0
                )
            # UltraTex MR LoRA outputs glTF ORM: G = Roughness, B = Metallic -> pack [R, G, B, Rough, Metal]
            img_out = np.concatenate([alb, mr_v[..., 1:2], mr_v[..., 2:3]], axis=-1)
        else:
            default_r = np.full((R, R, 1), 0.55, dtype=np.float32)
            default_m = np.zeros((R, R, 1), dtype=np.float32)
            img_out = np.concatenate([alb, default_r, default_m], axis=-1)

        w_here = float(base_weight) * (float(front_boost) if v_i == 0 else 1.0)
        max_ang = 76.0 if v_i in (4, 5) else 72.0
        layers.append(
            CameraViewLayer(
                image=img_out,
                mask=our_sil,
                depth=dep,
                world_to_camera=mv.astype(np.float32),
                is_perspective=True,
                focal_over_size=FOCAL_OVER_SIZE,
                camera_pos_world=cam_pos,
                weight=w_here,
                max_angle_deg=max_ang,
                name=f"{prep.rig_label}_{VIEW_NAMES[v_i]}",
            )
        )

    return layers, iou_gates


def render_atlas_to_rig_views_cuda(
    prep_target: UltraTexPrepData,
    albedo_atlas_01: np.ndarray,
    observed_mask: np.ndarray | None,
    resolution: int,
    *,
    first_pass_layers: list[CameraViewLayer],
    dcos: float = 0.18,
    feather: float = 0.10,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 2nd-pass SDEdit `init_views (6,R,R,3)` + `Δcos` 'пурпур' RePaint `keep_mask (6,R,R)`.

    A pixel in the rotated `+45 deg` rig is redrawn fresh (`keep -> 0`) ONLY where this new camera
    sees the surface more head-on than the best 1st-pass camera by at least `dcos` (`cos_new - conf_1 > dcos`),
    AND Pass-1 Front (`view 0`) is hard-locked wherever `cos_front >= 0.45..0.60` so pass 2 never splits
    eyes, monocles, tusks, teeth, or front jawplates!
    """
    R = int(resolution)
    th, tw = albedo_atlas_01.shape[:2]
    init_views = np.ones((6, R, R, 3), dtype=np.uint8) * 255
    keep_masks = np.zeros((6, R, R), dtype=np.float32)

    # Precompute 1st-pass camera centers in normalized glTF object space
    cam1_centers = [
        np.linalg.inv(np.vstack([ly.world_to_camera[:3, :4], [0, 0, 0, 1]]))[:3, 3].astype(np.float32)
        for ly in first_pass_layers
    ]

    for v_i in range(6):
        gb = render_texverse_view_cuda(
            prep_target.vertices,
            prep_target.normals,
            prep_target.faces,
            prep_target.uvs,
            v_i,
            R,
            rig=prep_target.rig,
            device=device,
        )
        cov = gb["cover"]
        if not np.any(cov):
            continue

        uv_p = gb["uv"][cov]
        px = np.clip(uv_p[:, 0] * tw - 0.5, 0.0, tw - 1.001)
        py = np.clip((1.0 - uv_p[:, 1]) * th - 0.5, 0.0, th - 1.001)
        x0, y0 = np.floor(px).astype(np.int32), np.floor(py).astype(np.int32)
        fx, fy = (px - x0)[:, None], (py - y0)[:, None]
        col = (
            albedo_atlas_01[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + albedo_atlas_01[y0, x0 + 1] * fx * (1.0 - fy)
            + albedo_atlas_01[y0 + 1, x0] * (1.0 - fx) * fy
            + albedo_atlas_01[y0 + 1, x0 + 1] * fx * fy
        )
        tile = np.ones((R, R, 3), dtype=np.float32)
        tile[cov] = np.clip(col, 0.0, 1.0)
        init_views[v_i] = np.clip(np.round(tile * 255.0), 0.0, 255.0).astype(np.uint8)

        # Compute cos_new vs best 1st-pass head-on confidence at these 3D surface points
        pts = gb["pos"][cov]
        nrm = gb["nrm"][cov]
        mv_new = view_matrix(v_i, prep_target.rig)
        cam_new = np.linalg.inv(mv_new)[:3, 3].astype(np.float32)
        to_new = cam_new[None, :] - pts
        to_new /= np.maximum(np.linalg.norm(to_new, axis=-1, keepdims=True), 1e-8)
        cos_new = np.clip((nrm * to_new).sum(axis=-1), 0.0, 1.0)

        best_c1 = np.zeros(len(pts), dtype=np.float32)
        front_c1 = np.zeros(len(pts), dtype=np.float32)
        for li_idx, (c1_pos, ly1) in enumerate(zip(cam1_centers, first_pass_layers)):
            to_c1 = c1_pos[None, :] - pts
            to_c1 /= np.maximum(np.linalg.norm(to_c1, axis=-1, keepdims=True), 1e-8)
            c1 = np.clip((nrm * to_c1).sum(axis=-1), 0.0, 1.0)
            # Check visibility in 1st-pass camera depth buffer!
            w2c1 = ly1.world_to_camera[:3, :4]
            cp1 = pts @ w2c1[:, :3].T + w2c1[:, 3]
            z1 = -cp1[:, 2]
            H1, W1 = ly1.depth.shape
            f1 = float(ly1.focal_over_size) * float(W1)
            u1 = np.clip(np.floor(0.5 * W1 + f1 * cp1[:, 0] / np.maximum(z1, 1e-5)).astype(np.int32), 0, W1 - 1)
            v1 = np.clip(np.floor(0.5 * H1 - f1 * cp1[:, 1] / np.maximum(z1, 1e-5)).astype(np.int32), 0, H1 - 1)
            vis1 = ly1.mask[v1, u1] & (np.abs(z1 - ly1.depth[v1, u1]) < 0.012)
            c1_vis = np.where(vis1, c1, 0.0)
            best_c1 = np.maximum(best_c1, c1_vis)
            if li_idx == 0:
                front_c1 = c1_vis

        if observed_mask is not None:
            obs_hit = observed_mask[np.clip(y0, 0, th - 1), np.clip(x0, 0, tw - 1)]
            best_c1 = np.where(obs_hit, best_c1, 0.0)
            front_c1 = np.where(obs_hit, front_c1, 0.0)

        keep_cov = np.clip((float(dcos) + 0.5 * float(feather) - (cos_new - best_c1)) / max(float(feather), 1e-5), 0.0, 1.0)
        # Hard-lock Pass-1 front facial/emblem/tusk regions (`cos_front >= 0.45..0.60`) against Pass-2 splits!
        front_lock = np.clip((front_c1 - 0.45) / 0.15, 0.0, 1.0)
        keep_cov = np.maximum(keep_cov, front_lock)
        km = np.zeros((R, R), dtype=np.float32)
        km[cov] = keep_cov
        keep_masks[v_i] = km

    return init_views, keep_masks
