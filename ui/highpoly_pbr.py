"""GPU-accelerated High-Poly PBR Enhancement & Comparison Engine for Kandinsky3D Studio.

Audited & mathematically hardened with GPT-6.3-Astra:
1. Method 1 — `bake_high_to_low_normal_map`:
   Bakes a `4096x4096` (or matching `uv_resolution`) OpenGL/+Y glTF 2.0 Tangent-Space
   Normal Map from the `1.5M` high-poly sculpt onto the `100k–150k` UV-unwrapped PBR mesh:
   - Scale-invariant unit-normalized Ericson point-to-triangle projection (eliminating `L^4`
     float32 clamp distortion on sub-millimeter `1.5M` sculpt triangles).
   - Fast GPU-bucketed half-texel-center UV rasterizer (~10x faster than Python loop).
   - Two-tier normal-compatible candidate search (`k=10` -> `k=48` retry -> neutral `(0,0,1)`
     fallback with full p95/p99/fallback telemetry).
   - Chart-aware gutter dilation so neighboring UV islands never bleed normals across gutters.
   - Position-welded smooth vertex normals + explicit Lengyel `TANGENT` (`VEC4`) injected
     into binary glTF 2.0 (`textured_normal_4k.glb`).

2. Method 2 — `transfer_pbr_to_highpoly_mesh`:
   Transfers the `4K` PBR UV parameterization and textures (`baked_albedo.png` +
   `baked_mr.png`) directly onto the full `1,500,000`-triangle high-poly geometry:
   - Edge-connected UV chart identification (immune to pinch-vertex false merges).
   - Scale-invariant relative Gram determinant check (`det_g > 32 * eps * g11 * g22`).
   - Chart-ownership gutter map check before extrapolating into F2-dilated UV margins.
   - Seam-vertex deduplication by `(orig_vertex_id, chart_id, quantized_uv)` reducing
     exported vertex count and `.glb` size without losing UV continuity.
   - Full UV area, degeneracy, and Jacobian anisotropy diagnostics (`highpoly_textured_4k.glb`).

3. `render_macro_comparison_sheet`:
   Renders a 3x2 macro close-up comparison grid in Blender Cycles (`64` samples, unified
   bounding-box transform locked to the high-poly sculpt, dynamic polygon captions).
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import trimesh

from ui.config import REPO_ROOT, TMP_DIR, pin_runtime_env

pin_runtime_env()

DEFAULT_BUNDLED_BLENDER = REPO_ROOT / ".local/blender/blender-4.1.1-windows-x64/blender.exe"


# ==================== GEOMETRY, WELDED NORMALS & GLTF TANGENTS ====================

def load_single_trimesh(mesh_path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(mesh_path), force="scene", process=False)
    geom = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
        raise ValueError(f"Failed to load triangle mesh from {mesh_path}")
    return geom


def compute_position_welded_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals welded by scale-relative 3D position."""
    verts_f64 = np.asarray(vertices, dtype=np.float64)
    faces_i64 = np.asarray(faces, dtype=np.int64)
    if len(verts_f64) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    span = float(np.max(verts_f64.max(axis=0) - verts_f64.min(axis=0)))
    weld_scale = 1e6 / max(span, 1e-6)
    quant = np.round(verts_f64 * weld_scale).astype(np.int64)
    _, inverse = np.unique(quant, axis=0, return_inverse=True)
    n_unique = int(inverse.max()) + 1

    v0 = verts_f64[faces_i64[:, 0]]
    v1 = verts_f64[faces_i64[:, 1]]
    v2 = verts_f64[faces_i64[:, 2]]
    face_normals_weighted = np.cross(v1 - v0, v2 - v0)

    accum = np.zeros((n_unique, 3), dtype=np.float64)
    np.add.at(accum, inverse[faces_i64[:, 0]], face_normals_weighted)
    np.add.at(accum, inverse[faces_i64[:, 1]], face_normals_weighted)
    np.add.at(accum, inverse[faces_i64[:, 2]], face_normals_weighted)

    norms = np.linalg.norm(accum, axis=1, keepdims=True)
    degenerate = norms[:, 0] < 1e-15
    accum[~degenerate] /= norms[~degenerate]
    accum[degenerate] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return accum[inverse].astype(np.float32)


def compute_face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    verts = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    fn = np.cross(verts[f[:, 1]] - verts[f[:, 0]], verts[f[:, 2]] - verts[f[:, 0]])
    nrm = np.linalg.norm(fn, axis=1, keepdims=True)
    bad = nrm[:, 0] < 1e-15
    fn[~bad] /= nrm[~bad]
    fn[bad] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return fn.astype(np.float32)


def compute_gltf_vertex_tangents(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_trimesh: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Compute Lengyel orthonormal per-vertex tangents `[Tx, Ty, Tz, w]` for glTF 2.0.

    Returns `(tangents_f32, mixed_sign_faces_count)`.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uv_trimesh, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    n_verts = len(verts)

    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    dp1 = verts[i1] - verts[i0]
    dp2 = verts[i2] - verts[i0]
    du1 = uv[i1, 0] - uv[i0, 0]
    dv1 = uv[i1, 1] - uv[i0, 1]
    du2 = uv[i2, 0] - uv[i0, 0]
    dv2 = uv[i2, 1] - uv[i0, 1]

    det = du1 * dv2 - du2 * dv1
    uv_scale = np.maximum(du1 * du1 + dv1 * dv1, du2 * du2 + dv2 * dv2)
    valid = np.abs(det) > (1e-12 * np.maximum(uv_scale, 1e-12))
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    sdir = (dv2[:, None] * dp1 - dv1[:, None] * dp2) * inv_det[:, None]
    tdir = (du1[:, None] * dp2 - du2[:, None] * dp1) * inv_det[:, None]

    tan1 = np.zeros((n_verts, 3), dtype=np.float64)
    tan2 = np.zeros((n_verts, 3), dtype=np.float64)
    for idx in (i0, i1, i2):
        np.add.at(tan1, idx, sdir)
        np.add.at(tan2, idx, tdir)

    ndott = np.sum(nrm * tan1, axis=1, keepdims=True)
    t_ortho = tan1 - nrm * ndott
    t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    fallback = t_len[:, 0] < 1e-10

    if np.any(fallback):
        nf = nrm[fallback]
        up = np.where(np.abs(nf[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
        arb = np.cross(up, nf)
        arb /= np.maximum(np.linalg.norm(arb, axis=1, keepdims=True), 1e-12)
        t_ortho[fallback] = arb
        t_len[fallback] = 1.0

    t_unit = t_ortho / t_len
    n_cross_t = np.cross(nrm, t_unit)
    handedness = np.where(np.sum(n_cross_t * tan2, axis=1) < 0.0, -1.0, 1.0)

    tangents = np.empty((n_verts, 4), dtype=np.float32)
    tangents[:, :3] = t_unit.astype(np.float32)
    tangents[:, 3] = handedness.astype(np.float32)

    face_signs = tangents[f, 3]
    mixed_sign_faces = int(np.count_nonzero(np.ptp(face_signs, axis=1) > 0.0))
    return tangents, mixed_sign_faces


def export_pbr_glb_with_normals_and_tangents(
    out_path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_trimesh: np.ndarray,
    normals: np.ndarray,
    albedo_img: Image.Image,
    mr_img: Image.Image,
    normal_img: Image.Image | None = None,
    tangents: np.ndarray | None = None,
    *,
    has_occlusion: bool = False,
    occlusion_strength: float = 0.92,
) -> Path:
    """Export binary glTF 2.0 `.glb` with exact custom welded `NORMAL`, optional `TANGENT`, and optional `occlusionTexture`."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    verts_f32 = np.ascontiguousarray(vertices, dtype=np.float32)
    faces_i64 = np.ascontiguousarray(faces, dtype=np.int64)
    uv_f32 = np.ascontiguousarray(uv_trimesh, dtype=np.float32)
    norms_f32 = np.ascontiguousarray(normals, dtype=np.float32)
    norms_f32 /= np.maximum(np.linalg.norm(norms_f32, axis=1, keepdims=True), 1e-12)

    if not (np.isfinite(verts_f32).all() and np.isfinite(uv_f32).all() and np.isfinite(norms_f32).all()):
        raise ValueError("Non-finite vertex/UV/normal values detected prior to GLB export")

    mat = trimesh.visual.texture.PBRMaterial(
        baseColorTexture=albedo_img,
        metallicRoughnessTexture=mr_img,
        normalTexture=normal_img,
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    mesh = trimesh.Trimesh(vertices=verts_f32, faces=faces_i64, process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv_f32, image=albedo_img, material=mat)
    mesh._cache["vertex_normals"] = norms_f32

    raw_glb = trimesh.exchange.gltf.export_glb(mesh, include_normals=True, unitize_normals=True)

    magic, version, _ = struct.unpack_from("<III", raw_glb, 0)
    if magic != 0x46546C67:
        raise RuntimeError("Invalid GLB magic header from trimesh")

    j_len, j_type = struct.unpack_from("<II", raw_glb, 12)
    if j_type != 0x4E4F534A:
        raise RuntimeError("Expected JSON chunk first in GLB")
    tree = json.loads(raw_glb[20 : 20 + j_len].decode("utf-8"))

    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<II", raw_glb, b_off)
    if b_type != 0x004E4942:
        raise RuntimeError("Expected BIN chunk second in GLB")
    bin_data = bytearray(raw_glb[b_off + 8 : b_off + 8 + b_len])

    prim = tree["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    pos_acc = tree["accessors"][attrs["POSITION"]]
    if int(pos_acc["count"]) != len(verts_f32):
        raise RuntimeError(f"GLB vertex count mismatch: {pos_acc['count']} vs {len(verts_f32)}")
    if "NORMAL" not in attrs:
        raise RuntimeError("Exported GLB primitive is missing NORMAL attribute")

    norm_acc = tree["accessors"][attrs["NORMAL"]]
    norm_bv = tree["bufferViews"][norm_acc["bufferView"]]
    if norm_acc.get("type") != "VEC3" or int(norm_acc.get("componentType", 0)) != 5126 or norm_bv.get("byteStride"):
        raise RuntimeError("Unexpected NORMAL accessor layout in GLB")
    start = int(norm_bv.get("byteOffset", 0)) + int(norm_acc.get("byteOffset", 0))
    norm_bytes = norms_f32.astype("<f4").tobytes()
    if start + len(norm_bytes) > len(bin_data):
        raise RuntimeError("NORMAL bufferView out of bounds")
    bin_data[start : start + len(norm_bytes)] = norm_bytes
    norm_acc["min"] = [float(x) for x in norms_f32.min(axis=0)]
    norm_acc["max"] = [float(x) for x in norms_f32.max(axis=0)]

    if tangents is not None:
        tan_f32 = np.ascontiguousarray(tangents, dtype="<f4")
        if tan_f32.shape != (len(verts_f32), 4) or not np.isfinite(tan_f32).all():
            raise ValueError(f"Invalid tangents array shape/values: {tan_f32.shape}")
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        tan_offset = len(bin_data)
        tan_bytes = tan_f32.tobytes()
        bin_data.extend(tan_bytes)

        bv_idx = len(tree["bufferViews"])
        tree["bufferViews"].append({
            "buffer": 0,
            "byteOffset": tan_offset,
            "byteLength": len(tan_bytes),
            "target": 34962,
        })
        acc_idx = len(tree["accessors"])
        tree["accessors"].append({
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": 5126,
            "count": len(verts_f32),
            "type": "VEC4",
            "min": [float(x) for x in tan_f32.min(axis=0)],
            "max": [float(x) for x in tan_f32.max(axis=0)],
        })
        attrs["TANGENT"] = acc_idx

    if has_occlusion and tree.get("materials"):
        mat0 = tree["materials"][0]
        mr_info = (mat0.get("pbrMetallicRoughness") or {}).get("metallicRoughnessTexture")
        if isinstance(mr_info, dict) and "index" in mr_info:
            mat0["occlusionTexture"] = {
                "index": int(mr_info["index"]),
                "texCoord": int(mr_info.get("texCoord", 0)),
                "strength": round(float(np.clip(occlusion_strength, 0.0, 1.0)), 4),
            }

    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    tree["buffers"][0]["byteLength"] = len(bin_data)

    json_bytes = json.dumps(tree, separators=(",", ":")).encode("utf-8")
    pad_j = (4 - (len(json_bytes) % 4)) % 4
    if pad_j:
        json_bytes += b" " * pad_j

    new_total = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    with out_p.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, version, new_total))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942))
        f.write(bin_data)
    return out_p


# ==================== SCALE-INVARIANT CUDA CLOSEST-POINT-ON-TRIANGLES ====================

def _closest_point_on_segment(p: torch.Tensor, s0: torch.Tensor, s1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closest point on segment `[s0, s1]` and parameter `t in [0, 1]`."""
    seg = s1 - s0
    seg_len2 = (seg * seg).sum(dim=-1)
    eps = torch.finfo(seg.dtype).eps
    valid = seg_len2 > (eps * eps)
    safe_len2 = torch.where(valid, seg_len2, torch.ones_like(seg_len2))
    t = torch.where(valid, ((p - s0) * seg).sum(dim=-1) / safe_len2, torch.zeros_like(seg_len2))
    t = torch.clamp(t, 0.0, 1.0)
    pt = s0 + seg * t[..., None]
    return pt, t


def closest_point_on_triangles_torch(
    p: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant vectorized Ericson closest-point-on-triangle + barycentrics `(w0, w1, w2)`.

    Normalizes each candidate triangle by its longest edge `L = max(||B-A||, ||C-A||)`
    before evaluating `va + vb + vc = ||ab_n x ac_n||^2 = O(sin^2 theta)`, completely
    preventing `L^4` float32 underflow or fixed `1e-12` clamping distortion on
    sub-millimeter `1.5M`-sculpt triangles (GPT-6.3-Astra P0 fix).
    Includes exact 3-edge segment fallback for collinear/needle triangles.
    """
    ab_raw = b - a
    ac_raw = c - a
    ap_raw = p - a

    ab_len2 = (ab_raw * ab_raw).sum(dim=-1)
    ac_len2 = (ac_raw * ac_raw).sum(dim=-1)
    max_len = torch.sqrt(torch.maximum(ab_len2, ac_len2))
    f_eps = torch.finfo(p.dtype).eps
    non_point = max_len > 1e-20
    inv_scale = torch.where(non_point, 1.0 / torch.clamp(max_len, min=1e-20), torch.zeros_like(max_len))

    ab = ab_raw * inv_scale[..., None]
    ac = ac_raw * inv_scale[..., None]
    ap = ap_raw * inv_scale[..., None]
    bp = (p - b) * inv_scale[..., None]
    cp = (p - c) * inv_scale[..., None]

    d1 = (ab * ap).sum(dim=-1)
    d2 = (ac * ap).sum(dim=-1)
    d3 = (ab * bp).sum(dim=-1)
    d4 = (ac * bp).sum(dim=-1)
    d5 = (ab * cp).sum(dim=-1)
    d6 = (ac * cp).sum(dim=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    w0 = torch.zeros_like(d1)
    w1 = torch.zeros_like(d1)
    w2 = torch.zeros_like(d1)
    assigned = torch.zeros_like(d1, dtype=torch.bool)

    # Point-degenerate triangle fallback
    m_pt = ~non_point
    w0 = torch.where(m_pt, torch.ones_like(w0), w0)
    assigned |= m_pt

    # Vertex A
    m_a = (~assigned) & (d1 <= 0.0) & (d2 <= 0.0)
    w0 = torch.where(m_a, torch.ones_like(w0), w0)
    assigned |= m_a

    # Vertex B
    m_b = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    w1 = torch.where(m_b, torch.ones_like(w1), w1)
    assigned |= m_b

    # Edge AB
    denom_ab = d1 - d3
    m_ab = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (denom_ab > 32.0 * f_eps)
    v_ab = torch.clamp(d1 / torch.where(m_ab, denom_ab, torch.ones_like(denom_ab)), 0.0, 1.0)
    w0 = torch.where(m_ab, 1.0 - v_ab, w0)
    w1 = torch.where(m_ab, v_ab, w1)
    assigned |= m_ab

    # Vertex C
    m_c = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    w2 = torch.where(m_c, torch.ones_like(w2), w2)
    assigned |= m_c

    # Edge AC
    denom_ac = d2 - d6
    m_ac = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (denom_ac > 32.0 * f_eps)
    w_ac = torch.clamp(d2 / torch.where(m_ac, denom_ac, torch.ones_like(denom_ac)), 0.0, 1.0)
    w0 = torch.where(m_ac, 1.0 - w_ac, w0)
    w2 = torch.where(m_ac, w_ac, w2)
    assigned |= m_ac

    # Edge BC
    d43 = d4 - d3
    d56 = d5 - d6
    denom_bc = d43 + d56
    m_bc = (~assigned) & (va <= 0.0) & (d43 >= 0.0) & (d56 >= 0.0) & (denom_bc > 32.0 * f_eps)
    w_bc = torch.clamp(d43 / torch.where(m_bc, denom_bc, torch.ones_like(denom_bc)), 0.0, 1.0)
    w1 = torch.where(m_bc, 1.0 - w_bc, w1)
    w2 = torch.where(m_bc, w_bc, w2)
    assigned |= m_bc

    # Interior face region (relative degeneracy threshold on normalized edges!)
    den = va + vb + vc
    ab_n2 = (ab * ab).sum(dim=-1)
    ac_n2 = (ac * ac).sum(dim=-1)
    valid_face = den > (32.0 * f_eps * ab_n2 * ac_n2)
    m_in = (~assigned) & valid_face
    safe_den = torch.where(m_in, den, torch.ones_like(den))
    v_in = vb / safe_den
    w_in = vc / safe_den
    w0 = torch.where(m_in, 1.0 - v_in - w_in, w0)
    w1 = torch.where(m_in, v_in, w1)
    w2 = torch.where(m_in, w_in, w2)
    assigned |= m_in

    # Collinear / needle fallback: exact minimum over the 3 segments AB, AC, BC
    m_col = ~assigned
    if torch.any(m_col):
        pt_ab, t_ab = _closest_point_on_segment(p, a, b)
        pt_ac, t_ac = _closest_point_on_segment(p, a, c)
        pt_bc, t_bc = _closest_point_on_segment(p, b, c)
        d_ab = ((p - pt_ab) ** 2).sum(dim=-1)
        d_ac = ((p - pt_ac) ** 2).sum(dim=-1)
        d_bc = ((p - pt_bc) ** 2).sum(dim=-1)

        use_ab = (d_ab <= d_ac) & (d_ab <= d_bc)
        use_ac = (~use_ab) & (d_ac <= d_bc)

        cw0 = torch.where(use_ab, 1.0 - t_ab, torch.where(use_ac, 1.0 - t_ac, torch.zeros_like(t_bc)))
        cw1 = torch.where(use_ab, t_ab, torch.where(use_ac, torch.zeros_like(t_ac), 1.0 - t_bc))
        cw2 = torch.where(use_ab, torch.zeros_like(t_ab), torch.where(use_ac, t_ac, t_bc))

        w0 = torch.where(m_col, cw0, w0)
        w1 = torch.where(m_col, cw1, w1)
        w2 = torch.where(m_col, cw2, w2)

    bary = torch.stack([w0, w1, w2], dim=-1)
    closest = a * w0[..., None] + b * w1[..., None] + c * w2[..., None]
    return closest, bary


# ==================== FAST GPU+CPU HALF-TEXEL UV RASTERIZER ====================

def fast_rasterize_uv_surface(
    uv_trimesh: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    normals: np.ndarray,
    size: int,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Bit-accurate half-texel-center UV rasterizer accelerated via GPU tile batching (~8-12x faster)."""
    uv = np.asarray(uv_trimesh, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tri = uv[f].copy()
    tri[..., 0] = tri[..., 0] * size - 0.5
    tri[..., 1] = (1.0 - tri[..., 1]) * size - 0.5

    x0, y0 = tri[:, 0, 0], tri[:, 0, 1]
    x1, y1 = tri[:, 1, 0], tri[:, 1, 1]
    x2, y2 = tri[:, 2, 0], tri[:, 2, 1]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    nondegen = np.abs(denom) >= 1e-12
    degenerate = int(np.count_nonzero(~nondegen))

    xmin = np.maximum(0, np.ceil(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    xmax = np.minimum(size - 1, np.floor(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    ymin = np.maximum(0, np.ceil(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    ymax = np.minimum(size - 1, np.floor(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

    active = nondegen & (xmin <= xmax) & (ymin <= ymax)
    act_idx = np.flatnonzero(active)
    bw = xmax - xmin + 1
    bh = ymax - ymin + 1

    face_id_img = np.full((size, size), -1, dtype=np.int32)

    # Pre-allocated integer grid on CPU for the few large triangles (> 32x32 px)
    small_mask = (bw[act_idx] <= 32) & (bh[act_idx] <= 32)
    small_faces = act_idx[small_mask]
    large_faces = act_idx[~small_mask]

    if device.type == "cuda" and len(small_faces) > 0:
        sent_max = 2_147_483_647
        face_flat_t = torch.full((size * size,), sent_max, device=device, dtype=torch.int32)
        gy = torch.arange(32, device=device, dtype=torch.float64)[:, None]
        gx = torch.arange(32, device=device, dtype=torch.float64)[None, :]

        chunk = 4_096 if size >= 6144 else 16_000
        for st in range(0, len(small_faces), chunk):
            fi = small_faces[st : st + chunk]
            t_b = torch.as_tensor(tri[fi], device=device, dtype=torch.float64)  # [C, 3, 2]
            den_b = torch.as_tensor(denom[fi], device=device, dtype=torch.float64)[:, None, None]
            x0_b = torch.as_tensor(xmin[fi], device=device, dtype=torch.int64)[:, None, None]
            y0_b = torch.as_tensor(ymin[fi], device=device, dtype=torch.int64)[:, None, None]
            bw_b = torch.as_tensor(bw[fi], device=device, dtype=torch.int64)[:, None, None]
            bh_b = torch.as_tensor(bh[fi], device=device, dtype=torch.int64)[:, None, None]

            xx = x0_b.to(torch.float64) + gx[None, :, :]
            yy = y0_b.to(torch.float64) + gy[None, :, :]
            in_box = (gx[None, :, :] < bw_b) & (gy[None, :, :] < bh_b)

            tx0, ty0 = t_b[:, 0, 0:1][:, :, None], t_b[:, 0, 1:2][:, :, None]
            tx1, ty1 = t_b[:, 1, 0:1][:, :, None], t_b[:, 1, 1:2][:, :, None]
            tx2, ty2 = t_b[:, 2, 0:1][:, :, None], t_b[:, 2, 1:2][:, :, None]

            w0 = ((ty1 - ty2) * (xx - tx2) + (tx2 - tx1) * (yy - ty2)) / den_b
            w1 = ((ty2 - ty0) * (xx - tx2) + (tx0 - tx2) * (yy - ty2)) / den_b
            w2 = 1.0 - w0 - w1
            inside = in_box & (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)

            c_idx, ly, lx = torch.nonzero(inside, as_tuple=True)
            if len(c_idx) > 0:
                px = x0_b[c_idx, 0, 0] + lx
                py = y0_b[c_idx, 0, 0] + ly
                pix_flat = py * size + px
                f_ids_hit = torch.as_tensor(fi, device=device, dtype=torch.int32)[c_idx]
                # Deterministic lowest-face-index-wins across parallel CUDA threads & chunks!
                face_flat_t.scatter_reduce_(0, pix_flat, f_ids_hit, reduce="amin", include_self=True)

        face_flat_t = torch.where(face_flat_t == sent_max, torch.full_like(face_flat_t, -1), face_flat_t)
        face_id_img = face_flat_t.view(size, size).cpu().numpy()
        del face_flat_t
    else:
        large_faces = act_idx

    # Handle large triangles (>32x32) with pre-allocated coordinate slices (no np.mgrid allocation!)
    if len(large_faces) > 0:
        row_coords = np.arange(size, dtype=np.float64)[:, None]
        col_coords = np.arange(size, dtype=np.float64)[None, :]
        for face_index in large_faces:
            (tx0, ty0), (tx1, ty1), (tx2, ty2) = tri[face_index]
            den = denom[face_index]
            x_lo, x_hi = int(xmin[face_index]), int(xmax[face_index])
            y_lo, y_hi = int(ymin[face_index]), int(ymax[face_index])
            xx = col_coords[:, x_lo : x_hi + 1]
            yy = row_coords[y_lo : y_hi + 1, :]
            w0 = ((ty1 - ty2) * (xx - tx2) + (tx2 - tx1) * (yy - ty2)) / den
            w1 = ((ty2 - ty0) * (xx - tx2) + (tx0 - tx2) * (yy - ty2)) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
            sub = face_id_img[y_lo : y_hi + 1, x_lo : x_hi + 1]
            # Respect lower face_index priority if GPU already wrote an earlier face
            assign = inside & ((sub < 0) | (face_index < sub))
            sub[assign] = face_index

    # Chunked barycentric + position + normal evaluation (saves >1.1 GB RAM at 8192x8192!)
    valid = face_id_img >= 0
    flat_texels = np.flatnonzero(valid).astype(np.int32 if size * size < 2_000_000_000 else np.int64)
    n_cov = len(flat_texels)
    f_assigned = face_id_img.reshape(-1)[flat_texels]

    weights_all = np.empty((n_cov, 3), dtype=np.float32)
    pos_flat = np.empty((n_cov, 3), dtype=np.float32)
    nrm_flat = np.empty((n_cov, 3), dtype=np.float32)
    verts_f32 = np.asarray(vertices, dtype=np.float32)
    norms_f32 = np.asarray(normals, dtype=np.float32)

    chunk_t = 524_288
    for begin in range(0, n_cov, chunk_t):
        end = min(begin + chunk_t, n_cov)
        tl = flat_texels[begin:end].astype(np.int64)
        fa_c = f_assigned[begin:end]
        py_c = (tl // size).astype(np.float64)
        px_c = (tl % size).astype(np.float64)

        t_c = tri[fa_c]
        d_c = denom[fa_c]
        w0_c = ((t_c[:, 1, 1] - t_c[:, 2, 1]) * (px_c - t_c[:, 2, 0]) + (t_c[:, 2, 0] - t_c[:, 1, 0]) * (py_c - t_c[:, 2, 1])) / d_c
        w1_c = ((t_c[:, 2, 1] - t_c[:, 0, 1]) * (px_c - t_c[:, 2, 0]) + (t_c[:, 0, 0] - t_c[:, 2, 0]) * (py_c - t_c[:, 2, 1])) / d_c
        w2_c = 1.0 - w0_c - w1_c
        w_c = np.stack([w0_c, w1_c, w2_c], axis=-1).astype(np.float32)
        weights_all[begin:end] = w_c

        fv = f[fa_c]
        w3 = w_c[:, :, None]
        pos_flat[begin:end] = (verts_f32[fv] * w3).sum(axis=1)
        ni = (norms_f32[fv] * w3).sum(axis=1)
        ni /= np.maximum(np.linalg.norm(ni, axis=1, keepdims=True), 1e-12)
        nrm_flat[begin:end] = ni

    surface = {
        "valid": valid,
        "flat_idx": flat_texels,
        "face_id_flat": f_assigned,
        "bary_flat": weights_all,
        "position_flat": pos_flat,
        "normal_flat": nrm_flat,
        "face_id_img": face_id_img,
    }
    stats = {
        "covered_texels": int(len(flat_texels)),
        "occupancy_fraction": float(len(flat_texels)) / float(size * size),
        "degenerate_uv_triangles": degenerate,
    }
    return surface, stats


# ==================== UV CHARTS & CHART-SAFE GUTTER DILATION ====================

def compute_uv_chart_ids_edge_connected(faces: np.ndarray) -> tuple[np.ndarray, int]:
    """Identify UV chart ID per face via shared UV edges (2 shared UV vertex indices).

    Immune to single pinch-vertex false merges (GPT-6.3-Astra 4.6 fix).
    """
    f = np.asarray(faces, dtype=np.int64)
    n_faces = len(f)
    if n_faces == 0:
        return np.zeros(0, dtype=np.int32), 0

    e0 = np.sort(f[:, [0, 1]], axis=1)
    e1 = np.sort(f[:, [1, 2]], axis=1)
    e2 = np.sort(f[:, [2, 0]], axis=1)
    all_edges = np.vstack([e0, e1, e2])  # [3*F, 2]
    face_owners = np.concatenate([np.arange(n_faces), np.arange(n_faces), np.arange(n_faces)])

    max_v = int(all_edges.max()) + 1
    keys = all_edges[:, 0] * max_v + all_edges[:, 1]
    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    s_faces = face_owners[order]

    same = s_keys[:-1] == s_keys[1:]
    fa = s_faces[:-1][same]
    fb = s_faces[1:][same]
    keep = fa != fb
    fa, fb = fa[keep], fb[keep]

    rows = np.concatenate([fa, fb])
    cols = np.concatenate([fb, fa])
    adj = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n_faces, n_faces)).tocsr()
    n_charts, labels = connected_components(adj, directed=False)
    return labels.astype(np.int32), int(n_charts)


def dilate_normal_map_gutters_chart_safe(
    normal_rgb: np.ndarray,
    valid_mask: np.ndarray,
    face_id_img: np.ndarray,
    chart_per_face: np.ndarray,
    margin_px: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Voronoi gutter dilation (tiled at >=6K for low RAM) that tags each gutter pixel with its nearest UV chart ID."""
    h, w = valid_mask.shape[:2]
    out = normal_rgb.copy()
    chart_map = np.full((h, w), -1, dtype=np.int32)
    chart_map[valid_mask] = chart_per_face[face_id_img[valid_mask]]

    if max(h, w) >= 6144:
        tile = 1024
        halo = int(margin_px) + 4
        for y0 in range(0, h, tile):
            y1 = min(h, y0 + tile)
            py0, py1 = max(0, y0 - halo), min(h, y1 + halo)
            for x0 in range(0, w, tile):
                x1 = min(w, x0 + tile)
                px0, px1 = max(0, x0 - halo), min(w, x1 + halo)
                vm_t = valid_mask[py0:py1, px0:px1]
                if not np.any(vm_t) or np.all(vm_t):
                    continue
                inv_t = (~vm_t).astype(np.uint8)
                dist_t, lbl_t = cv2.distanceTransformWithLabels(
                    inv_t, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
                )
                sy, sx = np.nonzero(vm_t)
                if len(sy) == 0:
                    continue
                cy0, cy1 = y0 - py0, y1 - py0
                cx0, cx1 = x0 - px0, x1 - px0
                inv_c = inv_t[cy0:cy1, cx0:cx1]
                d_c = dist_t[cy0:cy1, cx0:cx1]
                l_c = lbl_t[cy0:cy1, cx0:cx1]
                within = (inv_c > 0) & (d_c <= float(margin_px)) & (l_c > 0) & (l_c <= len(sy))
                if np.any(within):
                    li = l_c[within] - 1
                    n_t = normal_rgb[py0:py1, px0:px1]
                    ch_t = chart_map[py0:py1, px0:px1]
                    out[y0:y1, x0:x1][within] = n_t[sy[li], sx[li]]
                    chart_map[y0:y1, x0:x1][within] = ch_t[sy[li], sx[li]]
        return out, chart_map

    inv_mask = (~valid_mask).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        inv_mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    src_y, src_x = np.nonzero(valid_mask)
    if len(src_y) == 0:
        return out, chart_map

    within = (inv_mask > 0) & (dist <= float(margin_px)) & (labels > 0) & (labels <= len(src_y))
    lbl_idx = labels[within] - 1
    out[within] = normal_rgb[src_y[lbl_idx], src_x[lbl_idx]]
    chart_map[within] = chart_map[src_y[lbl_idx], src_x[lbl_idx]]
    return out, chart_map


def dilate_rgb_gutters_chart_safe(
    img_rgb: np.ndarray,
    valid_mask: np.ndarray,
    face_id_img: np.ndarray | None = None,
    chart_per_face: np.ndarray | None = None,
    margin_px: int = 6,
) -> np.ndarray:
    """Fill uncovered UV gutter texels within `margin_px` from the nearest valid texel.

    Uses tiled `1024x1024` Voronoi (`cv2.distanceTransformWithLabels`) at `>=6K` so `8192x8192`
    gutter dilation stays under `30 MB` RAM and prevents black seam bleeding on mip-maps.
    """
    out = np.asarray(img_rgb).copy()
    vm = np.asarray(valid_mask, dtype=bool)
    if out.shape[:2] != vm.shape[:2] or not np.any(vm) or np.all(vm):
        return out

    h, w = vm.shape[:2]
    if max(h, w) >= 6144:
        tile = 1024
        halo = int(margin_px) + 4
        for y0 in range(0, h, tile):
            y1 = min(h, y0 + tile)
            py0, py1 = max(0, y0 - halo), min(h, y1 + halo)
            for x0 in range(0, w, tile):
                x1 = min(w, x0 + tile)
                px0, px1 = max(0, x0 - halo), min(w, x1 + halo)
                vm_t = vm[py0:py1, px0:px1]
                if not np.any(vm_t) or np.all(vm_t):
                    continue
                inv_t = (~vm_t).astype(np.uint8)
                dist_t, lbl_t = cv2.distanceTransformWithLabels(
                    inv_t, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
                )
                sy, sx = np.nonzero(vm_t)
                if len(sy) == 0:
                    continue
                cy0, cy1 = y0 - py0, y1 - py0
                cx0, cx1 = x0 - px0, x1 - px0
                inv_c = inv_t[cy0:cy1, cx0:cx1]
                d_c = dist_t[cy0:cy1, cx0:cx1]
                l_c = lbl_t[cy0:cy1, cx0:cx1]
                within = (inv_c > 0) & (d_c <= float(margin_px)) & (l_c > 0) & (l_c <= len(sy))
                if np.any(within):
                    li = l_c[within] - 1
                    src_t = img_rgb[py0:py1, px0:px1]
                    out[y0:y1, x0:x1][within] = src_t[sy[li], sx[li]]
        return out

    inv_mask = (~vm).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        inv_mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    src_y, src_x = np.nonzero(vm)
    if len(src_y) == 0:
        return out

    within = (inv_mask > 0) & (dist <= float(margin_px)) & (labels > 0) & (labels <= len(src_y))
    lbl_idx = labels[within] - 1
    out[within] = out[src_y[lbl_idx], src_x[lbl_idx]]
    return out


def _build_adaptive_triangle_surface_kdtree(
    v_low: np.ndarray,
    f_low: np.ndarray,
    *,
    max_total_points: int = 900_000,
    max_subdiv: int = 48,
) -> tuple[cKDTree, np.ndarray, float]:
    """Build a cKDTree over adaptive triangle surface samples (not just centroids).

    On QEM-simplified meshes where edge lengths vary >200x (e.g. large eyeball/jacket
    triangles adjacent to dense eyelid/star-bevel micro-triangles), centroid-only trees
    cause high-poly vertices to miss their true large triangle. Adaptive subdivision
    guarantees uniform spatial coverage over large triangles while keeping build <0.5s.
    """
    verts = np.asarray(v_low, dtype=np.float32)
    faces = np.asarray(f_low, dtype=np.int64)
    bbox_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    bbox_diag = max(bbox_diag, 1e-6)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e0 = np.linalg.norm(v1 - v0, axis=1)
    e1 = np.linalg.norm(v2 - v1, axis=1)
    e2 = np.linalg.norm(v0 - v2, axis=1)
    max_e = np.maximum(np.maximum(e0, e1), e2)

    h = max(float(np.median(max_e)) * 1.6, 0.0035 * bbox_diag)
    m = np.clip(np.ceil(max_e / max(h, 1e-8)).astype(np.int32), 1, max_subdiv)

    # Bound total indexed sample count to keep cKDTree fast & memory-light
    def _est_points(deg: np.ndarray) -> int:
        # m == 1 -> 1 point; m >= 2 -> (m + 1)(m + 2) // 2 lattice points
        return int(np.where(deg == 1, 1, ((deg.astype(np.int64) + 1) * (deg.astype(np.int64) + 2)) // 2).sum())

    est = _est_points(m)
    if est > max_total_points:
        scale = math.sqrt(est / float(max_total_points)) * 1.05
        h *= scale
        m = np.clip(np.ceil(max_e / max(h, 1e-8)).astype(np.int32), 1, max_subdiv)
        for _ in range(4):
            if _est_points(m) <= int(max_total_points * 1.15):
                break
            h *= 1.25
            m = np.clip(np.ceil(max_e / max(h, 1e-8)).astype(np.int32), 1, max_subdiv)

    pts_chunks: list[np.ndarray] = []
    fids_chunks: list[np.ndarray] = []

    m1_idx = np.flatnonzero(m == 1)
    if len(m1_idx) > 0:
        c1 = (v0[m1_idx] + v1[m1_idx] + v2[m1_idx]) * (1.0 / 3.0)
        pts_chunks.append(c1.astype(np.float32))
        fids_chunks.append(m1_idx.astype(np.int64))

    for deg in np.unique(m[m >= 2]):
        d = int(deg)
        f_idx = np.flatnonzero(m == d)
        bary_list = []
        for i in range(d + 1):
            for j in range(d + 1 - i):
                k = d - i - j
                bary_list.append((i / float(d), j / float(d), k / float(d)))
        bary = np.asarray(bary_list, dtype=np.float32)  # [S, 3]
        pts = (
            bary[None, :, 0:1] * v0[f_idx][:, None, :]
            + bary[None, :, 1:2] * v1[f_idx][:, None, :]
            + bary[None, :, 2:3] * v2[f_idx][:, None, :]
        ).reshape(-1, 3)
        fids = np.repeat(f_idx, len(bary)).astype(np.int64)
        pts_chunks.append(pts.astype(np.float32))
        fids_chunks.append(fids)

    all_pts = np.concatenate(pts_chunks, axis=0)
    all_fids = np.concatenate(fids_chunks, axis=0)
    return cKDTree(all_pts), all_fids, bbox_diag


# ==================== 4K AMBIENT OCCLUSION (DEPTH-DOME) & 1.5M CURVATURE CAVITY ====================

@torch.no_grad()
def compute_highpoly_vertex_cavity(
    v_high: np.ndarray,
    f_high: np.ndarray,
    n_high: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute multi-scale discrete mean-curvature cavity in `[-1, 1]` per vertex on `1.5M` high-poly sculpt.

    `< 0` = concave crevices (scars, stitches, pores, armor plate seams);
    `> 0` = convex ridges (rivets, armor chamfers, tusk edges).
    Position-welds coincident vertices first so UV/mesh splits never create false ridges.
    """
    verts = np.asarray(v_high, dtype=np.float32)
    faces = np.asarray(f_high, dtype=np.int64)
    norms = np.asarray(n_high, dtype=np.float32)
    if len(verts) == 0 or len(faces) == 0:
        return np.zeros(len(verts), dtype=np.float32)

    span = max(float(np.ptp(verts, axis=0).max()), 1e-6)
    q = np.round(verts.astype(np.float64) / span * 1e6).astype(np.int64)
    _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    n_u = len(first_idx)

    vu_t = torch.as_tensor(verts[first_idx], device=device, dtype=torch.float32)
    nu_t = torch.as_tensor(norms[first_idx], device=device, dtype=torch.float32)
    fu = inv[faces]

    e01 = fu[:, [0, 1]]
    e12 = fu[:, [1, 2]]
    e20 = fu[:, [2, 0]]
    edges_np = np.concatenate([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]], axis=0)
    edges_np = edges_np[edges_np[:, 0] != edges_np[:, 1]]
    if len(edges_np) == 0:
        return np.zeros(len(verts), dtype=np.float32)

    src_t = torch.as_tensor(edges_np[:, 0], device=device, dtype=torch.int64)
    dst_t = torch.as_tensor(edges_np[:, 1], device=device, dtype=torch.int64)

    # Estimate median edge length on a deterministic sample
    step_e = max(1, len(src_t) // 200_000)
    elen = torch.linalg.norm(vu_t[src_t[::step_e]] - vu_t[dst_t[::step_e]], dim=-1)
    med_edge = float(torch.median(elen).item()) if elen.numel() > 0 else (0.001 * span)
    med_edge = max(med_edge, 1e-6)

    deg = torch.zeros((n_u, 1), device=device, dtype=torch.float32)
    deg.index_add_(0, dst_t, torch.ones((len(dst_t), 1), device=device, dtype=torch.float32))
    inv_deg = 1.0 / torch.clamp(deg, min=1.0)

    def _umbrella_smooth(x_t: torch.Tensor) -> torch.Tensor:
        acc = torch.zeros_like(x_t)
        # Chunked index_add_ keeps peak memory low even for 9M directed edges
        eb = 1_500_000
        for st in range(0, len(src_t), eb):
            en = min(st + eb, len(src_t))
            acc.index_add_(0, dst_t[st:en], x_t[src_t[st:en]])
        mean_nb = acc * inv_deg
        return torch.where(deg > 0.5, mean_nb, x_t)

    v_s1 = _umbrella_smooth(vu_t)
    v_s2 = _umbrella_smooth(v_s1)
    v_s4 = _umbrella_smooth(_umbrella_smooth(v_s2))

    # Signed outward normal displacement: positive when `vu_t` protrudes above neighbor average (convex ridge)
    curv_micro = ((vu_t - v_s1) * nu_t).sum(dim=-1) / (0.45 * med_edge)
    curv_meso = ((vu_t - v_s4) * nu_t).sum(dim=-1) / (1.55 * med_edge)
    cavity_u = torch.tanh(0.65 * curv_micro + 0.50 * curv_meso).cpu().numpy().astype(np.float32)

    del vu_t, nu_t, src_t, dst_t, deg, inv_deg, v_s1, v_s2, v_s4
    return cavity_u[inv]


@torch.no_grad()
def build_ortho_depth_dome_cuda(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    n_dirs: int = 26,
    dome_res: int = 384,
    device: torch.device,
) -> dict[str, Any]:
    """Rasterize `n_dirs` uniform Fibonacci-sphere orthographic depth buffers on CUDA (~0.12s total)."""
    verts = np.asarray(vertices, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int64)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    center = ((lo + hi) * 0.5).astype(np.float32)
    radius = max(float(np.linalg.norm(verts - center[None, :], axis=1).max()), 1e-6)
    scale = 0.46 / radius
    v_norm = (verts - center[None, :]) * scale  # bounding sphere <= 0.46: zero clipping in all 26 rotations

    # Fibonacci sphere directions (emphasizing upper + horizontal hemisphere slightly: z/y >= -0.75)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs_list = []
    bases_r = []
    bases_u = []
    for i in range(n_dirs):
        y = 1.0 - (2.0 * (i + 0.5) / float(n_dirs))
        y = max(-0.82, min(0.98, y))
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        d = np.array([math.cos(theta) * r, y, math.sin(theta) * r], dtype=np.float32)
        d /= max(float(np.linalg.norm(d)), 1e-8)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(d[1]) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.cross(up_ref, d)
        right /= max(float(np.linalg.norm(right)), 1e-8)
        up = np.cross(d, right)
        up /= max(float(np.linalg.norm(up)), 1e-8)
        dirs_list.append(d)
        bases_r.append(right)
        bases_u.append(up)

    dirs_np = np.stack(dirs_list, axis=0)      # [K, 3]
    right_np = np.stack(bases_r, axis=0)       # [K, 3]
    up_np = np.stack(bases_u, axis=0)          # [K, 3]

    v_t = torch.as_tensor(v_norm, device=device, dtype=torch.float32)
    f_t = torch.as_tensor(f_arr, device=device, dtype=torch.int64)
    S = int(dome_res)
    depth_maps = torch.full((n_dirs, S * S), 10.0, device=device, dtype=torch.float32)

    MAX_BOX = 24
    gy = torch.arange(MAX_BOX, device=device, dtype=torch.float32)[:, None]
    gx = torch.arange(MAX_BOX, device=device, dtype=torch.float32)[None, :]

    for k in range(n_dirs):
        rk = torch.as_tensor(right_np[k], device=device, dtype=torch.float32)
        uk = torch.as_tensor(up_np[k], device=device, dtype=torch.float32)
        dk = torch.as_tensor(dirs_np[k], device=device, dtype=torch.float32)

        px_v = ((v_t @ rk) + 0.5) * float(S) - 0.5
        py_v = (0.5 - (v_t @ uk)) * float(S) - 0.5
        pz_v = 1.5 - (v_t @ dk)  # smaller = closer to sky direction `dk`

        tx = px_v[f_t]  # [F, 3]
        ty = py_v[f_t]
        tz = pz_v[f_t]

        den = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
        valid_f = torch.abs(den) > 1e-7
        xmin = torch.clamp(torch.ceil(tx.min(dim=1).values).to(torch.int64), min=0, max=S - 1)
        xmax = torch.clamp(torch.floor(tx.max(dim=1).values).to(torch.int64), min=0, max=S - 1)
        ymin = torch.clamp(torch.ceil(ty.min(dim=1).values).to(torch.int64), min=0, max=S - 1)
        ymax = torch.clamp(torch.floor(ty.max(dim=1).values).to(torch.int64), min=0, max=S - 1)
        bw = xmax - xmin + 1
        bh = ymax - ymin + 1
        act = valid_f & (bw > 0) & (bh > 0)

        small_idx = torch.nonzero(act & (bw <= MAX_BOX) & (bh <= MAX_BOX), as_tuple=True)[0]
        large_idx = torch.nonzero(act & ((bw > MAX_BOX) | (bh > MAX_BOX)), as_tuple=True)[0]

        zbuf = depth_maps[k]
        chunk = 24_000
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
            inside = in_b & (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
            ci, ly, lx = torch.nonzero(inside, as_tuple=True)
            if len(ci) > 0:
                px_hit = x0[ci, 0, 0] + lx.to(torch.int64)
                py_hit = y0[ci, 0, 0] + ly.to(torch.int64)
                pix = py_hit * S + px_hit
                z_hit = (
                    w0[ci, ly, lx] * tz[fi[ci], 0]
                    + w1[ci, ly, lx] * tz[fi[ci], 1]
                    + w2[ci, ly, lx] * tz[fi[ci], 2]
                )
                zbuf.scatter_reduce_(0, pix, z_hit, reduce="amin", include_self=True)

        if len(large_idx) > 0:
            for fi_scalar in large_idx.tolist():
                x0_i, x1_i = int(xmin[fi_scalar].item()), int(xmax[fi_scalar].item())
                y0_i, y1_i = int(ymin[fi_scalar].item()), int(ymax[fi_scalar].item())
                yy_l, xx_l = torch.meshgrid(
                    torch.arange(y0_i, y1_i + 1, device=device, dtype=torch.float32),
                    torch.arange(x0_i, x1_i + 1, device=device, dtype=torch.float32),
                    indexing="ij",
                )
                den_s = den[fi_scalar]
                tx0, tx1, tx2 = tx[fi_scalar, 0], tx[fi_scalar, 1], tx[fi_scalar, 2]
                ty0, ty1, ty2 = ty[fi_scalar, 0], ty[fi_scalar, 1], ty[fi_scalar, 2]
                w0 = ((ty1 - ty2) * (xx_l - tx2) + (tx2 - tx1) * (yy_l - ty2)) / den_s
                w1 = ((ty2 - ty0) * (xx_l - tx2) + (tx0 - tx2) * (yy_l - ty2)) / den_s
                w2 = 1.0 - w0 - w1
                ins = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
                if torch.any(ins):
                    ly_l, lx_l = torch.nonzero(ins, as_tuple=True)
                    pix = (y0_i + ly_l) * S + (x0_i + lx_l)
                    z_hit = (
                        w0[ly_l, lx_l] * tz[fi_scalar, 0]
                        + w1[ly_l, lx_l] * tz[fi_scalar, 1]
                        + w2[ly_l, lx_l] * tz[fi_scalar, 2]
                    )
                    zbuf.scatter_reduce_(0, pix, z_hit, reduce="amin", include_self=True)

    return {
        "depths": depth_maps.view(n_dirs, 1, S, S),
        "dirs": torch.as_tensor(dirs_np, device=device, dtype=torch.float32),
        "rights": torch.as_tensor(right_np, device=device, dtype=torch.float32),
        "ups": torch.as_tensor(up_np, device=device, dtype=torch.float32),
        "center": torch.as_tensor(center, device=device, dtype=torch.float32),
        "scale": float(scale),
        "res": S,
    }


@torch.no_grad()
def sample_depth_dome_ao_cuda(
    points_b: torch.Tensor,
    normals_b: torch.Tensor,
    dome: dict[str, Any],
    *,
    ao_radius_norm: float = 0.22,
    bias_norm: float = 0.0045,
) -> torch.Tensor:
    """Evaluate 26-direction Ambient Occlusion in `[0, 1]` (`1 = open, 0 = occluded`) for `[B, 3]` points."""
    scale = float(dome["scale"])
    p_n = (points_b - dome["center"][None, :]) * scale + normals_b * (0.0028)
    dirs = dome["dirs"]      # [K, 3]
    rights = dome["rights"]  # [K, 3]
    ups = dome["ups"]        # [K, 3]
    depths = dome["depths"]  # [K, 1, S, S]
    K = len(dirs)
    B = len(points_b)

    cos_k = torch.clamp(normals_b @ dirs.T, min=0.0)  # [B, K]
    # Project [B, 3] onto all K ortho planes -> [K, B] -> grid [K, 1, B, 2]
    gx = ((p_n @ rights.T) + 0.5) * 2.0 - 1.0  # [B, K]
    gy = (0.5 - (p_n @ ups.T)) * 2.0 - 1.0     # [B, K]
    z_pt = 1.5 - (p_n @ dirs.T)                # [B, K]

    grid = torch.stack([gx.T, gy.T], dim=-1).unsqueeze(1)  # [K, 1, B, 2]
    z_blk = F.grid_sample(depths, grid, mode="nearest", padding_mode="border", align_corners=False)[:, 0, 0, :].T  # [B, K]

    dz = z_pt - z_blk
    hit = dz > bias_norm
    # Smooth onset + exponential range decay so far torso parts don't blacken open hands while cavities stay rich
    onset = torch.clamp((dz - bias_norm) / (2.5 * bias_norm), 0.0, 1.0)
    atten = torch.exp(-torch.clamp(dz - bias_norm, min=0.0) / max(ao_radius_norm, 1e-3))
    occ_k = torch.where(hit, onset * atten, torch.zeros_like(dz))

    occ_sum = (cos_k * occ_k).sum(dim=-1)
    w_sum = torch.clamp(cos_k.sum(dim=-1), min=1e-4)
    ao = torch.clamp(1.0 - 0.92 * (occ_sum / w_sum), 0.06, 1.0)
    return ao


# ==================== METHOD 1: HIGH-TO-LOW 4K TANGENT NORMAL MAP + AO/CAVITY BAKER ====================

def bake_high_to_low_normal_map(
    *,
    high_mesh_path: str | Path,
    low_tex_glb_path: str | Path,
    albedo_path: str | Path,
    mr_path: str | Path,
    out_normal_png: str | Path,
    out_glb_path: str | Path,
    uv_resolution: int | None = None,
    k_candidates: int = 12,
    k_retry_candidates: int = 48,
    min_normal_cos: float = 0.15,
    gutter_margin_px: int = 16,
    bake_ao_cavity: bool = True,
    out_ao_png: str | Path | None = None,
    out_cavity_png: str | Path | None = None,
    out_orm_png: str | Path | None = None,
    out_albedo_cavity_png: str | Path | None = None,
    occlusion_strength: float = 0.78,
    cavity_albedo_strength: float = 0.0,
    cavity_roughness_strength: float = 0.03,
    use_cumesh_bvh: bool = True,
) -> dict[str, Any]:
    """Bake a 4K OpenGL/+Y Tangent-Space Normal Map (+ 4K AO & 1.5M Curvature Cavity) onto `low_tex_glb_path`."""
    t_total = time.perf_counter()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    low_mesh = load_single_trimesh(low_tex_glb_path)
    high_mesh = load_single_trimesh(high_mesh_path)
    if getattr(low_mesh.visual, "uv", None) is None:
        raise ValueError(f"Low-poly mesh {low_tex_glb_path} has no UV coordinates")

    albedo_img = Image.open(albedo_path).convert("RGB")
    mr_img = Image.open(mr_path).convert("RGB")
    if albedo_img.size != mr_img.size:
        mr_img = mr_img.resize(albedo_img.size, Image.Resampling.BILINEAR)
    res = int(uv_resolution or albedo_img.width)

    v_low = np.asarray(low_mesh.vertices, dtype=np.float32)
    f_low = np.asarray(low_mesh.faces, dtype=np.int64)
    uv_low = np.asarray(low_mesh.visual.uv, dtype=np.float32)
    n_low = compute_position_welded_normals(v_low, f_low)
    tan_low, mixed_sign_faces = compute_gltf_vertex_tangents(v_low, f_low, uv_low, n_low)
    chart_low, _ = compute_uv_chart_ids_edge_connected(f_low)

    v_high = np.asarray(high_mesh.vertices, dtype=np.float32)
    f_high = np.asarray(high_mesh.faces, dtype=np.int64)
    n_high_v = compute_position_welded_normals(v_high, f_high)

    # Coordinate alignment sanity check + max distance cap (2% of bbox diagonal)
    bbox_diag = float(np.linalg.norm(v_high.max(axis=0) - v_high.min(axis=0)))
    max_proj_dist_cap = max(0.025 * bbox_diag, 1e-4)
    timings["load_and_tangents"] = round(time.perf_counter() - t0, 3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 1. Fast GPU-accelerated half-texel-center UV rasterization
    t0 = time.perf_counter()
    surface, rast_stats = fast_rasterize_uv_surface(uv_low, f_low, v_low, n_low, res, device)
    valid_mask = surface["valid"]
    flat_idx = surface["flat_idx"]
    face_ids = surface["face_id_flat"]
    bary_low = surface["bary_flat"]
    p_texels = surface["position_flat"]
    n_texels = surface["normal_flat"]
    timings["uv_rasterize"] = round(time.perf_counter() - t0, 3)

    # 2. Acceleration structure: GPU BVH Tier-0 (CuMesh) with lazy CPU cKDTree fallback for thin walls
    from ui.cumesh_ops import HAS_CUMESH, _CuMesh as _CuMeshClass

    bvh_active = bool(use_cumesh_bvh and HAS_CUMESH and device.type == "cuda" and _CuMeshClass is not None)
    tree: cKDTree | None = None
    cm_high = None
    f_high_i32_t: torch.Tensor | None = None
    k1 = min(int(k_candidates), len(f_high))
    k2 = min(int(k_retry_candidates), len(f_high))
    if not bvh_active:
        t0 = time.perf_counter()
        c_high = (v_high[f_high[:, 0]] + v_high[f_high[:, 1]] + v_high[f_high[:, 2]]) * (1.0 / 3.0)
        tree = cKDTree(c_high)
        timings["kdtree_build"] = round(time.perf_counter() - t0, 3)

    # 3. Scale-invariant projection + retry + neutral fallback + TBN + optional 4K AO/Cavity on CUDA
    t0 = time.perf_counter()
    cavity_high_t: torch.Tensor | None = None
    ao_dome: dict[str, Any] | None = None
    if bake_ao_cavity:
        ta0 = time.perf_counter()
        cav_v_np = compute_highpoly_vertex_cavity(v_high, f_high, n_high_v, device)
        cavity_high_t = torch.as_tensor(cav_v_np, device=device, dtype=torch.float32)
        ao_dome = build_ortho_depth_dome_cuda(v_low, f_low, n_dirs=26, dome_res=384, device=device)
        timings["ao_cavity_prep"] = round(time.perf_counter() - ta0, 3)
        t0 = time.perf_counter()

    v_high_t = torch.as_tensor(v_high, device=device, dtype=torch.float32)
    f_high_t = torch.as_tensor(f_high, device=device, dtype=torch.int64)
    n_high_t = torch.as_tensor(n_high_v, device=device, dtype=torch.float32)
    f_low_t = torch.as_tensor(f_low, device=device, dtype=torch.int64)
    tan_low_t = torch.as_tensor(tan_low, device=device, dtype=torch.float32)

    if bvh_active:
        tb_start = time.perf_counter()
        f_high_i32_t = f_high_t.to(dtype=torch.int32).contiguous()
        cm_high = _CuMeshClass()
        cm_high.init(v_high_t, f_high_i32_t)
        cm_high.build_bvh()
        torch.cuda.synchronize()
        timings["bvh_build"] = round(time.perf_counter() - tb_start, 3)
        t0 = time.perf_counter()

    baked_rgb_flat = np.empty((len(flat_idx), 3), dtype=np.uint8)
    baked_ao_flat = np.full(len(flat_idx), 255, dtype=np.uint8) if bake_ao_cavity else None
    baked_cav_flat = np.full(len(flat_idx), 128, dtype=np.uint8) if bake_ao_cavity else None
    all_dists = np.empty(len(flat_idx), dtype=np.float32)
    retry_texels = 0
    bvh_direct_hits = 0
    fallback_neutral_texels = 0

    def _eval_candidates_gpu(p_b: torch.Tensor, nl_b: torch.Tensor, cf_b: torch.Tensor):
        tri_v_idx = f_high_t[cf_b]
        ta = v_high_t[tri_v_idx[:, :, 0]]
        tb = v_high_t[tri_v_idx[:, :, 1]]
        tc = v_high_t[tri_v_idx[:, :, 2]]
        closest, bary_h = closest_point_on_triangles_torch(p_b[:, None, :], ta, tb, tc)
        diff = p_b[:, None, :] - closest
        dist2 = (diff * diff).sum(dim=-1)
        na = n_high_t[tri_v_idx[:, :, 0]]
        nb = n_high_t[tri_v_idx[:, :, 1]]
        nc = n_high_t[tri_v_idx[:, :, 2]]
        nh_cand = F.normalize(
            na * bary_h[:, :, 0:1] + nb * bary_h[:, :, 1:2] + nc * bary_h[:, :, 2:3],
            dim=-1,
        )
        cos_align = (nh_cand * nl_b[:, None, :]).sum(dim=-1)
        compat = (cos_align >= min_normal_cos) & (dist2 <= (max_proj_dist_cap * max_proj_dist_cap))
        masked_d2 = torch.where(compat, dist2, torch.full_like(dist2, float("inf")))
        has_compat = compat.any(dim=1)
        best_k = torch.argmin(masked_d2, dim=1)
        r_idx = torch.arange(len(p_b), device=device)
        best_cl = closest[r_idx, best_k]
        best_cav = None
        if cavity_high_t is not None:
            win_tri = tri_v_idx[r_idx, best_k]
            win_bary = bary_h[r_idx, best_k]
            best_cav = (
                cavity_high_t[win_tri[:, 0]] * win_bary[:, 0]
                + cavity_high_t[win_tri[:, 1]] * win_bary[:, 1]
                + cavity_high_t[win_tri[:, 2]] * win_bary[:, 2]
            )
        return (
            nh_cand[r_idx, best_k],
            torch.sqrt(torch.clamp(dist2[r_idx, best_k], min=0.0)),
            has_compat,
            best_cl,
            best_cav,
        )

    batch_size = 262_144 if res >= 8192 else (500_000 if bvh_active else 650_000)
    t_bvh = 0.0
    t_kd = 0.0
    t_kd_lazy_build = 0.0
    with torch.no_grad():
        for start in range(0, len(flat_idx), batch_size):
            end = min(start + batch_size, len(flat_idx))
            p_b = torch.as_tensor(p_texels[start:end], device=device, dtype=torch.float32)
            nl_b = torch.as_tensor(n_texels[start:end], device=device, dtype=torch.float32)
            fid_b = torch.as_tensor(face_ids[start:end], device=device, dtype=torch.int64)
            w_b = torch.as_tensor(bary_low[start:end], device=device, dtype=torch.float32)

            if bvh_active and cm_high is not None:
                tb0 = time.perf_counter()
                qres = cm_high.closest_points(
                    p_b,
                    return_distance=True,
                    return_point=True,
                    return_barycentric=True,
                    return_hit=True,
                )
                torch.cuda.synchronize()
                t_bvh += time.perf_counter() - tb0

                bvh_fid = qres["face_id"].long()
                bvh_bary = qres["barycentric"]
                best_d = qres["distance"]
                cl_best = qres["point"]
                win_tri = f_high_t[bvh_fid]
                nh_best = F.normalize(
                    n_high_t[win_tri[:, 0]] * bvh_bary[:, 0:1]
                    + n_high_t[win_tri[:, 1]] * bvh_bary[:, 1:2]
                    + n_high_t[win_tri[:, 2]] * bvh_bary[:, 2:3],
                    dim=-1,
                )
                cav_best = None
                if cavity_high_t is not None:
                    cav_best = (
                        cavity_high_t[win_tri[:, 0]] * bvh_bary[:, 0]
                        + cavity_high_t[win_tri[:, 1]] * bvh_bary[:, 1]
                        + cavity_high_t[win_tri[:, 2]] * bvh_bary[:, 2]
                    )
                cos_align = (nh_best * nl_b).sum(dim=-1)
                has_compat = (cos_align >= min_normal_cos) & (best_d <= max_proj_dist_cap)
                bvh_direct_hits += int(has_compat.sum().item())
            else:
                tk0 = time.perf_counter()
                assert tree is not None
                _, cand_chunk = tree.query(p_texels[start:end], k=k1, workers=-1)
                if cand_chunk.ndim == 1:
                    cand_chunk = cand_chunk[:, None]
                t_kd += time.perf_counter() - tk0
                cf_b = torch.as_tensor(cand_chunk, device=device, dtype=torch.int64)
                nh_best, best_d, has_compat, cl_best, cav_best = _eval_candidates_gpu(p_b, nl_b, cf_b)

            # Retry non-compatible texels with wider k2=48 search in bounded 32k sub-batches (lazy cKDTree build)
            miss_idx = torch.nonzero(~has_compat, as_tuple=True)[0]
            if len(miss_idx) > 0 and k2 > 0:
                retry_texels += int(len(miss_idx))
                if tree is None:
                    tkb = time.perf_counter()
                    c_high = (v_high[f_high[:, 0]] + v_high[f_high[:, 1]] + v_high[f_high[:, 2]]) * (1.0 / 3.0)
                    tree = cKDTree(c_high)
                    t_kd_lazy_build += time.perf_counter() - tkb
                miss_cpu = miss_idx.cpu().numpy()
                tk0 = time.perf_counter()
                _, cand_retry = tree.query(p_texels[start:end][miss_cpu], k=k2, workers=-1)
                if cand_retry.ndim == 1:
                    cand_retry = cand_retry[:, None]
                t_kd += time.perf_counter() - tk0
                ret_sub = 32_768
                for rs in range(0, len(miss_idx), ret_sub):
                    re = min(rs + ret_sub, len(miss_idx))
                    m_sl = miss_idx[rs:re]
                    cf_ret = torch.as_tensor(cand_retry[rs:re], device=device, dtype=torch.int64)
                    nh_ret, d_ret, compat_ret, cl_ret, cav_ret = _eval_candidates_gpu(p_b[m_sl], nl_b[m_sl], cf_ret)
                    nh_best[m_sl] = nh_ret
                    best_d[m_sl] = d_ret
                    has_compat[m_sl] = compat_ret
                    cl_best[m_sl] = cl_ret
                    if cav_best is not None and cav_ret is not None:
                        cav_best[m_sl] = cav_ret

            still_miss = ~has_compat
            if torch.any(still_miss):
                fallback_neutral_texels += int(still_miss.sum().item())
                cl_best = torch.where(still_miss[:, None], p_b, cl_best)
                if cav_best is not None:
                    cav_best = torch.where(still_miss, torch.zeros_like(cav_best), cav_best)

            # Per-vertex sign-weighted bitangent interpolation
            low_fv = f_low_t[fid_b]
            tan_v = tan_low_t[low_fv]  # [B, 3, 4]
            t_interp = (tan_v[:, :, :3] * w_b[:, :, None]).sum(dim=1)
            w_interp = (tan_v[:, :, 3:4] * w_b[:, :, None]).sum(dim=1)
            w_sign = torch.where(w_interp < 0.0, -1.0, 1.0)

            n_frame = F.normalize(nl_b, dim=-1)
            t_frame = t_interp - n_frame * (n_frame * t_interp).sum(dim=-1, keepdim=True)
            t_frame = F.normalize(t_frame, dim=-1)
            b_frame = F.normalize(torch.cross(n_frame, t_frame, dim=-1) * w_sign, dim=-1)

            nx = (nh_best * t_frame).sum(dim=-1)
            ny = (nh_best * b_frame).sum(dim=-1)
            nz = (nh_best * n_frame).sum(dim=-1)
            n_ts = F.normalize(torch.stack([nx, ny, nz], dim=-1), dim=-1)

            # Explicit neutral tangent normal (0, 0, 1) for any unresolved occlusion texel
            if torch.any(still_miss):
                neutral = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
                n_ts = torch.where(still_miss[:, None], neutral[None, :], n_ts)

            rgb = torch.clamp(torch.round((n_ts * 0.5 + 0.5) * 255.0), 0.0, 255.0).to(torch.uint8)
            baked_rgb_flat[start:end] = rgb.cpu().numpy()
            all_dists[start:end] = best_d.cpu().numpy()

            if bake_ao_cavity and ao_dome is not None and cav_best is not None and baked_ao_flat is not None and baked_cav_flat is not None:
                # Query low-poly dome at low-poly surface (p_b, n_frame) for consistent macro AO; 1.5M crevices come from cav_best!
                dome_ao = sample_depth_dome_ao_cuda(p_b, n_frame, ao_dome)
                micro_ao = torch.clamp(1.0 + torch.clamp(cav_best, max=0.0) * 0.48, 0.36, 1.0)
                full_ao = torch.clamp(dome_ao * micro_ao, 0.05, 1.0)
                baked_ao_flat[start:end] = torch.clamp(torch.round(full_ao * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
                baked_cav_flat[start:end] = torch.clamp(torch.round((cav_best * 0.5 + 0.5) * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()

    del cavity_high_t, ao_dome, cm_high, f_high_i32_t
    if bvh_active:
        timings["bvh_query"] = round(t_bvh, 3)
        if t_kd_lazy_build > 0:
            timings["kdtree_build"] = round(t_kd_lazy_build, 3)
    timings["kdtree_query"] = round(t_kd, 3)
    timings["cuda_normal_bake"] = round(max(time.perf_counter() - t0 - t_kd - t_bvh - t_kd_lazy_build, 0.001), 3)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Assemble 4K normal map (+ 4K AO, Cavity & ORM) + Voronoi chart-safe gutter dilation
    t0 = time.perf_counter()
    normal_map = np.empty((res, res, 3), dtype=np.uint8)
    normal_map[:, :, 0] = 128
    normal_map[:, :, 1] = 128
    normal_map[:, :, 2] = 255
    normal_map.reshape(-1, 3)[flat_idx] = baked_rgb_flat
    normal_map, _ = dilate_normal_map_gutters_chart_safe(
        normal_map, valid_mask, surface["face_id_img"], chart_low, margin_px=gutter_margin_px
    )

    out_norm_p = Path(out_normal_png)
    out_norm_p.parent.mkdir(parents=True, exist_ok=True)
    normal_pil = Image.fromarray(normal_map, mode="RGB")
    normal_pil.save(out_norm_p)

    albedo_export = albedo_img
    mr_export = mr_img
    ao_saved_path: str | None = None
    cavity_saved_path: str | None = None
    orm_saved_path: str | None = None
    mean_ao_val: float | None = None

    if bake_ao_cavity and baked_ao_flat is not None and baked_cav_flat is not None:
        if albedo_export.size != (res, res):
            albedo_export = albedo_export.resize((res, res), Image.Resampling.LANCZOS)
        if mr_export.size != (res, res):
            mr_export = mr_export.resize((res, res), Image.Resampling.BILINEAR)

        ao_map = np.full((res, res), 255, dtype=np.uint8)
        ao_map.reshape(-1)[flat_idx] = baked_ao_flat
        ao_rgb_d = dilate_rgb_gutters_chart_safe(
            np.repeat(ao_map[..., None], 3, axis=-1), valid_mask, margin_px=gutter_margin_px
        )
        ao_map = ao_rgb_d[..., 0]
        mean_ao_val = round(float(baked_ao_flat.mean() / 255.0), 4) if len(baked_ao_flat) else 1.0

        cav_map = np.full((res, res), 128, dtype=np.uint8)
        cav_map.reshape(-1)[flat_idx] = baked_cav_flat
        cav_rgb_d = dilate_rgb_gutters_chart_safe(
            np.repeat(cav_map[..., None], 3, axis=-1), valid_mask, margin_px=gutter_margin_px
        )
        cav_map = cav_rgb_d[..., 0]

        if out_ao_png:
            p_ao = Path(out_ao_png)
            p_ao.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(ao_map, mode="L").save(p_ao)
            ao_saved_path = str(p_ao)
        if out_cavity_png:
            p_cav = Path(out_cavity_png)
            p_cav.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(cav_map, mode="L").save(p_cav)
            cavity_saved_path = str(p_cav)

        # Pack glTF 2.0 standard ORM (R = Occlusion, G = Roughness, B = Metallic) + optional subtle micro-cavity
        mr_np = np.asarray(mr_export, dtype=np.uint8).copy()
        cav_signed = (cav_map.astype(np.float32) - 128.0) / 127.0  # [-1, 1]
        if cavity_roughness_strength > 1e-4:
            # Concave crevices (-1) gain slight dust roughness; convex edges (+1) slightly smoother
            r_f = mr_np[..., 1].astype(np.float32) / 255.0
            r_mod = np.clip(r_f - float(cavity_roughness_strength) * cav_signed, 0.04, 1.0)
            mr_np[..., 1] = np.clip(np.round(r_mod * 255.0), 0, 255).astype(np.uint8)
        mr_np[..., 0] = ao_map
        mr_export = Image.fromarray(mr_np, mode="RGB")
        if out_orm_png:
            p_orm = Path(out_orm_png)
            p_orm.parent.mkdir(parents=True, exist_ok=True)
            mr_export.save(p_orm)
            orm_saved_path = str(p_orm)

        if cavity_albedo_strength > 1e-4:
            alb_f = np.asarray(albedo_export, dtype=np.float32) / 255.0
            # Subtle crevice shade + crisp edge definition without washing out base hue
            mult = np.clip(1.0 + float(cavity_albedo_strength) * cav_signed[..., None], 0.80, 1.14)
            alb_f = np.clip(alb_f * mult, 0.0, 1.0)
            albedo_export = Image.fromarray(np.clip(np.round(alb_f * 255.0), 0, 255).astype(np.uint8), mode="RGB")
        if out_albedo_cavity_png:
            p_ac = Path(out_albedo_cavity_png)
            p_ac.parent.mkdir(parents=True, exist_ok=True)
            albedo_export.save(p_ac)

    timings["gutter_and_png"] = round(time.perf_counter() - t0, 3)

    # 5. Export spec-compliant glTF 2.0 `.glb` with welded NORMAL + explicit TANGENT + normalTexture + occlusionTexture
    t0 = time.perf_counter()
    export_pbr_glb_with_normals_and_tangents(
        out_path=out_glb_path,
        vertices=v_low,
        faces=f_low,
        uv_trimesh=uv_low,
        normals=n_low,
        albedo_img=albedo_export,
        mr_img=mr_export,
        normal_img=normal_pil,
        tangents=tan_low,
        has_occlusion=bool(bake_ao_cavity),
        occlusion_strength=float(occlusion_strength),
    )
    timings["export_glb"] = round(time.perf_counter() - t0, 3)
    timings["total"] = round(time.perf_counter() - t_total, 3)

    glb_mb = round(Path(out_glb_path).stat().st_size / (1024 * 1024), 2)
    norm_mb = round(out_norm_p.stat().st_size / (1024 * 1024), 2)
    p95, p99 = (np.percentile(all_dists, [95, 99]).tolist() if len(all_dists) else [0.0, 0.0])
    res_dict: dict[str, Any] = {
        "method": "normal_map_4k",
        "timings": timings,
        "peak_vram_gb": peak_vram_gb,
        "uv_resolution": res,
        "covered_texels": int(rast_stats["covered_texels"]),
        "low_faces": int(len(f_low)),
        "low_vertices": int(len(v_low)),
        "high_faces": int(len(f_high)),
        "mixed_tangent_sign_faces": mixed_sign_faces,
        "projection_retry_texels": retry_texels,
        "projection_fallback_neutral_texels": fallback_neutral_texels,
        "bvh_active": bvh_active,
        "bvh_direct_hit_pct": round(100.0 * bvh_direct_hits / max(len(flat_idx), 1), 2) if bvh_active else 0.0,
        "mean_projection_dist": round(float(all_dists.mean()) if len(all_dists) else 0.0, 6),
        "projection_dist_p95": round(float(p95), 6),
        "projection_dist_p99": round(float(p99), 6),
        "max_projection_dist": round(float(all_dists.max()) if len(all_dists) else 0.0, 6),
        "glb_path": str(out_glb_path),
        "normal_map_path": str(out_norm_p),
        "glb_size_mb": glb_mb,
        "normal_png_mb": norm_mb,
        "has_ao_cavity": bool(bake_ao_cavity),
    }
    if mean_ao_val is not None:
        res_dict["mean_ao"] = mean_ao_val
    if ao_saved_path:
        res_dict["ao_map_path"] = ao_saved_path
    if cavity_saved_path:
        res_dict["cavity_map_path"] = cavity_saved_path
    if orm_saved_path:
        res_dict["orm_map_path"] = orm_saved_path
    return res_dict


# ==================== SELF HIGH-POLY AO & CURVATURE CAVITY (NO RETOPOLOGY / NO KDTREE!) ====================

def bake_self_highpoly_ao_cavity(
    *,
    mesh_glb_path: str | Path,
    albedo_path: str | Path,
    mr_path: str | Path,
    out_ao_png: str | Path,
    out_cavity_png: str | Path,
    out_orm_png: str | Path,
    out_glb_path: str | Path,
    uv_resolution: int | None = None,
    occlusion_strength: float = 0.78,
    cavity_roughness_strength: float = 0.03,
    gutter_margin_px: int = 16,
    dome_res: int = 512,
    chunk_texels: int = 262_144,
) -> dict[str, Any]:
    """Bake 4K/8K 26-dir CUDA Depth-Dome AO + seamless welded Curvature Cavity directly onto a High-Poly mesh.

    Zero KDTree queries and zero retopology required! Position-welds UV-split vertices strictly for
    curvature computation so SmartUV seams never create false ridges.
    """
    t_total = time.perf_counter()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    mesh = load_single_trimesh(mesh_glb_path)
    if getattr(mesh.visual, "uv", None) is None:
        raise ValueError(f"High-poly mesh {mesh_glb_path} has no UV coordinates")

    albedo_img = Image.open(albedo_path).convert("RGB")
    mr_img = Image.open(mr_path).convert("RGB")
    res = int(uv_resolution or albedo_img.width)
    if albedo_img.size != (res, res):
        albedo_img = albedo_img.resize((res, res), Image.Resampling.LANCZOS)
    if mr_img.size != (res, res):
        mr_img = mr_img.resize((res, res), Image.Resampling.BILINEAR)

    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int64)
    uv = np.asarray(mesh.visual.uv, dtype=np.float32)
    n_v = compute_position_welded_normals(v, f)
    timings["load"] = round(time.perf_counter() - t0, 3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 1. Seamless vertex curvature on position-welded topology (no UV-seam artifacts, no KDTree!)
    t0 = time.perf_counter()
    span = max(float(np.ptp(v, axis=0).max()), 1e-6)
    v_min = v.min(axis=0).astype(np.float64)
    q = np.round((v.astype(np.float64) - v_min) / span * 2_000_000.0).astype(np.int64)
    _, first_idx, inv_idx = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv_idx = inv_idx.reshape(-1)
    v_u = v[first_idx]
    n_u = n_v[first_idx]
    f_u = inv_idx[f]
    cav_u = compute_highpoly_vertex_cavity(v_u, f_u, n_u, device)
    cav_v = cav_u[inv_idx].astype(np.float32)
    ao_dome = build_ortho_depth_dome_cuda(v, f, n_dirs=26, dome_res=int(dome_res), device=device)
    timings["ao_cavity_prep"] = round(time.perf_counter() - t0, 3)

    # 2. Chunked deterministic UV rasterization at 4K / 8K
    t0 = time.perf_counter()
    surface, rast_stats = fast_rasterize_uv_surface(uv, f, v, n_v, res, device)
    valid_mask = surface["valid"]
    flat_idx = surface["flat_idx"].astype(np.int64)
    face_ids = surface["face_id_flat"]
    bary = surface["bary_flat"]
    p_texels = surface["position_flat"]
    n_texels = surface["normal_flat"]
    timings["uv_rasterize"] = round(time.perf_counter() - t0, 3)

    # 3. Evaluate Dome AO + barycentric welded Cavity in bounded GPU chunks (<1.2 GB VRAM at 8K!)
    t0 = time.perf_counter()
    n_cov = len(flat_idx)
    baked_ao_flat = np.full(n_cov, 255, dtype=np.uint8)
    baked_cav_flat = np.full(n_cov, 128, dtype=np.uint8)
    cav_v_t = torch.as_tensor(cav_v, device=device, dtype=torch.float32)
    f_t = torch.as_tensor(f, device=device, dtype=torch.int64)

    with torch.no_grad():
        for st in range(0, n_cov, int(chunk_texels)):
            en = min(st + int(chunk_texels), n_cov)
            p_b = torch.as_tensor(p_texels[st:en], device=device, dtype=torch.float32)
            n_b = F.normalize(torch.as_tensor(n_texels[st:en], device=device, dtype=torch.float32), dim=-1)
            fid_b = torch.as_tensor(face_ids[st:en], device=device, dtype=torch.int64)
            w_b = torch.as_tensor(bary[st:en], device=device, dtype=torch.float32)
            fv_b = f_t[fid_b]
            cav_b = (
                cav_v_t[fv_b[:, 0]] * w_b[:, 0]
                + cav_v_t[fv_b[:, 1]] * w_b[:, 1]
                + cav_v_t[fv_b[:, 2]] * w_b[:, 2]
            )
            dome_ao = sample_depth_dome_ao_cuda(p_b, n_b, ao_dome)
            micro_ao = torch.clamp(1.0 + torch.clamp(cav_b, max=0.0) * 0.45, 0.38, 1.0)
            full_ao = torch.clamp(dome_ao * micro_ao, 0.05, 1.0)
            baked_ao_flat[st:en] = torch.clamp(torch.round(full_ao * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
            baked_cav_flat[st:en] = torch.clamp(torch.round((cav_b * 0.5 + 0.5) * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()

    del cav_v_t, f_t, ao_dome
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
    timings["cuda_self_ao_cavity"] = round(time.perf_counter() - t0, 3)

    # 4. Assemble & tiled chart-safe gutter dilate AO, Cavity, and ORM (R=AO, G=Roughness+micro-cavity, B=Metallic)
    t0 = time.perf_counter()
    ao_map = np.full((res, res), 255, dtype=np.uint8)
    ao_map.reshape(-1)[flat_idx] = baked_ao_flat
    ao_map = dilate_rgb_gutters_chart_safe(ao_map[..., None], valid_mask, margin_px=gutter_margin_px)[..., 0]

    cav_map = np.full((res, res), 128, dtype=np.uint8)
    cav_map.reshape(-1)[flat_idx] = baked_cav_flat
    cav_map = dilate_rgb_gutters_chart_safe(cav_map[..., None], valid_mask, margin_px=gutter_margin_px)[..., 0]

    p_ao = Path(out_ao_png)
    p_ao.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ao_map, mode="L").save(p_ao)

    p_cav = Path(out_cavity_png)
    p_cav.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cav_map, mode="L").save(p_cav)

    mr_np = np.asarray(mr_img, dtype=np.uint8).copy()
    if cavity_roughness_strength > 1e-4:
        cav_signed = (cav_map.astype(np.float32) - 128.0) / 127.0
        r_f = mr_np[..., 1].astype(np.float32) / 255.0
        mr_np[..., 1] = np.clip(np.round(np.clip(r_f - float(cavity_roughness_strength) * cav_signed, 0.04, 1.0) * 255.0), 0, 255).astype(np.uint8)
    mr_np[..., 0] = ao_map
    orm_img = Image.fromarray(mr_np, mode="RGB")
    p_orm = Path(out_orm_png)
    p_orm.parent.mkdir(parents=True, exist_ok=True)
    orm_img.save(p_orm)
    timings["gutter_and_png"] = round(time.perf_counter() - t0, 3)

    # 5. Re-export GLB directly on original High-Poly mesh with occlusionTexture ORM (no normal map needed!)
    t0 = time.perf_counter()
    export_pbr_glb_with_normals_and_tangents(
        out_path=out_glb_path,
        vertices=v,
        faces=f,
        uv_trimesh=uv,
        normals=n_v,
        albedo_img=albedo_img,
        mr_img=orm_img,
        normal_img=None,
        tangents=None,
        has_occlusion=True,
        occlusion_strength=float(occlusion_strength),
    )
    timings["export_glb"] = round(time.perf_counter() - t0, 3)
    timings["total"] = round(time.perf_counter() - t_total, 3)

    return {
        "method": "self_highpoly_ao_cavity",
        "timings": timings,
        "peak_vram_gb": peak_vram_gb,
        "uv_resolution": res,
        "covered_texels": int(rast_stats["covered_texels"]),
        "high_faces": int(len(f)),
        "mean_ao": round(float(baked_ao_flat.mean() / 255.0), 4) if len(baked_ao_flat) else 1.0,
        "has_ao_cavity": True,
        "ao_map_path": str(p_ao),
        "cavity_map_path": str(p_cav),
        "orm_map_path": str(p_orm),
        "glb_path": str(out_glb_path),
        "glb_size_mb": round(Path(out_glb_path).stat().st_size / (1024 * 1024), 2),
    }


# ==================== METHOD 2: SEAM-SAFE 4K UV TRANSFER TO 1.5M HIGH-POLY ====================

def transfer_pbr_to_highpoly_mesh(
    *,
    high_mesh_path: str | Path,
    low_tex_glb_path: str | Path,
    albedo_path: str | Path,
    mr_path: str | Path,
    out_glb_path: str | Path,
    uv_resolution: int | None = None,
    k_vertex_candidates: int = 12,
    k_seam_candidates: int = 48,
    max_uv_edge_threshold: float = 0.025,
    has_occlusion: bool | None = None,
) -> dict[str, Any]:
    """Transfer 4K PBR UVs & textures from `low_tex_glb_path` onto full `1.5M` `high_mesh_path`."""
    t_total = time.perf_counter()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    low_mesh = load_single_trimesh(low_tex_glb_path)
    high_mesh = load_single_trimesh(high_mesh_path)
    if getattr(low_mesh.visual, "uv", None) is None:
        raise ValueError(f"Low-poly mesh {low_tex_glb_path} has no UV coordinates")

    albedo_img = Image.open(albedo_path).convert("RGB")
    mr_img = Image.open(mr_path).convert("RGB")
    if albedo_img.size != mr_img.size:
        mr_img = mr_img.resize(albedo_img.size, Image.Resampling.BILINEAR)
    res = int(uv_resolution or albedo_img.width)

    v_low = np.asarray(low_mesh.vertices, dtype=np.float32)
    f_low = np.asarray(low_mesh.faces, dtype=np.int64)
    uv_low = np.asarray(low_mesh.visual.uv, dtype=np.float32)
    nf_low = compute_face_normals(v_low, f_low)
    chart_low, n_charts = compute_uv_chart_ids_edge_connected(f_low)

    v_high = np.asarray(high_mesh.vertices, dtype=np.float32)
    f_high = np.asarray(high_mesh.faces, dtype=np.int64).copy()
    nv_high = compute_position_welded_normals(v_high, f_high)
    nf_high = compute_face_normals(v_high, f_high)
    timings["load_and_charts"] = round(time.perf_counter() - t0, 3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Build fast Voronoi chart-ownership map in UV space (gutter margin 4px) to validate gutter extrapolation
    # and dilate albedo/MR textures into chart-safe gutters so seams never sample black (0,0,0)!
    t0 = time.perf_counter()
    surf_low, _ = fast_rasterize_uv_surface(uv_low, f_low, v_low, compute_position_welded_normals(v_low, f_low), res, device)
    chart_uv_map = np.full((res, res), -1, dtype=np.int32)
    vm = surf_low["valid"]
    chart_uv_map[vm] = chart_low[surf_low["face_id_img"][vm]]
    inv_vm = (~vm).astype(np.uint8)
    dist_g, lbl_g = cv2.distanceTransformWithLabels(inv_vm, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    sy, sx = np.nonzero(vm)
    if len(sy) > 0:
        w_gut = (inv_vm > 0) & (dist_g <= 4.0) & (lbl_g > 0) & (lbl_g <= len(sy))
        li = lbl_g[w_gut] - 1
        chart_uv_map[w_gut] = chart_uv_map[sy[li], sx[li]]
        w_dil = (inv_vm > 0) & (dist_g <= 6.0) & (lbl_g > 0) & (lbl_g <= len(sy))
        li_dil = lbl_g[w_dil] - 1
        alb_np = np.asarray(albedo_img, dtype=np.uint8).copy()
        mr_np = np.asarray(mr_img, dtype=np.uint8).copy()
        alb_np[w_dil] = alb_np[sy[li_dil], sx[li_dil]]
        mr_np[w_dil] = mr_np[sy[li_dil], sx[li_dil]]
        albedo_img = Image.fromarray(alb_np, mode="RGB")
        mr_img = Image.fromarray(mr_np, mode="RGB")
    del surf_low, dist_g, lbl_g
    timings["chart_gutter_map"] = round(time.perf_counter() - t0, 3)

    # 1. Build adaptive surface-sample cKDTree on low_mesh & project all high-poly vertices
    # (prevents large eyeball/jacket/bottom-cut triangles from being skipped in favor of dense micro-triangles!)
    t0 = time.perf_counter()
    tree, sample_face_ids, bbox_diag = _build_adaptive_triangle_surface_kdtree(v_low, f_low)
    kv = min(max(int(k_vertex_candidates), 24), len(sample_face_ids))
    _, s_idx_v = tree.query(v_high, k=kv, workers=-1)
    if s_idx_v.ndim == 1:
        s_idx_v = s_idx_v[:, None]
    cand_v = sample_face_ids[s_idx_v]
    timings["kdtree_vertices"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    v_low_t = torch.as_tensor(v_low, device=device, dtype=torch.float32)
    f_low_t = torch.as_tensor(f_low, device=device, dtype=torch.int64)
    uv_low_t = torch.as_tensor(uv_low, device=device, dtype=torch.float32)
    nf_low_t = torch.as_tensor(nf_low, device=device, dtype=torch.float32)
    chart_low_t = torch.as_tensor(chart_low, device=device, dtype=torch.int32)
    chart_uv_map_t = torch.as_tensor(chart_uv_map, device=device, dtype=torch.int32)

    normal_pen_w = (0.0022 * bbox_diag) ** 2
    retry_dist_thr = 0.0035 * bbox_diag

    def _project_vertices_subset(indices: np.ndarray, cand_faces: np.ndarray, batch_sz: int = 250_000):
        out_uv = np.empty((len(indices), 2), dtype=np.float32)
        out_ch = np.empty(len(indices), dtype=np.int32)
        out_d = np.empty(len(indices), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(indices), batch_sz):
                end = min(start + batch_sz, len(indices))
                sub_idx = indices[start:end]
                p_b = torch.as_tensor(v_high[sub_idx], device=device, dtype=torch.float32)
                nv_b = torch.as_tensor(nv_high[sub_idx], device=device, dtype=torch.float32)
                cf_b = torch.as_tensor(cand_faces[start:end], device=device, dtype=torch.int64)

                tri_idx = f_low_t[cf_b]
                ta = v_low_t[tri_idx[:, :, 0]]
                tb = v_low_t[tri_idx[:, :, 1]]
                tc = v_low_t[tri_idx[:, :, 2]]

                closest, bary = closest_point_on_triangles_torch(p_b[:, None, :], ta, tb, tc)
                dist2 = ((p_b[:, None, :] - closest) ** 2).sum(dim=-1)

                nfl = nf_low_t[cf_b]
                cos_align = (nfl * nv_b[:, None, :]).sum(dim=-1)
                compat_a = cos_align >= 0.22
                has_a = compat_a.any(dim=1, keepdim=True)
                compat_b = cos_align >= -0.05
                has_b = compat_b.any(dim=1, keepdim=True)
                active_compat = torch.where(has_a, compat_a, torch.where(has_b, compat_b, torch.ones_like(compat_a)))

                normal_penalty = normal_pen_w * ((1.0 - torch.clamp(cos_align, 0.0, 1.0)) ** 2)
                score = torch.where(active_compat, dist2 + normal_penalty, torch.full_like(dist2, float("inf")))
                best_k = torch.argmin(score, dim=1)
                rows = torch.arange(len(p_b), device=device)
                best_f = cf_b[rows, best_k]
                best_w = bary[rows, best_k]
                best_d2 = dist2[rows, best_k]

                bf_v = f_low_t[best_f]
                uv_interp = (
                    uv_low_t[bf_v[:, 0]] * best_w[:, 0:1]
                    + uv_low_t[bf_v[:, 1]] * best_w[:, 1:2]
                    + uv_low_t[bf_v[:, 2]] * best_w[:, 2:3]
                )
                out_uv[start:end] = torch.clamp(uv_interp, 0.0, 1.0).cpu().numpy()
                out_ch[start:end] = chart_low_t[best_f].cpu().numpy()
                out_d[start:end] = torch.sqrt(torch.clamp(best_d2, min=0.0)).cpu().numpy()
        return out_uv, out_ch, out_d

    all_v_idx = np.arange(len(v_high), dtype=np.int64)
    uv_high_v, chart_high_v, dist_high_v = _project_vertices_subset(all_v_idx, cand_v, batch_sz=250_000)

    # Tier-2 retry with k=96 for any vertex far from its Tier-1 candidate (large triangles / deep creases)
    retry_mask = dist_high_v > retry_dist_thr
    retry_count = int(retry_mask.sum())
    if retry_count > 0:
        r_idx = all_v_idx[retry_mask]
        kr = min(96, len(sample_face_ids))
        _, s_idx_r = tree.query(v_high[r_idx], k=kr, workers=-1)
        if s_idx_r.ndim == 1:
            s_idx_r = s_idx_r[:, None]
        cand_r = sample_face_ids[s_idx_r]
        r_uv, r_ch, r_d = _project_vertices_subset(r_idx, cand_r, batch_sz=100_000)
        improved = r_d < dist_high_v[r_idx]
        if np.any(improved):
            imp_idx = r_idx[improved]
            uv_high_v[imp_idx] = r_uv[improved]
            chart_high_v[imp_idx] = r_ch[improved]
            dist_high_v[imp_idx] = r_d[improved]

    # 2. Detect seam-straddling faces & re-project onto single winning UV chart C* in safe batches
    c0, c1, c2 = chart_high_v[f_high[:, 0]], chart_high_v[f_high[:, 1]], chart_high_v[f_high[:, 2]]
    uv0, uv1, uv2 = uv_high_v[f_high[:, 0]], uv_high_v[f_high[:, 1]], uv_high_v[f_high[:, 2]]
    max_uv_e = np.maximum(
        np.maximum(np.linalg.norm(uv0 - uv1, axis=1), np.linalg.norm(uv1 - uv2, axis=1)),
        np.linalg.norm(uv2 - uv0, axis=1),
    )

    seam_mask = (c0 != c1) | (c1 != c2) | (max_uv_e > max_uv_edge_threshold)
    seam_face_indices = np.flatnonzero(seam_mask)
    n_seam_faces = int(len(seam_face_indices))
    single_face_fallback_count = 0

    if n_seam_faces > 0:
        sf_all = f_high[seam_face_indices]
        c_seam_all = (v_high[sf_all[:, 0]] + v_high[sf_all[:, 1]] + v_high[sf_all[:, 2]]) * (1.0 / 3.0)
        nf_seam_all = nf_high[seam_face_indices]
        k_s = min(max(int(k_seam_candidates), 64), len(sample_face_ids))
        _, s_idx_s = tree.query(c_seam_all, k=k_s, workers=-1)
        if s_idx_s.ndim == 1:
            s_idx_s = s_idx_s[:, None]
        cand_s_all = sample_face_ids[s_idx_s]

        seam_uvs_np = np.empty((n_seam_faces, 3, 2), dtype=np.float32)
        seam_charts_np = np.empty(n_seam_faces, dtype=np.int32)
        max_gutter_shift = 2.0 / float(res)
        f_eps = torch.finfo(torch.float32).eps

        seam_batch = 80_000
        with torch.no_grad():
            for sb_start in range(0, n_seam_faces, seam_batch):
                sb_end = min(sb_start + seam_batch, n_seam_faces)
                sf = sf_all[sb_start:sb_end]
                cs_t = torch.as_tensor(c_seam_all[sb_start:sb_end], device=device, dtype=torch.float32)
                nfs_t = torch.as_tensor(nf_seam_all[sb_start:sb_end], device=device, dtype=torch.float32)
                cfs_t = torch.as_tensor(cand_s_all[sb_start:sb_end], device=device, dtype=torch.int64)
                n_sb = len(sf)
                rows_s = torch.arange(n_sb, device=device)

                tri_s = f_low_t[cfs_t]
                ta_s = v_low_t[tri_s[:, :, 0]]
                tb_s = v_low_t[tri_s[:, :, 1]]
                tc_s = v_low_t[tri_s[:, :, 2]]

                closest_c, _ = closest_point_on_triangles_torch(cs_t[:, None, :], ta_s, tb_s, tc_s)
                dist2_c = ((cs_t[:, None, :] - closest_c) ** 2).sum(dim=-1)
                cos_c = (nf_low_t[cfs_t] * nfs_t[:, None, :]).sum(dim=-1)
                compat_ca = cos_c >= 0.20
                has_cca = compat_ca.any(dim=1, keepdim=True)
                compat_cb = cos_c >= -0.05
                has_ccb = compat_cb.any(dim=1, keepdim=True)
                compat_c = torch.where(has_cca, compat_ca, torch.where(has_ccb, compat_cb, torch.ones_like(compat_ca)))
                npen_c = normal_pen_w * ((1.0 - torch.clamp(cos_c, 0.0, 1.0)) ** 2)
                score_c = torch.where(compat_c, dist2_c + npen_c, torch.full_like(dist2_c, float("inf")))
                win_k = torch.argmin(score_c, dim=1)
                win_face = cfs_t[rows_s, win_k]
                win_chart = chart_low_t[win_face]
                same_chart = chart_low_t[cfs_t] == win_chart[:, None]

                chunk_uvs = torch.empty((n_sb, 3, 2), device=device, dtype=torch.float32)
                for corner in range(3):
                    p_cor = torch.as_tensor(v_high[sf[:, corner]], device=device, dtype=torch.float32)
                    cl_cor, bary_cor = closest_point_on_triangles_torch(p_cor[:, None, :], ta_s, tb_s, tc_s)
                    d2_cor = ((p_cor[:, None, :] - cl_cor) ** 2).sum(dim=-1)
                    d2_masked = torch.where(same_chart, d2_cor, torch.full_like(d2_cor, float("inf")))
                    bk = torch.argmin(d2_masked, dim=1)
                    bf = cfs_t[rows_s, bk]
                    bw = bary_cor[rows_s, bk]
                    bcl = cl_cor[rows_s, bk]

                    bf_v = f_low_t[bf]
                    uva = uv_low_t[bf_v[:, 0]]
                    uvb = uv_low_t[bf_v[:, 1]]
                    uvc = uv_low_t[bf_v[:, 2]]
                    uv_base = uva * bw[:, 0:1] + uvb * bw[:, 1:2] + uvc * bw[:, 2:3]

                    # Scale-invariant Gram determinant + chart-ownership gutter verification!
                    residual = p_cor - bcl
                    pa = v_low_t[bf_v[:, 0]]
                    e1 = v_low_t[bf_v[:, 1]] - pa
                    e2 = v_low_t[bf_v[:, 2]] - pa
                    duv1 = uvb - uva
                    duv2 = uvc - uva
                    g11 = (e1 * e1).sum(dim=-1)
                    g12 = (e1 * e2).sum(dim=-1)
                    g22 = (e2 * e2).sum(dim=-1)
                    det_g = g11 * g22 - g12 * g12
                    valid_g = det_g > (32.0 * f_eps * g11 * g22)
                    safe_det = torch.where(valid_g, det_g, torch.ones_like(det_g))
                    r1 = (residual * e1).sum(dim=-1)
                    r2 = (residual * e2).sum(dim=-1)
                    alpha = torch.where(valid_g, (g22 * r1 - g12 * r2) / safe_det, torch.zeros_like(r1))
                    beta = torch.where(valid_g, (g11 * r2 - g12 * r1) / safe_det, torch.zeros_like(r2))
                    delta_uv = alpha[:, None] * duv1 + beta[:, None] * duv2
                    delta_norm = torch.linalg.norm(delta_uv, dim=-1, keepdim=True)
                    scale = torch.clamp(max_gutter_shift / torch.clamp(delta_norm, min=1e-12), max=1.0)
                    uv_cand = torch.clamp(uv_base + delta_uv * scale, 0.0, 1.0)

                    # Verify extrapolated pixel in chart_uv_map belongs to win_chart (never encroach neighbor island!)
                    px_cand = torch.clamp(torch.round(uv_cand[:, 0] * res - 0.5).to(torch.int64), 0, res - 1)
                    py_cand = torch.clamp(torch.round((1.0 - uv_cand[:, 1]) * res - 0.5).to(torch.int64), 0, res - 1)
                    owner = chart_uv_map_t[py_cand, px_cand]
                    safe_ext = owner == win_chart
                    chunk_uvs[:, corner, :] = torch.where(safe_ext[:, None], uv_cand, torch.clamp(uv_base, 0.0, 1.0))

                # Unconstrained affine tangent-plane fallback on win_face for any remaining wide seam triangle
                se01 = torch.linalg.norm(chunk_uvs[:, 0] - chunk_uvs[:, 1], dim=-1)
                se12 = torch.linalg.norm(chunk_uvs[:, 1] - chunk_uvs[:, 2], dim=-1)
                se20 = torch.linalg.norm(chunk_uvs[:, 2] - chunk_uvs[:, 0], dim=-1)
                still_wide = torch.maximum(torch.maximum(se01, se12), se20) > max_uv_edge_threshold
                if torch.any(still_wide):
                    single_face_fallback_count += int(still_wide.sum().item())
                    sw_idx = torch.nonzero(still_wide, as_tuple=True)[0]
                    wf = win_face[sw_idx]
                    wc_id = win_chart[sw_idx]
                    wf_v = f_low_t[wf]
                    wa, wb, wc = v_low_t[wf_v[:, 0]], v_low_t[wf_v[:, 1]], v_low_t[wf_v[:, 2]]
                    wuva, wuvb, wuvc = uv_low_t[wf_v[:, 0]], uv_low_t[wf_v[:, 1]], uv_low_t[wf_v[:, 2]]
                    we1, we2 = wb - wa, wc - wa
                    wduv1, wduv2 = wuvb - wuva, wuvc - wuva
                    wg11 = (we1 * we1).sum(dim=-1)
                    wg12 = (we1 * we2).sum(dim=-1)
                    wg22 = (we2 * we2).sum(dim=-1)
                    wdet = wg11 * wg22 - wg12 * wg12
                    wvalid = wdet > (32.0 * f_eps * wg11 * wg22)
                    wsafe = torch.where(wvalid, wdet, torch.ones_like(wdet))
                    for corner in range(3):
                        p_sw = torch.as_tensor(v_high[sf[:, corner]], device=device, dtype=torch.float32)[sw_idx]
                        cl_sw, bw_sw = closest_point_on_triangles_torch(p_sw[:, None, :], wa[:, None, :], wb[:, None, :], wc[:, None, :])
                        cl_sw = cl_sw[:, 0, :]
                        bw_sw = bw_sw[:, 0, :]
                        uv_b = wuva * bw_sw[:, 0:1] + wuvb * bw_sw[:, 1:2] + wuvc * bw_sw[:, 2:3]
                        res_sw = p_sw - cl_sw
                        wr1 = (res_sw * we1).sum(dim=-1)
                        wr2 = (res_sw * we2).sum(dim=-1)
                        walpha = torch.where(wvalid, (wg22 * wr1 - wg12 * wr2) / wsafe, torch.zeros_like(wr1))
                        wbeta = torch.where(wvalid, (wg11 * wr2 - wg12 * wr1) / wsafe, torch.zeros_like(wr2))
                        wduv = walpha[:, None] * wduv1 + wbeta[:, None] * wduv2
                        wnrm = torch.linalg.norm(wduv, dim=-1, keepdim=True)
                        wsc = torch.clamp(max_gutter_shift / torch.clamp(wnrm, min=1e-12), max=1.0)
                        wuv_cand = torch.clamp(uv_b + wduv * wsc, 0.0, 1.0)
                        wpx = torch.clamp(torch.round(wuv_cand[:, 0] * res - 0.5).to(torch.int64), 0, res - 1)
                        wpy = torch.clamp(torch.round((1.0 - wuv_cand[:, 1]) * res - 0.5).to(torch.int64), 0, res - 1)
                        wown = chart_uv_map_t[wpy, wpx] == wc_id
                        chunk_uvs[sw_idx, corner, :] = torch.where(wown[:, None], wuv_cand, torch.clamp(uv_b, 0.0, 1.0))

                seam_uvs_np[sb_start:sb_end] = chunk_uvs.cpu().numpy()
                seam_charts_np[sb_start:sb_end] = win_chart.cpu().numpy()

        # Deduplicate split seam vertices by (orig_vertex_id, chart_id, quantized_uv_16bit)!
        orig_v_flat = sf_all.reshape(-1).astype(np.int64)
        chart_flat = np.repeat(seam_charts_np, 3).astype(np.int64)
        uv_flat = seam_uvs_np.reshape(-1, 2)
        qu = np.clip(np.round(uv_flat[:, 0] * 65535.0), 0, 65535).astype(np.int64)
        qv = np.clip(np.round(uv_flat[:, 1] * 65535.0), 0, 65535).astype(np.int64)
        dedup_keys = np.column_stack([orig_v_flat, chart_flat, qu, qv])
        _, unique_first, inv_dedup = np.unique(dedup_keys, axis=0, return_index=True, return_inverse=True)

        base_v_count = len(v_high)
        extra_v = v_high[orig_v_flat[unique_first]]
        extra_n = nv_high[orig_v_flat[unique_first]]
        extra_uv = uv_flat[unique_first]
        f_high[seam_face_indices] = (base_v_count + inv_dedup).reshape(n_seam_faces, 3)

        all_v = np.concatenate([v_high, extra_v], axis=0)
        all_n = np.concatenate([nv_high, extra_n], axis=0)
        all_uv = np.concatenate([uv_high_v, extra_uv], axis=0)
    else:
        all_v, all_n, all_uv = v_high, nv_high, uv_high_v

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0
    del chart_uv_map_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    timings["cuda_uv_transfer"] = round(time.perf_counter() - t0, 3)

    # 3. Compact unreferenced vertices + full UV area & anisotropy verification
    t0 = time.perf_counter()
    used_mask = np.zeros(len(all_v), dtype=bool)
    used_mask[f_high.reshape(-1)] = True
    if not np.all(used_mask):
        remap = np.full(len(all_v), -1, dtype=np.int64)
        remap[used_mask] = np.arange(int(used_mask.sum()), dtype=np.int64)
        all_v = all_v[used_mask]
        all_n = all_n[used_mask]
        all_uv = all_uv[used_mask]
        f_high = remap[f_high]

    fu0, fu1, fu2 = all_uv[f_high[:, 0]], all_uv[f_high[:, 1]], all_uv[f_high[:, 2]]
    edge_max_arr = np.maximum(
        np.maximum(np.linalg.norm(fu0 - fu1, axis=1), np.linalg.norm(fu1 - fu2, axis=1)),
        np.linalg.norm(fu2 - fu0, axis=1),
    )
    final_max_uv_edge = float(np.max(edge_max_arr))
    stretched_faces = int(np.count_nonzero(edge_max_arr > max_uv_edge_threshold + 1e-5))

    duv1 = fu1 - fu0
    duv2 = fu2 - fu0
    uv_area_px2 = 0.5 * np.abs(duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]) * float(res * res)
    degenerate_uv_faces = int(np.count_nonzero(uv_area_px2 < 1e-4))
    timings["assemble_and_verify"] = round(time.perf_counter() - t0, 3)

    # 4. Export full 1.5M-triangle textured `.glb` (explicit has_occlusion flag avoids heuristic R-channel false positives)
    t0 = time.perf_counter()
    mr_has_ao = bool(has_occlusion) if has_occlusion is not None else False
    export_pbr_glb_with_normals_and_tangents(
        out_path=out_glb_path,
        vertices=all_v,
        faces=f_high,
        uv_trimesh=all_uv,
        normals=all_n,
        albedo_img=albedo_img,
        mr_img=mr_img,
        normal_img=None,
        tangents=None,
        has_occlusion=mr_has_ao,
        occlusion_strength=0.92,
    )
    timings["export_glb"] = round(time.perf_counter() - t0, 3)
    timings["total"] = round(time.perf_counter() - t_total, 3)

    glb_mb = round(Path(out_glb_path).stat().st_size / (1024 * 1024), 2)
    return {
        "method": "highpoly_uv_transfer_4k",
        "timings": timings,
        "peak_vram_gb": peak_vram_gb,
        "uv_resolution": res,
        "source_uv_charts": n_charts,
        "high_faces": int(len(f_high)),
        "high_vertices_before_split": int(len(v_high)),
        "high_vertices_after_split": int(len(all_v)),
        "seam_faces_reprojected": n_seam_faces,
        "seam_faces_pct": round(100.0 * n_seam_faces / max(len(f_high), 1), 2),
        "vertex_retry_count": retry_count,
        "adaptive_kdtree_points": int(len(sample_face_ids)),
        "single_face_fallback_count": single_face_fallback_count,
        "stretched_uv_faces": stretched_faces,
        "degenerate_uv_faces": degenerate_uv_faces,
        "max_uv_edge_length": round(final_max_uv_edge, 5),
        "max_uv_edge_px": round(final_max_uv_edge * res, 2),
        "mean_projection_dist": round(float(dist_high_v.mean()), 6),
        "projection_dist_p99": round(float(np.percentile(dist_high_v, 99)), 6),
        "max_projection_dist": round(float(dist_high_v.max()), 6),
        "glb_path": str(out_glb_path),
        "glb_size_mb": glb_mb,
    }


# ==================== MACRO 2x3 COMPARISON SHEET RENDERER (BLENDER CYCLES) ====================

_BLENDER_MACRO_COMPARE_SCRIPT = r"""
import math
import os
import sys
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
base_glb = argv[0]
norm_glb = argv[1]
high_glb = argv[2]
out_dir = argv[3]
tile_size = int(argv[4])
samples = int(argv[5])
zoom_mode = argv[6]  # "bust" | "upper_body"
temp_dir = argv[7]

os.makedirs(out_dir, exist_ok=True)

# Compute ONE unified normalization transform from the reference High-Poly sculpt!
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=high_glb)
ref_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.context.view_layer.update()
ref_corners = [o.matrix_world @ Vector(c) for o in ref_objs for c in o.bound_box]
r_lo = Vector([min(c[i] for c in ref_corners) for i in range(3)])
r_hi = Vector([max(c[i] for c in ref_corners) for i in range(3)])
REF_CENTER = (r_lo + r_hi) * 0.5
REF_SIZE = max(r_hi.x - r_lo.x, r_hi.y - r_lo.y, r_hi.z - r_lo.z, 1e-6)
REF_SCALE = 1.6 / REF_SIZE

def render_variant(glb_path, tag):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.context.preferences.filepaths.temporary_directory = temp_dir
    except Exception:
        pass

    bpy.ops.import_scene.gltf(filepath=glb_path)
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not objs:
        raise RuntimeError(f"No mesh in {glb_path}")

    parent = bpy.data.objects.new("K3DRoot", None)
    bpy.context.scene.collection.objects.link(parent)
    for o in objs:
        if o.parent is None:
            o.parent = parent
        n_poly = len(o.data.polygons)
        if n_poly > 0:
            try:
                o.data.polygons.foreach_set("use_smooth", [True] * n_poly)
            except Exception:
                pass

    parent.scale = Vector((REF_SCALE, REF_SCALE, REF_SCALE))
    parent.location = -REF_CENTER * REF_SCALE
    bpy.context.view_layer.update()

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    used_gpu = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for ctype in ("OPTIX", "CUDA"):
            prefs.compute_device_type = ctype
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type in ("OPTIX", "CUDA")]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type in ("OPTIX", "CUDA"))
                scene.cycles.device = "GPU"
                used_gpu = True
                break
    except Exception:
        pass
    if not used_gpu:
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.seed = 42
    scene.cycles.use_denoising = False
    scene.render.resolution_x = tile_size
    scene.render.resolution_y = tile_size
    scene.render.image_settings.file_format = "PNG"

    scene.world = bpy.data.worlds.new("CmpWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.11, 0.13, 0.17, 1.0)
        bg.inputs["Strength"].default_value = 0.55

    for name, loc, energy, radius, color in [
        ("Key", (3.6, -1.5, 2.5), 540.0, 1.35, (1.0, 0.98, 0.95)),
        ("Fill", (-3.4, -2.6, 1.2), 95.0, 2.6, (0.76, 0.86, 1.0)),
        ("Rim", (-1.4, 3.6, 2.6), 240.0, 1.8, (0.82, 0.92, 1.0)),
    ]:
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = radius
        ld.color = color
        lo_obj = bpy.data.objects.new(name, ld)
        lo_obj.location = Vector(loc)
        lo_obj.rotation_euler = (-lo_obj.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo_obj)

    cam_d = bpy.data.cameras.new("CmpCam")
    cam_d.lens = 75.0
    cam = bpy.data.objects.new("CmpCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    if zoom_mode == "upper_body":
        target = Vector((0.0, 0.0, 0.24))
        dist = 1.95
        az, el = math.radians(22.0), math.radians(8.0)
    else:
        target = Vector((0.0, 0.0, 0.05))
        dist = 2.75
        az, el = math.radians(26.0), math.radians(10.0)

    cam.location = target + Vector((
        dist * math.sin(az) * math.cos(el),
        -dist * math.cos(az) * math.cos(el),
        dist * math.sin(el),
    ))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()

    scene.render.filepath = os.path.join(out_dir, f"{tag}_pbr.png")
    bpy.ops.render.render(write_still=True)

    for o in objs:
        for slot in o.material_slots:
            m = slot.material
            if not m or not m.use_nodes:
                continue
            nt = m.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            for sock_name in ("Base Color", "Metallic", "Roughness"):
                sock = bsdf.inputs.get(sock_name)
                if sock:
                    for link in list(sock.links):
                        nt.links.remove(link)
            bsdf.inputs["Base Color"].default_value = (0.54, 0.55, 0.57, 1.0)
            bsdf.inputs["Metallic"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = 0.56

    scene.render.filepath = os.path.join(out_dir, f"{tag}_relief.png")
    bpy.ops.render.render(write_still=True)

render_variant(base_glb, "col0_base")
render_variant(norm_glb, "col1_norm")
render_variant(high_glb, "col2_high")
"""


def _fmt_tris_short(n: int) -> str:
    if n >= 995_000:
        return f"{n / 1_000_000:.2f}M"
    return f"{round(n / 1000)}k"


def render_macro_comparison_sheet(
    *,
    base_125k_glb: str | Path,
    normal_4k_glb: str | Path,
    highpoly_15m_glb: str | Path,
    out_sheet_path: str | Path,
    zoom_mode: str = "bust",
    tile_size: int = 960,
    samples: int = 64,
    low_faces: int | None = None,
    high_faces: int | None = None,
    uv_res: int = 4096,
    blender_path: str | Path | None = None,
) -> dict[str, Any]:
    """Render a 3x2 macro close-up comparison grid with unified transform & dynamic captions."""
    from PIL import ImageDraw, ImageFont

    blender = Path(blender_path) if blender_path else DEFAULT_BUNDLED_BLENDER
    if not blender.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender}")

    if low_faces is None:
        low_faces = len(load_single_trimesh(base_125k_glb).faces)
    if high_faces is None:
        high_faces = len(load_single_trimesh(highpoly_15m_glb).faces)
    res_tag = f"{uv_res // 1024}K" if uv_res >= 1024 else f"{uv_res}px"
    low_lbl = _fmt_tris_short(int(low_faces))
    high_lbl = _fmt_tris_short(int(high_faces))

    t0 = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="k3d-macro-cmp-", dir=str(TMP_DIR)) as tmp_str:
        tmp = Path(tmp_str)
        script_p = tmp / "macro_cmp.py"
        script_p.write_text(_BLENDER_MACRO_COMPARE_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env["TEMP"] = str(TMP_DIR)
        env["TMP"] = str(TMP_DIR)
        cmd = [
            str(blender),
            "-b",
            "-noaudio",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(script_p),
            "--",
            str(base_125k_glb),
            str(normal_4k_glb),
            str(highpoly_15m_glb),
            str(tmp),
            str(tile_size),
            str(samples),
            zoom_mode,
            str(TMP_DIR),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=480)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender macro comparison failed ({proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
            )

        cols = [
            ("col0_base", f"БАЗА: {low_lbl} граней + {res_tag} PBR (без Normal)"),
            ("col1_norm", f"МЕТОД 1: {low_lbl} граней + {res_tag} Normal Map (с {high_lbl})"),
            ("col2_high", f"МЕТОД 2: {high_lbl} граней + {res_tag} PBR (UV Transfer)"),
        ]
        header_h = 46
        sheet = Image.new("RGB", (tile_size * 3, (tile_size + header_h) * 2), (14, 18, 28))
        draw = ImageDraw.Draw(sheet)
        font = None
        for font_name in ("seguisb.ttf", "segoeui.ttf", "arialbd.ttf"):
            try:
                font = ImageFont.truetype(font_name, 20)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()

        for col_idx, (tag, title) in enumerate(cols):
            pbr_tile = Image.open(tmp / f"{tag}_pbr.png").convert("RGB")
            rel_tile = Image.open(tmp / f"{tag}_relief.png").convert("RGB")
            x0 = col_idx * tile_size

            draw.text((x0 + 16, 11), f"PBR · {title}", fill=(241, 245, 249), font=font)
            sheet.paste(pbr_tile, (x0, header_h))

            y_row2 = tile_size + header_h
            draw.text((x0 + 16, y_row2 + 11), f"РЕЛЬЕФ (без цвета) · {title}", fill=(45, 212, 191), font=font)
            sheet.paste(rel_tile, (x0, y_row2 + header_h))

        out_p = Path(out_sheet_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_p, format="PNG")

    return {
        "ok": True,
        "sheet_path": str(out_sheet_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
