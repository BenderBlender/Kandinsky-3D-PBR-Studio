"""Reproducible A/B benchmark suite: TRELLIS.3 CuMesh vs Kandinsky3D Studio baselines.

Runs 5 benchmark series on real assets from ``library/projects/`` and writes
``benchmark_report.json`` + ``benchmark_report.md`` under ``.tmp/trellis3_bench/``.
Zero writes to ``C:``, zero mutations of ``Kandinsky3D/`` or ``library/``.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = WORKSPACE_ROOT / ".tmp"
BENCH_DIR = TMP_ROOT / "trellis3_bench"
VISUAL_DIR = BENCH_DIR / "visual_qa"
for _d in (TMP_ROOT, BENCH_DIR, VISUAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_k] = str(TMP_ROOT)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(TMP_ROOT / "torchinductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(TMP_ROOT / "triton"))
tempfile.tempdir = str(TMP_ROOT)

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(WORKSPACE_ROOT / "Kandinsky3D") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "Kandinsky3D"))

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import trimesh

import cumesh
from cumesh import Atlas, CuMesh, remeshing, unbake_normals, unbake_normals_gn

from kandinsky3d.uv_utils import prepare_mesh_uv, validate_preserved_surface, validate_uv_atlas
from ui.highpoly_pbr import (
    _build_adaptive_triangle_surface_kdtree,
    bake_high_to_low_normal_map,
    closest_point_on_triangles_torch,
    compute_face_normals,
    compute_gltf_vertex_tangents,
    compute_position_welded_normals,
    compute_uv_chart_ids_edge_connected,
    dilate_normal_map_gutters_chart_safe,
    fast_rasterize_uv_surface,
    load_single_trimesh,
    transfer_pbr_to_highpoly_mesh,
)
from ui.worker import _prepare_mesh_uv_blender


def _sync_reset_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / (1024**3), 3)


def _edge_stats_np(faces: np.ndarray, n_verts: int) -> dict[str, int]:
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return {"boundary_edges": 0, "non_manifold_edges": 0}
    edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    nv = max(int(n_verts), 1)
    keys = edges[:, 0] * nv + edges[:, 1]
    _, counts = np.unique(keys, return_counts=True)
    return {
        "boundary_edges": int((counts == 1).sum()),
        "non_manifold_edges": int((counts > 2).sum()),
    }


def _cumesh_uv_preserve(
    source_mesh: trimesh.Trimesh,
    resolution: int,
    *,
    cone_half_angle_deg: float = 88.0,
    refine_iterations: int = 100,
    global_iterations: int = 3,
    smooth_strength: float = 1.0,
    padding: int = 2,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Run CuMesh GPU chart clustering + Atlas packing while preserving EVERY face 1-to-1."""
    t0 = time.perf_counter()
    verts_np = np.asarray(source_mesh.vertices, dtype=np.float32)
    faces_np = np.asarray(source_mesh.faces, dtype=np.int64)

    tris = verts_np[faces_np].astype(np.float64)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    valid_mask = area2 > 1e-12
    n_degen = int((~valid_mask).sum())

    if valid_mask.any():
        vf = faces_np[valid_mask]
        used_v, inv_f = np.unique(vf.reshape(-1), return_inverse=True)
        sub_v = np.ascontiguousarray(verts_np[used_v], dtype=np.float32)
        sub_f = np.ascontiguousarray(inv_f.reshape(-1, 3), dtype=np.int32)
    else:
        raise RuntimeError("Mesh has no non-degenerate faces")

    t_gpu0 = time.perf_counter()
    cm = CuMesh()
    cm.init(
        torch.as_tensor(sub_v, device="cuda", dtype=torch.float32),
        torch.as_tensor(sub_f, device="cuda", dtype=torch.int32),
    )
    cm.compute_charts(
        threshold_cone_half_angle_rad=math.radians(cone_half_angle_deg),
        refine_iterations=int(refine_iterations),
        global_iterations=int(global_iterations),
        smooth_strength=float(smooth_strength),
    )
    new_v_gpu, _ = cm.read()
    num_charts, _, chart_vmap, chart_faces, chart_vo, chart_fo = cm.read_atlas_charts()
    new_v_cpu = new_v_gpu.cpu()
    chart_vmap_cpu = chart_vmap.cpu()
    chart_verts_cpu = new_v_cpu[chart_vmap_cpu]
    chart_faces_cpu = chart_faces.cpu()
    chart_vo_cpu = chart_vo.cpu()
    chart_fo_cpu = chart_fo.cpu()
    torch.cuda.synchronize()
    t_gpu = time.perf_counter() - t_gpu0

    t_pack0 = time.perf_counter()
    atlas = Atlas()
    chart_vmaps_list = []
    for i in range(int(num_charts)):
        vs = int(chart_vo_cpu[i])
        ve = int(chart_vo_cpu[i + 1])
        fs = int(chart_fo_cpu[i])
        fe = int(chart_fo_cpu[i + 1])
        if fe <= fs:
            chart_vmaps_list.append(None)
            continue
        chart_vmaps_list.append(chart_vmap_cpu[vs:ve])
        atlas.add_mesh(
            chart_verts_cpu[vs:ve].contiguous(),
            (chart_faces_cpu[fs:fe] - vs).contiguous(),
        )
    atlas.compute_charts(verbose=False)
    atlas.pack_charts(padding=int(padding), verbose=False)

    vmaps_out = []
    faces_out = []
    uvs_out = []
    cnt = 0
    mesh_idx = 0
    for i in range(int(num_charts)):
        cvmap_i = chart_vmaps_list[i]
        if cvmap_i is None:
            continue
        vmap_x, xf, xuv = atlas.get_mesh(mesh_idx)
        mesh_idx += 1
        vmaps_out.append(cvmap_i[vmap_x.long()])
        faces_out.append(xf.long() + cnt)
        uvs_out.append(xuv)
        cnt += int(vmap_x.shape[0])

    vmaps_cat = torch.cat(vmaps_out, dim=0)
    out_v = new_v_cpu[vmaps_cat].numpy().astype(np.float64)
    out_f = torch.cat(faces_out, dim=0).numpy().astype(np.int64)
    out_uv = np.clip(torch.cat(uvs_out, dim=0).numpy().astype(np.float32), 0.0, 1.0)
    t_pack = time.perf_counter() - t_pack0

    # Re-attach any degenerate faces 1-to-1 so validate_preserved_surface passes
    if n_degen > 0:
        degen_faces = faces_np[~valid_mask]
        du_v, dinv_f = np.unique(degen_faces.reshape(-1), return_inverse=True)
        extra_v = verts_np[du_v].astype(np.float64)
        extra_uv = np.zeros((len(extra_v), 2), dtype=np.float32)
        extra_f = dinv_f.reshape(-1, 3) + len(out_v)
        out_v = np.vstack([out_v, extra_v])
        out_uv = np.vstack([out_uv, extra_uv])
        out_f = np.vstack([out_f, extra_f])

    selected = source_mesh.copy()
    selected.vertices = out_v
    selected.faces = out_f
    selected.visual = trimesh.visual.texture.TextureVisuals(uv=out_uv)
    elapsed = time.perf_counter() - t0
    val = validate_uv_atlas(selected, resolution)
    pres = validate_preserved_surface(source_mesh, selected)
    _, edge_charts = compute_uv_chart_ids_edge_connected(out_f)
    return selected, {
        "elapsed_s": round(elapsed, 3),
        "gpu_chart_s": round(t_gpu, 3),
        "xatlas_pack_s": round(t_pack, 3),
        "cumesh_charts": int(num_charts),
        "edge_connected_charts": int(edge_charts),
        "degen_faces_preserved": n_degen,
        "valid": bool(val.valid),
        "reason": val.reason,
        "occupancy_pct": round(100.0 * float(val.metrics.get("rasterized_surface_fraction", 0.0)), 2),
        "degenerate_uv_faces": int(val.metrics.get("degenerate_uv_faces", 0)),
        "triangle_geometry_equivalent": bool(pres.get("triangle_geometry_equivalent", False)),
    }


def bench_3_1_uv() -> dict[str, Any]:
    print("\n=== BENCHMARK 3.1: UV UNWRAP (CuMesh GPU vs CPU xatlas vs Blender SmartUV) ===")
    cases = [
        ("orc_100k", WORKSPACE_ROOT / "library/projects/space_orc_armored/geo_20261231_133643_faea1b/geometry/detail.glb", 2048, 120.0),
        ("moto_100k", WORKSPACE_ROOT / "library/projects/motoruota_1931/geo_20261231_134257_793ea6/geometry/detail.glb", 2048, 120.0),
        ("orc_800k", WORKSPACE_ROOT / "library/projects/space_orc_armored/geo_20261231_133103_28c995/geometry/detail.glb", 2048, 60.0),
    ]
    results: dict[str, Any] = {}
    for name, path, res, xatlas_to in cases:
        if not path.is_file():
            results[name] = {"skipped": f"missing {path}"}
            continue
        mesh = load_single_trimesh(path)
        entry: dict[str, Any] = {"faces": int(len(mesh.faces)), "vertices": int(len(mesh.vertices))}
        print(f"\n[{name}] faces={len(mesh.faces):,} verts={len(mesh.vertices):,}")

        # 1. CuMesh GPU chart clustering + xatlas
        try:
            _sync_reset_vram()
            cm_mesh, cm_info = _cumesh_uv_preserve(mesh, res)
            cm_info["peak_vram_gb"] = _peak_vram_gb()
            entry["cumesh"] = cm_info
            print(f"  CuMesh: {cm_info['elapsed_s']}s (gpu={cm_info['gpu_chart_s']}s, pack={cm_info['xatlas_pack_s']}s) "
                  f"occ={cm_info['occupancy_pct']}% charts={cm_info['edge_connected_charts']} "
                  f"degen_uv={cm_info['degenerate_uv_faces']} vram={cm_info['peak_vram_gb']}GB equiv={cm_info['triangle_geometry_equivalent']}")
            if name == "orc_100k":
                # Save mesh with checker texture for visual QA
                cm_mesh.export(str(VISUAL_DIR / "uv_cumesh_orc_100k.glb"), file_type="glb")
        except Exception as exc:
            entry["cumesh"] = {"error": str(exc)}
            print(f"  CuMesh ERROR: {exc}")

        # 2. CPU xatlas
        try:
            t0 = time.perf_counter()
            xm, xr = prepare_mesh_uv(mesh, res, work_dir=BENCH_DIR, xatlas_timeout_seconds=xatlas_to)
            el = time.perf_counter() - t0
            _, x_charts = compute_uv_chart_ids_edge_connected(np.asarray(xm.faces))
            vm = xr["validation"]
            entry["xatlas"] = {
                "elapsed_s": round(el, 3),
                "edge_connected_charts": int(x_charts),
                "valid": bool(vm["valid"]),
                "occupancy_pct": round(100.0 * float(vm.get("rasterized_surface_fraction", 0.0)), 2),
                "degenerate_uv_faces": int(vm.get("degenerate_uv_faces", 0)),
                "triangle_geometry_equivalent": bool(xr["surface_preservation"].get("triangle_geometry_equivalent", False)),
            }
            print(f"  xatlas: {entry['xatlas']['elapsed_s']}s occ={entry['xatlas']['occupancy_pct']}% "
                  f"charts={x_charts} degen_uv={entry['xatlas']['degenerate_uv_faces']}")
        except Exception as exc:
            entry["xatlas"] = {"error": str(exc)}
            print(f"  xatlas ERROR/TIMEOUT: {exc}")

        # 3. Blender SmartUV
        try:
            t0 = time.perf_counter()
            bm, br = _prepare_mesh_uv_blender(mesh, res, work_dir=BENCH_DIR, timeout_seconds=180.0)
            el = time.perf_counter() - t0
            _, b_charts = compute_uv_chart_ids_edge_connected(np.asarray(bm.faces))
            vm = br["validation"]
            entry["blender_smart"] = {
                "elapsed_s": round(el, 3),
                "edge_connected_charts": int(b_charts),
                "valid": bool(vm["valid"]),
                "occupancy_pct": round(100.0 * float(vm.get("rasterized_surface_fraction", 0.0)), 2),
                "degenerate_uv_faces": int(vm.get("degenerate_uv_faces", 0)),
                "triangle_geometry_equivalent": bool(br["surface_preservation"].get("triangle_geometry_equivalent", False)),
            }
            print(f"  Blender SmartUV: {entry['blender_smart']['elapsed_s']}s occ={entry['blender_smart']['occupancy_pct']}% "
                  f"charts={b_charts} degen_uv={entry['blender_smart']['degenerate_uv_faces']}")
        except Exception as exc:
            entry["blender_smart"] = {"error": str(exc)}
            print(f"  Blender SmartUV ERROR: {exc}")

        results[name] = entry
    return results


def _bake_normal_bvh_tier0(
    *,
    high_mesh_path: Path,
    low_tex_glb_path: Path,
    albedo_path: Path,
    mr_path: Path,
    out_normal_png: Path,
    min_normal_cos: float = 0.15,
    k_retry: int = 48,
    gutter_margin_px: int = 16,
) -> dict[str, Any]:
    """Benchmark GPU BVH Tier-0 normal bake (exact global minimum when compat holds; lazy cKDTree fallback)."""
    _sync_reset_vram()
    t_total = time.perf_counter()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    low_mesh = load_single_trimesh(low_tex_glb_path)
    high_mesh = load_single_trimesh(high_mesh_path)
    res = int(Image.open(albedo_path).width)

    v_low = np.asarray(low_mesh.vertices, dtype=np.float32)
    f_low = np.asarray(low_mesh.faces, dtype=np.int64)
    uv_low = np.asarray(low_mesh.visual.uv, dtype=np.float32)
    n_low = compute_position_welded_normals(v_low, f_low)
    tan_low, _ = compute_gltf_vertex_tangents(v_low, f_low, uv_low, n_low)
    chart_low, _ = compute_uv_chart_ids_edge_connected(f_low)

    v_high = np.asarray(high_mesh.vertices, dtype=np.float32)
    f_high = np.asarray(high_mesh.faces, dtype=np.int64)
    n_high_v = compute_position_welded_normals(v_high, f_high)
    bbox_diag = float(np.linalg.norm(v_high.max(axis=0) - v_high.min(axis=0)))
    max_proj_dist_cap = max(0.025 * bbox_diag, 1e-4)
    timings["load_and_tangents"] = round(time.perf_counter() - t0, 3)

    device = torch.device("cuda")
    t0 = time.perf_counter()
    surface, rast_stats = fast_rasterize_uv_surface(uv_low, f_low, v_low, n_low, res, device)
    valid_mask = surface["valid"]
    flat_idx = surface["flat_idx"]
    face_ids = surface["face_id_flat"]
    bary_low = surface["bary_flat"]
    p_texels = surface["position_flat"]
    n_texels = surface["normal_flat"]
    timings["uv_rasterize"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    v_high_t = torch.as_tensor(v_high, device=device, dtype=torch.float32)
    f_high_i32_t = torch.as_tensor(f_high, device=device, dtype=torch.int32)
    f_high_t = f_high_i32_t.long()
    n_high_t = torch.as_tensor(n_high_v, device=device, dtype=torch.float32)
    f_low_t = torch.as_tensor(f_low, device=device, dtype=torch.int64)
    tan_low_t = torch.as_tensor(tan_low, device=device, dtype=torch.float32)
    cm_high = CuMesh()
    cm_high.init(v_high_t, f_high_i32_t)
    cm_high.build_bvh()
    torch.cuda.synchronize()
    timings["bvh_build"] = round(time.perf_counter() - t0, 3)

    baked_rgb_flat = np.empty((len(flat_idx), 3), dtype=np.uint8)
    tree: cKDTree | None = None
    t_bvh = 0.0
    t_kd = 0.0
    t_kd_build = 0.0
    direct_hits = 0
    miss_total = 0
    fallback_neutral = 0

    batch_size = 500_000
    with torch.no_grad():
        for start in range(0, len(flat_idx), batch_size):
            end = min(start + batch_size, len(flat_idx))
            p_b = torch.as_tensor(p_texels[start:end], device=device, dtype=torch.float32)
            nl_b = torch.as_tensor(n_texels[start:end], device=device, dtype=torch.float32)
            fid_b = torch.as_tensor(face_ids[start:end], device=device, dtype=torch.int64)
            w_b = torch.as_tensor(bary_low[start:end], device=device, dtype=torch.float32)

            tb0 = time.perf_counter()
            qres = cm_high.closest_points(p_b, return_distance=True, return_point=False, return_barycentric=True, return_hit=True)
            torch.cuda.synchronize()
            t_bvh += time.perf_counter() - tb0

            bvh_fid = qres["face_id"].long()
            bvh_bary = qres["barycentric"]
            bvh_dist = qres["distance"]
            tri_v = f_high_t[bvh_fid]
            nh_best = F.normalize(
                n_high_t[tri_v[:, 0]] * bvh_bary[:, 0:1]
                + n_high_t[tri_v[:, 1]] * bvh_bary[:, 1:2]
                + n_high_t[tri_v[:, 2]] * bvh_bary[:, 2:3],
                dim=-1,
            )
            cos_align = (nh_best * nl_b).sum(dim=-1)
            has_compat = (cos_align >= min_normal_cos) & (bvh_dist <= max_proj_dist_cap)
            direct_hits += int(has_compat.sum().item())

            miss_idx = torch.nonzero(~has_compat, as_tuple=True)[0]
            if len(miss_idx) > 0:
                miss_total += int(len(miss_idx))
                if tree is None:
                    tkb = time.perf_counter()
                    c_high = (v_high[f_high[:, 0]] + v_high[f_high[:, 1]] + v_high[f_high[:, 2]]) * (1.0 / 3.0)
                    tree = cKDTree(c_high)
                    t_kd_build += time.perf_counter() - tkb
                miss_cpu = miss_idx.cpu().numpy()
                tk0 = time.perf_counter()
                _, cand_ret = tree.query(p_texels[start:end][miss_cpu], k=min(k_retry, len(f_high)), workers=-1)
                if cand_ret.ndim == 1:
                    cand_ret = cand_ret[:, None]
                t_kd += time.perf_counter() - tk0
                ret_sub = 32_768
                for rs in range(0, len(miss_idx), ret_sub):
                    re = min(rs + ret_sub, len(miss_idx))
                    m_sl = miss_idx[rs:re]
                    cf_ret = torch.as_tensor(cand_ret[rs:re], device=device, dtype=torch.int64)
                    pm = p_b[m_sl]
                    nlm = nl_b[m_sl]
                    tvi = f_high_t[cf_ret]
                    cl, bh = closest_point_on_triangles_torch(
                        pm[:, None, :], v_high_t[tvi[:, :, 0]], v_high_t[tvi[:, :, 1]], v_high_t[tvi[:, :, 2]]
                    )
                    d2 = ((pm[:, None, :] - cl) ** 2).sum(dim=-1)
                    nhc = F.normalize(
                        n_high_t[tvi[:, :, 0]] * bh[:, :, 0:1]
                        + n_high_t[tvi[:, :, 1]] * bh[:, :, 1:2]
                        + n_high_t[tvi[:, :, 2]] * bh[:, :, 2:3],
                        dim=-1,
                    )
                    cm = ((nhc * nlm[:, None, :]).sum(dim=-1) >= min_normal_cos) & (d2 <= max_proj_dist_cap**2)
                    md2 = torch.where(cm, d2, torch.full_like(d2, float("inf")))
                    ok = cm.any(dim=1)
                    bk = torch.argmin(md2, dim=1)
                    ri = torch.arange(len(m_sl), device=device)
                    nh_best[m_sl] = nhc[ri, bk]
                    has_compat[m_sl] = ok

            still_miss = ~has_compat
            if torch.any(still_miss):
                fallback_neutral += int(still_miss.sum().item())

            low_fv = f_low_t[fid_b]
            tan_v = tan_low_t[low_fv]
            t_interp = (tan_v[:, :, :3] * w_b[:, :, None]).sum(dim=1)
            w_interp = (tan_v[:, :, 3:4] * w_b[:, :, None]).sum(dim=1)
            w_sign = torch.where(w_interp < 0.0, -1.0, 1.0)
            n_frame = F.normalize(nl_b, dim=-1)
            t_frame = F.normalize(t_interp - n_frame * (n_frame * t_interp).sum(dim=-1, keepdim=True), dim=-1)
            b_frame = F.normalize(torch.cross(n_frame, t_frame, dim=-1) * w_sign, dim=-1)
            n_ts = F.normalize(torch.stack([
                (nh_best * t_frame).sum(dim=-1),
                (nh_best * b_frame).sum(dim=-1),
                (nh_best * n_frame).sum(dim=-1),
            ], dim=-1), dim=-1)
            if torch.any(still_miss):
                neutral = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
                n_ts = torch.where(still_miss[:, None], neutral[None, :], n_ts)
            rgb = torch.clamp(torch.round((n_ts * 0.5 + 0.5) * 255.0), 0.0, 255.0).to(torch.uint8)
            baked_rgb_flat[start:end] = rgb.cpu().numpy()

    timings["bvh_query"] = round(t_bvh, 3)
    timings["lazy_kdtree_build"] = round(t_kd_build, 3)
    timings["lazy_kdtree_query"] = round(t_kd, 3)
    peak_vram = _peak_vram_gb()
    del cm_high, v_high_t, f_high_i32_t

    t0 = time.perf_counter()
    normal_map = np.empty((res, res, 3), dtype=np.uint8)
    normal_map[:, :, 0] = 128; normal_map[:, :, 1] = 128; normal_map[:, :, 2] = 255
    normal_map.reshape(-1, 3)[flat_idx] = baked_rgb_flat
    normal_map, _ = dilate_normal_map_gutters_chart_safe(
        normal_map, valid_mask, surface["face_id_img"], chart_low, margin_px=gutter_margin_px
    )
    Image.fromarray(normal_map, mode="RGB").save(out_normal_png)
    timings["gutter_and_png"] = round(time.perf_counter() - t0, 3)
    timings["total"] = round(time.perf_counter() - t_total, 3)
    return {
        "timings": timings,
        "peak_vram_gb": peak_vram,
        "covered_texels": int(rast_stats["covered_texels"]),
        "bvh_direct_hit_pct": round(100.0 * direct_hits / max(len(flat_idx), 1), 2),
        "lazy_kdtree_miss_texels": miss_total,
        "fallback_neutral_texels": fallback_neutral,
    }


def _normal_map_diff(path_a: Path, path_b: Path) -> dict[str, float]:
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-8 else float(10.0 * math.log10((255.0**2) / mse))
    na = a / 127.5 - 1.0
    nb = b / 127.5 - 1.0
    na /= np.maximum(np.linalg.norm(na, axis=-1, keepdims=True), 1e-6)
    nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-6)
    dot = np.clip(np.sum(na * nb, axis=-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))
    return {
        "psnr_db": round(psnr, 2),
        "mean_ang_deg": round(float(ang.mean()), 4),
        "p99_ang_deg": round(float(np.percentile(ang, 99)), 4),
        "pct_diff_gt_2deg": round(float(100.0 * (ang > 2.0).mean()), 4),
    }


def _method2_bvh_tier0_proj_bench(high_mesh_path: Path, low_glb_path: Path) -> dict[str, Any]:
    """Benchmark Method 2 vertex-to-low-mesh projection: cKDTree vs CuMesh BVH."""
    low_mesh = load_single_trimesh(low_glb_path)
    high_mesh = load_single_trimesh(high_mesh_path)
    v_low = np.asarray(low_mesh.vertices, dtype=np.float32)
    f_low = np.asarray(low_mesh.faces, dtype=np.int64)
    nf_low = compute_face_normals(v_low, f_low)
    v_high = np.asarray(high_mesh.vertices, dtype=np.float32)
    nv_high = compute_position_welded_normals(v_high, np.asarray(high_mesh.faces, dtype=np.int64))
    bbox_diag = float(np.linalg.norm(v_high.max(axis=0) - v_high.min(axis=0)))

    # Baseline: adaptive surface cKDTree build + query
    t0 = time.perf_counter()
    tree, sfids, _ = _build_adaptive_triangle_surface_kdtree(v_low, f_low)
    t_kd_b = time.perf_counter() - t0
    t0 = time.perf_counter()
    _, si = tree.query(v_high, k=24, workers=-1)
    t_kd_q = time.perf_counter() - t0

    # CuMesh BVH Tier-0
    _sync_reset_vram()
    device = torch.device("cuda")
    t0 = time.perf_counter()
    v_low_t = torch.as_tensor(v_low, device=device, dtype=torch.float32)
    f_low_t = torch.as_tensor(f_low, device=device, dtype=torch.int32)
    nf_low_t = torch.as_tensor(nf_low, device=device, dtype=torch.float32)
    cm = CuMesh(); cm.init(v_low_t, f_low_t); cm.build_bvh()
    torch.cuda.synchronize()
    t_bvh_b = time.perf_counter() - t0

    t0 = time.perf_counter()
    direct = 0
    for st in range(0, len(v_high), 400_000):
        en = min(st + 400_000, len(v_high))
        pb = torch.as_tensor(v_high[st:en], device=device, dtype=torch.float32)
        nvb = torch.as_tensor(nv_high[st:en], device=device, dtype=torch.float32)
        qr = cm.closest_points(pb, return_distance=True, return_point=False, return_barycentric=False, return_hit=True)
        cos_a = (nf_low_t[qr["face_id"].long()] * nvb).sum(dim=-1)
        direct += int(((cos_a >= 0.22) & (qr["distance"] <= 0.0035 * bbox_diag)).sum().item())
    torch.cuda.synchronize()
    t_bvh_q = time.perf_counter() - t0
    return {
        "kdtree_build_s": round(t_kd_b, 3),
        "kdtree_query_k24_s": round(t_kd_q, 3),
        "kdtree_total_s": round(t_kd_b + t_kd_q, 3),
        "bvh_build_s": round(t_bvh_b, 3),
        "bvh_query_s": round(t_bvh_q, 3),
        "bvh_total_s": round(t_bvh_b + t_bvh_q, 3),
        "bvh_direct_hit_pct": round(100.0 * direct / max(len(v_high), 1), 2),
        "bvh_peak_vram_gb": _peak_vram_gb(),
    }


def bench_3_2_bvh() -> dict[str, Any]:
    print("\n=== BENCHMARK 3.2: 1.5M -> 4K RELIEF TRANSFER (GPU BVH Tier-0 vs CPU cKDTree) ===")
    pairs = [
        (
            "big_ben_soldier",
            WORKSPACE_ROOT / "library/projects/big_ben_soldier/geo_20261231_193324_22c24e/geometry/detail.glb",
            WORKSPACE_ROOT / "library/projects/big_ben_soldier/tex_20261231_200511_16dea4/textures/textured_mesh.glb",
            WORKSPACE_ROOT / "library/projects/big_ben_soldier/tex_20261231_200511_16dea4/textures/baked_albedo.png",
            WORKSPACE_ROOT / "library/projects/big_ben_soldier/tex_20261231_200511_16dea4/textures/baked_mr.png",
        ),
        (
            "space_orc_armored_ultra",
            WORKSPACE_ROOT / "library/projects/space_orc_armored_ultra/geo_20261231_192555_242b6f/geometry/detail.glb",
            WORKSPACE_ROOT / "library/projects/space_orc_armored_ultra/tex_20261231_195435_ea596e/textures/textured_mesh.glb",
            WORKSPACE_ROOT / "library/projects/space_orc_armored_ultra/tex_20261231_195435_ea596e/textures/baked_albedo.png",
            WORKSPACE_ROOT / "library/projects/space_orc_armored_ultra/tex_20261231_195435_ea596e/textures/baked_mr.png",
        ),
    ]
    out: dict[str, Any] = {}
    for name, hp, lp, alb, mr in pairs:
        if not (hp.is_file() and lp.is_file() and alb.is_file() and mr.is_file()):
            out[name] = {"skipped": "missing files"}
            continue
        print(f"\n[{name}]")
        n_kd = BENCH_DIR / f"{name}_norm_kd.png"
        g_kd = BENCH_DIR / f"{name}_kd.glb"
        n_bvh = BENCH_DIR / f"{name}_norm_bvh.png"

        r_kd = bake_high_to_low_normal_map(
            high_mesh_path=hp, low_tex_glb_path=lp, albedo_path=alb, mr_path=mr,
            out_normal_png=n_kd, out_glb_path=g_kd, bake_ao_cavity=False,
        )
        r_bvh = _bake_normal_bvh_tier0(
            high_mesh_path=hp, low_tex_glb_path=lp, albedo_path=alb, mr_path=mr,
            out_normal_png=n_bvh,
        )
        diff = _normal_map_diff(n_kd, n_bvh)
        m2_proj = _method2_bvh_tier0_proj_bench(hp, lp)
        speedup = round(r_kd["timings"]["total"] / max(r_bvh["timings"]["total"], 1e-3), 2)
        m1_kd_search = r_kd["timings"]["kdtree_build"] + r_kd["timings"]["kdtree_query"] + r_kd["timings"]["cuda_normal_bake"]
        m1_bvh_search = r_bvh["timings"]["bvh_build"] + r_bvh["timings"]["bvh_query"] + r_bvh["timings"]["lazy_kdtree_build"] + r_bvh["timings"]["lazy_kdtree_query"]
        out[name] = {
            "kdtree_normal_bake": {"timings": r_kd["timings"], "peak_vram_gb": r_kd["peak_vram_gb"]},
            "bvh_tier0_normal_bake": r_bvh,
            "normal_diff_vs_kdtree": diff,
            "total_speedup_x": speedup,
            "search_stage_speedup_x": round(m1_kd_search / max(m1_bvh_search, 1e-3), 2),
            "method2_vertex_proj": m2_proj,
        }
        print(f"  Method1 total: KDTree={r_kd['timings']['total']}s vs BVH={r_bvh['timings']['total']}s ({speedup}x) "
              f"| direct_hit={r_bvh['bvh_direct_hit_pct']}% | PSNR={diff['psnr_db']}dB mean_ang={diff['mean_ang_deg']}deg")
        print(f"  Method1 search-only: KD={m1_kd_search:.2f}s vs BVH={m1_bvh_search:.2f}s ({out[name]['search_stage_speedup_x']}x)")
        print(f"  Method2 v_proj: KDTree={m2_proj['kdtree_total_s']}s vs BVH={m2_proj['bvh_total_s']}s "
              f"direct_hit={m2_proj['bvh_direct_hit_pct']}%")
    return out


def _weld_for_unbake(mesh: trimesh.Trimesh):
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int64)
    uv = np.asarray(mesh.visual.uv, dtype=np.float32)
    n_v = compute_position_welded_normals(v, f)
    span = max(float(np.ptp(v, axis=0).max()), 1e-6)
    v_min = v.min(axis=0).astype(np.float64)
    q = np.round((v.astype(np.float64) - v_min) / span * 2_000_000.0).astype(np.int64)
    _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    v_u = v[first_idx]
    n_u = n_v[first_idx]
    f_u = inv[f].astype(np.int32)
    cn = n_v[f]  # [F, 3, 3] welded normals per corner
    uv_f = uv[f]  # [F, 3, 2] original UV per corner
    return v_u, f_u, cn, uv_f


def _mean_dist_to_mesh(query_v: np.ndarray, target_v: np.ndarray, target_f: np.ndarray) -> dict[str, float]:
    device = torch.device("cuda")
    cm = CuMesh()
    cm.init(
        torch.as_tensor(target_v, device=device, dtype=torch.float32),
        torch.as_tensor(target_f, device=device, dtype=torch.int32),
    )
    cm.build_bvh()
    dists = []
    for st in range(0, len(query_v), 400_000):
        en = min(st + 400_000, len(query_v))
        qb = torch.as_tensor(query_v[st:en], device=device, dtype=torch.float32)
        d = cm.closest_points(qb, return_distance=True, return_point=False, return_barycentric=False, return_hit=False)["distance"]
        dists.append(d.cpu().numpy())
    all_d = np.concatenate(dists)
    return {
        "mean": round(float(all_d.mean()), 6),
        "p95": round(float(np.percentile(all_d, 95)), 6),
        "max": round(float(all_d.max()), 6),
    }


def bench_3_3_unbake() -> dict[str, Any]:
    print("\n=== BENCHMARK 3.3: UNBAKE NORMALS (PCG vs GN, V-FLIP SIGN CHECK & REAL 1.5M RECOVERY) ===")
    out: dict[str, Any] = {}
    device = torch.device("cuda")

    # A. Synthetic planar patch facing +Z with outward convex dome normal map (checks PNG V-flip sign!)
    nx, ny = 24, 24
    xs = np.linspace(-1, 1, nx)
    ys = np.linspace(-1, 1, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts_s = np.stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)], axis=-1).astype(np.float32)
    uvs_s = np.stack([(gx.ravel() + 1) * 0.5, (gy.ravel() + 1) * 0.5], axis=-1).astype(np.float32)
    faces_s = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i; b = a + 1; c = a + nx; d = c + 1
            faces_s.append([a, b, d]); faces_s.append([a, d, c])
    faces_s = np.asarray(faces_s, dtype=np.int32)
    cn_s = np.zeros((len(faces_s), 3, 3), dtype=np.float32); cn_s[..., 2] = 1.0
    uv_f_s = uvs_s[faces_s]
    mat_ids_s = torch.zeros(len(faces_s), device=device, dtype=torch.int32)

    # Convex dome centered at u=0.5, v=0.75 (upper half -> PNG row=0.25*H when flipped properly!)
    h_res = 256
    pu = (np.arange(h_res) + 0.5) / h_res
    pv_gl = 1.0 - (np.arange(h_res) + 0.5) / h_res  # row 0 = v=1.0
    uu, vv = np.meshgrid(pu, pv_gl, indexing="xy")
    sigma = 0.14
    r2 = (uu - 0.5) ** 2 + (vv - 0.75) ** 2
    g = np.exp(-r2 / (2 * sigma**2)) * 0.18
    # dh/du, dh/dv (OpenGL +Y = +v!)
    dhdu = -g * (uu - 0.5) / (sigma**2)
    dhdv = -g * (vv - 0.75) / (sigma**2)
    n_syn = np.stack([-dhdu, -dhdv, np.ones_like(g)], axis=-1)
    n_syn /= np.linalg.norm(n_syn, axis=-1, keepdims=True)
    nmap_png_t = torch.as_tensor(n_syn * 0.5 + 0.5, device=device, dtype=torch.float32)  # row 0 is v=1
    nmap_flipped_t = torch.flip(nmap_png_t, dims=[0]).contiguous()  # row 0 is v=0 for grid_sample!

    def _run_syn(tex_t, label):
        vs_t = torch.as_tensor(verts_s, device=device)
        fs_t = torch.as_tensor(faces_s, device=device)
        cns_t = torch.as_tensor(cn_s, device=device)
        uvs_t = torch.as_tensor(uv_f_s, device=device)
        ov, of, _ = unbake_normals(
            vs_t, fs_t, cns_t, edge_threshold=0.05, max_levels=2,
            normal_maps=[tex_t], mat_ids=mat_ids_s, uvs=uvs_t,
            normal_map_encoding="unorm", normal_map_y_flip=False,
            displacement_weight=4.0, enable_compile=False,
        )
        ov_np = ov.cpu().numpy()
        # Check center of dome (x=0, y=0.5 -> v=0.75) vs opposite half (x=0, y=-0.5 -> v=0.25)
        d_top = np.linalg.norm(ov_np[:, :2] - np.array([0.0, 0.5]), axis=1)
        d_bot = np.linalg.norm(ov_np[:, :2] - np.array([0.0, -0.5]), axis=1)
        z_top = float(ov_np[d_top < 0.15, 2].mean())
        z_bot = float(ov_np[d_bot < 0.15, 2].mean())
        print(f"  Synthetic ({label}): z_at_dome_v0.75={z_top:+.5f}, z_at_flat_v0.25={z_bot:+.5f}, max_z={ov_np[:,2].max():+.5f}")
        return {"z_at_dome": round(z_top, 5), "z_at_flat": round(z_bot, 5), "max_z": round(float(ov_np[:, 2].max()), 5)}

    out["synthetic_vflip_check"] = {
        "with_flip_expected_positive_at_dome": _run_syn(nmap_flipped_t, "WITH_VFLIP"),
        "without_flip_control": _run_syn(nmap_png_t, "NO_VFLIP"),
    }

    # B. Real 100k -> 4K normal map -> recovered relief vs 1.5M ground truth (big_ben_soldier)
    low_p = WORKSPACE_ROOT / "library/projects/big_ben_soldier/tex_20261231_200511_16dea4/textures/textured_mesh.glb"
    norm_p = WORKSPACE_ROOT / "library/projects/big_ben_soldier/tex_20261231_200511_16dea4/textures/baked_normal.png"
    high_p = WORKSPACE_ROOT / "library/projects/big_ben_soldier/geo_20261231_193324_22c24e/geometry/detail.glb"
    if low_p.is_file() and norm_p.is_file() and high_p.is_file():
        low_m = load_single_trimesh(low_p)
        high_m = load_single_trimesh(high_p)
        v_h = np.asarray(high_m.vertices, dtype=np.float32)
        f_h = np.asarray(high_m.faces, dtype=np.int32)
        base_dist = _mean_dist_to_mesh(np.asarray(low_m.vertices, np.float32), v_h, f_h)
        print(f"\n  [big_ben_soldier] baseline 100k->1.5M dist: {base_dist}")
        out["big_ben_soldier_baseline_100k"] = {"faces": int(len(low_m.faces)), "dist_to_15m": base_dist}

        v_u, f_u, cn_u, uv_f_u = _weld_for_unbake(low_m)
        bbox_diag = float(np.linalg.norm(v_u.max(axis=0) - v_u.min(axis=0)))
        edge_thr = 0.0055 * bbox_diag
        nmap_np = np.asarray(Image.open(norm_p).convert("RGB"), dtype=np.float32) / 255.0
        # Downsample 4K -> 2K if needed for memory? 4K fp32 is 200MB — fits effortlessly on 24GB 4090!
        nmap_t = torch.flip(torch.as_tensor(nmap_np, device=device, dtype=torch.float32), dims=[0]).contiguous()
        mat_ids = torch.zeros(len(f_u), device=device, dtype=torch.int32)
        v_t = torch.as_tensor(v_u, device=device, dtype=torch.float32)
        f_t = torch.as_tensor(f_u, device=device, dtype=torch.int32)
        cn_t = torch.as_tensor(cn_u, device=device, dtype=torch.float32)
        uv_t = torch.as_tensor(uv_f_u, device=device, dtype=torch.float32)

        for solver in ("pcg", "gn"):
            try:
                _sync_reset_vram()
                t0 = time.perf_counter()
                if solver == "pcg":
                    ov, of, _ = unbake_normals(
                        v_t, f_t, cn_t, edge_threshold=edge_thr, max_levels=2,
                        normal_maps=[nmap_t], mat_ids=mat_ids, uvs=uv_t,
                        normal_map_encoding="unorm", normal_map_y_flip=False,
                        displacement_weight=12.0, enable_compile=False,
                    )
                else:
                    ov, of, _ = unbake_normals_gn(
                        v_t, f_t, cn_t, edge_threshold=edge_thr, max_levels=2,
                        normal_maps=[nmap_t], mat_ids=mat_ids, uvs=uv_t,
                        normal_map_encoding="unorm", normal_map_y_flip=False,
                    )
                torch.cuda.synchronize()
                el = time.perf_counter() - t0
                pv = _peak_vram_gb()
                ov_np = ov.cpu().numpy()
                of_np = of.cpu().numpy()
                finite_ok = bool(np.isfinite(ov_np).all())
                dist_res = _mean_dist_to_mesh(ov_np, v_h, f_h) if finite_ok else {}
                out[f"big_ben_soldier_unbake_{solver}"] = {
                    "elapsed_s": round(el, 3),
                    "peak_vram_gb": pv,
                    "input_faces": int(len(f_u)),
                    "output_faces": int(len(of_np)),
                    "output_vertices": int(len(ov_np)),
                    "finite_ok": finite_ok,
                    "edge_threshold": round(edge_thr, 6),
                    "dist_to_15m": dist_res,
                }
                trimesh.Trimesh(ov_np, of_np, process=False).export(str(VISUAL_DIR / f"big_ben_unbake_{solver}.glb"), file_type="glb")
                print(f"  unbake_{solver}: {el:.2f}s faces={len(of_np):,} vram={pv}GB finite={finite_ok} dist_to_15m={dist_res}")
            except Exception as exc:
                out[f"big_ben_soldier_unbake_{solver}"] = {"error": str(exc)}
                print(f"  unbake_{solver} ERROR: {exc}")
        # Export baseline 100k too for visual QA comparison
        trimesh.Trimesh(v_u, f_u, process=False).export(str(VISUAL_DIR / "big_ben_base_100k.glb"), file_type="glb")
        trimesh.Trimesh(v_h, f_h, process=False).export(str(VISUAL_DIR / "big_ben_gt_15m.glb"), file_type="glb")
    return out


def bench_3_4_repair_and_dc() -> dict[str, Any]:
    print("\n=== BENCHMARK 3.4: GPU REPAIR + TAUBIN + QEM + WATERTIGHT DUAL CONTOURING ===")
    src_p = WORKSPACE_ROOT / "library/projects/motoruota_1931/geo_20261231_133654_98fdb3/geometry/detail.glb"
    if not src_p.is_file():
        return {"skipped": f"missing {src_p}"}
    mesh = load_single_trimesh(src_p)
    v_np = np.asarray(mesh.vertices, dtype=np.float32)
    f_np = np.asarray(mesh.faces, dtype=np.int32)
    es_in = _edge_stats_np(f_np, len(v_np))
    out: dict[str, Any] = {"input": {"vertices": int(len(v_np)), "faces": int(len(f_np)), **es_in}}
    print(f"  Input motoruota_1931: verts={len(v_np):,} faces={len(f_np):,} {es_in}")

    device = torch.device("cuda")
    v_t = torch.as_tensor(v_np, device=device)
    f_t = torch.as_tensor(f_np, device=device)

    # Chain A: repair -> smooth -> simplify (50%)
    _sync_reset_vram()
    t0 = time.perf_counter()
    cm = CuMesh(); cm.init(v_t.clone(), f_t.clone())
    cm.remove_duplicate_faces()
    cm.remove_degenerate_faces()
    cm.repair_non_manifold_edges()
    cm.remove_non_manifold_faces()
    cm.fill_holes_fast(max_hole_perimeter=0.08)
    cm.unify_face_orientations()
    cm.taubin_smooth(iterations=4)
    cm.simplify(target_num_faces=len(f_np) // 2, verbose=False, options={"lambda_skinny": 1e-2})
    rv, rf = cm.read()
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    pv = _peak_vram_gb()
    rv_np = rv.cpu().numpy(); rf_np = rf.cpu().numpy()
    es_rep = _edge_stats_np(rf_np, len(rv_np))
    d_rep = _mean_dist_to_mesh(rv_np, v_np, f_np)
    trimesh.Trimesh(rv_np, rf_np, process=False).export(str(VISUAL_DIR / "motoruota_repaired_qem.glb"), file_type="glb")
    out["repair_taubin_qem"] = {
        "elapsed_s": round(el, 3), "peak_vram_gb": pv,
        "vertices": int(len(rv_np)), "faces": int(len(rf_np)),
        **es_rep, "dist_to_orig": d_rep,
    }
    print(f"  Repair+Taubin+QEM: {el:.2f}s faces={len(rf_np):,} {es_rep} dist={d_rep} vram={pv}GB")

    # Chain B: Watertight narrow-band Dual Contouring remesh (resolution=384)
    _sync_reset_vram()
    t0 = time.perf_counter()
    lo = v_t.min(dim=0).values; hi = v_t.max(dim=0).values
    center = (lo + hi) * 0.5
    scale = float((hi - lo).max().item()) * 1.06
    dv, df = remeshing.remesh_narrow_band_dc(
        v_t, f_t, center=center, scale=scale, resolution=384, band=1.5, project_back=0.6
    )
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    pv = _peak_vram_gb()
    dv_np = dv.cpu().numpy(); df_np = df.cpu().numpy()
    es_dc = _edge_stats_np(df_np, len(dv_np))
    d_dc = _mean_dist_to_mesh(dv_np, v_np, f_np)
    trimesh.Trimesh(dv_np, df_np, process=False).export(str(VISUAL_DIR / "motoruota_remesh_dc384.glb"), file_type="glb")
    trimesh.Trimesh(v_np, f_np, process=False).export(str(VISUAL_DIR / "motoruota_orig.glb"), file_type="glb")
    out["remesh_narrow_band_dc_384"] = {
        "elapsed_s": round(el, 3), "peak_vram_gb": pv,
        "vertices": int(len(dv_np)), "faces": int(len(df_np)),
        **es_dc, "dist_to_orig": d_dc,
    }
    print(f"  remesh_narrow_band_dc(384): {el:.2f}s faces={len(df_np):,} {es_dc} dist={d_dc} vram={pv}GB")
    return out


def bench_3_5_cfg_rescale() -> dict[str, Any]:
    print("\n=== BENCHMARK 3.5: CFG RESCALE (BITWISE 0.0 + VARIANCE DAMPING CHECK) ===")
    torch.manual_seed(42)
    xt = torch.randn(1, 2048, 32, device="cuda", dtype=torch.float32)
    t = torch.tensor(0.75, device="cuda", dtype=torch.float32)
    v_pos = torch.randn_like(xt) * 0.9
    v_neg = -v_pos * 0.6 + torch.randn_like(xt) * 0.5
    cfg = 4.5

    v_cfg = v_pos + cfg * (v_pos - v_neg)

    def _apply_rescale(xt_, t_, v_pos_, v_cfg_, rescale: float):
        if rescale <= 0.0:
            return v_cfg_
        x0_pos = xt_ - t_ * v_pos_
        x0_cfg = xt_ - t_ * v_cfg_
        dims = list(range(1, x0_pos.ndim))
        std_pos = x0_pos.std(dim=dims, keepdim=True)
        std_cfg = x0_cfg.std(dim=dims, keepdim=True).clamp_min(1e-8)
        x0_rescaled = x0_cfg * (std_pos / std_cfg)
        x0_out = rescale * x0_rescaled + (1.0 - rescale) * x0_cfg
        return (xt_ - x0_out) / t_.clamp_min(1e-6)

    v0 = _apply_rescale(xt, t, v_pos, v_cfg, 0.0)
    bitwise_ok = bool(torch.equal(v0, v_cfg))
    v7 = _apply_rescale(xt, t, v_pos, v_cfg, 0.7)
    x0_pos = xt - t * v_pos
    x0_cfg = xt - t * v_cfg
    x0_r7 = xt - t * v7
    res = {
        "bitwise_equal_at_0": bitwise_ok,
        "std_x0_pos": round(float(x0_pos.std().item()), 5),
        "std_x0_cfg45_no_rescale": round(float(x0_cfg.std().item()), 5),
        "std_x0_cfg45_rescale07": round(float(x0_r7.std().item()), 5),
        "overshoot_ratio_no_rescale": round(float(x0_cfg.std().item() / x0_pos.std().item()), 3),
        "overshoot_ratio_rescale07": round(float(x0_r7.std().item() / x0_pos.std().item()), 3),
    }
    print(f"  bitwise_0={bitwise_ok} overshoot: {res['overshoot_ratio_no_rescale']}x -> {res['overshoot_ratio_rescale07']}x")
    return res


def main() -> None:
    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cumesh_version": cumesh.__version__,
    }
    report["bench_3_1_uv"] = bench_3_1_uv()
    report["bench_3_2_bvh"] = bench_3_2_bvh()
    report["bench_3_3_unbake"] = bench_3_3_unbake()
    report["bench_3_4_repair_and_dc"] = bench_3_4_repair_and_dc()
    report["bench_3_5_cfg_rescale"] = bench_3_5_cfg_rescale()

    json_path = BENCH_DIR / "benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact markdown summary
    md_lines = [
        f"# TRELLIS.3 CuMesh Benchmark Report ({report['timestamp']})",
        f"- GPU: `{report['gpu']}` | CuMesh: `{report['cumesh_version']}`",
        "",
        "## 3.1 UV Unwrap",
    ]
    for name, d in report["bench_3_1_uv"].items():
        md_lines.append(f"### {name} ({d.get('faces', '?')} faces)")
        for m in ("cumesh", "xatlas", "blender_smart"):
            md_lines.append(f"- `{m}`: `{json.dumps(d.get(m, {}), ensure_ascii=False)}`")
    md_lines += ["", "## 3.2 1.5M -> 4K Relief Transfer (BVH Tier-0 vs cKDTree)"]
    for name, d in report["bench_3_2_bvh"].items():
        md_lines.append(f"- `{name}`: speedup=`{d.get('total_speedup_x')}x`, search=`{d.get('search_stage_speedup_x')}x`, diff=`{d.get('normal_diff_vs_kdtree')}`, m2=`{d.get('method2_vertex_proj')}`")
    md_lines += ["", "## 3.3 Unbake Normals", f"```json\n{json.dumps(report['bench_3_3_unbake'], indent=2, ensure_ascii=False)}\n```"]
    md_lines += ["", "## 3.4 Repair + Taubin + QEM + DC Remesh", f"```json\n{json.dumps(report['bench_3_4_repair_and_dc'], indent=2, ensure_ascii=False)}\n```"]
    md_lines += ["", "## 3.5 CFG Rescale", f"```json\n{json.dumps(report['bench_3_5_cfg_rescale'], indent=2, ensure_ascii=False)}\n```"]
    (BENCH_DIR / "benchmark_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSAVED: {json_path}")


if __name__ == "__main__":
    main()
