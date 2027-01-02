import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

REPO_ROOT = Path(r"M:\Neyrosety\Kandinsky3D-geo")
TMP_ROOT = REPO_ROOT / ".tmp"
OUT_TMP = TMP_ROOT / "trellis3_bench" / "orc_full_ab"
OUT_PACK = REPO_ROOT / "outputs" / "ab_compare_for_blender" / "01b_OLD_vs_NEW_Simplifier_EqualPolys"
OUT_TMP.mkdir(parents=True, exist_ok=True)
OUT_PACK.mkdir(parents=True, exist_ok=True)

for _k in ("TEMP", "TMP", "TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
    os.environ[_k] = str(TMP_ROOT)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
tempfile.tempdir = str(TMP_ROOT)

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "Kandinsky3D"))

import numpy as np
import torch
import trimesh

from kandinsky3d.ops import mesh as k3d_mesh_ops
from ui.cumesh_ops import (
    _edge_stats_np,
    bvh_closest_points_gpu,
    postprocess_mesh_cumesh,
    prepare_mesh_uv_cumesh,
)

ORC_ULTRA_DIR = REPO_ROOT / "library" / "projects" / "space_orc_head_ultra"
HIGH_GLB = ORC_ULTRA_DIR / "geo_20261231_191637_33c70f" / "geometry" / "detail.glb"
OLD_REDECODE_125K_GLB = ORC_ULTRA_DIR / "geo_20261231_192535_a1804a" / "geometry" / "detail.glb"
OLD_REDECODE_META = ORC_ULTRA_DIR / "geo_20261231_192535_a1804a" / "metadata.json"


def load_single_mesh(path: Path) -> trimesh.Trimesh:
    obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(obj, trimesh.Scene):
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    return obj


def sample_surface_points(mesh: trimesh.Trimesh, count: int = 500_000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    tris = v[f]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    probs = areas / np.maximum(areas.sum(), 1e-12)
    fidx = rng.choice(len(f), size=count, replace=True, p=probs)
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    chosen = tris[fidx]
    pts = w0[:, None] * chosen[:, 0] + w1[:, None] * chosen[:, 1] + w2[:, None] * chosen[:, 2]
    return np.ascontiguousarray(pts, dtype=np.float32)


def triangle_quality_stats(v: np.ndarray, f: np.ndarray) -> dict:
    vf = v[f].astype(np.float64)
    e0 = vf[:, 1] - vf[:, 0]
    e1 = vf[:, 2] - vf[:, 1]
    e2 = vf[:, 0] - vf[:, 2]
    l0_sq = np.einsum("ij,ij->i", e0, e0)
    l1_sq = np.einsum("ij,ij->i", e1, e1)
    l2_sq = np.einsum("ij,ij->i", e2, e2)
    denom = np.maximum(l0_sq + l1_sq + l2_sq, 1e-24)
    area2 = np.linalg.norm(np.cross(e0, -e2), axis=1)
    area = 0.5 * area2
    q = (4.0 * math.sqrt(3.0) * area) / denom
    q = np.clip(q, 0.0, 1.0)
    degen = int((area < 1e-11).sum())
    skinny_15 = int((q < 0.15).sum())
    skinny_05 = int((q < 0.05).sum())
    return {
        "mean_q": round(float(q.mean()), 4),
        "median_q": round(float(np.median(q)), 4),
        "p05_q": round(float(np.percentile(q, 5)), 4),
        "skinny_lt_015_count": skinny_15,
        "skinny_lt_015_pct": round(100.0 * skinny_15 / max(len(f), 1), 3),
        "skinny_lt_005_count": skinny_05,
        "skinny_lt_005_pct": round(100.0 * skinny_05 / max(len(f), 1), 3),
        "degenerate_area_lt_1e11": degen,
    }


def run_libmesh_simplify(v_np: np.ndarray, f_np: np.ndarray, n_faces: int, out_path: Path) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    vt = torch.as_tensor(v_np, device="cuda", dtype=torch.float32)
    ft = torch.as_tensor(f_np, device="cuda", dtype=torch.int32)
    ov_t, of_t = k3d_mesh_ops.simplify(vt, ft, n_faces=int(n_faces), multiwave_qem=True)
    torch.cuda.synchronize()
    gpu_s = time.perf_counter() - t0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    ov_np = ov_t.detach().cpu().numpy().astype(np.float32)
    of_np = of_t.detach().cpu().numpy().astype(np.int32)
    del vt, ft, ov_t, of_t
    torch.cuda.empty_cache()
    trimesh.Trimesh(ov_np, of_np, process=False).export(str(out_path), file_type="glb")
    return {
        "gpu_s": round(gpu_s, 3),
        "peak_vram_gb": peak_vram,
        "out_mesh_path": str(out_path),
        "out_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "vertices": int(len(ov_np)),
        "faces": int(len(of_np)),
    }


def eval_variant(
    name: str,
    mesh_path: Path,
    gt_v: np.ndarray,
    gt_f: np.ndarray,
    gt_pts: np.ndarray,
    run_info: dict,
    run_uv: bool = False,
) -> dict:
    m = load_single_mesh(mesh_path)
    v = np.asarray(m.vertices, dtype=np.float32)
    f = np.asarray(m.faces, dtype=np.int32)
    edges = _edge_stats_np(f, len(v))
    tq = triangle_quality_stats(v, f)

    # Forward: GT 500k surface samples -> simplified mesh (captures lost micro-relief!)
    fwd = bvh_closest_points_gpu(v, f, gt_pts, device="cuda")["distance"]
    # Backward: simplified vertices -> GT 1.50M mesh (captures surface drift/shrinkage!)
    bwd = bvh_closest_points_gpu(gt_v, gt_f, v, device="cuda")["distance"]

    res = {
        "name": name,
        "path": str(mesh_path),
        "size_mb": round(mesh_path.stat().st_size / (1024 * 1024), 2),
        "vertices": int(len(v)),
        "faces": int(len(f)),
        **run_info,
        "topology": edges,
        "tri_quality": tq,
        "err_gt_to_simp": {
            "mean": round(float(fwd.mean()), 6),
            "p95": round(float(np.percentile(fwd, 95)), 6),
            "p99": round(float(np.percentile(fwd, 99)), 6),
            "max": round(float(fwd.max()), 6),
        },
        "err_simp_to_gt": {
            "mean": round(float(bwd.mean()), 6),
            "p95": round(float(np.percentile(bwd, 95)), 6),
            "max": round(float(bwd.max()), 6),
        },
    }

    if run_uv:
        print(f"  Running CuMesh UV unwrap check on {name}...", flush=True)
        _, uv_rep = prepare_mesh_uv_cumesh(m, resolution=2048)
        res["uv_cumesh"] = {
            "cumesh_charts": uv_rep.get("cumesh_charts"),
            "edge_connected_charts": uv_rep.get("edge_connected_charts"),
            "occupancy": uv_rep.get("validation", {}).get("occupancy"),
            "timings": uv_rep.get("timings"),
        }

    # Check if meshes are aligned in world space (bbox)
    res["bbox_min"] = [round(float(x), 4) for x in v.min(axis=0)]
    res["bbox_max"] = [round(float(x), 4) for x in v.max(axis=0)]
    torch.cuda.empty_cache()
    return res


def main() -> None:
    print("Loading 1.50M source mesh & old redecode 125k...", flush=True)
    gt_mesh = load_single_mesh(HIGH_GLB)
    gt_v = np.asarray(gt_mesh.vertices, dtype=np.float32)
    gt_f = np.asarray(gt_mesh.faces, dtype=np.int32)
    print(f"GT: verts={len(gt_v)}, faces={len(gt_f)}, size={HIGH_GLB.stat().st_size / (1024**2):.2f} MB", flush=True)

    gt_pts = sample_surface_points(gt_mesh, count=500_000, seed=42)
    old_meta = json.loads(OLD_REDECODE_META.read_text(encoding="utf-8"))

    # Warmup both CUDA simplifiers on a tiny icosphere so kernel compilation/init doesn't skew timings
    print("Warming up CUDA kernels on small sphere...", flush=True)
    sph = trimesh.creation.icosphere(subdivisions=3)
    sv = np.asarray(sph.vertices, dtype=np.float32)
    sf = np.asarray(sph.faces, dtype=np.int32)
    _ = k3d_mesh_ops.simplify(torch.as_tensor(sv, device="cuda"), torch.as_tensor(sf, device="cuda"), n_faces=500, multiwave_qem=True)
    warm_in = OUT_TMP / "_warm_in.glb"
    warm_out = OUT_TMP / "_warm_out.glb"
    sph.export(str(warm_in), file_type="glb")
    _ = postprocess_mesh_cumesh(warm_in, warm_out, mode="repair", target_faces=500, taubin_iters=0)
    torch.cuda.synchronize()

    # File paths in Blender comparison folder
    p_old_redec_125 = OUT_PACK / "OLD_A_Redecode_FromLatents_125k.glb"
    p_old_lib_125 = OUT_PACK / "OLD_B_KandinskyLibmesh_Direct_125k.glb"
    p_new_cm_125_t0 = OUT_PACK / "NEW_CuMesh_Mode1_Taubin0_125k.glb"

    p_old_lib_240 = OUT_PACK / "OLD_KandinskyLibmesh_Direct_240k.glb"
    p_new_cm_240_t0 = OUT_PACK / "NEW_CuMesh_Mode1_Taubin0_240k.glb"
    p_new_cm_240_t1 = OUT_PACK / "NEW_CuMesh_Mode1_Taubin1_240k.glb"

    # 1. Copy OLD_A (redecode 125k from .pt latents)
    shutil.copy2(OLD_REDECODE_125K_GLB, p_old_redec_125)
    old_redec_info = {
        "gpu_s": float(old_meta.get("timings", {}).get("decode_and_postprocess", 12.41)),
        "total_s": float(old_meta.get("timings", {}).get("total", 17.87)),
        "peak_vram_gb": float(old_meta.get("gpu", {}).get("peak_allocated_gb", 15.56)),
        "requires_latents": True,
    }

    # 2. Run OLD_B _libmesh.simplify -> 125k
    print("Running OLD_B _libmesh.simplify -> 125,000...", flush=True)
    info_old_lib_125 = run_libmesh_simplify(gt_v, gt_f, 125_000, p_old_lib_125)
    info_old_lib_125["requires_latents"] = False
    print("  ->", info_old_lib_125, flush=True)

    # 3. Run NEW CuMesh Mode 1 (taubin=0) -> 125k
    print("Running NEW CuMesh Mode 1 (taubin=0) -> 125,000...", flush=True)
    cm_125 = postprocess_mesh_cumesh(HIGH_GLB, p_new_cm_125_t0, mode="repair", target_faces=125_000, taubin_iters=0)
    info_new_cm_125 = {
        "gpu_s": cm_125["gpu_s"],
        "total_s": cm_125["total_s"],
        "peak_vram_gb": cm_125["peak_vram_gb"],
        "requires_latents": False,
    }
    print("  ->", info_new_cm_125, "out_faces=", cm_125["output"]["faces"], flush=True)

    # 4. Run OLD _libmesh.simplify -> 240k
    print("Running OLD _libmesh.simplify -> 240,000...", flush=True)
    info_old_lib_240 = run_libmesh_simplify(gt_v, gt_f, 240_000, p_old_lib_240)
    info_old_lib_240["requires_latents"] = False
    print("  ->", info_old_lib_240, flush=True)

    # 5. Run NEW CuMesh Mode 1 (taubin=0) -> 240k
    print("Running NEW CuMesh Mode 1 (taubin=0) -> 240,000...", flush=True)
    cm_240_t0 = postprocess_mesh_cumesh(HIGH_GLB, p_new_cm_240_t0, mode="repair", target_faces=240_000, taubin_iters=0)
    info_new_cm_240_t0 = {
        "gpu_s": cm_240_t0["gpu_s"],
        "total_s": cm_240_t0["total_s"],
        "peak_vram_gb": cm_240_t0["peak_vram_gb"],
        "requires_latents": False,
    }
    print("  ->", info_new_cm_240_t0, "out_faces=", cm_240_t0["output"]["faces"], flush=True)

    # 6. Run NEW CuMesh Mode 1 (taubin=1) -> 240k
    print("Running NEW CuMesh Mode 1 (taubin=1) -> 240,000...", flush=True)
    cm_240_t1 = postprocess_mesh_cumesh(HIGH_GLB, p_new_cm_240_t1, mode="repair", target_faces=240_000, taubin_iters=1)
    info_new_cm_240_t1 = {
        "gpu_s": cm_240_t1["gpu_s"],
        "total_s": cm_240_t1["total_s"],
        "peak_vram_gb": cm_240_t1["peak_vram_gb"],
        "requires_latents": False,
    }
    print("  ->", info_new_cm_240_t1, "out_faces=", cm_240_t1["output"]["faces"], flush=True)

    # Evaluate all 6 against 1.50M ground truth!
    print("Evaluating all 6 variants against 1.50M GT...", flush=True)
    variants = [
        eval_variant("OLD_A_Redecode_FromLatents_125k", p_old_redec_125, gt_v, gt_f, gt_pts, old_redec_info, run_uv=True),
        eval_variant("OLD_B_KandinskyLibmesh_Direct_125k", p_old_lib_125, gt_v, gt_f, gt_pts, info_old_lib_125, run_uv=True),
        eval_variant("NEW_CuMesh_Mode1_Taubin0_125k", p_new_cm_125_t0, gt_v, gt_f, gt_pts, info_new_cm_125, run_uv=True),
        eval_variant("OLD_KandinskyLibmesh_Direct_240k", p_old_lib_240, gt_v, gt_f, gt_pts, info_old_lib_240, run_uv=False),
        eval_variant("NEW_CuMesh_Mode1_Taubin0_240k", p_new_cm_240_t0, gt_v, gt_f, gt_pts, info_new_cm_240_t0, run_uv=False),
        eval_variant("NEW_CuMesh_Mode1_Taubin1_240k", p_new_cm_240_t1, gt_v, gt_f, gt_pts, info_new_cm_240_t1, run_uv=False),
    ]

    # Also evaluate GT triangle quality for reference
    gt_info = {
        "vertices": int(len(gt_v)),
        "faces": int(len(gt_f)),
        "size_mb": round(HIGH_GLB.stat().st_size / (1024 * 1024), 2),
        "topology": _edge_stats_np(gt_f, len(gt_v)),
        "tri_quality": triangle_quality_stats(gt_v, gt_f),
        "bbox_min": [round(float(x), 4) for x in gt_v.min(axis=0)],
        "bbox_max": [round(float(x), 4) for x in gt_v.max(axis=0)],
    }

    report = {"ground_truth_1500k": gt_info, "variants": variants}
    rep_path = OUT_TMP / "equal_polys_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for r in variants:
        print(
            f"{r['name']}: faces={r['faces']}, gpu_s={r['gpu_s']}, vram={r['peak_vram_gb']}GB, "
            f"gt->simp(mean={r['err_gt_to_simp']['mean']}, p95={r['err_gt_to_simp']['p95']}, max={r['err_gt_to_simp']['max']}), "
            f"simp->gt(mean={r['err_simp_to_gt']['mean']}, p95={r['err_simp_to_gt']['p95']}), "
            f"q_mean={r['tri_quality']['mean_q']}, q_p05={r['tri_quality']['p05_q']}, "
            f"skinny<0.15={r['tri_quality']['skinny_lt_015_pct']}% ({r['tri_quality']['skinny_lt_015_count']}), "
            f"skinny<0.05={r['tri_quality']['skinny_lt_005_pct']}%, "
            f"bnd={r['topology']['boundary_edges']}, nm={r['topology']['non_manifold_edges']}"
            + (f", uv_charts={r['uv_cumesh']['edge_connected_charts']} (occ={r['uv_cumesh']['occupancy']})" if "uv_cumesh" in r else ""),
            flush=True,
        )
    print(f"REPORT_SAVED: {rep_path}", flush=True)


if __name__ == "__main__":
    main()
