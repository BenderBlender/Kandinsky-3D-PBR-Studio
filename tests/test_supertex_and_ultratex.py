"""Unit & HTTP API tests for v4.0 Dual-Engine 4K PBR (SuperTex 4K + Standalone UltraTex FLUX.2 + 4K AO/Cavity)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = REPO_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_k] = str(TMP_ROOT)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ui.config as cfg  # noqa: E402
from ui.highpoly_pbr import (  # noqa: E402
    bake_high_to_low_normal_map,
    compute_position_welded_normals,
    compute_uv_chart_ids_edge_connected,
    fast_rasterize_uv_surface,
)
from ui.supertex_enhancer import (  # noqa: E402
    apply_source_color_match,
    bake_multiview_frequency_hybrid_gpu,
    clean_view_white_rim_and_dilate,
    cure_bottom_view_lab_by_side_arbiter,
    srgb_to_lab,
    upscale_material_view_guided,
    upscale_rgb_ultrasharp,
)
from ui.ultratex_standalone.pipeline import resolve_ultratex_weights_dir, uno_schedule  # noqa: E402
from ui.ultratex_standalone.texverse_gbuffer import (  # noqa: E402
    build_ultratex_prep,
    make_camera_layers_from_prep,
    render_atlas_to_rig_views_cuda,
    rotate_ultratex_prep,
)


def _extract_glb_json(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    magic, _ver, _length = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF"
    chunk_len, chunk_type = struct.unpack_from("<I4s", raw, 12)
    assert chunk_type == b"JSON"
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


class TestSuperTexAndUltraTexMath(unittest.TestCase):
    def test_local_weights_present(self) -> None:
        wdir = resolve_ultratex_weights_dir()
        self.assertTrue((wdir / "flux-2-klein-base-9b-fp8.safetensors").is_file())
        self.assertTrue((cfg.MODELS_DIR / "upscale" / "4x-UltraSharp.pth").is_file())

    def test_ultrasharp_4x_and_guided_material_upscale(self) -> None:
        rng = np.random.default_rng(7)
        rgb = rng.uniform(0.15, 0.85, size=(32, 32, 3)).astype(np.float32)
        up = upscale_rgb_ultrasharp(rgb, target_scale=4.0, tile_size=24, tile_overlap=4)
        self.assertEqual(up.shape, (128, 128, 3))
        self.assertEqual(up.dtype, np.float32)
        self.assertTrue(np.isfinite(up).all())

        mat = np.full((32, 32, 3), 120, dtype=np.uint8)
        mat[:, 16:] = 210
        nrm = np.full((32, 32, 3), 0.5, dtype=np.float32)
        nrm[:, 16:, 0] = 0.9
        m_up = upscale_material_view_guided(mat, nrm, 128)
        self.assertEqual(m_up.shape, (128, 128, 3))
        self.assertEqual(m_up.dtype, np.uint8)

    def test_white_rim_cleanup_and_bottom_lab_cure(self) -> None:
        # 1. White rim cleanup: interior orange disk surrounded by a 2px near-white halo inside fg_mask
        yy, xx = np.mgrid[0:128, 0:128]
        r = np.hypot(xx - 64, yy - 64)
        fg = r <= 44.0
        img = np.ones((128, 128, 3), dtype=np.float32)
        img[r <= 41.5] = [0.75, 0.28, 0.12]  # warm rust interior
        img[(r > 41.5) & fg] = [0.97, 0.97, 0.97]  # undesired white silhouette halo
        cleaned, valid = clean_view_white_rim_and_dilate(img, fg, white_rim_px_at_1024=24.0)
        halo_band = (r > 41.8) & fg
        self.assertFalse(valid[halo_band].any())
        # Voronoi dilation must replace stripped white halo with warm rust (~0.75, 0.28, 0.12)
        self.assertLess(float(cleaned[halo_band, 2].mean()), 0.25)

        # 2. Bottom view Lab dark-drop cure: dark-dropped sole segment lifted toward side ring_l
        bot_mask = r <= 48.0
        bot_rgb = np.zeros((128, 128, 3), dtype=np.float32)
        left_half = bot_mask & (xx < 64)
        right_half = bot_mask & (xx >= 64)
        bot_rgb[left_half] = [0.06, 0.05, 0.05]   # Unnaturally dark-collapsed bottom half
        bot_rgb[right_half] = [0.08, 0.08, 0.09]  # Truly dark rubber half
        ring_l = np.full((128, 128), np.nan, dtype=np.float32)
        # Side views say left_half should be L*=56, while right_half really is dark L*=9
        ring_l[left_half & (r >= 40.0)] = 56.0
        ring_l[right_half & (r >= 40.0)] = 9.0
        cured, info = cure_bottom_view_lab_by_side_arbiter(bot_rgb, bot_mask, ring_l, k_clusters=4, seed=42)
        self.assertTrue(info["applied"])
        l_before_left = float(srgb_to_lab(bot_rgb)[left_half, 0].mean())
        l_after_left = float(srgb_to_lab(cured)[left_half, 0].mean())
        l_after_right = float(srgb_to_lab(cured)[right_half, 0].mean())
        self.assertGreater(l_after_left - l_before_left, 15.0)
        self.assertLess(l_after_right, 15.0)

    def test_texverse_gbuffer_hybrid_bake_and_source_color(self) -> None:
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.8)
        v = np.asarray(mesh.vertices, dtype=np.float32)
        f = np.asarray(mesh.faces, dtype=np.int64)
        n = compute_position_welded_normals(v, f)
        theta = np.arctan2(v[:, 0], v[:, 2])
        phi = np.arccos(np.clip(v[:, 1] / 0.8, -1.0, 1.0))
        uv = np.stack([(theta / (2.0 * np.pi)) % 1.0, phi / np.pi], axis=-1).astype(np.float32)

        ref = np.zeros((256, 256, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:256, 0:256]
        disk = ((xx - 128) ** 2 + (yy - 128) ** 2) <= 96 ** 2
        ref[disk] = [220, 75, 45, 255]

        prep = build_ultratex_prep(
            vertices=v, normals=n, faces=f, uvs=uv, reference_rgba=ref, render_size=256, alignment="fit_iou"
        )
        self.assertGreater(prep.fit_stats["iou"], 0.90)

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        uv_surf, _ = fast_rasterize_uv_surface(prep.uvs, prep.faces, prep.vertices, prep.normals, 256, dev)
        chart_ids, _ = compute_uv_chart_ids_edge_connected(prep.faces)

        alb_views = np.full((6, 256, 256, 3), 0.45, dtype=np.float32)
        mr_views = np.full((6, 256, 256, 3), 0.55, dtype=np.float32)
        layers, gates = make_camera_layers_from_prep(prep, alb_views, mr_views)
        self.assertGreaterEqual(min(g["iou"] for g in gates), 0.98)

        baked, obs, diag = bake_multiview_frequency_hybrid_gpu(
            uv_positions=uv_surf["position_flat"],
            uv_normals=uv_surf["normal_flat"],
            uv_valid_mask=uv_surf["valid"],
            uv_face_id_img=uv_surf["face_id_img"],
            chart_per_face=chart_ids,
            layers=layers,
            uv_resolution=256,
            device=dev,
        )
        self.assertEqual(baked.shape, (256, 256, 5))
        self.assertGreater(diag["observed_texels_pct"], 98.0)

        prep_rot = rotate_ultratex_prep(prep, azimuth_deg=45.0, elevation_deg=15.0, per_view=True)
        init2, keep2 = render_atlas_to_rig_views_cuda(
            prep_rot, baked[..., :3].astype(np.float32) / 255.0, obs, 256, first_pass_layers=layers
        )
        self.assertEqual(init2.shape, (6, 256, 256, 3))
        self.assertEqual(keep2.shape, (6, 256, 256))

        matched, sc_stats = apply_source_color_match(
            albedo_atlas_u8=baked[..., :3],
            source_rgba_pil=Image.fromarray(ref, mode="RGBA"),
            front_layer=layers[0],
            mesh_vertices=prep.vertices,
            mesh_faces=prep.faces,
            uv_positions=uv_surf["position_flat"],
            uv_normals=uv_surf["normal_flat"],
            uv_valid_mask=uv_surf["valid"],
            uv_face_ids_flat=uv_surf["face_id_flat"],
            uv_bary_flat=uv_surf["bary_flat"],
            device=dev,
        )
        self.assertTrue(sc_stats["applied"])
        self.assertEqual(matched.shape, (256, 256, 3))
        # Must be strictly JSON-serializable (no numpy scalar types leaking)
        json.dumps(sc_stats)

        sched = uno_schedule(22, 2592)
        self.assertEqual(len(sched), 23)
        self.assertAlmostEqual(sched[0], 1.0)
        self.assertAlmostEqual(sched[-1], 0.0)

    def test_astra_zbuffer_depths_beyond_2_0_and_rotated_cube_ao(self) -> None:
        from ui.highpoly_pbr import build_ortho_depth_dome_cuda, sample_depth_dome_ao_cuda
        from ui.ultratex_standalone.texverse_gbuffer import render_texverse_view_cuda

        # 1. Astra P0 regression: vertices at camera depth z = 2.15 (> 2.0) must NOT be clipped by INF_KEY
        quad_v = np.array(
            [[-0.3, -0.3, -0.48], [0.3, -0.3, -0.48], [0.3, 0.3, -0.48], [-0.3, 0.3, -0.48]],
            dtype=np.float32,
        )
        quad_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        quad_n = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
        gb = render_texverse_view_cuda(quad_v, quad_n, quad_f, None, 0, 128)
        self.assertTrue(gb["cover"][64, 64], "Depth z=2.15 must be covered (not dropped by INF_KEY)")
        self.assertAlmostEqual(float(gb["depth"][64, 64]), 1.67 + 0.48, places=2)

        # 2. Astra P1 regression: rotated cube corners in 26-dir AO depth dome must fit inside [-0.5, 0.5]
        cube = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dome = build_ortho_depth_dome_cuda(cube.vertices, cube.faces, n_dirs=26, dome_res=128, device=dev)
        self.assertLessEqual(float(np.linalg.norm(cube.vertices, axis=1).max() * dome["scale"]), 0.47)
        pts_t = torch.as_tensor(cube.vertices, device=dev, dtype=torch.float32)
        nrm_t = torch.as_tensor(compute_position_welded_normals(cube.vertices, cube.faces), device=dev, dtype=torch.float32)
        ao_vals = sample_depth_dome_ao_cuda(pts_t, nrm_t, dome)
        self.assertTrue(torch.isfinite(ao_vals).all())

    def test_4k_normal_ao_cavity_glb_occlusion_texture(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(TMP_ROOT)) as td_str:
            td = Path(td_str)
            low = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            v_l = np.asarray(low.vertices, dtype=np.float32)
            theta = np.arctan2(v_l[:, 0], v_l[:, 2])
            phi = np.arccos(np.clip(v_l[:, 1], -1.0, 1.0))
            uv_l = np.stack([(theta / (2.0 * np.pi)) % 1.0, phi / np.pi], axis=-1).astype(np.float32)
            low.visual = trimesh.visual.TextureVisuals(uv=uv_l)
            low_p = td / "low.glb"
            low.export(str(low_p))

            high = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
            vh = np.asarray(high.vertices, dtype=np.float32).copy()
            # Carve a sinusoidal groove so cavity & AO have real signal
            vh *= (1.0 + 0.04 * np.sin(vh[:, 1] * 18.0))[:, None]
            high.vertices = vh
            high_p = td / "high.glb"
            high.export(str(high_p))

            alb_p = td / "alb.png"
            mr_p = td / "mr.png"
            Image.new("RGB", (256, 256), (160, 140, 120)).save(alb_p)
            Image.new("RGB", (256, 256), (0, 150, 25)).save(mr_p)

            res = bake_high_to_low_normal_map(
                high_mesh_path=high_p,
                low_tex_glb_path=low_p,
                albedo_path=alb_p,
                mr_path=mr_p,
                out_normal_png=td / "norm.png",
                out_glb_path=td / "out_norm_ao.glb",
                uv_resolution=256,
                bake_ao_cavity=True,
                out_ao_png=td / "ao.png",
                out_cavity_png=td / "cavity.png",
                out_orm_png=td / "orm.png",
            )
            self.assertTrue(res["has_ao_cavity"])
            self.assertTrue((td / "ao.png").is_file())
            self.assertTrue((td / "cavity.png").is_file())
            self.assertTrue((td / "orm.png").is_file())
            gltf_json = _extract_glb_json(td / "out_norm_ao.glb")
            mat0 = gltf_json["materials"][0]
            self.assertIn("normalTexture", mat0)
            self.assertIn("occlusionTexture", mat0)

    def test_worker_mutex_vram_arbiter(self) -> None:
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import ui.worker as wrk
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        st = wrk.WorkerState()
        unloaded = []

        class _DummyUt:
            def is_loaded(self):
                return True

            def unload(self):
                unloaded.append("ultratex")

        st.geo_pipe = object()
        st.tex_pipe = object()
        st.ultratex_engine = _DummyUt()

        st.unload_all_except("ultratex")
        self.assertIsNone(st.geo_pipe)
        self.assertIsNone(st.tex_pipe)
        self.assertIsNotNone(st.ultratex_engine)

        st.unload_all_except("geo")
        self.assertIsNone(st.ultratex_engine)
        self.assertEqual(unloaded, ["ultratex"])

    def test_flux2_rope_inplace_memory_sla_linearity_and_chunked_fp8(self) -> None:
        from ui.ultratex_standalone.flux2_backbone import ScaledFP8LoRALinear, apply_rope_inplace
        from ui.ultratex_standalone.sparse_attention.utils import get_block_map, mean_pool

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Chunked ScaledFP8LoRALinear (with attached LoRA) matches unchunked forward
        lin = ScaledFP8LoRALinear(128, 256, bias=False).to(dev)
        w_bf = torch.randn(256, 128, device=dev, dtype=torch.bfloat16) * 0.05
        ws = torch.tensor(0.02, device=dev, dtype=torch.float32)
        w_fp8 = (w_bf.float() / ws).clamp(-448, 448).to(torch.float8_e4m3fn)
        lin.load_fp8_or_bf16(w_fp8, ws, None)
        lin.set_lora(
            torch.randn(16, 128, device=dev, dtype=torch.bfloat16) * 0.05,
            torch.randn(256, 16, device=dev, dtype=torch.bfloat16) * 0.05,
            scale=0.85,
        )
        x = torch.randn(1, 5000, 128, device=dev, dtype=torch.bfloat16)
        out_full = lin(x)
        out_chunk = lin.forward_chunked(x, token_chunk=1024)
        self.assertTrue(torch.allclose(out_full, out_chunk, atol=1e-2, rtol=1e-2))

        # 2. apply_rope_inplace bit-exactness vs float32 reference + <350 MB peak scratch at L=32768 on CUDA
        l_test = 32768 if dev.type == "cuda" else 1024
        q = torch.randn(1, 32, l_test, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, 32, l_test, 128, device=dev, dtype=torch.bfloat16)
        pe = torch.randn(1, 1, l_test, 64, 2, 2, device=dev, dtype=torch.float32)
        # Verify reference on a 2048 slice (or full on CPU)
        sl = min(l_test, 2048)
        qr_in = q[:, :, :sl].float().reshape(1, 32, sl, 64, 1, 2)
        kr_in = k[:, :, :sl].float().reshape(1, 32, sl, 64, 1, 2)
        pe_sl = pe[:, :, :sl]
        q_ref = (pe_sl[..., 0] * qr_in[..., 0] + pe_sl[..., 1] * qr_in[..., 1]).reshape(1, 32, sl, 128).to(torch.bfloat16)
        k_ref = (pe_sl[..., 0] * kr_in[..., 0] + pe_sl[..., 1] * kr_in[..., 1]).reshape(1, 32, sl, 128).to(torch.bfloat16)
        del qr_in, kr_in

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base_b = torch.cuda.memory_allocated()
        apply_rope_inplace(q, k, pe, token_chunk=4096)
        if dev.type == "cuda":
            spike_mb = (torch.cuda.max_memory_allocated() - base_b) / (1024 ** 2)
            self.assertLess(spike_mb, 350.0, f"RoPE scratch spike {spike_mb:.1f} MB exceeded 350 MB")
        self.assertEqual(float((q[:, :, :sl] - q_ref).abs().max().item()), 0.0)
        self.assertEqual(float((k[:, :, :sl] - k_ref).abs().max().item()), 0.0)

        # 3. SLA get_block_map linearity optimization (pooled_k == mean_pool(k - k_mean))
        if dev.type == "cuda":
            qs = torch.randn(1, 4, 2048, 128, device=dev, dtype=torch.bfloat16)
            ks = torch.randn(1, 4, 2048, 128, device=dev, dtype=torch.bfloat16)
            sp_none, lut_new, topk_new = get_block_map(qs, ks, 0.25, BLKQ=128, BLKK=64, return_sparse_map=False)
            self.assertIsNone(sp_none)
            arg_k = ks - torch.mean(ks, dim=-2, keepdim=True)
            old_scores = mean_pool(qs, 128) @ mean_pool(arg_k, 64).transpose(-1, -2)
            new_scores = mean_pool(qs, 128) @ (mean_pool(ks, 64) - torch.mean(ks, dim=-2, keepdim=True)).transpose(-1, -2)
            self.assertLess(float((old_scores - new_scores).abs().max().item()), 0.15)
            self.assertEqual(lut_new.shape[-1], topk_new)

    def test_sh9_delit_photometry_and_pbr_regularizer(self) -> None:
        from ui.texture_photometry import (
            calibrate_multiview_albedo_photometry,
            rec709_srgb_luma_255,
            regularize_kandinsky_pbr_materials,
        )

        # Build spherical normals on 256x256 disk
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        nx = (xx - 128.0) / 96.0
        ny = (128.0 - yy) / 96.0
        r2 = nx * nx + ny * ny
        fg = r2 <= 1.0
        nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        nrm_world = np.stack([nx, ny, nz], axis=-1)
        nrm_u8 = np.clip((nrm_world * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

        # 1. Zombie-like overexposed multi-view set with directional left->right studio shading on ref
        ref_rgb = np.zeros((256, 256, 3), dtype=np.float32)
        ref_rgb[fg] = np.array([0.50, 0.25, 0.12], dtype=np.float32)  # mid-tone orange/skin (~76 luma)
        # Apply strong directional shading strictly to ref (left dark, right lit)
        shade_l = np.clip(0.55 + 0.55 * nx, 0.35, 1.15)[..., None]
        ref_rgb = np.clip(ref_rgb * shade_l, 0.0, 1.0)
        # Neutral white teeth patch in center
        teeth = fg & (np.abs(xx - 128) < 18) & (np.abs(yy - 160) < 12)
        ref_rgb[teeth] = [0.96, 0.96, 0.96]
        ref_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        ref_rgba[..., :3] = np.clip(np.round(ref_rgb * 255.0), 0, 255).astype(np.uint8)
        ref_rgba[..., 3] = fg.astype(np.uint8) * 255

        # Generated views: +50% overexposed flat albedo (uniform left vs right!)
        gen_base = np.zeros((256, 256, 3), dtype=np.float32)
        gen_base[fg] = np.array([0.78, 0.39, 0.24], dtype=np.float32)
        gen_base[teeth] = [0.97, 0.97, 0.97]
        gen_views = [gen_base.copy() for _ in range(6)]
        fg_masks = [fg.copy() for _ in range(6)]
        nrm_list = [nrm_u8.copy() for _ in range(6)]

        luma_before = float(np.median(rec709_srgb_luma_255(gen_views[3])[fg]))
        cal_views, ph_stats = calibrate_multiview_albedo_photometry(
            gen_views,
            fg_masks,
            ref_rgba,
            front_view_idx=3,
            front_normal_map=nrm_u8,
            view_normal_maps=nrm_list,
            strength=0.88,
            delight_views_strength=0.25,
        )
        self.assertTrue(ph_stats["applied"])
        luma_after = float(np.median(rec709_srgb_luma_255(cal_views[3])[fg]))
        # Must cure overexposure meaningfully while keeping white teeth bright and left/right uniform (no baked shadows!)
        self.assertLess(luma_after, luma_before - 18.0)
        left_band = fg & (xx < 110) & (~teeth)
        right_band = fg & (xx > 146) & (~teeth)
        lr_diff = abs(
            float(rec709_srgb_luma_255(cal_views[3])[left_band].mean())
            - float(rec709_srgb_luma_255(cal_views[3])[right_band].mean())
        )
        self.assertLess(lr_diff, 3.0, f"Directional shadow leaked into calibrated albedo (L-R diff={lr_diff:.2f})")
        self.assertGreater(float(cal_views[3][teeth].mean() * 255.0), 220.0)

        # 2. Orc-like already balanced view must self-gate (unchanged <= 2.0/255)
        orc_ref = ref_rgba.copy()
        orc_ref[..., :3] = np.clip(np.round(np.full((256, 256, 3), 0.38) * 255.0), 0, 255).astype(np.uint8)
        orc_gen = [np.repeat(np.where(fg[..., None], 0.39, 1.0), 3, axis=-1).astype(np.float32) for _ in range(6)]
        orc_cal, orc_stats = calibrate_multiview_albedo_photometry(
            orc_gen, fg_masks, orc_ref, front_view_idx=3, front_normal_map=nrm_u8, strength=0.88
        )
        self.assertLessEqual(float(np.abs(orc_cal[3][fg] - orc_gen[3][fg]).mean() * 255.0), 2.0)
        self.assertLessEqual(float(orc_stats.get("gate", 0.0)), 0.15)

        # 3. PBR Material Regularizer: kills Zombie orange copper-foil shirt, preserves neutral steel & compact brass
        alb_m = np.full((256, 256, 3), 0.0, dtype=np.float32)
        mat_m = np.zeros((256, 256, 3), dtype=np.float32)  # ch0=Metallic, ch1=Roughness
        shirt = fg & (yy >= 120)
        steel = fg & (yy < 120) & (xx < 128)
        brass = fg & (yy < 120) & (xx >= 128) & (xx < 148) & (yy >= 90) & (yy < 110)  # compact <3% area
        skin = fg & (yy < 120) & (~steel) & (~brass)
        alb_m[shirt] = [142 / 255.0, 64 / 255.0, 25 / 255.0]
        mat_m[shirt] = [1.0, 68 / 255.0, 0.0]  # bogus copper foil!
        alb_m[steel] = [112 / 255.0, 114 / 255.0, 118 / 255.0]
        mat_m[steel] = [225 / 255.0, 90 / 255.0, 0.0]
        alb_m[brass] = [212 / 255.0, 172 / 255.0, 72 / 255.0]  # Hue ~43 deg
        mat_m[brass] = [220 / 255.0, 85 / 255.0, 0.0]
        alb_m[skin] = [125 / 255.0, 140 / 255.0, 92 / 255.0]
        mat_m[skin] = [156 / 255.0, 165 / 255.0, 0.0]

        reg_mats, mr_stats = regularize_kandinsky_pbr_materials(
            [alb_m.copy()], [mat_m.copy()], [fg], strength=1.0
        )
        json.dumps(mr_stats)
        self.assertLess(float(reg_mats[0][shirt, 0].mean()), 0.05)
        self.assertGreaterEqual(float(reg_mats[0][shirt, 1].mean()), 0.58)
        self.assertGreater(float(reg_mats[0][steel, 0].mean()), 0.84)  # >=95% of 225/255 preserved
        self.assertGreater(float(reg_mats[0][brass, 0].mean()), 0.82)  # compact brass preserved

    def test_chunked_hybrid_bake_and_deterministic_raster(self) -> None:
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.8)
        v = np.asarray(mesh.vertices, dtype=np.float32)
        f = np.asarray(mesh.faces, dtype=np.int64)
        n = compute_position_welded_normals(v, f)
        theta = np.arctan2(v[:, 0], v[:, 2])
        phi = np.arccos(np.clip(v[:, 1] / 0.8, -1.0, 1.0))
        uv = np.stack([(theta / (2.0 * np.pi)) % 1.0, phi / np.pi], axis=-1).astype(np.float32)
        ref = np.zeros((256, 256, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:256, 0:256]
        ref[((xx - 128) ** 2 + (yy - 128) ** 2) <= 96 ** 2] = [180, 110, 70, 255]

        prep = build_ultratex_prep(
            vertices=v, normals=n, faces=f, uvs=uv, reference_rgba=ref, render_size=128, alignment="fit_iou"
        )
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        r1, _ = fast_rasterize_uv_surface(prep.uvs, prep.faces, prep.vertices, prep.normals, 128, dev)
        r2, _ = fast_rasterize_uv_surface(prep.uvs, prep.faces, prep.vertices, prep.normals, 128, dev)
        self.assertTrue(np.array_equal(r1["face_id_img"], r2["face_id_img"]), "Rasterizer must be deterministic!")

        chart_ids, _ = compute_uv_chart_ids_edge_connected(prep.faces)
        rng = np.random.default_rng(123)
        alb_views = rng.uniform(0.15, 0.85, size=(6, 128, 128, 3)).astype(np.float32)
        mr_views = np.full((6, 128, 128, 3), 0.50, dtype=np.float32)
        layers, _ = make_camera_layers_from_prep(prep, alb_views, mr_views)

        baked_big, obs_big, _ = bake_multiview_frequency_hybrid_gpu(
            uv_positions=r1["position_flat"],
            uv_normals=r1["normal_flat"],
            uv_valid_mask=r1["valid"],
            uv_face_id_img=r1["face_id_img"],
            chart_per_face=chart_ids,
            layers=layers,
            uv_resolution=128,
            device=dev,
            chunk_texels=1_000_000,
        )
        baked_ch, obs_ch, _ = bake_multiview_frequency_hybrid_gpu(
            uv_positions=r1["position_flat"],
            uv_normals=r1["normal_flat"],
            uv_valid_mask=r1["valid"],
            uv_face_id_img=r1["face_id_img"],
            chart_per_face=chart_ids,
            layers=layers,
            uv_resolution=128,
            device=dev,
            chunk_texels=2048,
        )
        self.assertTrue(np.array_equal(obs_big, obs_ch))
        max_diff = int(np.abs(baked_big.astype(np.int16) - baked_ch.astype(np.int16)).max())
        self.assertLessEqual(max_diff, 1, f"Chunked bake diverged from unchunked by {max_diff}")

    def test_self_highpoly_ao_cavity(self) -> None:
        from ui.highpoly_pbr import bake_self_highpoly_ao_cavity

        with tempfile.TemporaryDirectory(dir=str(TMP_ROOT)) as td_str:
            td = Path(td_str)
            hp = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
            vh = np.asarray(hp.vertices, dtype=np.float32).copy()
            vh *= (1.0 + 0.05 * np.sin(vh[:, 1] * 20.0))[:, None]
            hp.vertices = vh
            theta = np.arctan2(vh[:, 0], vh[:, 2])
            phi = np.arccos(np.clip(vh[:, 1] / np.maximum(np.linalg.norm(vh, axis=1), 1e-6), -1.0, 1.0))
            uv = np.stack([(theta / (2.0 * np.pi)) % 1.0, phi / np.pi], axis=-1).astype(np.float32)
            hp.visual = trimesh.visual.TextureVisuals(uv=uv)
            hp_glb = td / "hp.glb"
            hp.export(str(hp_glb))

            alb_p = td / "alb.png"
            mr_p = td / "mr.png"
            Image.new("RGB", (256, 256), (160, 120, 90)).save(alb_p)
            Image.new("RGB", (256, 256), (0, 175, 0)).save(mr_p)

            res = bake_self_highpoly_ao_cavity(
                mesh_glb_path=hp_glb,
                albedo_path=alb_p,
                mr_path=mr_p,
                out_ao_png=td / "ao.png",
                out_cavity_png=td / "cavity.png",
                out_orm_png=td / "orm.png",
                out_glb_path=td / "hp_orm.glb",
                uv_resolution=256,
                dome_res=128,
                chunk_texels=4096,
            )
            self.assertTrue((td / "ao.png").is_file())
            self.assertTrue((td / "cavity.png").is_file())
            self.assertTrue((td / "orm.png").is_file())
            ao_arr = np.asarray(Image.open(td / "ao.png").convert("L"), dtype=np.float32)
            self.assertTrue(np.isfinite(ao_arr).all())
            self.assertGreater(float(ao_arr.std()), 2.0)
            gltf_json = _extract_glb_json(td / "hp_orm.glb")
            self.assertIn("occlusionTexture", gltf_json["materials"][0])
            json.dumps(res)


class TestUltraTexApiEndpoint(unittest.TestCase):
    def test_ultratex_endpoint_and_dual_engine_library_grouping(self) -> None:
        tmp_lib = TMP_ROOT / f"ut_api_lib_{uuid.uuid4().hex[:8]}"
        (tmp_lib / "projects" / "default").mkdir(parents=True, exist_ok=True)
        (tmp_lib / "uploads").mkdir(parents=True, exist_ok=True)

        img_p = tmp_lib / "uploads" / "front.png"
        side1_p = tmp_lib / "uploads" / "right.png"
        side2_p = tmp_lib / "uploads" / "back.png"
        side3_p = tmp_lib / "uploads" / "left.png"
        for p, col in ((img_p, (200, 80, 60, 255)), (side1_p, (80, 200, 60, 255)), (side2_p, (60, 80, 200, 255)), (side3_p, (200, 200, 60, 255))):
            Image.new("RGBA", (64, 64), col).save(p)
        mesh_p = tmp_lib / "uploads" / "mesh.glb"
        trimesh.creation.box().export(str(mesh_p), file_type="glb")

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])

        harness = r"""
import sys
from pathlib import Path
from PIL import Image
import uvicorn
import ui.server as srv

def _fake_cmd(cmd, payload, settings, timeout=3600.0):
    layout = payload.get("layout") or {}
    if cmd == "run_tex":
        tdir = Path(layout["textures"])
        pdir = Path(layout["preview"])
        tdir.mkdir(parents=True, exist_ok=True)
        pdir.mkdir(parents=True, exist_ok=True)
        tglb = tdir / "textured_mesh.glb"
        tglb.write_bytes(b"glTF-mock-ut")
        ps = pdir / "pbr_sheet.png"
        Image.new("RGB", (128, 128), (120, 80, 180)).save(ps)
        eng = (payload.get("params") or {}).get("tex_engine", "kandinsky")
        return {
            "ok": True,
            "data": {
                "tex_engine": eng,
                "timings": {"total": 0.04},
                "artifacts": {"textured_glb": str(tglb), "pbr_sheet": str(ps)},
                "mesh_stats": {"textured": {"faces": 12000, "vertices": 6000}},
                "tex_stats": {"engine": eng, "sides": 4 if payload.get("side_image_paths") else 1},
                "gpu": {"peak_vram_gb": 14.2},
                "repro": "# mock",
            },
        }
    return {"ok": True, "data": {}}

srv.WORKER.send_command = _fake_cmd
uvicorn.run(srv.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""
        env = os.environ.copy()
        env["TEMP"] = str(TMP_ROOT)
        env["TMP"] = str(TMP_ROOT)
        env["TMPDIR"] = str(TMP_ROOT)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["KANDINSKY3D_LIBRARY_DIR"] = str(tmp_lib)

        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", harness, str(port)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            ready = False
            deadline = time.time() + 28.0
            while time.time() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=5)
                    raise RuntimeError(f"Ephemeral server exited early: {out}\n{err}")
                try:
                    with urllib.request.urlopen(f"{base_url}/api/status", timeout=8) as r:
                        if r.status == 200:
                            st_json = json.loads(r.read().decode("utf-8"))
                            ready = True
                            break
                except Exception:
                    time.sleep(0.25)
            self.assertTrue(ready)
            self.assertTrue(st_json["models"]["ultratex"]["downloaded"])
            self.assertTrue(st_json["models"]["upscale"]["downloaded"])

            # Submit SuperTex 4K job + UltraTex 4-side Turnaround job in same project
            for ep, payload in (
                (
                    "/api/tex/run",
                    {
                        "preset": "tex_supertex_4k",
                        "image_path": str(img_p),
                        "mesh_path": str(mesh_p),
                        "project": "dual_test",
                        "asset_group_id": "hero_dual",
                    },
                ),
                (
                    "/api/ultratex/run",
                    {
                        "preset": "ultratex_hero_4k",
                        "image_path": str(img_p),
                        "side_image_paths": [str(side1_p), str(side2_p), str(side3_p)],
                        "mesh_path": str(mesh_p),
                        "project": "dual_test",
                        "asset_group_id": "hero_dual",
                    },
                ),
            ):
                req = urllib.request.Request(
                    f"{base_url}{ep}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    sub = json.loads(resp.read().decode("utf-8"))
                jid = sub["job_id"]
                done_item = None
                for _ in range(40):
                    with urllib.request.urlopen(f"{base_url}/api/library/items/{jid}", timeout=5) as pr:
                        pdata = json.loads(pr.read().decode("utf-8"))
                        if pdata["item"]["status"] in ("done", "error"):
                            done_item = pdata["item"]
                            break
                    time.sleep(0.1)
                self.assertIsNotNone(done_item)
                self.assertEqual(done_item["status"], "done")

            with urllib.request.urlopen(f"{base_url}/api/library/models?project=dual_test", timeout=5) as mr:
                mdata = json.loads(mr.read().decode("utf-8"))
            self.assertEqual(len(mdata["models"]), 1)
            m = mdata["models"][0]
            self.assertIn("supertex", m["tex_engines"])
            self.assertIn("ultratex", m["tex_engines"])
            self.assertIn("variants", m["tex_engines"]["supertex"])
            self.assertIn("variants", m["tex_engines"]["ultratex"])

            # Astra P1/P2 checks: UltraTex rejects mode != 'full' and partial side_image_paths (e.g. len 1)
            for bad_payload in (
                {"preset": "ultratex_hero_4k", "image_path": str(img_p), "mesh_path": str(mesh_p), "params": {"mode": "rebake_def"}},
                {"preset": "ultratex_hero_4k", "image_path": str(img_p), "side_image_paths": [str(side1_p)], "mesh_path": str(mesh_p)},
            ):
                bad_req = urllib.request.Request(
                    f"{base_url}/api/ultratex/run",
                    data=json.dumps(bad_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            shutil.rmtree(tmp_lib, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
