"""Unit tests for ui.highpoly_pbr (Astra P0 micro-triangle barycentrics, glTF tangents, and UV transfer)."""

from __future__ import annotations

import os
import shutil
import sys
import unittest
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = REPO_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_k] = str(TMP_ROOT)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "Kandinsky3D") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "Kandinsky3D"))

from ui.highpoly_pbr import (  # noqa: E402
    bake_high_to_low_normal_map,
    closest_point_on_triangles_torch,
    compute_gltf_vertex_tangents,
    compute_position_welded_normals,
    transfer_pbr_to_highpoly_mesh,
)


class TestHighPolyPbrMath(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TMP_ROOT / f"test_hp_pbr_{uuid.uuid4().hex[:8]}"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_astra_p0_submillimeter_triangle_barycentrics(self) -> None:
        """Sub-millimeter triangle (L=0.0005, L^4=6.25e-14 << 1e-12) must return exact (1/3, 1/3, 1/3)."""
        a = torch.tensor([[[0.0, 0.0, 0.0]]], dtype=torch.float32)
        b = torch.tensor([[[0.0005, 0.0, 0.0]]], dtype=torch.float32)
        c = torch.tensor([[[0.0, 0.0005, 0.0]]], dtype=torch.float32)
        p = (a + b + c) / 3.0

        closest, bary = closest_point_on_triangles_torch(p, a, b, c)
        np.testing.assert_allclose(bary[0, 0].numpy(), [1 / 3, 1 / 3, 1 / 3], atol=1e-5)
        np.testing.assert_allclose(closest[0, 0].numpy(), p[0, 0].numpy(), atol=1e-8)

        # Collinear needle fallback must also remain finite and lie on segment
        c_col = torch.tensor([[[0.001, 0.0, 0.0]]], dtype=torch.float32)
        p_off = torch.tensor([[[0.00025, 0.0004, 0.0]]], dtype=torch.float32)
        cl2, bary2 = closest_point_on_triangles_torch(p_off, a, b, c_col)
        self.assertTrue(torch.isfinite(cl2).all())
        self.assertAlmostEqual(float(bary2.sum().item()), 1.0, places=5)
        np.testing.assert_allclose(cl2[0, 0].numpy(), [0.00025, 0.0, 0.0], atol=1e-6)

    def test_mirrored_and_rotated_uv_islands_tangent_roundtrip(self) -> None:
        """Verify Lengyel TANGENT.w (+1 and -1 mirrored islands) reconstructs world normal accurately."""
        # Two quads in XY plane: Island 0 normal UV (+1), Island 1 mirrored U (-1)
        verts = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [2.0, 1.0, 0.0],
        ], dtype=np.float32)
        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
        ], dtype=np.int64)
        uv = np.array([
            [0.05, 0.05], [0.45, 0.05], [0.45, 0.45], [0.05, 0.45],
            [0.95, 0.05], [0.55, 0.05], [0.55, 0.45], [0.95, 0.45],  # mirrored horizontally!
        ], dtype=np.float32)
        normals = compute_position_welded_normals(verts, faces)
        tangents, mixed = compute_gltf_vertex_tangents(verts, faces, uv, normals)
        self.assertEqual(mixed, 0)
        self.assertAlmostEqual(float(tangents[0, 3]), 1.0)
        self.assertAlmostEqual(float(tangents[4, 3]), -1.0)

        # Asymmetric world normal tilted in both +X and +Y
        n_world = np.array([0.28, 0.36, 0.889719], dtype=np.float32)
        n_world /= np.linalg.norm(n_world)
        for v_idx in (0, 4):
            n = normals[v_idx]
            t = tangents[v_idx, :3]
            w = tangents[v_idx, 3]
            b = np.cross(n, t) * w
            ts = np.array([np.dot(n_world, t), np.dot(n_world, b), np.dot(n_world, n)], dtype=np.float32)
            recon = t * ts[0] + b * ts[1] + n * ts[2]
            np.testing.assert_allclose(recon, n_world, atol=1e-5)

    def test_end_to_end_normal_bake_and_uv_transfer_on_sphere(self) -> None:
        """End-to-end synthetic check of Method 1 (GLB with TANGENT+normalTexture) and Method 2 (UV transfer)."""
        high = trimesh.creation.icosphere(subdivisions=3, radius=0.8)
        low = trimesh.creation.icosphere(subdivisions=1, radius=0.8)

        # Simple spherical UVs split cleanly by face so every triangle has valid UVs
        v_f = np.asarray(low.vertices, dtype=np.float32)[np.asarray(low.faces, dtype=np.int64)].reshape(-1, 3)
        f_f = np.arange(len(v_f), dtype=np.int64).reshape(-1, 3)
        u = np.clip(0.5 + np.arctan2(v_f[:, 2], v_f[:, 0]) / (2 * np.pi), 0.02, 0.98)
        v = np.clip(0.5 + np.arcsin(np.clip(v_f[:, 1] / 0.8, -1.0, 1.0)) / np.pi, 0.02, 0.98)
        # Keep only non-wrapping faces for clean test atlas
        tri_u = u.reshape(-1, 3)
        keep = (tri_u.max(axis=1) - tri_u.min(axis=1)) < 0.35
        v_f = v_f.reshape(-1, 3, 3)[keep].reshape(-1, 3)
        uv_f = np.column_stack([u, v]).reshape(-1, 3, 2)[keep].reshape(-1, 2)
        f_f = np.arange(len(v_f), dtype=np.int64).reshape(-1, 3)

        alb_p = self.tmp_dir / "albedo.png"
        mr_p = self.tmp_dir / "mr.png"
        Image.new("RGB", (256, 256), (120, 150, 90)).save(alb_p)
        Image.new("RGB", (256, 256), (0, 160, 20)).save(mr_p)

        low_mesh = trimesh.Trimesh(vertices=v_f, faces=f_f, process=False)
        mat = trimesh.visual.texture.PBRMaterial(
            baseColorTexture=Image.open(alb_p),
            metallicRoughnessTexture=Image.open(mr_p),
        )
        low_mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv_f, material=mat)
        low_p = self.tmp_dir / "low_tex.glb"
        high_p = self.tmp_dir / "high.glb"
        low_mesh.export(str(low_p))
        high.export(str(high_p))

        norm_png = self.tmp_dir / "baked_normal.png"
        norm_glb = self.tmp_dir / "textured_normal.glb"
        hp_glb = self.tmp_dir / "highpoly_textured.glb"

        r1 = bake_high_to_low_normal_map(
            high_mesh_path=high_p,
            low_tex_glb_path=low_p,
            albedo_path=alb_p,
            mr_path=mr_p,
            out_normal_png=norm_png,
            out_glb_path=norm_glb,
            uv_resolution=256,
        )
        self.assertTrue(norm_png.is_file())
        self.assertTrue(norm_glb.is_file())
        self.assertGreater(r1["covered_texels"], 1000)

        r2 = transfer_pbr_to_highpoly_mesh(
            high_mesh_path=high_p,
            low_tex_glb_path=low_p,
            albedo_path=alb_p,
            mr_path=mr_p,
            out_glb_path=hp_glb,
            uv_resolution=256,
            max_uv_edge_threshold=0.35,
        )
        self.assertTrue(hp_glb.is_file())
        self.assertEqual(r2["high_faces"], len(high.faces))
        self.assertEqual(r2["stretched_uv_faces"], 0)


if __name__ == "__main__":
    unittest.main()
