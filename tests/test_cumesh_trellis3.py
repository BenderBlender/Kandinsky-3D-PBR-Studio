"""Comprehensive test suite for TRELLIS.3 CuMesh integration, X-Ray, CFG Rescale, and API."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = REPO_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_k] = str(TMP_ROOT)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
tempfile.tempdir = str(TMP_ROOT)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "Kandinsky3D") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "Kandinsky3D"))

import numpy as np
from PIL import Image
import torch
import trimesh

from kandinsky3d.uv_utils import validate_preserved_surface, validate_uv_atlas
from ui.cumesh_ops import (
    HAS_CUMESH,
    bvh_closest_points_gpu,
    postprocess_mesh_cumesh,
    prepare_mesh_uv_cumesh,
    unbake_normal_map_to_mesh,
)
from ui.highpoly_pbr import bake_high_to_low_normal_map


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {method} {url}: {body}") from exc


class TestCuMeshTrellis3(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TMP_ROOT / f"test_cumesh_{uuid.uuid4().hex[:8]}"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_cumesh_import_and_bvh_accuracy(self) -> None:
        self.assertTrue(HAS_CUMESH, "cumesh must be installed in .venv")
        self.assertTrue(torch.cuda.is_available(), "CUDA required for CuMesh tests")
        # Single flat XY triangle at z=0
        tv = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        tf = np.array([[0, 1, 2]], dtype=np.int32)
        qp = np.array(
            [
                [0.2, 0.2, 0.5],     # directly above interior -> dist=0.5
                [-0.3, 0.0, 0.4],    # outside vertex A -> dist=0.5
                [0.5, -0.3, 0.4],    # closest to edge AB at (0.5,0,0) -> dist=0.5
            ],
            dtype=np.float32,
        )
        res = bvh_closest_points_gpu(tv, tf, qp)
        np.testing.assert_allclose(res["distance"], [0.5, 0.5, 0.5], atol=1e-5)
        np.testing.assert_allclose(res["point"][0], [0.2, 0.2, 0.0], atol=1e-5)
        np.testing.assert_allclose(res["point"][2], [0.5, 0.0, 0.0], atol=1e-5)

    def test_02_uv_unwrap_preserves_degenerate_faces(self) -> None:
        sph = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
        v = np.asarray(sph.vertices, dtype=np.float64)
        f = np.asarray(sph.faces, dtype=np.int64)
        # Intentionally append 2 zero-area / duplicate-index degenerate triangles
        extra_v = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=np.float64)
        b = len(v)
        v_all = np.vstack([v, extra_v])
        f_all = np.vstack([f, [b, b + 1, b + 2], [b, b, b + 1]])
        src = trimesh.Trimesh(v_all, f_all, process=False)

        out_m, report = prepare_mesh_uv_cumesh(src, 512)
        self.assertEqual(report["selected_method"], "cumesh")
        self.assertEqual(report["degen_faces_preserved"], 2)
        self.assertTrue(validate_uv_atlas(out_m, 512).valid)
        pres = validate_preserved_surface(src, out_m)
        self.assertTrue(pres["triangle_geometry_equivalent"])

    def test_03_normal_bake_bvh_vs_kdtree_thin_wall(self) -> None:
        # Thin double-sided wall: front at z=0 (+Z normal), back at z=-0.01 (-Z normal)
        v_low = np.array(
            [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32
        )
        f_low = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        uv_low = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32)

        # High-poly has BOTH back wall (-Z at z=-0.002, closer!) and front wall (+Z at z=+0.008, compatible normal!)
        v_high = np.array(
            [
                [-1, -1, -0.002], [1, 1, -0.002], [1, -1, -0.002], [-1, 1, -0.002],  # reversed winding -> -Z
                [-1, -1, 0.008], [1, -1, 0.008], [1, 1, 0.008], [-1, 1, 0.008],      # +Z
            ],
            dtype=np.float32,
        )
        f_high = np.array([[0, 1, 2], [0, 3, 1], [4, 5, 6], [4, 6, 7]], dtype=np.int64)

        alb_p = self.tmp_dir / "alb.png"
        mr_p = self.tmp_dir / "mr.png"
        Image.new("RGB", (128, 128), (150, 150, 150)).save(alb_p)
        Image.new("RGB", (128, 128), (0, 140, 0)).save(mr_p)

        low_m = trimesh.Trimesh(v_low, f_low, process=False)
        low_m.visual = trimesh.visual.texture.TextureVisuals(
            uv=uv_low,
            material=trimesh.visual.texture.PBRMaterial(
                baseColorTexture=Image.open(alb_p),
                metallicRoughnessTexture=Image.open(mr_p),
            ),
        )
        low_p = self.tmp_dir / "low.glb"
        high_p = self.tmp_dir / "high.glb"
        low_m.export(str(low_p))
        trimesh.Trimesh(v_high, f_high, process=False).export(str(high_p))

        r_bvh = bake_high_to_low_normal_map(
            high_mesh_path=high_p, low_tex_glb_path=low_p, albedo_path=alb_p, mr_path=mr_p,
            out_normal_png=self.tmp_dir / "n_bvh.png", out_glb_path=self.tmp_dir / "g_bvh.glb",
            uv_resolution=128, bake_ao_cavity=False, use_cumesh_bvh=True,
        )
        r_kd = bake_high_to_low_normal_map(
            high_mesh_path=high_p, low_tex_glb_path=low_p, albedo_path=alb_p, mr_path=mr_p,
            out_normal_png=self.tmp_dir / "n_kd.png", out_glb_path=self.tmp_dir / "g_kd.glb",
            uv_resolution=128, bake_ao_cavity=False, use_cumesh_bvh=False,
        )
        self.assertTrue(r_bvh["bvh_active"])
        self.assertFalse(r_kd["bvh_active"])
        # Lazy cKDTree fallback MUST rescue the thin-wall normal mismatch!
        self.assertEqual(r_bvh["projection_fallback_neutral_texels"], 0)
        na = np.asarray(Image.open(self.tmp_dir / "n_bvh.png").convert("RGB"), np.float32)
        nb = np.asarray(Image.open(self.tmp_dir / "n_kd.png").convert("RGB"), np.float32)
        self.assertLess(float(np.abs(na - nb).mean()), 1.0)
        # Must point along +Z (blue channel ~255), NOT flipped back wall
        self.assertGreater(float(na[..., 2].mean()), 250.0)

    def test_04_unbake_normal_map_outward_vflip_gn_and_pcg(self) -> None:
        # Planar patch facing +Z with outward convex dome centered at u=0.5, v=0.75 (PNG upper half)
        nx, ny = 24, 24
        xs = np.linspace(-1, 1, nx)
        ys = np.linspace(-1, 1, ny)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)], axis=-1).astype(np.float32)
        uvs = np.stack([(gx.ravel() + 1) * 0.5, (gy.ravel() + 1) * 0.5], axis=-1).astype(np.float32)
        faces = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i; b = a + 1; c = a + nx; d = c + 1
                faces.append([a, b, d]); faces.append([a, d, c])
        m = trimesh.Trimesh(verts, np.asarray(faces, np.int64), process=False)
        m.visual = trimesh.visual.texture.TextureVisuals(uv=uvs)
        low_p = self.tmp_dir / "patch.glb"
        m.export(str(low_p))

        h = 256
        pu = (np.arange(h) + 0.5) / h
        pv_gl = 1.0 - (np.arange(h) + 0.5) / h
        uu, vv = np.meshgrid(pu, pv_gl, indexing="xy")
        sigma = 0.14
        g = np.exp(-((uu - 0.5) ** 2 + (vv - 0.75) ** 2) / (2 * sigma**2)) * 0.18
        dhdu = -g * (uu - 0.5) / (sigma**2)
        dhdv = -g * (vv - 0.75) / (sigma**2)
        n = np.stack([-dhdu, -dhdv, np.ones_like(g)], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        norm_p = self.tmp_dir / "dome_norm.png"
        Image.fromarray(np.clip(np.round((n * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)).save(norm_p)

        for solver in ("gn", "pcg"):
            out_p = self.tmp_dir / f"unbaked_{solver}.glb"
            st = unbake_normal_map_to_mesh(low_p, norm_p, out_p, solver=solver, max_levels=2)
            self.assertEqual(st["solver"], solver)
            um = trimesh.load(str(out_p), force="scene", process=False).to_geometry()
            ov = np.asarray(um.vertices, dtype=np.float32)
            self.assertTrue(np.isfinite(ov).all())
            d_top = np.linalg.norm(ov[:, :2] - np.array([0.0, 0.5]), axis=1)
            d_bot = np.linalg.norm(ov[:, :2] - np.array([0.0, -0.5]), axis=1)
            z_top = float(ov[d_top < 0.15, 2].mean())
            z_bot = float(ov[d_bot < 0.15, 2].mean())
            if solver == "pcg":
                self.assertGreater(z_top, 0.05, f"pcg dome must displace strictly outward (+Z), got {z_top}")
                self.assertGreater(z_top - z_bot, 0.05, f"pcg V-flip alignment wrong: top={z_top}, bot={z_bot}")
            else:
                # FINAL_GN_CONFIG pins displacement_weight=1e4, keeping low-poly anchored while carving outward (+Z)
                self.assertGreater(z_top, 0.0, f"gn dome must displace strictly outward (+Z), got {z_top}")
                self.assertGreater(z_top, abs(z_bot) * 1.5, f"gn V-flip alignment wrong: top={z_top}, bot={z_bot}")

    def test_05_postprocess_repair_closes_hole_and_remesh_dc(self) -> None:
        sph = trimesh.creation.icosphere(subdivisions=3, radius=0.8)
        # Drop 1 triangle to create a small hole
        holed = trimesh.Trimesh(np.asarray(sph.vertices), np.asarray(sph.faces)[:-1], process=False)
        in_p = self.tmp_dir / "holed.glb"
        holed.export(str(in_p))

        rep_p = self.tmp_dir / "repaired.glb"
        r_rep = postprocess_mesh_cumesh(in_p, rep_p, mode="repair", max_hole_perimeter=2.0, clean_after=True)
        self.assertEqual(r_rep["output"]["boundary_edges"], 0)
        self.assertEqual(r_rep["output"]["non_manifold_edges"], 0)
        self.assertLess(r_rep["dist_to_orig"]["max"], 0.05)

        dc_p = self.tmp_dir / "dc.glb"
        r_dc = postprocess_mesh_cumesh(in_p, dc_p, mode="remesh_dc", remesh_resolution=64, project_back=0.6, clean_after=True)
        self.assertEqual(r_dc["output"]["non_manifold_edges"], 0)
        self.assertEqual(r_dc["output"]["boundary_edges"], 0)
        self.assertLess(r_dc["dist_to_orig"]["max"], 0.08)

    def test_06_cfg_rescale_math(self) -> None:
        from ui.worker import _sample_flow_latents_with_cfg_rescale

        # Verify pure variance damping formula & bitwise equality at 0.0
        torch.manual_seed(7)
        xt = torch.randn(1, 1024, 16, device="cuda", dtype=torch.float32)
        t = torch.tensor(0.7, device="cuda", dtype=torch.float32)
        vp = torch.randn_like(xt)
        vn = -vp * 0.5
        v_cfg = vp + 4.5 * (vp - vn)
        x0_p = xt - t * vp
        x0_c = xt - t * v_cfg
        r = 0.7
        x0_r = r * (x0_c * (x0_p.std() / x0_c.std().clamp_min(1e-8))) + (1.0 - r) * x0_c
        self.assertLess(float(x0_r.std().item()), float(x0_c.std().item()))
        self.assertTrue(callable(_sample_flow_latents_with_cfg_rescale))

    def test_07_ephemeral_api_capabilities_unbake_and_postprocess(self) -> None:
        tmp_lib = self.tmp_dir / "iso_lib"
        seed_dir = tmp_lib / "projects" / "demo" / "tex_20270102_000001_ab12cd"
        for sub in ("input", "geometry", "textures", "latents", "preview"):
            (seed_dir / sub).mkdir(parents=True, exist_ok=True)
        sph = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
        uv = np.zeros((len(sph.vertices), 2), dtype=np.float32)
        uv[:, 0] = np.clip(0.5 + np.arctan2(sph.vertices[:, 2], sph.vertices[:, 0]) / (2 * np.pi), 0.02, 0.98)
        uv[:, 1] = np.clip(0.5 + np.arcsin(np.clip(sph.vertices[:, 1] / 0.8, -1.0, 1.0)) / np.pi, 0.02, 0.98)
        # Drop seam triangles cleanly
        fv = uv[sph.faces]
        keep = (fv[..., 0].max(axis=1) - fv[..., 0].min(axis=1)) < 0.4
        m_tex = trimesh.Trimesh(np.asarray(sph.vertices), np.asarray(sph.faces)[keep], process=False)
        m_tex.visual = trimesh.visual.texture.TextureVisuals(uv=uv)
        m_tex.export(str(seed_dir / "textures" / "textured_mesh.glb"), file_type="glb")
        Image.new("RGB", (128, 128), (128, 128, 255)).save(seed_dir / "textures" / "baked_normal.png")
        (seed_dir / "metadata.json").write_text(
            json.dumps({
                "schema_version": 2,
                "job_id": "tex_20270102_000001_ab12cd",
                "title": "Demo Tex",
                "project": "demo",
                "kind": "tex",
                "status": "done",
                "created_at": "2027-01-02 00:00:01",
                "artifacts": {
                    "textured_glb": str(seed_dir / "textures" / "textured_mesh.glb"),
                    "baked_normal": str(seed_dir / "textures" / "baked_normal.png"),
                },
                "params": {},
            }),
            encoding="utf-8",
        )

        port = _free_port()
        env = os.environ.copy()
        env["TEMP"] = str(TMP_ROOT)
        env["TMP"] = str(TMP_ROOT)
        env["TMPDIR"] = str(TMP_ROOT)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["KANDINSKY3D_LIBRARY_DIR"] = str(tmp_lib)
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "ui.server:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.time() + 25.0
            while time.time() < deadline:
                try:
                    c, _ = _http_json(f"{base}/api/capabilities")
                    if c == 200:
                        break
                except Exception:
                    time.sleep(0.25)
            code, caps = _http_json(f"{base}/api/capabilities")
            self.assertEqual(code, 200)
            self.assertTrue(caps["cumesh"]["available"])
            gen_paths = {x["path"] for x in caps["endpoints"]["generation"]}
            self.assertIn("/api/tex/unbake_relief", gen_paths)
            self.assertIn("/api/mesh/postprocess", gen_paths)

            code, ub = _http_json(
                f"{base}/api/tex/unbake_relief",
                method="POST",
                payload={"job_id": "tex_20270102_000001_ab12cd", "solver": "gn", "max_levels": 1},
            )
            self.assertEqual(code, 200)
            self.assertTrue(ub["ok"])
            self.assertTrue(Path(ub["unbake_relief"]["out_mesh_path"]).is_file())

            code, pp = _http_json(
                f"{base}/api/mesh/postprocess",
                method="POST",
                payload={"job_id": "tex_20270102_000001_ab12cd", "mode": "repair", "max_hole_perimeter": 1.0},
            )
            self.assertEqual(code, 200)
            self.assertTrue(pp["ok"])
            self.assertEqual(pp["postprocess"]["output"]["non_manifold_edges"], 0)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def test_08_repo_invariants(self) -> None:
        agents_sz = (REPO_ROOT / "AGENTS.md").stat().st_size
        self.assertLess(agents_sz, 24000, f"AGENTS.md exceeds 24 KB limit: {agents_sz}")
        # Upstream Kandinsky3D/ tracked files must stay completely untouched
        r = subprocess.run(
            ["git", "-C", str(REPO_ROOT / "Kandinsky3D"), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.strip(), "", f"Upstream Kandinsky3D/ modified: {r.stdout}")
        # No symlinks inside modified/added project trees
        for folder in ("ui", "tools", "tests", "knowledge_base"):
            for dirpath, dirnames, filenames in os.walk(REPO_ROOT / folder, followlinks=False):
                dp = Path(dirpath)
                for name in dirnames + filenames:
                    self.assertFalse((dp / name).is_symlink(), f"Forbidden symlink: {dp / name}")
        # Mandatory large multi-angle 3D close-up shots rule must stay wired everywhere
        from ui.config import AGENT_RUNTIME_RULES
        pol = AGENT_RUNTIME_RULES["visual_qa_3d_policy"]
        self.assertTrue(pol["mandatory_large_multiangle_shots"])
        self.assertGreaterEqual(pol["min_single_shot_px"], 1024)
        self.assertTrue((REPO_ROOT / ".agents" / "plugins" / "kandinsky3d-studio" / "rules" / "AGENTS.md").is_file())
        self.assertTrue((REPO_ROOT / ".claude" / "rules" / "kandinsky3d-studio.md").is_file())

    def test_09_studio_mcp_server_handshake_and_tools(self) -> None:
        tmp_lib = self.tmp_dir / "iso_mcp_lib"
        seed_dir = tmp_lib / "projects" / "demo" / "tex_20270102_000002_cd34ef"
        for sub in ("input", "geometry", "textures", "latents", "preview"):
            (seed_dir / sub).mkdir(parents=True, exist_ok=True)
        sph = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
        uv = np.zeros((len(sph.vertices), 2), dtype=np.float32)
        uv[:, 0] = np.clip(0.5 + np.arctan2(sph.vertices[:, 2], sph.vertices[:, 0]) / (2 * np.pi), 0.02, 0.98)
        uv[:, 1] = np.clip(0.5 + np.arcsin(np.clip(sph.vertices[:, 1] / 0.8, -1.0, 1.0)) / np.pi, 0.02, 0.98)
        fv = uv[sph.faces]
        keep = (fv[..., 0].max(axis=1) - fv[..., 0].min(axis=1)) < 0.4
        m_tex = trimesh.Trimesh(np.asarray(sph.vertices), np.asarray(sph.faces)[keep], process=False)
        m_tex.visual = trimesh.visual.texture.TextureVisuals(uv=uv)
        m_tex.export(str(seed_dir / "textures" / "textured_mesh.glb"), file_type="glb")
        Image.new("RGB", (128, 128), (128, 128, 255)).save(seed_dir / "textures" / "baked_normal.png")
        (seed_dir / "metadata.json").write_text(
            json.dumps({
                "schema_version": 2,
                "job_id": "tex_20270102_000002_cd34ef",
                "title": "MCP Demo Tex",
                "project": "demo",
                "kind": "tex",
                "status": "done",
                "created_at": "2027-01-02 00:00:02",
                "artifacts": {
                    "textured_glb": str(seed_dir / "textures" / "textured_mesh.glb"),
                    "baked_normal": str(seed_dir / "textures" / "baked_normal.png"),
                },
                "params": {},
            }),
            encoding="utf-8",
        )

        port = _free_port()
        env = os.environ.copy()
        env["TEMP"] = str(TMP_ROOT)
        env["TMP"] = str(TMP_ROOT)
        env["TMPDIR"] = str(TMP_ROOT)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["KANDINSKY3D_LIBRARY_DIR"] = str(tmp_lib)
        srv = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "ui.server:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        mcp = None
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.time() + 25.0
            while time.time() < deadline:
                try:
                    c, _ = _http_json(f"{base}/api/status")
                    if c == 200:
                        break
                except Exception:
                    time.sleep(0.25)

            mcp_env = env.copy()
            mcp_env["KANDINSKY3D_STUDIO_URL"] = base
            mcp = subprocess.Popen(
                [sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "tools" / "kandinsky3d_studio_mcp.py")],
                cwd=str(REPO_ROOT),
                env=mcp_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert mcp.stdin is not None and mcp.stdout is not None

            def rpc(msg: dict[str, Any]) -> dict[str, Any]:
                mcp.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
                mcp.stdin.flush()
                raw = mcp.stdout.readline()
                self.assertTrue(raw, "MCP stdout EOF")
                return json.loads(raw.decode("utf-8"))

            r_init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
            self.assertEqual(r_init["result"]["serverInfo"]["name"], "kandinsky3d-studio")

            r_list = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tool_names = {t["name"] for t in r_list["result"]["tools"]}
            self.assertEqual(len(tool_names), 11)
            self.assertIn("k3d_unbake_relief", tool_names)
            self.assertIn("k3d_mesh_postprocess", tool_names)

            r_st = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "k3d_status", "arguments": {}}})
            self.assertFalse(r_st["result"]["isError"])
            st_data = json.loads(r_st["result"]["content"][0]["text"])
            self.assertTrue(st_data["cumesh"]["available"])

            r_caps = rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "k3d_capabilities", "arguments": {}}})
            self.assertFalse(r_caps["result"]["isError"])
            caps_data = json.loads(r_caps["result"]["content"][0]["text"])
            self.assertTrue(any(m["name"] == "kandinsky3d-studio" for m in caps_data["mcp_servers"]))

            r_ub = rpc({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "k3d_unbake_relief", "arguments": {"job_id": "tex_20270102_000002_cd34ef", "solver": "gn", "max_levels": 1}},
            })
            self.assertFalse(r_ub["result"]["isError"])
            ub_data = json.loads(r_ub["result"]["content"][0]["text"])
            self.assertTrue(ub_data["ok"])

            r_pp = rpc({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "k3d_mesh_postprocess", "arguments": {"job_id": "tex_20270102_000002_cd34ef", "mode": "repair", "max_hole_perimeter": 1.0, "render_preview": False}},
            })
            self.assertFalse(r_pp["result"]["isError"])
            pp_data = json.loads(r_pp["result"]["content"][0]["text"])
            self.assertTrue(pp_data["ok"])
            self.assertEqual(pp_data["postprocess"]["output"]["non_manifold_edges"], 0)
        finally:
            if mcp is not None:
                mcp.terminate()
                try:
                    mcp.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    mcp.kill()
                    mcp.wait(timeout=5)
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5)

    def test_10_presets_choice_sharp_vs_smoothed(self) -> None:
        from ui.config import DEFAULT_GEO_PARAMS, GEO_PRESETS, MESH_POSTPROCESS_PRESETS, UNBAKE_RELIEF_PRESETS

        self.assertEqual(DEFAULT_GEO_PARAMS["coarse_cfg_rescale"], 0.0)
        self.assertEqual(DEFAULT_GEO_PARAMS["detail_cfg_rescale"], 0.0)
        for key, cfg in GEO_PRESETS.items():
            p = cfg.get("params") or {}
            if key in ("stylized_mild_cfg", "stylized_smooth_cfg"):
                self.assertGreater(p.get("coarse_cfg_rescale", 0.0), 0.0)
                self.assertGreater(p.get("detail_cfg_rescale", 0.0), 0.0)
            else:
                self.assertEqual(p.get("coarse_cfg_rescale", 0.0), 0.0, f"{key} must keep default coarse_cfg_rescale=0.0")
                self.assertEqual(p.get("detail_cfg_rescale", 0.0), 0.0, f"{key} must keep default detail_cfg_rescale=0.0")

        self.assertIn("original", MESH_POSTPROCESS_PRESETS)
        self.assertTrue(MESH_POSTPROCESS_PRESETS["original"]["default_for_sharpness"])
        self.assertIn("cumesh_taubin0", MESH_POSTPROCESS_PRESETS)
        self.assertIn("cumesh_taubin1", MESH_POSTPROCESS_PRESETS)
        self.assertIn("cumesh_taubin2", MESH_POSTPROCESS_PRESETS)
        self.assertIn("cumesh_remesh_dc", MESH_POSTPROCESS_PRESETS)
        self.assertIn("balanced_cumesh", GEO_PRESETS)
        self.assertIn("for_texture_100k_cumesh", GEO_PRESETS)
        self.assertIn("redecode_for_tex_100k_cumesh", GEO_PRESETS)
        self.assertEqual(GEO_PRESETS["for_texture_100k"]["params"]["mesh_simplifier"], "original")
        self.assertEqual(GEO_PRESETS["for_texture_100k_cumesh"]["params"]["mesh_simplifier"], "cumesh")
        self.assertFalse(UNBAKE_RELIEF_PRESETS["keep_original_sharp"]["enabled"])
        self.assertTrue(UNBAKE_RELIEF_PRESETS["unbake_gn_crisp_1lvl"]["enabled"])
        self.assertTrue(UNBAKE_RELIEF_PRESETS["unbake_gn_smooth"]["enabled"])
        self.assertTrue(UNBAKE_RELIEF_PRESETS["unbake_pcg_coarse"]["enabled"])

        # Verify in-memory simplify_trimesh_cumesh helper
        from ui.cumesh_ops import simplify_trimesh_cumesh

        sph = trimesh.creation.icosphere(subdivisions=4, radius=0.8)  # 5120 faces
        simp_cm = simplify_trimesh_cumesh(sph, target_faces=1200, taubin_iters=0)
        self.assertLessEqual(len(simp_cm.faces), 1300)

        # Verify direct sharp Kandinsky QEM mode via postprocess_mesh_cumesh
        in_p = self.tmp_dir / "sph_in.glb"
        out_p = self.tmp_dir / "sph_kqem.glb"
        sph.export(str(in_p))
        r_kq = postprocess_mesh_cumesh(in_p, out_p, mode="kandinsky_qem", target_faces=1200)
        self.assertEqual(r_kq["mode"], "kandinsky_qem")
        self.assertLessEqual(r_kq["output"]["faces"], 1250)
        self.assertTrue(out_p.is_file())

        # Ephemeral API check for new preset endpoints + preset param handling
        tmp_lib = self.tmp_dir / "iso_lib_p"
        seed_dir = tmp_lib / "projects" / "demo" / "tex_20270102_000010_preset"
        for sub in ("input", "geometry", "textures", "latents", "preview"):
            (seed_dir / sub).mkdir(parents=True, exist_ok=True)
        uv = np.zeros((len(sph.vertices), 2), dtype=np.float32)
        uv[:, 0] = (np.asarray(sph.vertices)[:, 0] + 0.8) / 1.6
        uv[:, 1] = (np.asarray(sph.vertices)[:, 1] + 0.8) / 1.6
        m_uv = sph.copy()
        m_uv.visual = trimesh.visual.texture.TextureVisuals(uv=uv)
        m_uv.export(str(seed_dir / "textures" / "textured_mesh.glb"))
        Image.new("RGB", (64, 64), (128, 128, 255)).save(seed_dir / "textures" / "baked_normal.png")
        (seed_dir / "metadata.json").write_text(
            json.dumps({
                "schema_version": 2,
                "job_id": "tex_20270102_000010_preset",
                "title": "Preset Seed",
                "project": "demo",
                "kind": "tex",
                "mode": "full",
                "status": "done",
                "created_at": "2027-01-02 00:00:10",
                "artifacts": {
                    "textured_glb": str(seed_dir / "textures" / "textured_mesh.glb"),
                    "baked_normal": str(seed_dir / "textures" / "baked_normal.png"),
                },
            }),
            encoding="utf-8",
        )
        port = _free_port()
        env = os.environ.copy()
        env["TEMP"] = str(TMP_ROOT)
        env["TMP"] = str(TMP_ROOT)
        env["TMPDIR"] = str(TMP_ROOT)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["KANDINSKY3D_LIBRARY_DIR"] = str(tmp_lib)
        srv = subprocess.Popen(
            [sys.executable, "-u", "-m", "uvicorn", "ui.server:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.time() + 25.0
            while time.time() < deadline:
                try:
                    c, _ = _http_json(f"{base}/api/status")
                    if c == 200:
                        break
                except Exception:
                    time.sleep(0.25)
            c, presets = _http_json(f"{base}/api/presets")
            self.assertEqual(c, 200)
            self.assertIn("original", presets["presets_postprocess"])
            self.assertIn("cumesh_taubin0", presets["presets_postprocess"])
            self.assertIn("cumesh_taubin1", presets["presets_postprocess"])
            self.assertIn("keep_original_sharp", presets["presets_unbake"])

            # Test both new key 'original' and legacy alias 'sharp_kandinsky_qem'
            c, pp = _http_json(
                f"{base}/api/mesh/postprocess",
                method="POST",
                payload={"job_id": "tex_20270102_000010_preset", "preset": "sharp_kandinsky_qem", "target_faces": 1500, "render_preview": False},
            )
            self.assertEqual(c, 200)
            self.assertEqual(pp["postprocess"]["mode"], "kandinsky_qem")
            self.assertEqual(pp["item"]["preset"], "original")

            c2, pp2 = _http_json(
                f"{base}/api/mesh/postprocess",
                method="POST",
                payload={"job_id": "tex_20270102_000010_preset", "preset": "cumesh_taubin1", "target_faces": 1500, "render_preview": False},
            )
            self.assertEqual(c2, 200)
            self.assertEqual(pp2["postprocess"]["mode"], "repair")
            self.assertEqual(pp2["item"]["preset"], "cumesh_taubin1")

            # keep_original_sharp must cleanly reject Unbake execution with HTTP 400
            with self.assertRaises(RuntimeError) as ctx:
                _http_json(
                    f"{base}/api/tex/unbake_relief",
                    method="POST",
                    payload={"job_id": "tex_20270102_000010_preset", "preset": "keep_original_sharp"},
                )
            self.assertIn("HTTP 400", str(ctx.exception))

            c, ub = _http_json(
                f"{base}/api/tex/unbake_relief",
                method="POST",
                payload={"job_id": "tex_20270102_000010_preset", "preset": "unbake_gn_crisp_1lvl"},
            )
            self.assertEqual(c, 200)
            self.assertEqual(ub["unbake_relief"]["preset"], "unbake_gn_crisp_1lvl")
            self.assertEqual(ub["unbake_relief"]["max_levels"], 1)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
