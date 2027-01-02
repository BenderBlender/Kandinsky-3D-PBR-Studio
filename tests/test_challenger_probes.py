"""Empirical Challenger probe & regression tests (isolated to .tmp, read-only on library/)."""

from __future__ import annotations

import concurrent.futures
import io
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
import zipfile
from pathlib import Path
from unittest import mock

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
import ui.library as lib  # noqa: E402
import ui.server as srv  # noqa: E402


def _make_png_bytes(color: tuple[int, int, int] = (200, 100, 50), size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_valid_glb(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box().export(str(path), file_type="glb")


class TestChallengerMathAndConfig(unittest.TestCase):
    def test_unrotate_mesh_exact_inverse_of_rotate_vertices(self) -> None:
        from kandinsky3d.mesh_processor import rotate_vertices
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import ui.worker as wrk
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        rng = np.random.default_rng(12345)
        faces = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32)
        max_err = 0.0
        for _ in range(10):
            pts = rng.uniform(-2.0, 2.0, size=(500, 3)).astype(np.float32)
            rot_pts = rotate_vertices(torch.from_numpy(pts)).numpy()
            m_rot = trimesh.Trimesh(rot_pts, faces, process=False, validate=False)
            m_unrot = wrk._unrotate_mesh(m_rot)
            err = float(np.max(np.abs(np.asarray(m_unrot.vertices) - pts)))
            max_err = max(max_err, err)
        self.assertLess(max_err, 1e-6)

    def test_presets_and_r5_env_invariants(self) -> None:
        for pname, pdata in cfg.GEO_PRESETS.items():
            for k in pdata.get("params", {}):
                self.assertIn(k, cfg.DEFAULT_GEO_PARAMS, f"Unknown geo preset key {pname}.{k}")
        for pname, pdata in cfg.TEX_PRESETS.items():
            for k in pdata.get("params", {}):
                self.assertIn(k, cfg.DEFAULT_TEX_PARAMS, f"Unknown tex preset key {pname}.{k}")

        self.assertEqual(cfg.DEFAULT_STUDIO_SETTINGS["tex_offload"], "sequential")
        self.assertEqual(cfg.DEFAULT_STUDIO_SETTINGS["tex_dtype"], "bfloat16")
        self.assertEqual(cfg.DEFAULT_STUDIO_SETTINGS["geo_offload"], "staged")

        env, _ = srv.WORKER._build_env(cfg.load_studio_settings())
        self.assertEqual(env.get("TORCH_COMPILE_DISABLE"), "1")
        for var in ("TEMP", "TMP", "TMPDIR"):
            self.assertEqual(Path(env[var]).resolve(), TMP_ROOT.resolve())
        msvc_env = srv.WORKER._load_msvc_env()
        self.assertTrue(msvc_env)
        self.assertIsNotNone(shutil.which("cl.exe", path=env.get("PATH", "")))


class TestChallengerRealLibraryIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self._old_env = os.environ.get("KANDINSKY3D_LIBRARY_DIR")
        os.environ.pop("KANDINSKY3D_LIBRARY_DIR", None)
        self.real_lib = REPO_ROOT / "library"
        if not (self.real_lib / "projects").is_dir():
            self.skipTest("Real library/projects directory not present")

    def tearDown(self) -> None:
        if self._old_env is not None:
            os.environ["KANDINSKY3D_LIBRARY_DIR"] = self._old_env

    def test_real_assets_glb_and_pt_integrity(self) -> None:
        meta_files = sorted((self.real_lib / "projects").glob("*/*/metadata.json"))
        self.assertGreaterEqual(len(meta_files), 10)
        for mf in meta_files:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            self.assertIn("job_id", meta)
            jdir = mf.parent
            for glb in jdir.rglob("*.glb"):
                self.assertEqual(glb.read_bytes()[:4], b"glTF", f"Corrupt GLB header: {glb}")
            for pt in jdir.rglob("*.pt"):
                self.assertTrue(zipfile.is_zipfile(pt), f"Corrupt .pt archive: {pt}")


class TestChallengerLibraryEdgeCases(unittest.TestCase):
    def setUp(self) -> None:
        self._old_env = os.environ.get("KANDINSKY3D_LIBRARY_DIR")
        self.tmp_lib = TMP_ROOT / f"challenger_lib_{uuid.uuid4().hex[:8]}"
        self.tmp_lib.mkdir(parents=True, exist_ok=True)
        os.environ["KANDINSKY3D_LIBRARY_DIR"] = str(self.tmp_lib)

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("KANDINSKY3D_LIBRARY_DIR", None)
        else:
            os.environ["KANDINSKY3D_LIBRARY_DIR"] = self._old_env
        shutil.rmtree(self.tmp_lib, ignore_errors=True)

    def test_corrupt_sibling_and_error_newer_than_done(self) -> None:
        img = _make_png_bytes((220, 40, 40))
        j_done = "geo_20261231_100000_done01"
        d1 = self.tmp_lib / "projects" / "proj_a" / j_done
        (d1 / "input").mkdir(parents=True, exist_ok=True)
        (d1 / "geometry").mkdir(parents=True, exist_ok=True)
        (d1 / "input" / "original.png").write_bytes(img)
        _make_valid_glb(d1 / "geometry" / "detail.glb")
        (d1 / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": j_done, "title": "Valid Run",
            "project": "proj_a", "kind": "geo", "mode": "full", "status": "done",
            "created_at": "2026-12-31 10:00:00",
            "artifacts": {"detail_glb": str(d1 / "geometry" / "detail.glb")},
            "mesh_stats": {"detail": {"faces": 12}},
        }), encoding="utf-8")

        j_err = "tex_20261231_235959_err001"
        d_err = self.tmp_lib / "projects" / "proj_a" / j_err
        (d_err / "input").mkdir(parents=True, exist_ok=True)
        (d_err / "input" / "original.png").write_bytes(img)
        (d_err / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": j_err, "title": "Failed Tex",
            "project": "proj_a", "kind": "tex", "mode": "full", "status": "error",
            "created_at": "2026-12-31 23:59:59",
        }), encoding="utf-8")

        d_bad = self.tmp_lib / "projects" / "proj_a" / "geo_20261231_235959_bad001"
        d_bad.mkdir(parents=True, exist_ok=True)
        (d_bad / "metadata.json").write_text("{corrupt", encoding="utf-8")

        models = lib.list_unified_models(project="proj_a")
        self.assertEqual(len(models), 1)
        m = models[0]
        self.assertEqual(m["cover_job_id"], j_done)
        self.assertIsNone(m["slots"]["textured"])
        self.assertEqual(m["version_count"], 2)

    def test_thumbnail_edge_cases(self) -> None:
        jid = "geo_20261231_100000_thumb1"
        jdir = self.tmp_lib / "projects" / "thumb_proj" / jid
        (jdir / "preview").mkdir(parents=True, exist_ok=True)
        (jdir / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": jid, "project": "thumb_proj",
            "kind": "geo", "mode": "full", "status": "done",
        }), encoding="utf-8")

        item = lib.save_viewer_thumbnail(jid, _make_png_bytes((10, 20, 200), (2000, 1000)))
        self.assertIsNotNone(item)
        self.assertEqual(item["thumb_source"], "viewer_snapshot")
        with Image.open(item["artifacts"]["thumb"]) as im:
            self.assertEqual(im.size, (512, 256))

        with self.assertRaises(Exception):
            lib.save_viewer_thumbnail(jid, b"not-an-image")
        self.assertIsNone(lib.save_viewer_thumbnail("geo_missing_999", _make_png_bytes()))

        # Ensure viewer_snapshot survives rebuild_index even when clay_sheet exists
        Image.new("RGB", (256, 256), (255, 255, 0)).save(jdir / "preview" / "clay_sheet.png")
        before = Path(item["artifacts"]["thumb"]).read_bytes()
        lib.rebuild_index(backfill_thumbs=True)
        self.assertEqual(Path(item["artifacts"]["thumb"]).read_bytes(), before)

    def test_missing_glb_excluded_from_slots_and_cover(self) -> None:
        """Regression: missing .glb on disk must not populate slots['detail'] with a dead 404 URL."""
        img = _make_png_bytes((90, 180, 90))
        j_valid = "geo_20261231_100000_ok0001"
        d_ok = self.tmp_lib / "projects" / "miss_proj" / j_valid
        (d_ok / "input").mkdir(parents=True, exist_ok=True)
        (d_ok / "geometry").mkdir(parents=True, exist_ok=True)
        (d_ok / "input" / "original.png").write_bytes(img)
        _make_valid_glb(d_ok / "geometry" / "detail.glb")
        (d_ok / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": j_valid, "project": "miss_proj",
            "kind": "geo", "mode": "full", "status": "done",
            "created_at": "2026-12-31 10:00:00",
            "artifacts": {"detail_glb": str(d_ok / "geometry" / "detail.glb")},
            "mesh_stats": {"detail": {"faces": 12}},
        }), encoding="utf-8")

        j_miss = "geo_20261231_110000_miss01"
        d_miss = self.tmp_lib / "projects" / "miss_proj" / j_miss
        (d_miss / "input").mkdir(parents=True, exist_ok=True)
        (d_miss / "geometry").mkdir(parents=True, exist_ok=True)
        (d_miss / "input" / "original.png").write_bytes(img)
        missing_glb = d_miss / "geometry" / "detail.glb"  # Not created on disk
        (d_miss / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": j_miss, "project": "miss_proj",
            "kind": "geo", "mode": "full", "status": "done",
            "created_at": "2026-12-31 11:00:00",
            "artifacts": {"detail_glb": str(missing_glb)},
            "mesh_stats": {"detail": {"faces": 5000}},
        }), encoding="utf-8")

        models = lib.list_unified_models(project="miss_proj")
        self.assertEqual(len(models), 1)
        self.assertIsNotNone(models[0]["slots"]["detail"])
        self.assertEqual(models[0]["slots"]["detail"]["job_id"], j_valid)
        self.assertEqual(models[0]["cover_job_id"], j_valid)

    def test_invoke_blender_preview_passes_sheet_and_thumb_paths_and_does_not_fake_blender_render(self) -> None:
        """Regression: _invoke_blender_preview must pass sheet_path/thumb_path and never mislabel failed renders."""
        jid = "geo_20261231_120000_blnd01"
        jdir = self.tmp_lib / "projects" / "blnd_proj" / jid
        (jdir / "input").mkdir(parents=True, exist_ok=True)
        (jdir / "geometry").mkdir(parents=True, exist_ok=True)
        (jdir / "preview").mkdir(parents=True, exist_ok=True)
        (jdir / "input" / "original.png").write_bytes(_make_png_bytes((255, 0, 0)))
        glb_path = jdir / "geometry" / "detail.glb"
        _make_valid_glb(glb_path)
        meta = {
            "schema_version": 2, "job_id": jid, "project": "blnd_proj",
            "kind": "geo", "mode": "full", "status": "done",
            "image_path": str(jdir / "input" / "original.png"),
            "artifacts": {"detail_glb": str(glb_path)},
        }
        (jdir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

        # Pre-seed fallback thumbnail like startup backfill does
        lib.ensure_3d_thumbnail(jdir, meta, allow_blender=False)
        self.assertEqual(meta["thumb_source"], "canvas_fallback")

        # If Blender preview fails (e.g., mocked failure), ensure_3d_thumbnail MUST NOT claim "blender_render"
        with mock.patch("ui.preview_renderer.render_mesh_preview", return_value={"ok": False, "error": "boom"}):
            src_fail = lib.ensure_3d_thumbnail(jdir, meta, allow_blender=True)
        self.assertNotEqual(src_fail, "blender_render")
        self.assertNotEqual(meta.get("thumb_source"), "blender_render")

        # With real preview_renderer signature (mocking subprocess.run only), _invoke_blender_preview must supply sheet_path & thumb_path
        captured_cmds = []

        def fake_subproc(cmd, **kwargs):
            captured_cmds.append(cmd)
            out_dir = Path(cmd[cmd.index("--") + 2])
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(4):
                Image.new("RGB", (64, 64), (180, 180, 190)).save(out_dir / f"view_{idx}.png")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch("ui.preview_renderer.resolve_blender_path", return_value="blender.exe"), \
             mock.patch("ui.preview_renderer.subprocess.run", side_effect=fake_subproc):
            res = lib._invoke_blender_preview(glb_path, jdir / "preview", "geo")
        self.assertTrue(res.get("ok"), f"Expected ok=True, got {res}")
        self.assertTrue(captured_cmds)

    def test_resolve_source_mesh_from_job_rebake_and_rediffuse(self) -> None:
        """rebake_def / rediffuse_tex must pick original input mesh_path over textured_mesh.glb."""
        geo_jid = "geo_20261231_100000_srcg01"
        geo_dir = self.tmp_lib / "projects" / "tex_chain" / geo_jid
        geo_detail = geo_dir / "geometry" / "detail.glb"
        _make_valid_glb(geo_detail)
        (geo_dir / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": geo_jid, "project": "tex_chain",
            "kind": "geo", "mode": "full", "status": "done",
            "artifacts": {"detail_glb": str(geo_detail), "primary_mesh": str(geo_detail)},
        }), encoding="utf-8")

        tex_jid = "tex_20261231_100500_srct01"
        tex_dir = self.tmp_lib / "projects" / "tex_chain" / tex_jid
        tex_glb = tex_dir / "textures" / "textured_mesh.glb"
        _make_valid_glb(tex_glb)
        (tex_dir / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": tex_jid, "project": "tex_chain",
            "kind": "tex", "mode": "full", "status": "done",
            "mesh_path": str(geo_detail),
            "source_job_id": geo_jid,
            "source_mesh_job_id": geo_jid,
            "artifacts": {"textured_glb": str(tex_glb), "primary_mesh": str(tex_glb)},
        }), encoding="utf-8")

        for mode in ("rebake_def", "rediffuse_tex"):
            resolved = srv._resolve_source_mesh_from_job(tex_dir, mode=mode)
            self.assertEqual(Path(resolved).resolve(), geo_detail.resolve(), f"mode={mode} picked {resolved}")

        # Fallback when tex metadata's mesh_path points to a deleted file: resolves parent geo job's detail.glb
        (tex_dir / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": tex_jid, "project": "tex_chain",
            "kind": "tex", "mode": "full", "status": "done",
            "mesh_path": str(tex_dir / "deleted_input.glb"),
            "source_job_id": geo_jid,
            "source_mesh_job_id": geo_jid,
            "artifacts": {"textured_glb": str(tex_glb), "primary_mesh": str(tex_glb)},
        }), encoding="utf-8")
        self.assertEqual(
            Path(srv._resolve_source_mesh_from_job(tex_dir, mode="rebake_def")).resolve(),
            geo_detail.resolve(),
        )
        # Geo job still resolves its own detail.glb
        self.assertEqual(
            Path(srv._resolve_source_mesh_from_job(geo_dir, mode="full")).resolve(),
            geo_detail.resolve(),
        )

    def test_save_meta_atomic_under_concurrent_library_get_item(self) -> None:
        """Regression: concurrent save_meta + library_get_item must not raise JSONDecodeError (HTTP 500)."""
        import threading

        jid = "geo_20261231_000000_race01"
        layout = lib.create_asset_layout("race_proj", jid)
        meta = {
            "schema_version": 2,
            "job_id": jid,
            "project": "race_proj",
            "kind": "geo",
            "mode": "full",
            "status": "running",
            "params": {"payload": list(range(300))},
        }
        lib.save_meta(layout["root"], meta)

        errors: list[str] = []
        stop = False

        def _writer() -> None:
            for i in range(400):
                meta["step"] = i
                lib.save_meta(layout["root"], meta)

        def _reader() -> None:
            while not stop:
                try:
                    res = srv.library_get_item(jid)
                    self.assertEqual(res["item"]["job_id"], jid)
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")

        t_r = threading.Thread(target=_reader, daemon=True)
        t_w = threading.Thread(target=_writer, daemon=True)
        t_r.start()
        t_w.start()
        t_w.join(timeout=10)
        stop = True
        t_r.join(timeout=5)
        self.assertEqual(errors, [], f"Concurrent read/write race errors: {errors[:3]}")


class TestChallengerEphemeralApiEdgeCases(unittest.TestCase):
    def test_malformed_json_invalid_presets_and_concurrent_reads(self) -> None:
        tmp_lib = TMP_ROOT / f"challenger_ephem_{uuid.uuid4().hex[:8]}"
        tmp_lib.mkdir(parents=True, exist_ok=True)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["KANDINSKY3D_LIBRARY_DIR"] = str(tmp_lib)
        env["TEMP"] = str(TMP_ROOT)
        env["TMP"] = str(TMP_ROOT)
        env["TMPDIR"] = str(TMP_ROOT)
        env["TORCH_COMPILE_DISABLE"] = "1"

        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "ui.server:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        def req(method: str, path: str, body=None, raw_bytes=None, headers=None):
            hdrs = dict(headers or {})
            data = raw_bytes
            if data is None and body is not None:
                data = json.dumps(body).encode("utf-8")
                hdrs.setdefault("Content-Type", "application/json")
            r = urllib.request.Request(base_url + path, data=data, method=method, headers=hdrs)
            try:
                with urllib.request.urlopen(r, timeout=15) as resp:
                    return resp.status, resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode("utf-8", errors="replace")

        try:
            for _ in range(60):
                try:
                    if req("GET", "/api/presets")[0] == 200:
                        break
                except Exception:
                    time.sleep(0.25)
            else:
                self.fail("Ephemeral uvicorn did not start")

            self.assertEqual(req("POST", "/api/geo/run", raw_bytes=b"{bad", headers={"Content-Type": "application/json"})[0], 422)
            self.assertEqual(req("POST", "/api/tex/run", raw_bytes=b"{bad", headers={"Content-Type": "application/json"})[0], 422)
            self.assertEqual(req("POST", "/api/geo/run", body={"preset": "bad_preset"})[0], 400)
            self.assertEqual(req("POST", "/api/tex/run", body={"preset": "bad_preset"})[0], 400)
            self.assertEqual(req("PATCH", "/api/library/models/missing__00000000", body={"favorite": True})[0], 404)
            self.assertEqual(req("GET", "/api/library/files/../../studio_settings.json")[0], 404)

            endpoints = ["/api/library/models", "/api/presets", "/api/capabilities", "/api/status"]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                statuses = list(pool.map(lambda i: req("GET", endpoints[i % len(endpoints)])[0], range(24)))
            self.assertTrue(all(st == 200 for st in statuses), f"Unexpected status codes: {statuses}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            shutil.rmtree(tmp_lib, ignore_errors=True)


class TestTexSourceImagePreparation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TMP_ROOT / f"test_tex_src_{uuid.uuid4().hex[:8]}"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_prepare_tex_source_image_auto_rmbg_for_rgb_and_opaque_rgba(self) -> None:
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import ui.worker as wrk
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        rgb_p = self.tmp_dir / "rgb_input.png"
        Image.new("RGB", (32, 32), (20, 40, 80)).save(rgb_p)

        opaque_rgba_p = self.tmp_dir / "opaque_rgba.png"
        Image.new("RGBA", (32, 32), (20, 40, 80, 255)).save(opaque_rgba_p)

        trans_rgba_p = self.tmp_dir / "trans_rgba.png"
        im_tr = Image.new("RGBA", (32, 32), (20, 40, 80, 0))
        im_tr.putpixel((16, 16), (200, 100, 50, 255))
        im_tr.save(trans_rgba_p)

        calls: list[str] = []

        class _FakeRemover:
            def __init__(self):
                self.model = mock.Mock()

            def __call__(self, img: Image.Image) -> Image.Image:
                calls.append(img.mode)
                out = img.convert("RGBA")
                out.putpixel((0, 0), (0, 0, 0, 0))
                return out

        fake_bg_mod = mock.Mock()
        fake_bg_mod.RMBGBackgroundRemover.from_pretrained.return_value = _FakeRemover()
        fake_bg_mod.RMBG_MODEL_ID = "briaai/RMBG-2.0"
        fake_bg_mod.RMBG_REVISION = "rev"
        unloaded: list[bool] = []

        with mock.patch.dict(sys.modules, {"kandinsky3d.background_removal": fake_bg_mod}), \
             mock.patch.object(wrk, "_resolve_rmbg_source", return_value=("mock_rmbg", {"local_files_only": True})):
            # 1. RGB with remove_background=False MUST still run RMBG instead of failing after 25GB load
            out1 = wrk._prepare_tex_source_image(
                rgb_p, {"remove_background": False}, {}, unload_geo_cb=lambda: unloaded.append(True),
            )
            self.assertEqual(out1.mode, "RGBA")
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(unloaded), 1)

            # 2. Opaque RGBA with remove_background=True MUST also run RMBG
            out2 = wrk._prepare_tex_source_image(
                opaque_rgba_p, {"remove_background": True}, {},
            )
            self.assertEqual(out2.mode, "RGBA")
            self.assertEqual(len(calls), 2)

            # 3. Real transparent RGBA skips RMBG completely
            out3 = wrk._prepare_tex_source_image(
                trans_rgba_p, {"remove_background": True}, {},
            )
            self.assertEqual(out3.mode, "RGBA")
            self.assertEqual(len(calls), 2)

        with self.assertRaises(FileNotFoundError):
            wrk._prepare_tex_source_image(self.tmp_dir / "missing.png", {}, {})


class TestUvFallback(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TMP_ROOT / f"test_uv_fallback_{uuid.uuid4().hex[:8]}"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_auto_falls_back_to_blender_on_xatlas_error_and_blender_smart_validates(self) -> None:
        from kandinsky3d.uv_utils import UVPreparationError, validate_preserved_surface, validate_uv_atlas

        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import ui.worker as wrk
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.7)
        blender_exe = REPO_ROOT / "Kandinsky3D/.local/blender/blender-4.1.1-windows-x64/blender.exe"
        if not blender_exe.is_file():
            self.skipTest("Bundled Blender 4.1.1 not present")

        # 1. uv_method='auto' falls back to Blender SmartUV when CuMesh & xatlas raise errors
        with mock.patch("ui.cumesh_ops.prepare_mesh_uv_cumesh", side_effect=RuntimeError("cumesh disabled")), \
             mock.patch("kandinsky3d.uv_utils.prepare_mesh_uv", side_effect=UVPreparationError("timeout")):
            uv_mesh, report = wrk._prepare_mesh_uv_smart(
                mesh,
                512,
                self.tmp_dir,
                xatlas_timeout_seconds=1.0,
                uv_method="auto",
                blender_path=str(blender_exe),
            )
        self.assertEqual(report["selected_method"], "blender_smart_uv")
        self.assertTrue(validate_uv_atlas(uv_mesh, 512).valid)
        self.assertTrue(validate_preserved_surface(mesh, uv_mesh)["triangle_geometry_equivalent"])

        # 2. Explicit uv_method='blender_smart' runs directly without invoking xatlas
        with mock.patch("kandinsky3d.uv_utils.prepare_mesh_uv", side_effect=AssertionError("xatlas should not be called")):
            uv_mesh2, report2 = wrk._prepare_mesh_uv_smart(
                mesh,
                512,
                self.tmp_dir,
                xatlas_timeout_seconds=1.0,
                uv_method="blender_smart",
                blender_path=str(blender_exe),
            )
        self.assertEqual(report2["selected_method"], "blender_smart_uv")
        self.assertTrue(validate_uv_atlas(uv_mesh2, 512).valid)
        self.assertTrue(validate_preserved_surface(mesh, uv_mesh2)["triangle_geometry_equivalent"])


class TestQARegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="k3d-qa-reg-"))
        self.orig_lib = os.environ.get("KANDINSKY3D_LIBRARY_DIR")
        os.environ["KANDINSKY3D_LIBRARY_DIR"] = str(self.tmp_dir)

    def tearDown(self) -> None:
        if self.orig_lib is None:
            os.environ.pop("KANDINSKY3D_LIBRARY_DIR", None)
        else:
            os.environ["KANDINSKY3D_LIBRARY_DIR"] = self.orig_lib
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_heal_occluded_components_3d_transfers_from_3d_neighbor(self) -> None:
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import ui.worker as wrk
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        # Component 0 (main observed purple hair) + Component 1 (tiny nearby floating hair tuft with orange bleed)
        v = np.asarray([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [0.01, 0.01, 0.02], [0.05, 0.01, 0.02], [0.01, 0.05, 0.02],
        ], dtype=np.float32)
        f = np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)

        H = W = 16
        valid = np.zeros((H, W), dtype=bool)
        obs = np.zeros((H, W), dtype=bool)
        fid = np.full((H, W), -1, dtype=np.int32)
        pos = np.zeros((H, W, 3), dtype=np.float32)
        baked = np.zeros((H, W, 5), dtype=np.uint8)

        # Component 0 observed texels: purple [160, 40, 180]
        valid[0:6, 0:6] = True
        obs[0:6, 0:6] = True
        fid[0:6, 0:6] = 0
        pos[0:6, 0:6] = np.array([0.02, 0.02, 0.0], dtype=np.float32)
        baked[0:6, 0:6] = np.array([160, 40, 180, 200, 10], dtype=np.uint8)

        # Component 1 unobserved texels: orange bleed [240, 90, 10]
        valid[10:14, 10:14] = True
        fid[10:14, 10:14] = 1
        pos[10:14, 10:14] = np.array([0.02, 0.02, 0.02], dtype=np.float32)
        baked[10:14, 10:14] = np.array([240, 90, 10, 80, 200], dtype=np.uint8)

        healed, stats = wrk._heal_occluded_components_3d(
            mesh, baked, obs, {"surface": {"valid": valid, "face_id": fid, "position": pos}}
        )
        self.assertEqual(stats["healed_components"], 1)
        self.assertEqual(stats["healed_texels"], 16)
        # Main observed component untouched
        self.assertTrue(np.array_equal(healed[0:6, 0:6], baked[0:6, 0:6]))
        # Floating tuft healed to purple from nearby 3D neighbor
        self.assertTrue(np.all(healed[10:14, 10:14, 0] == 160))
        self.assertTrue(np.all(healed[10:14, 10:14, 1] == 40))
        self.assertTrue(np.all(healed[10:14, 10:14, 2] == 180))

    def test_repro_snippets_compile_cleanly_on_windows_paths(self) -> None:
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import ui.worker as wrk
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        from ui.config import DEFAULT_GEO_PARAMS, DEFAULT_TEX_PARAMS

        geo_snip = wrk._make_repro_geo_snippet(
            r"M:\Neyrosety\Kandinsky3D-geo\models\Kandinsky3D-geo",
            DEFAULT_GEO_PARAMS,
            r"M:\Neyrosety\Kandinsky3D-geo\in.png",
            r"M:\Neyrosety\Kandinsky3D-geo\out.glb",
        )
        geo_py = geo_snip.split("# Python API", 1)[1].split("\n", 1)[1]
        compile(geo_py, "<geo_repro>", "exec")
        self.assertNotIn(": true", geo_py)
        self.assertNotIn(": false", geo_py)
        self.assertNotIn(": null", geo_py)

        tex_snip = wrk._make_repro_tex_snippet(
            r"M:\Neyrosety\Kandinsky3D-geo\models\Kandinsky3D-tex",
            DEFAULT_TEX_PARAMS,
            {"tex_offload": "sequential", "tex_dtype": "bfloat16", "blender_path": r"M:\Neyrosety\blender.exe"},
            r"M:\Neyrosety\Kandinsky3D-geo\in.png",
            r"M:\Neyrosety\Kandinsky3D-geo\mesh.glb",
            r"M:\Neyrosety\Kandinsky3D-geo\out.glb",
        )
        tex_py = tex_snip.split("# Python API", 1)[1].split("\n", 1)[1]
        compile(tex_py, "<tex_repro>", "exec")
        self.assertNotIn(": true", tex_py)
        self.assertNotIn(": false", tex_py)
        self.assertNotIn(": null", tex_py)

    def test_primary_glb_prefers_normal_4k_and_detail_slot_prefers_max_faces(self) -> None:
        proj = self.tmp_dir / "projects" / "qa_slot_proj"
        # High-poly 1.5M job created FIRST
        d_hi = proj / "geo_20270101_000001_high01"
        (d_hi / "geometry").mkdir(parents=True, exist_ok=True)
        (d_hi / "input").mkdir(parents=True, exist_ok=True)
        img_bytes = _make_png_bytes((40, 120, 200))
        (d_hi / "input" / "original.png").write_bytes(img_bytes)
        _make_valid_glb(d_hi / "geometry" / "detail.glb")
        (d_hi / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": "geo_20270101_000001_high01",
            "project": "qa_slot_proj", "kind": "geo", "mode": "full", "status": "done",
            "created_at": "2027-01-01 00:00:01",
            "mesh_stats": {"detail": {"faces": 1463552}},
            "artifacts": {"detail_glb": str(d_hi / "geometry" / "detail.glb")},
        }), encoding="utf-8")

        # Lower-poly 240k detail job created LATER
        d_lo = proj / "geo_20270101_001000_low001"
        (d_lo / "geometry").mkdir(parents=True, exist_ok=True)
        (d_lo / "input").mkdir(parents=True, exist_ok=True)
        (d_lo / "input" / "original.png").write_bytes(img_bytes)
        _make_valid_glb(d_lo / "geometry" / "detail.glb")
        (d_lo / "metadata.json").write_text(json.dumps({
            "schema_version": 2, "job_id": "geo_20270101_001000_low001",
            "project": "qa_slot_proj", "kind": "geo", "mode": "detail_from_coarse_latents", "status": "done",
            "created_at": "2027-01-01 00:10:00",
            "mesh_stats": {"detail": {"faces": 240188}},
            "artifacts": {"detail_glb": str(d_lo / "geometry" / "detail.glb")},
        }), encoding="utf-8")

        models = lib.list_unified_models(project="qa_slot_proj")
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["slots"]["detail"]["job_id"], "geo_20270101_000001_high01")
        self.assertEqual(models[0]["slots"]["detail"]["faces"], 1463552)

        # _resolve_primary_glb for kind=='tex' prefers textured_normal_4k.glb over textured_mesh.glb
        d_tex = proj / "tex_20270101_002000_tex001"
        (d_tex / "textures").mkdir(parents=True, exist_ok=True)
        base_g = d_tex / "textures" / "textured_mesh.glb"
        norm_g = d_tex / "textures" / "textured_normal_4k.glb"
        _make_valid_glb(base_g)
        _make_valid_glb(norm_g)
        meta_tex = {
            "kind": "tex",
            "artifacts": {"textured_glb": str(base_g), "textured_normal_glb": str(norm_g)},
        }
        self.assertEqual(lib._resolve_primary_glb(d_tex, meta_tex).resolve(), norm_g.resolve())


if __name__ == "__main__":
    unittest.main()
