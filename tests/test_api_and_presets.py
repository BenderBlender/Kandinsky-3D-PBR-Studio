"""Ephemeral uvicorn HTTP API, preset matrix, and R5 runtime invariant tests."""

from __future__ import annotations

import base64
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
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = REPO_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_k] = str(TMP_ROOT)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_png_bytes(color: tuple[int, int, int, int] = (40, 120, 210, 255), size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = raw
        return exc.code, body


def _http_text(url: str) -> tuple[int, str, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.headers.get("content-type", ""), resp.read().decode("utf-8")


def _http_multipart_file(url: str, field: str, filename: str, content: bytes, ctype: str = "image/png") -> tuple[int, Any]:
    boundary = f"----K3DBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


_SERVER_HARNESS = r"""
import json, os, sys
from pathlib import Path
from PIL import Image
import uvicorn
import ui.server as srv

def _fake_send_command(cmd, payload, settings, timeout=3600.0):
    layout = payload.get("layout") or {}
    if cmd == "run_geo":
        gdir = Path(layout["geometry"])
        pdir = Path(layout["preview"])
        gdir.mkdir(parents=True, exist_ok=True)
        pdir.mkdir(parents=True, exist_ok=True)
        dglb = gdir / "detail.glb"
        dglb.write_bytes(b"glTF-mock-detail")
        cs = pdir / "clay_sheet.png"
        im = Image.new("RGB", (256, 256), (40, 40, 50))
        im.paste(Image.new("RGB", (128, 128), (150, 160, 175)), (128, 0))
        im.save(cs, format="PNG")
        return {
            "ok": True,
            "data": {
                "timings": {"total": 0.05},
                "artifacts": {"detail_glb": str(dglb), "primary_mesh": str(dglb), "clay_sheet": str(cs)},
                "mesh_stats": {"detail": {"faces": int((payload.get("params") or {}).get("n_faces") or 50000), "vertices": 25000}},
                "decode_stats": {},
                "gpu": {"peak_vram_gb": 0.0},
                "repro": "python mock_geo.py",
            },
        }
    if cmd == "run_tex":
        tdir = Path(layout["textures"])
        pdir = Path(layout["preview"])
        tdir.mkdir(parents=True, exist_ok=True)
        pdir.mkdir(parents=True, exist_ok=True)
        tglb = tdir / "textured_mesh.glb"
        tglb.write_bytes(b"glTF-mock-textured")
        ps = pdir / "pbr_sheet.png"
        im = Image.new("RGB", (256, 256), (30, 30, 40))
        im.paste(Image.new("RGB", (128, 128), (220, 130, 40)), (128, 0))
        im.save(ps, format="PNG")
        return {
            "ok": True,
            "data": {
                "timings": {"total": 0.05},
                "artifacts": {"textured_glb": str(tglb), "pbr_sheet": str(ps)},
                "mesh_stats": {"textured": {"faces": 50000, "vertices": 25000}},
                "tex_stats": {"uv_coverage_pct": 84.2, "degenerate_uv_faces": 0},
                "gpu": {"peak_vram_gb": 0.0},
                "repro": "python mock_tex.py",
            },
        }
    return {"ok": True, "data": {}}

srv.WORKER.send_command = _fake_send_command
port = int(sys.argv[1])
uvicorn.run(srv.app, host="127.0.0.1", port=port, log_level="warning")
"""


class TestApiAndPresets(unittest.TestCase):
    """End-to-end HTTP tests against an ephemeral uvicorn instance with isolated library."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_lib = TMP_ROOT / f"test_api_lib_{uuid.uuid4().hex[:8]}"
        (cls.tmp_lib / "projects" / "default").mkdir(parents=True, exist_ok=True)
        (cls.tmp_lib / "uploads").mkdir(parents=True, exist_ok=True)

        # Populate a synthetic test_inputs/mock_hero_rgba entry inside isolated library
        ti_dir = cls.tmp_lib / "test_inputs" / "mock_hero"
        ti_dir.mkdir(parents=True, exist_ok=True)
        (ti_dir / "hero_front_rgba.png").write_bytes(_make_png_bytes((210, 80, 50, 255)))
        (ti_dir / "info.json").write_text(
            json.dumps({"slug": "mock_hero", "title": "Mock Hero RGBA"}), encoding="utf-8"
        )

        # Seed an initial job with 3D sheet for GET/PATCH/thumbnail tests
        seed_job = cls.tmp_lib / "projects" / "seed_proj" / "geo_20261231_090000_seed01"
        for sub in ("input", "geometry", "textures", "latents", "preview"):
            (seed_job / sub).mkdir(parents=True, exist_ok=True)
        (seed_job / "input" / "original.png").write_bytes(_make_png_bytes((50, 180, 90, 255)))
        (seed_job / "geometry" / "detail.glb").write_bytes(b"glTF-seed")
        cs = Image.new("RGB", (256, 256), (25, 25, 35))
        cs.paste(Image.new("RGB", (128, 128), (110, 190, 230)), (128, 0))
        cs.save(seed_job / "preview" / "clay_sheet.png", format="PNG")
        (seed_job / "metadata.json").write_text(
            json.dumps({
                "schema_version": 2,
                "job_id": "geo_20261231_090000_seed01",
                "title": "Seed Hero",
                "project": "seed_proj",
                "preset": "draft_fast",
                "kind": "geo",
                "mode": "full",
                "status": "done",
                "created_at": "2026-12-31 09:00:00",
                "image_path": str(seed_job / "input" / "original.png"),
                "artifacts": {
                    "detail_glb": str(seed_job / "geometry" / "detail.glb"),
                    "clay_sheet": str(seed_job / "preview" / "clay_sheet.png"),
                },
                "mesh_stats": {"detail": {"faces": 50000, "vertices": 25000}},
                "params": {"mode": "full", "n_faces": 50000},
            }),
            encoding="utf-8",
        )

        cls.port = _free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

        env = os.environ.copy()
        env["TEMP"] = str(TMP_ROOT)
        env["TMP"] = str(TMP_ROOT)
        env["TMPDIR"] = str(TMP_ROOT)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["KANDINSKY3D_LIBRARY_DIR"] = str(cls.tmp_lib)

        cls.proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _SERVER_HARNESS, str(cls.port)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        deadline = time.time() + 25.0
        ready = False
        while time.time() < deadline:
            if cls.proc.poll() is not None:
                out, err = cls.proc.communicate(timeout=5)
                raise RuntimeError(f"Ephemeral uvicorn exited early: {out}\n{err}")
            try:
                code, _ = _http_json(f"{cls.base_url}/api/presets")
                if code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            cls.proc.kill()
            raise RuntimeError("Timed out waiting for ephemeral uvicorn server")

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "proc", None) is not None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=5)
        shutil.rmtree(cls.tmp_lib, ignore_errors=True)

    def test_r5_env_invariants(self) -> None:
        import ui.config as cfg
        for var in ("TEMP", "TMP", "TMPDIR"):
            val = Path(os.environ[var]).resolve()
            self.assertEqual(val, TMP_ROOT.resolve(), f"{var} must point to .tmp")
        self.assertEqual(os.environ.get("TORCH_COMPILE_DISABLE"), "1")
        self.assertEqual(Path(tempfile.gettempdir()).resolve(), TMP_ROOT.resolve())
        self.assertEqual(cfg.DEFAULT_STUDIO_SETTINGS["tex_offload"], "sequential")
        self.assertEqual(cfg.DEFAULT_STUDIO_SETTINGS["geo_offload"], "staged")

    def test_discovery_and_agent_endpoints(self) -> None:
        code, boot = _http_json(f"{self.base_url}/api/bootstrap")
        self.assertEqual(code, 200)
        self.assertIn("presets_geo", boot)
        self.assertIn("presets_tex", boot)
        self.assertIn("hidden_audit", boot)
        self.assertEqual(Path(boot["library_root"]).resolve(), self.tmp_lib.resolve())

        code, presets = _http_json(f"{self.base_url}/api/presets")
        self.assertEqual(code, 200)
        self.assertIn("draft_fast", presets["presets_geo"])
        self.assertIn("tex_draft_1k", presets["presets_tex"])
        self.assertIn("selection_guide", presets)

        for ep in ("/api/capabilities", "/api/agent-manifest"):
            c, caps = _http_json(f"{self.base_url}{ep}")
            self.assertEqual(c, 200)
            self.assertEqual(caps["runtime_invariants"]["temp_and_cache_policy"]["TORCH_COMPILE_DISABLE"], "1")
            self.assertIn("geo", caps["presets"])
            self.assertIn("tex", caps["presets"])
            self.assertIn("hidden_settings_audit", caps)

        code, ctype, md = _http_text(f"{self.base_url}/api/agents.md")
        self.assertEqual(code, 200)
        self.assertIn("markdown", ctype.lower())
        self.assertIn("Kandinsky3D", md)

    def test_library_models_patch_and_thumbnail_uploads(self) -> None:
        code, data = _http_json(f"{self.base_url}/api/library/models?project=seed_proj")
        self.assertEqual(code, 200)
        self.assertEqual(len(data["models"]), 1)
        model = data["models"][0]
        model_id = model["model_id"]
        job_id = "geo_20261231_090000_seed01"
        self.assertEqual(model["thumb_source"], "clay_sheet_34")

        # GET single item
        code, item_resp = _http_json(f"{self.base_url}/api/library/items/{job_id}")
        self.assertEqual(code, 200)
        self.assertEqual(item_resp["item"]["job_id"], job_id)
        self.assertEqual(item_resp["model_id"], model_id)

        # PATCH unified model metadata
        code, patched = _http_json(
            f"{self.base_url}/api/library/models/{model_id}",
            method="PATCH",
            payload={"favorite": True, "rating": 4, "tags": ["qa", "orc"]},
        )
        self.assertEqual(code, 200)
        self.assertTrue(patched["model"]["favorite"])
        self.assertEqual(patched["model"]["rating"], 4)
        self.assertEqual(patched["model"]["tags"], ["orc", "qa"])

        # POST JSON base64 thumbnail
        b64 = base64.b64encode(_make_png_bytes((250, 50, 50, 255), size=(640, 640))).decode("ascii")
        code, thumb1 = _http_json(
            f"{self.base_url}/api/library/items/{job_id}/thumbnail",
            method="POST",
            payload={"image_base64": f"data:image/png;base64,{b64}"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(thumb1["item"]["thumb_source"], "viewer_snapshot")

        # POST multipart thumbnail
        png2 = _make_png_bytes((30, 220, 180, 255), size=(300, 300))
        code, thumb2 = _http_multipart_file(
            f"{self.base_url}/api/library/items/{job_id}/thumbnail",
            "file",
            "snap.png",
            png2,
        )
        self.assertEqual(code, 200)
        self.assertEqual(thumb2["item"]["thumb_source"], "viewer_snapshot")

    def test_preset_merge_validation_and_job_lineage(self) -> None:
        # Validation failures
        code, err = _http_json(
            f"{self.base_url}/api/geo/run",
            method="POST",
            payload={"preset": "nonexistent_preset", "test_input_slug": "mock_hero"},
        )
        self.assertEqual(code, 400)
        self.assertIn("пресет", str(err))

        code, _ = _http_json(
            f"{self.base_url}/api/geo/run",
            method="POST",
            payload={"preset": "draft_fast"},
        )
        self.assertEqual(code, 400)

        code, _ = _http_json(
            f"{self.base_url}/api/tex/run",
            method="POST",
            payload={"preset": "tex_draft_1k"},
        )
        self.assertEqual(code, 400)

        # Valid Geo submission with test_input_slug (*_rgba -> remove_background=False) and param override
        code, geo_sub = _http_json(
            f"{self.base_url}/api/geo/run",
            method="POST",
            payload={
                "preset": "draft_fast",
                "test_input_slug": "mock_hero",
                "project": "preset_test",
                "title": "Preset Merge Hero",
                "params": {"n_faces": 77777, "seed": 123},
            },
        )
        self.assertEqual(code, 200)
        geo_id = geo_sub["job_id"]

        # Poll until done
        geo_item = None
        for _ in range(40):
            c, res = _http_json(f"{self.base_url}/api/library/items/{geo_id}")
            if c == 200 and res["item"]["status"] in ("done", "error"):
                geo_item = res["item"]
                break
            time.sleep(0.1)
        self.assertIsNotNone(geo_item)
        self.assertEqual(geo_item["status"], "done")
        # Preset param (coarse_steps=15) merged with explicit override (n_faces=77777, seed=123) and default
        self.assertEqual(geo_item["params"]["coarse_steps"], 15)
        self.assertEqual(geo_item["params"]["n_faces"], 77777)
        self.assertEqual(geo_item["params"]["seed"], 123)
        self.assertFalse(geo_item["params"]["remove_background"])

        # Valid Tex submission auto-resolving mesh_path & image_path from source_job_id
        code, tex_sub = _http_json(
            f"{self.base_url}/api/tex/run",
            method="POST",
            payload={
                "preset": "tex_draft_1k",
                "source_job_id": geo_id,
                "project": "preset_test",
                "params": {"guidance_scale": 3.3},
            },
        )
        self.assertEqual(code, 200)
        tex_id = tex_sub["job_id"]

        tex_item = None
        for _ in range(40):
            c, res = _http_json(f"{self.base_url}/api/library/items/{tex_id}")
            if c == 200 and res["item"]["status"] in ("done", "error"):
                tex_item = res["item"]
                break
            time.sleep(0.1)
        self.assertIsNotNone(tex_item)
        self.assertEqual(tex_item["status"], "done")
        self.assertEqual(tex_item["params"]["num_inference_steps"], 10)
        self.assertEqual(tex_item["params"]["uv_resolution"], 1024)
        self.assertAlmostEqual(tex_item["params"]["guidance_scale"], 3.3)
        self.assertEqual(tex_item["source_mesh_job_id"], geo_id)

        # Unified model groups both Geo + Tex
        code, models_resp = _http_json(f"{self.base_url}/api/library/models?project=preset_test")
        self.assertEqual(code, 200)
        self.assertEqual(len(models_resp["models"]), 1)
        m = models_resp["models"][0]
        self.assertEqual(m["version_count"], 2)
        self.assertIsNotNone(m["slots"]["detail"])
        self.assertIsNotNone(m["slots"]["textured"])

        # Regression: rebake_def & rediffuse_tex from a prior tex job must resolve mesh_path
        # to the underlying geometry mesh (src_meta["mesh_path"]), NOT textured_mesh.glb.
        expected_geo_mesh = str(Path(geo_item["artifacts"]["detail_glb"]).resolve())
        for tex_preset, tex_mode in (("tex_rebake_def", "rebake_def"), ("tex_rediffuse", "rediffuse_tex")):
            c_sub, r_sub = _http_json(
                f"{self.base_url}/api/tex/run",
                method="POST",
                payload={
                    "preset": tex_preset,
                    "source_job_id": tex_id,
                    "project": "preset_test",
                },
            )
            self.assertEqual(c_sub, 200)
            child_id = r_sub["job_id"]
            child_item = None
            for _ in range(40):
                c_poll, res_poll = _http_json(f"{self.base_url}/api/library/items/{child_id}")
                if c_poll == 200 and res_poll["item"]["status"] in ("done", "error"):
                    child_item = res_poll["item"]
                    break
                time.sleep(0.1)
            self.assertIsNotNone(child_item)
            self.assertEqual(child_item["status"], "done")
            self.assertEqual(child_item["mode"], tex_mode)
            self.assertEqual(str(Path(child_item["mesh_path"]).resolve()), expected_geo_mesh)
            self.assertNotIn("textured_mesh.glb", child_item["mesh_path"])

    def test_upload_alpha_detection_and_rgb_tex_auto_remove_background(self) -> None:
        buf_rgb = io.BytesIO()
        Image.new("RGB", (64, 64), (15, 30, 60)).save(buf_rgb, format="PNG")
        code, up_rgb = _http_multipart_file(
            f"{self.base_url}/api/upload", "file", "dark_bg.png", buf_rgb.getvalue()
        )
        self.assertEqual(code, 200)
        self.assertFalse(up_rgb["has_alpha"])
        self.assertFalse(up_rgb["has_transparency"])

        buf_tr = io.BytesIO()
        im_tr = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        im_tr.putpixel((32, 32), (255, 100, 50, 255))
        im_tr.save(buf_tr, format="PNG")
        code, up_tr = _http_multipart_file(
            f"{self.base_url}/api/upload", "file", "cutout.png", buf_tr.getvalue()
        )
        self.assertEqual(code, 200)
        self.assertTrue(up_tr["has_alpha"])
        self.assertTrue(up_tr["has_transparency"])

        # Run Geo with RGB image + remove_background=True -> Re-decode -> Tex (without passing remove_background)
        code, geo_sub = _http_json(
            f"{self.base_url}/api/geo/run",
            method="POST",
            payload={
                "preset": "draft_fast",
                "image_path": up_rgb["path"],
                "project": "rgb_tex_proj",
                "params": {"remove_background": True},
            },
        )
        self.assertEqual(code, 200)
        geo_id = geo_sub["job_id"]
        for _ in range(40):
            c, r = _http_json(f"{self.base_url}/api/library/items/{geo_id}")
            if c == 200 and r["item"]["status"] in ("done", "error"):
                break
            time.sleep(0.1)

        code, redec_sub = _http_json(
            f"{self.base_url}/api/geo/run",
            method="POST",
            payload={
                "preset": "redecode_for_tex_100k",
                "source_job_id": geo_id,
                "project": "rgb_tex_proj",
                "params": {"mode": "redecode", "source_job_id": geo_id},
            },
        )
        self.assertEqual(code, 200)
        redec_id = redec_sub["job_id"]
        redec_item = None
        for _ in range(40):
            c, r = _http_json(f"{self.base_url}/api/library/items/{redec_id}")
            if c == 200 and r["item"]["status"] in ("done", "error"):
                redec_item = r["item"]
                break
            time.sleep(0.1)
        self.assertIsNotNone(redec_item)
        self.assertTrue(redec_item["params"]["remove_background"])

        code, tex_sub = _http_json(
            f"{self.base_url}/api/tex/run",
            method="POST",
            payload={
                "preset": "tex_draft_1k",
                "source_job_id": redec_id,
                "project": "rgb_tex_proj",
            },
        )
        self.assertEqual(code, 200)
        tex_id = tex_sub["job_id"]
        tex_item = None
        for _ in range(40):
            c, r = _http_json(f"{self.base_url}/api/library/items/{tex_id}")
            if c == 200 and r["item"]["status"] in ("done", "error"):
                tex_item = r["item"]
                break
            time.sleep(0.1)
        self.assertIsNotNone(tex_item)
        self.assertEqual(tex_item["status"], "done")
        self.assertTrue(tex_item["params"]["remove_background"])


if __name__ == "__main__":
    unittest.main()
