"""Acceptance & regression tests for ui.library Unified Model Cards and 3D thumbnails."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import unittest
import uuid
from pathlib import Path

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


def _make_png_bytes(color: tuple[int, int, int, int] = (80, 160, 220, 255), size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_quadrant_sheet(path: Path, top_right_color: tuple[int, int, int] = (20, 200, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (256, 256), (30, 30, 40))
    quad = Image.new("RGB", (128, 128), top_right_color)
    im.paste(quad, (128, 0))
    im.save(path, format="PNG")


class TestRealLibraryReadOnly(unittest.TestCase):
    """Read-only compatibility checks against M:\\Neyrosety\\Kandinsky3D-geo\\library."""

    def setUp(self) -> None:
        self._old_env = os.environ.get("KANDINSKY3D_LIBRARY_DIR")
        os.environ.pop("KANDINSKY3D_LIBRARY_DIR", None)
        self.real_lib = REPO_ROOT / "library"
        if not (self.real_lib / "projects").is_dir():
            self.skipTest("Real library/projects directory not present")

    def tearDown(self) -> None:
        if self._old_env is not None:
            os.environ["KANDINSKY3D_LIBRARY_DIR"] = self._old_env

    def test_existing_10_assets_and_3_unified_models(self) -> None:
        items = lib.list_all_items()
        known_projects = {"space_orc_head", "space_orc_armored", "motoruota_1931"}
        core_items = [it for it in items if it.get("project") in known_projects]
        self.assertGreaterEqual(len(core_items), 10)

        models = lib.list_unified_models()
        by_proj = {m["project"]: m for m in models if m["project"] in known_projects}
        self.assertEqual(set(by_proj.keys()), known_projects)

        expected_counts = {
            "space_orc_head": 4,
            "space_orc_armored": 3,
            "motoruota_1931": 3,
        }
        for proj, expected_n in expected_counts.items():
            m = by_proj[proj]
            self.assertEqual(m["version_count"], expected_n, f"{proj} version_count mismatch")
            self.assertEqual(len(m["versions"]), expected_n)

            slots = m["slots"]
            for slot_name in ("coarse", "detail", "redecode", "textured"):
                self.assertIsNotNone(slots[slot_name], f"{proj} missing slot {slot_name}")
                self.assertTrue(slots[slot_name]["url"], f"{proj} slot {slot_name} empty url")
                self.assertGreater(slots[slot_name]["faces"], 0, f"{proj} slot {slot_name} faces == 0")

            # Verify Geo vs PBR versions have distinct thumbnail URLs
            geo_versions = [v for v in m["versions"] if v["kind"] == "geo"]
            tex_versions = [v for v in m["versions"] if v["kind"] == "tex"]
            self.assertTrue(geo_versions and tex_versions)
            geo_thumbs = {v["urls"].get("thumb") for v in geo_versions}
            tex_thumbs = {v["urls"].get("thumb") for v in tex_versions}
            self.assertTrue(geo_thumbs.isdisjoint(tex_thumbs), f"{proj} Geo and Tex thumbs must be distinct")

            # Once backfilled, thumb_source differs between Geo and PBR
            tex_src = {v.get("thumb_source") for v in tex_versions}
            geo_src = {v.get("thumb_source") for v in geo_versions}
            if tex_src != {""} and tex_src != {"canvas_fallback"}:
                self.assertNotEqual(tex_src, geo_src)


class TestSyntheticUnifiedLibrary(unittest.TestCase):
    """Isolated synthetic tests in .tmp via KANDINSKY3D_LIBRARY_DIR."""

    def setUp(self) -> None:
        self._old_env = os.environ.get("KANDINSKY3D_LIBRARY_DIR")
        self.tmp_lib = TMP_ROOT / f"test_lib_{uuid.uuid4().hex[:8]}"
        self.tmp_lib.mkdir(parents=True, exist_ok=True)
        os.environ["KANDINSKY3D_LIBRARY_DIR"] = str(self.tmp_lib)

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("KANDINSKY3D_LIBRARY_DIR", None)
        else:
            os.environ["KANDINSKY3D_LIBRARY_DIR"] = self._old_env
        shutil.rmtree(self.tmp_lib, ignore_errors=True)

    def _create_synthetic_job(
        self,
        *,
        project: str,
        job_id: str,
        kind: str = "geo",
        mode: str = "full",
        title: str = "",
        created_at: str = "2026-12-31 10:00:00",
        input_bytes: bytes | None = None,
        source_job_id: str = "",
        mesh_path: str = "",
        with_detail_glb: bool = True,
        with_coarse_glb: bool = False,
        with_tex_glb: bool = False,
        asset_group_id: str = "",
        status: str = "done",
    ) -> Path:
        layout = lib.create_asset_layout(project, job_id)
        img_path = ""
        if input_bytes is not None:
            orig = layout["input"] / "original.png"
            orig.write_bytes(input_bytes)
            img_path = str(orig)

        arts: dict[str, str] = {}
        if with_coarse_glb:
            cg = layout["geometry"] / "coarse.glb"
            cg.write_bytes(b"glTF-coarse")
            arts["coarse_glb"] = str(cg)
        if with_detail_glb and kind == "geo":
            dg = layout["geometry"] / "detail.glb"
            dg.write_bytes(b"glTF-detail")
            arts["detail_glb"] = str(dg)
        if with_tex_glb and kind == "tex":
            tg = layout["textures"] / "textured_mesh.glb"
            tg.write_bytes(b"glTF-textured")
            arts["textured_glb"] = str(tg)

        meta = {
            "schema_version": 2,
            "job_id": job_id,
            "title": title or job_id,
            "project": lib.sanitize_slug(project, "default"),
            "preset": "draft_fast" if kind == "geo" else "tex_draft_1k",
            "asset_group_id": asset_group_id,
            "kind": kind,
            "mode": mode,
            "status": status,
            "created_at": created_at,
            "image_path": img_path,
            "source_job_id": source_job_id,
            "mesh_path": mesh_path,
            "artifacts": arts,
            "mesh_stats": {
                "coarse": {"faces": 120000, "vertices": 60000} if with_coarse_glb else {},
                "detail": {"faces": 50000, "vertices": 25000} if with_detail_glb else {},
                "textured": {"faces": 50000, "vertices": 25000} if with_tex_glb else {},
            },
            "params": {"mode": mode},
        }
        lib.save_meta(layout["root"], meta)
        return layout["root"]

    def test_default_project_groups_by_input_hash_and_keeps_unrelated_separate(self) -> None:
        img_a = _make_png_bytes((200, 40, 40, 255))
        img_b = _make_png_bytes((40, 200, 40, 255))

        j1 = "geo_20261231_100001_aaaa01"
        j2 = "geo_20261231_100101_aaaa02"
        j3 = "tex_20261231_100201_aaaa03"
        j4 = "geo_20261231_100301_bbbb01"

        d1 = self._create_synthetic_job(
            project="default", job_id=j1, kind="geo", mode="full",
            title="Concept Alpha", created_at="2026-12-31 10:00:01",
            input_bytes=img_a, with_coarse_glb=True, with_detail_glb=True,
        )
        # Same input image (no source_job_id), should still merge with j1
        self._create_synthetic_job(
            project="default", job_id=j2, kind="geo", mode="redecode",
            title="Concept Alpha Redec", created_at="2026-12-31 10:01:01",
            input_bytes=img_a, source_job_id="", with_detail_glb=True,
        )
        # Tex linked ONLY via mesh_path (no source_job_id, no input_bytes)
        self._create_synthetic_job(
            project="default", job_id=j3, kind="tex", mode="full",
            title="Concept Alpha Tex", created_at="2026-12-31 10:02:01",
            input_bytes=None, source_job_id="",
            mesh_path=str(d1 / "geometry" / "detail.glb"),
            with_detail_glb=False, with_tex_glb=True,
        )
        # Different concept in same 'default' project must stay separate
        self._create_synthetic_job(
            project="default", job_id=j4, kind="geo", mode="full",
            title="Concept Beta", created_at="2026-12-31 10:03:01",
            input_bytes=img_b, with_detail_glb=True,
        )

        models = lib.list_unified_models(project="default")
        self.assertEqual(len(models), 2)
        by_count = {m["version_count"]: m for m in models}
        self.assertIn(3, by_count)
        self.assertIn(1, by_count)

        alpha = by_count[3]
        self.assertEqual(alpha["cover_job_id"], j3)
        self.assertIsNotNone(alpha["slots"]["coarse"])
        self.assertIsNotNone(alpha["slots"]["detail"])
        self.assertIsNotNone(alpha["slots"]["redecode"])
        self.assertIsNotNone(alpha["slots"]["textured"])
        tex_v = next(v for v in alpha["versions"] if v["job_id"] == j3)
        self.assertEqual(tex_v["parent_job_id"], j1)
        self.assertEqual(tex_v["stage_role"], "textured")

    def test_3d_thumbnail_cropping_and_viewer_snapshot_preservation(self) -> None:
        j_geo = "geo_20261231_110001_ccc001"
        j_tex = "tex_20261231_110101_ccc002"
        d_geo = self._create_synthetic_job(project="demo", job_id=j_geo, kind="geo", mode="full")
        d_tex = self._create_synthetic_job(
            project="demo", job_id=j_tex, kind="tex", mode="full",
            source_job_id=j_geo, with_detail_glb=False, with_tex_glb=True,
        )

        _make_quadrant_sheet(d_geo / "preview" / "clay_sheet.png", top_right_color=(120, 140, 160))
        _make_quadrant_sheet(d_tex / "preview" / "pbr_sheet.png", top_right_color=(240, 110, 30))

        m_geo = json.loads((d_geo / "metadata.json").read_text(encoding="utf-8"))
        m_tex = json.loads((d_tex / "metadata.json").read_text(encoding="utf-8"))

        src_geo = lib.ensure_3d_thumbnail(d_geo, m_geo, allow_blender=False)
        src_tex = lib.ensure_3d_thumbnail(d_tex, m_tex, allow_blender=False)
        self.assertEqual(src_geo, "clay_sheet_34")
        self.assertEqual(src_tex, "pbr_sheet_34")

        # Verify cropped 3/4 quadrant color preserved in thumb.png
        with Image.open(d_geo / "preview" / "thumb.png") as im_g:
            self.assertEqual(im_g.size, (384, 384))
            self.assertEqual(im_g.getpixel((192, 192))[:3], (120, 140, 160))
        with Image.open(d_tex / "preview" / "thumb.png") as im_t:
            self.assertEqual(im_t.size, (384, 384))
            self.assertEqual(im_t.getpixel((192, 192))[:3], (240, 110, 30))

        # Save manual viewer snapshot and verify ensure_3d_thumbnail preserves it
        snap_bytes = _make_png_bytes((10, 20, 250, 255), size=(700, 700))
        updated = lib.save_viewer_thumbnail(j_tex, snap_bytes, max_size=512)
        self.assertIsNotNone(updated)
        self.assertEqual(updated["thumb_source"], "viewer_snapshot")
        with Image.open(d_tex / "preview" / "thumb.png") as im_s:
            self.assertEqual(im_s.size, (512, 512))
            self.assertEqual(im_s.getpixel((256, 256))[:3], (10, 20, 250))

        m_tex_after = json.loads((d_tex / "metadata.json").read_text(encoding="utf-8"))
        src_again = lib.ensure_3d_thumbnail(d_tex, m_tex_after, allow_blender=False)
        self.assertEqual(src_again, "viewer_snapshot")
        with Image.open(d_tex / "preview" / "thumb.png") as im_s2:
            self.assertEqual(im_s2.getpixel((256, 256))[:3], (10, 20, 250))

    def test_update_model_meta_and_safe_delete_parent(self) -> None:
        img = _make_png_bytes((90, 90, 200, 255))
        j_parent = "geo_20261231_120001_ddd001"
        j_child = "tex_20261231_120101_ddd002"
        self._create_synthetic_job(
            project="proj_x", job_id=j_parent, kind="geo", mode="full",
            input_bytes=img, with_detail_glb=True,
        )
        self._create_synthetic_job(
            project="proj_x", job_id=j_child, kind="tex", mode="full",
            input_bytes=img, source_job_id=j_parent, with_detail_glb=False, with_tex_glb=True,
        )

        models = lib.list_unified_models(project="proj_x")
        self.assertEqual(len(models), 1)
        mid = models[0]["model_id"]

        patched = lib.update_model_meta(mid, {"favorite": True, "rating": 5, "tags": ["mech", "hero"]})
        self.assertIsNotNone(patched)
        self.assertTrue(patched["favorite"])
        self.assertEqual(patched["rating"], 5)
        self.assertEqual(patched["tags"], ["hero", "mech"])

        # Delete parent; child lineage & unified models listing must remain valid and crash-free
        self.assertTrue(lib.delete_item(j_parent))
        models_after = lib.list_unified_models(project="proj_x")
        self.assertEqual(len(models_after), 1)
        self.assertEqual(models_after[0]["version_count"], 1)
        self.assertEqual(models_after[0]["versions"][0]["job_id"], j_child)
        self.assertEqual(models_after[0]["versions"][0]["parent_job_id"], j_parent)


if __name__ == "__main__":
    unittest.main()
