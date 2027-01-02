"""Modern structured asset library & Unified Model Cards for Kandinsky3D Studio.

Directory layout:
    library/
      projects/
        <project_slug>/
          <job_id>/
            input/        (original image, canvas_preview.png, aligned_input.png)
            geometry/     (coarse.glb, detail.glb, detail.obj/.ply/.stl)
            textures/     (textured_mesh.glb, albedo_sheet.png, material_sheet.png, baked_*.png)
            latents/      (coarse_latents.pt, detail_latents.pt, key_pcd.pt)
            preview/      (thumb.png, clay_sheet.png, pbr_sheet.png)
            metadata.json (schema_version=2)
      test_inputs/
        <slug>/           (curated reference assets & turnarounds)
      uploads/            (user-uploaded images & meshes)
      index.json          (fast rebuildable catalog)
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

import ui.config as _cfg

LEGACY_OUTPUTS_DIR = _cfg.LEGACY_OUTPUTS_DIR

# Exported path constants (also dynamically resolved below for test/agent isolation)
LIBRARY_DIR = _cfg.LIBRARY_DIR
LIBRARY_PROJECTS_DIR = _cfg.LIBRARY_PROJECTS_DIR
LIBRARY_TEST_INPUTS_DIR = _cfg.LIBRARY_TEST_INPUTS_DIR
LIBRARY_UPLOADS_DIR = _cfg.LIBRARY_UPLOADS_DIR
LIBRARY_INDEX_FILE = _cfg.LIBRARY_INDEX_FILE

_INIT_ENV_LIB_DIR = os.environ.get("KANDINSKY3D_LIBRARY_DIR", "").strip()
_INIT_LIBRARY_DIR = LIBRARY_DIR
_INIT_PROJECTS_DIR = LIBRARY_PROJECTS_DIR
_INIT_TEST_INPUTS_DIR = LIBRARY_TEST_INPUTS_DIR
_INIT_UPLOADS_DIR = LIBRARY_UPLOADS_DIR
_INIT_INDEX_FILE = LIBRARY_INDEX_FILE

_LOCK = threading.Lock()
_META_LOCK = threading.Lock()
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9а-яА-ЯёЁ_-]+")
_JOB_ID_SEGMENT_RE = re.compile(r"^(?:geo|tex)_\d{8}_\d{6}_[0-9a-fA-F]+$")


def get_library_dir() -> Path:
    """Resolve current library root respecting env overrides and monkeypatches."""
    if LIBRARY_DIR != _INIT_LIBRARY_DIR:
        return Path(LIBRARY_DIR)
    if _cfg.LIBRARY_DIR != _INIT_LIBRARY_DIR:
        return Path(_cfg.LIBRARY_DIR)
    env_dir = os.environ.get("KANDINSKY3D_LIBRARY_DIR", "").strip()
    if env_dir and env_dir != _INIT_ENV_LIB_DIR:
        return Path(env_dir).resolve()
    return Path(LIBRARY_DIR)


def get_projects_dir() -> Path:
    if LIBRARY_PROJECTS_DIR != _INIT_PROJECTS_DIR:
        return Path(LIBRARY_PROJECTS_DIR)
    if _cfg.LIBRARY_PROJECTS_DIR != _INIT_PROJECTS_DIR:
        return Path(_cfg.LIBRARY_PROJECTS_DIR)
    lib_dir = get_library_dir()
    if lib_dir != _INIT_LIBRARY_DIR:
        return lib_dir / "projects"
    return Path(LIBRARY_PROJECTS_DIR)


def get_test_inputs_dir() -> Path:
    if LIBRARY_TEST_INPUTS_DIR != _INIT_TEST_INPUTS_DIR:
        return Path(LIBRARY_TEST_INPUTS_DIR)
    if _cfg.LIBRARY_TEST_INPUTS_DIR != _INIT_TEST_INPUTS_DIR:
        return Path(_cfg.LIBRARY_TEST_INPUTS_DIR)
    lib_dir = get_library_dir()
    if lib_dir != _INIT_LIBRARY_DIR:
        return lib_dir / "test_inputs"
    return Path(LIBRARY_TEST_INPUTS_DIR)


def get_uploads_dir() -> Path:
    if LIBRARY_UPLOADS_DIR != _INIT_UPLOADS_DIR:
        return Path(LIBRARY_UPLOADS_DIR)
    if _cfg.LIBRARY_UPLOADS_DIR != _INIT_UPLOADS_DIR:
        return Path(_cfg.LIBRARY_UPLOADS_DIR)
    lib_dir = get_library_dir()
    if lib_dir != _INIT_LIBRARY_DIR:
        return lib_dir / "uploads"
    return Path(LIBRARY_UPLOADS_DIR)


def get_index_file() -> Path:
    if LIBRARY_INDEX_FILE != _INIT_INDEX_FILE:
        return Path(LIBRARY_INDEX_FILE)
    if _cfg.LIBRARY_INDEX_FILE != _INIT_INDEX_FILE:
        return Path(_cfg.LIBRARY_INDEX_FILE)
    lib_dir = get_library_dir()
    if lib_dir != _INIT_LIBRARY_DIR:
        return lib_dir / "index.json"
    return Path(LIBRARY_INDEX_FILE)


def sanitize_slug(value: str | None, fallback: str = "default") -> str:
    raw = (value or "").strip().replace(" ", "_")
    slug = _SAFE_SLUG_RE.sub("_", raw).strip("._-")
    return slug[:64] or fallback


def ensure_library_dirs() -> None:
    lib_dir = get_library_dir()
    projects_dir = get_projects_dir()
    test_inputs_dir = get_test_inputs_dir()
    uploads_dir = get_uploads_dir()
    for d in (lib_dir, projects_dir, test_inputs_dir, uploads_dir):
        d.mkdir(parents=True, exist_ok=True)
    (projects_dir / "default").mkdir(parents=True, exist_ok=True)


def create_asset_layout(project: str, job_id: str) -> dict[str, Path]:
    ensure_library_dirs()
    slug = sanitize_slug(project, "default")
    root = get_projects_dir() / slug / job_id
    layout = {
        "root": root,
        "input": root / "input",
        "geometry": root / "geometry",
        "textures": root / "textures",
        "latents": root / "latents",
        "preview": root / "preview",
        "meta": root / "metadata.json",
    }
    for key in ("input", "geometry", "textures", "latents", "preview"):
        layout[key].mkdir(parents=True, exist_ok=True)
    return layout


def file_url(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str).resolve()
    lib_dir = get_library_dir().resolve()
    try:
        rel = p.relative_to(lib_dir)
        return "/api/library/files/" + rel.as_posix()
    except ValueError:
        pass
    if LEGACY_OUTPUTS_DIR.is_dir():
        try:
            rel = p.relative_to(LEGACY_OUTPUTS_DIR.resolve())
            return "/api/outputs/" + rel.as_posix()
        except ValueError:
            pass
    return None


def _dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def generate_thumb(source_img: Path | None, dst_thumb: Path, size: int = 384) -> Path | None:
    if source_img is None or not source_img.is_file():
        return None
    try:
        dst_thumb.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source_img) as im:
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (22, 26, 36, 255))
            comp = Image.alpha_composite(bg, im).convert("RGB")
            comp.thumbnail((size, size), Image.Resampling.LANCZOS)
            comp.save(dst_thumb, format="PNG", optimize=True)
        return dst_thumb
    except Exception:
        return None


def _crop_sheet_top_right_34(sheet_path: Path, dst_thumb: Path, size: int = 384) -> Path | None:
    if not sheet_path.is_file():
        return None
    try:
        dst_thumb.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(sheet_path) as im:
            w, h = im.size
            if w < 2 or h < 2:
                return None
            # Top-right 3/4 quadrant: [w//2:w, 0:h//2]
            quad = im.crop((w // 2, 0, w, h // 2))
            if quad.mode == "RGBA":
                bg = Image.new("RGBA", quad.size, (22, 26, 36, 255))
                quad = Image.alpha_composite(bg, quad).convert("RGB")
            elif quad.mode != "RGB":
                quad = quad.convert("RGB")
            quad = quad.resize((size, size), Image.Resampling.LANCZOS)
            quad.save(dst_thumb, format="PNG", optimize=True)
        return dst_thumb
    except Exception:
        return None


def _resolve_primary_glb(job_dir: Path, meta: dict[str, Any]) -> Path | None:
    arts = meta.get("artifacts") or {}
    kind = meta.get("kind", "")
    candidates: list[Path] = []
    if kind == "tex":
        for key, rel in (
            ("textured_normal_glb", "textures/textured_normal_4k.glb"),
            ("highpoly_textured_glb", "textures/highpoly_textured_4k.glb"),
            ("textured_glb", "textures/textured_mesh.glb"),
        ):
            if arts.get(key):
                candidates.append(Path(arts[key]))
            candidates.append(job_dir / rel)
    else:
        for key in ("detail_glb", "coarse_glb", "primary_mesh"):
            if arts.get(key):
                candidates.append(Path(arts[key]))
        candidates.extend([
            job_dir / "geometry" / "detail.glb",
            job_dir / "geometry" / "coarse.glb",
        ])
    for c in candidates:
        try:
            if c.is_file() and c.suffix.lower() == ".glb":
                return c
        except OSError:
            continue
    return None


def _invoke_blender_preview(
    mesh_path: Path,
    preview_dir: Path,
    kind: str,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        from ui import preview_renderer
    except ImportError:
        return {"ok": False, "error": "preview_renderer not available"}
    fn = getattr(preview_renderer, "render_mesh_preview", None)
    if fn is None:
        return {"ok": False, "error": "render_mesh_preview not found"}

    preview_dir.mkdir(parents=True, exist_ok=True)
    mode = "pbr" if kind == "tex" else "clay"
    sheet_name = "pbr_sheet.png" if kind == "tex" else "clay_sheet.png"
    sheet_dst = preview_dir / sheet_name
    thumb_dst = preview_dir / "thumb.png"
    blender_path = (settings or {}).get("blender_path") or None

    res = fn(
        str(mesh_path),
        sheet_path=str(sheet_dst),
        thumb_path=str(thumb_dst),
        mode=mode,
        blender_path=blender_path,
    )
    if isinstance(res, dict):
        return res
    if isinstance(res, (str, Path)):
        return {"ok": Path(res).is_file(), "thumb_path": str(res)}
    return {"ok": False}


def ensure_3d_thumbnail(
    job_dir: Path,
    meta: dict[str, Any],
    *,
    allow_blender: bool = False,
    settings: dict[str, Any] | None = None,
) -> str:
    """Resolve or build preview/thumb.png with strict priority & non-blocking defaults.

    Priority:
      1. Preserve existing viewer_snapshot.
      2. Crop 3/4 quadrant from preview/pbr_sheet.png (for kind=='tex').
      3. Crop 3/4 quadrant from preview/clay_sheet.png (for kind=='geo').
      4. Invoke CPU Cycles Blender preview renderer ONLY when allow_blender=True.
      5. Fallback to canvas_preview.png / original.* ONLY if preview/thumb.png doesn't exist.
    """
    preview_dir = job_dir / "preview"
    thumb_dst = preview_dir / "thumb.png"
    arts = dict(meta.get("artifacts") or {})
    kind = str(meta.get("kind") or "geo")

    # 1. Preserve manual viewer snapshot
    if meta.get("thumb_source") == "viewer_snapshot" and thumb_dst.is_file():
        arts["thumb"] = str(thumb_dst)
        meta["artifacts"] = arts
        return "viewer_snapshot"

    # 2. Tex PBR sheet 3/4 crop
    pbr_sheet = preview_dir / "pbr_sheet.png"
    if not pbr_sheet.is_file() and arts.get("pbr_sheet"):
        cand = Path(arts["pbr_sheet"])
        if cand.is_file():
            pbr_sheet = cand
    if kind == "tex" and pbr_sheet.is_file():
        if _crop_sheet_top_right_34(pbr_sheet, thumb_dst, size=384):
            arts["pbr_sheet"] = str(pbr_sheet)
            arts["thumb"] = str(thumb_dst)
            meta["artifacts"] = arts
            meta["thumb_source"] = "pbr_sheet_34"
            return "pbr_sheet_34"

    # 3. Geo Clay sheet 3/4 crop
    clay_sheet = preview_dir / "clay_sheet.png"
    if not clay_sheet.is_file() and arts.get("clay_sheet"):
        cand = Path(arts["clay_sheet"])
        if cand.is_file():
            clay_sheet = cand
    if kind == "geo" and clay_sheet.is_file():
        if _crop_sheet_top_right_34(clay_sheet, thumb_dst, size=384):
            arts["clay_sheet"] = str(clay_sheet)
            arts["thumb"] = str(thumb_dst)
            meta["artifacts"] = arts
            meta["thumb_source"] = "clay_sheet_34"
            return "clay_sheet_34"

    # 4. Blender CPU Cycles render (only when explicitly allowed)
    if allow_blender:
        glb_path = _resolve_primary_glb(job_dir, meta)
        if glb_path is not None:
            res = _invoke_blender_preview(glb_path, preview_dir, kind, settings=settings)
            if res.get("ok"):
                sheet_key = "pbr_sheet" if kind == "tex" else "clay_sheet"
                sheet_path = preview_dir / f"{sheet_key}.png"
                if res.get("sheet_path") and Path(res["sheet_path"]).is_file():
                    sheet_path = Path(res["sheet_path"])
                elif res.get(sheet_key) and Path(res[sheet_key]).is_file():
                    sheet_path = Path(res[sheet_key])
                if sheet_path.is_file():
                    arts[sheet_key] = str(sheet_path)
                rendered_thumb = Path(res["thumb_path"]) if res.get("thumb_path") else thumb_dst
                if not thumb_dst.is_file() and rendered_thumb.is_file() and rendered_thumb != thumb_dst:
                    shutil.copy2(rendered_thumb, thumb_dst)
                if not thumb_dst.is_file() and sheet_path.is_file():
                    _crop_sheet_top_right_34(sheet_path, thumb_dst, size=384)
                if thumb_dst.is_file():
                    arts["thumb"] = str(thumb_dst)
                    meta["artifacts"] = arts
                    meta["thumb_source"] = "blender_render"
                    return "blender_render"

    # 5. Fallback to 2D canvas/original only if thumb.png doesn't exist yet
    if not thumb_dst.is_file():
        input_orig = next((job_dir / "input").glob("original.*"), None)
        for cand in (
            arts.get("canvas_preview"),
            job_dir / "input" / "canvas_preview.png",
            arts.get("aligned_input"),
            arts.get("baked_albedo"),
            meta.get("image_path"),
            input_orig,
        ):
            if cand and Path(cand).is_file():
                if generate_thumb(Path(cand), thumb_dst):
                    arts["thumb"] = str(thumb_dst)
                    meta["artifacts"] = arts
                    meta["thumb_source"] = "canvas_fallback"
                    return "canvas_fallback"
    else:
        arts["thumb"] = str(thumb_dst)
        meta["artifacts"] = arts
        if not meta.get("thumb_source"):
            meta["thumb_source"] = "canvas_fallback"
        return str(meta["thumb_source"])

    return str(meta.get("thumb_source") or "")


def organize_job_outputs(layout: dict[str, Path], meta: dict[str, Any]) -> dict[str, Any]:
    """Ensure 3D thumbnail exists and update disk size / schema v2 fields."""
    root = layout["root"]
    ensure_3d_thumbnail(root, meta, allow_blender=False)
    meta["schema_version"] = 2
    meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["disk_size_mb"] = _dir_size_mb(root)
    return meta


def find_job_dir(job_id: str) -> Path | None:
    ensure_library_dirs()
    projects_dir = get_projects_dir()
    for meta_file in projects_dir.glob(f"*/{job_id}/metadata.json"):
        return meta_file.parent
    legacy = LEGACY_OUTPUTS_DIR / job_id
    if (legacy / "metadata.json").is_file():
        return legacy
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.005 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _read_json(path: Path) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            raise ValueError(f"Expected JSON object in {path}")
        except (PermissionError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            if attempt < 4:
                time.sleep(0.005 * (attempt + 1))
    assert last_err is not None
    raise last_err


def load_meta(job_dir: Path) -> dict[str, Any]:
    return _read_json(job_dir / "metadata.json")


def save_meta(job_dir: Path, meta: dict[str, Any]) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    meta.setdefault("schema_version", 2)
    meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    with _META_LOCK:
        _atomic_write_text(job_dir / "metadata.json", payload)


def decorate_item(meta: dict[str, Any], job_dir: Path) -> dict[str, Any]:
    out = dict(meta)
    out.setdefault("project", job_dir.parent.name if job_dir.parent != LEGACY_OUTPUTS_DIR else "default")
    out.setdefault("title", out.get("job_id", job_dir.name))
    out.setdefault("preset", "")
    out.setdefault("tags", [])
    out.setdefault("favorite", False)
    out.setdefault("rating", 0)
    out.setdefault("notes", "")
    out.setdefault("source_mesh_job_id", "")
    out.setdefault("tex_stats", {})
    out.setdefault("decode_stats", {})
    out.setdefault("disk_size_mb", _dir_size_mb(job_dir))
    out["folder_path"] = str(job_dir)

    arts = dict(out.get("artifacts") or {})
    urls: dict[str, Any] = {}
    for k, v in arts.items():
        if isinstance(v, str):
            u = file_url(v)
            if u:
                urls[k] = u
        elif isinstance(v, list):
            urls[k] = [u for x in v if isinstance(x, str) and (u := file_url(x))]

    # Direct folder discovery fallback for thumbnails/sheets/meshes/latents
    thumb_path = job_dir / "preview" / "thumb.png"
    if not thumb_path.is_file():
        thumb_path = job_dir / "canvas_preview.png"
    if thumb_path.is_file() and "thumb" not in urls:
        urls["thumb"] = file_url(str(thumb_path))

    for sheet_name in ("clay_sheet", "pbr_sheet", "macro_comparison_sheet", "inspection_sheet", "unbaked_clay_sheet"):
        sp = job_dir / "preview" / f"{sheet_name}.png"
        if sp.is_file() and sheet_name not in urls:
            urls[sheet_name] = file_url(str(sp))
    closeup_dir = job_dir / "preview" / "closeup_shots"
    if closeup_dir.is_dir():
        c_urls = [file_url(str(p)) for p in sorted(closeup_dir.glob("*.png")) if p.is_file()]
        c_urls = [u for u in c_urls if u]
        if c_urls:
            urls["closeup_shots"] = c_urls

    if "coarse_glb" not in urls and (job_dir / "geometry" / "coarse.glb").is_file():
        urls["coarse_glb"] = file_url(str(job_dir / "geometry" / "coarse.glb"))
    if "detail_glb" not in urls and (job_dir / "geometry" / "detail.glb").is_file():
        urls["detail_glb"] = file_url(str(job_dir / "geometry" / "detail.glb"))
    if "unbaked_relief_glb" not in urls and (job_dir / "geometry" / "unbaked_relief.glb").is_file():
        urls["unbaked_relief_glb"] = file_url(str(job_dir / "geometry" / "unbaked_relief.glb"))
    if "textured_glb" not in urls and (job_dir / "textures" / "textured_mesh.glb").is_file():
        urls["textured_glb"] = file_url(str(job_dir / "textures" / "textured_mesh.glb"))
    if "textured_normal_glb" not in urls and (job_dir / "textures" / "textured_normal_4k.glb").is_file():
        urls["textured_normal_glb"] = file_url(str(job_dir / "textures" / "textured_normal_4k.glb"))
    if "highpoly_textured_glb" not in urls and (job_dir / "textures" / "highpoly_textured_4k.glb").is_file():
        urls["highpoly_textured_glb"] = file_url(str(job_dir / "textures" / "highpoly_textured_4k.glb"))
    if "baked_normal" not in urls and (job_dir / "textures" / "baked_normal.png").is_file():
        urls["baked_normal"] = file_url(str(job_dir / "textures" / "baked_normal.png"))
    if "baked_ao" not in urls and (job_dir / "textures" / "baked_ao.png").is_file():
        urls["baked_ao"] = file_url(str(job_dir / "textures" / "baked_ao.png"))
    if "baked_cavity" not in urls and (job_dir / "textures" / "baked_cavity.png").is_file():
        urls["baked_cavity"] = file_url(str(job_dir / "textures" / "baked_cavity.png"))
    if "baked_orm" not in urls and (job_dir / "textures" / "baked_orm.png").is_file():
        urls["baked_orm"] = file_url(str(job_dir / "textures" / "baked_orm.png"))
    if "albedo_sheet_supertex" not in urls and (job_dir / "textures" / "albedo_sheet_supertex.png").is_file():
        urls["albedo_sheet_supertex"] = file_url(str(job_dir / "textures" / "albedo_sheet_supertex.png"))

    if out.get("image_path") and "input_image" not in urls:
        u = file_url(out["image_path"])
        if u:
            urls["input_image"] = u
    if "input_image" not in urls:
        orig_in = next((job_dir / "input").glob("original.*"), None)
        if orig_in and orig_in.is_file():
            u = file_url(str(orig_in))
            if u:
                urls["input_image"] = u

    if not out.get("thumb_source"):
        if (job_dir / "preview" / "thumb.png").is_file():
            out["thumb_source"] = "canvas_fallback"
        else:
            out["thumb_source"] = ""

    out["urls"] = urls
    out["has_coarse_latents"] = (
        (job_dir / "latents" / "coarse_latents.pt").is_file() and (job_dir / "latents" / "key_pcd.pt").is_file()
    ) or (
        (job_dir / "coarse_latents.pt").is_file() and (job_dir / "key_pcd.pt").is_file()
    )
    out["has_detail_latents"] = (
        (job_dir / "latents" / "detail_latents.pt").is_file() and (job_dir / "latents" / "key_pcd.pt").is_file()
    ) or (
        (job_dir / "detail_latents.pt").is_file() and (job_dir / "key_pcd.pt").is_file()
    )
    out["has_sheets"] = (
        (job_dir / "textures" / "albedo_sheet.png").is_file() and (job_dir / "textures" / "material_sheet.png").is_file()
    ) or (
        (job_dir / "albedo_sheet.png").is_file() and (job_dir / "material_sheet.png").is_file()
    )
    uv_prep = arts.get("uv_prepared_glb")
    passes_npz = arts.get("rendered_passes") or arts.get("rendered_passes_npz")
    out["has_tex_cache"] = (
        ((job_dir / "textures" / "uv_prepared.glb").is_file() or (bool(uv_prep) and Path(uv_prep).is_file()))
        and ((job_dir / "latents" / "rendered_passes.npz").is_file() or (bool(passes_npz) and Path(passes_npz).is_file()))
    )
    return out


def resolve_subdir_file(job_dir: Path, subdir: str, filename: str) -> Path | None:
    p1 = job_dir / subdir / filename
    if p1.is_file():
        return p1
    p2 = job_dir / filename
    if p2.is_file():
        return p2
    return None


def migrate_legacy_outputs() -> int:
    """Move any legacy flat outputs/<job_id> into library/projects/default/<job_id>."""
    ensure_library_dirs()
    if not LEGACY_OUTPUTS_DIR.is_dir():
        return 0
    projects_dir = get_projects_dir()
    moved = 0
    for meta_file in list(LEGACY_OUTPUTS_DIR.glob("*/metadata.json")):
        src = meta_file.parent
        dst = projects_dir / "default" / src.name
        if dst.exists():
            continue
        try:
            shutil.move(str(src), str(dst))
            meta = load_meta(dst)
            meta["project"] = "default"
            meta["schema_version"] = 2
            save_meta(dst, meta)
            moved += 1
        except Exception:
            pass
    return moved


def list_projects() -> list[dict[str, Any]]:
    ensure_library_dirs()
    projects_dir = get_projects_dir()
    projects: dict[str, dict[str, Any]] = {}
    for pdir in sorted(projects_dir.iterdir()):
        if not pdir.is_dir():
            continue
        count = sum(1 for _ in pdir.glob("*/metadata.json"))
        projects[pdir.name] = {
            "slug": pdir.name,
            "count": count,
            "size_mb": _dir_size_mb(pdir),
            "path": str(pdir),
        }
    return list(projects.values())


def create_project(name: str) -> dict[str, Any]:
    ensure_library_dirs()
    slug = sanitize_slug(name, "project")
    pdir = get_projects_dir() / slug
    pdir.mkdir(parents=True, exist_ok=True)
    rebuild_index()
    return {"slug": slug, "count": 0, "size_mb": 0.0, "path": str(pdir)}


def list_all_items() -> list[dict[str, Any]]:
    ensure_library_dirs()
    projects_dir = get_projects_dir()
    items = []
    for meta_file in projects_dir.glob("*/*/metadata.json"):
        try:
            meta = load_meta(meta_file.parent)
            items.append(decorate_item(meta, meta_file.parent))
        except Exception:
            continue
    items.sort(key=lambda x: (x.get("created_at", ""), x.get("job_id", "")), reverse=True)
    return items


# ==================== UNIFIED MODEL LINEAGE & GROUPING ====================

def infer_job_lineage(job: dict[str, Any], all_jobs_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Resolve parent_job_id and stage_role for a job."""
    job_id = str(job.get("job_id") or "")
    kind = str(job.get("kind") or "geo")
    mode = str(job.get("mode") or "full")

    parent_job_id: str | None = None
    for candidate in (
        job.get("source_job_id"),
        (job.get("params") or {}).get("source_job_id"),
        job.get("source_mesh_job_id"),
        (job.get("params") or {}).get("source_mesh_job_id"),
    ):
        cand_str = str(candidate or "").strip()
        if cand_str and cand_str != job_id:
            parent_job_id = cand_str
            break

    if not parent_job_id and kind == "tex" and job.get("mesh_path"):
        parts = [p for p in re.split(r"[\\/]+", str(job["mesh_path"])) if p]
        for seg in parts:
            if seg != job_id and seg in all_jobs_by_id:
                parent_job_id = seg
                break
        if not parent_job_id:
            for seg in parts:
                if seg != job_id and _JOB_ID_SEGMENT_RE.match(seg):
                    parent_job_id = seg
                    break

    if kind == "tex":
        stage_role = "rebake_def" if mode == "rebake_def" else "textured"
    else:
        if mode == "coarse_only":
            stage_role = "coarse"
        elif mode == "redecode":
            stage_role = "redecode"
        else:
            stage_role = "detail"

    return {
        "parent_job_id": parent_job_id,
        "stage_role": stage_role,
    }


def _original_image_sha256(job: dict[str, Any]) -> str:
    folder_str = job.get("folder_path")
    candidates: list[Path] = []
    if folder_str:
        inp_dir = Path(folder_str) / "input"
        if inp_dir.is_dir():
            for p in sorted(inp_dir.glob("original.*")):
                if p.is_file():
                    candidates.append(p)
    img_path = job.get("image_path")
    if img_path:
        p = Path(img_path)
        if p.is_file() and p.name.startswith("original"):
            candidates.append(p)
    for cand in candidates:
        try:
            h = hashlib.sha256()
            with cand.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()
        except OSError:
            continue
    return ""


def _resolve_slot_mesh(
    job: dict[str, Any],
    url_key: str,
    rel_candidates: tuple[str, ...],
) -> tuple[str | None, Path | None]:
    folder_str = job.get("folder_path")
    job_dir = Path(folder_str) if folder_str else None
    urls = job.get("urls") or {}
    arts = job.get("artifacts") or {}

    # Check artifact path first
    art_val = arts.get(url_key)
    if isinstance(art_val, str) and art_val:
        p = Path(art_val)
        if p.is_file():
            return urls.get(url_key) or file_url(str(p)), p

    # Check direct relative candidates in job_dir
    if job_dir is not None:
        for rel in rel_candidates:
            p = job_dir / rel
            if p.is_file():
                return urls.get(url_key) or file_url(str(p)), p

    return None, None


def _build_slot_payload(
    job: dict[str, Any],
    *,
    slot_name: str,
    mesh_url: str,
) -> dict[str, Any]:
    ms = job.get("mesh_stats") or {}
    if slot_name == "coarse":
        stats_block = ms.get("coarse") or ms.get("detail") or {}
    elif slot_name == "textured":
        stats_block = ms.get("textured") or ms.get("detail") or {}
    else:
        stats_block = ms.get("detail") or ms.get("coarse") or {}
    params_dict = job.get("params") or {}
    tex_engine = str(params_dict.get("tex_engine") or "kandinsky").lower()
    is_supertex = bool(
        tex_engine == "kandinsky"
        and (
            params_dict.get("supertex_upscale_4x")
            or params_dict.get("supertex_hybrid_bake")
            or params_dict.get("bottom_cure")
            or params_dict.get("source_color_match")
            or float(params_dict.get("white_rim_px") or 0.0) > 0.0
        )
    )
    return {
        "job_id": job["job_id"],
        "url": mesh_url,
        "faces": int(stats_block.get("faces") or 0),
        "vertices": int(stats_block.get("vertices") or 0),
        "preset": job.get("preset", ""),
        "mode": job.get("mode", ""),
        "stage_role": job.get("stage_role", ""),
        "tex_engine": "ultratex" if tex_engine == "ultratex" else ("supertex" if is_supertex else "kandinsky"),
        "has_ao": bool((job.get("urls") or {}).get("baked_ao")),
        "title": job.get("title", job["job_id"]),
        "thumb_url": (job.get("urls") or {}).get("thumb"),
        "thumb_source": job.get("thumb_source", ""),
        "created_at": job.get("created_at", ""),
        "timings": job.get("timings", {}),
        "params": params_dict,
        "mesh_stats": ms,
        "tex_stats": job.get("tex_stats", {}),
    }


def _clean_model_title(cover_job: dict[str, Any], project: str) -> str:
    raw_title = str(cover_job.get("title") or "").strip()
    if raw_title:
        cleaned = re.split(r"\s+[—-]\s+|\s+\[", raw_title, maxsplit=1)[0].strip()
        if cleaned and not cleaned.startswith(("geo_", "tex_", "Tex ")):
            return cleaned
    if project and project != "default":
        return project.replace("_", " ").title()
    return raw_title or cover_job.get("job_id", "Model")


def _max_faces_for_versions(versions: list[dict[str, Any]]) -> int:
    best = 0
    for v in versions:
        ms = v.get("mesh_stats") or {}
        for k in ("detail", "textured", "coarse"):
            f = int((ms.get(k) or {}).get("faces") or 0)
            if f > best:
                best = f
    return best


def _build_unified_model(
    project: str,
    versions_raw: list[dict[str, Any]],
    group_key: str,
) -> dict[str, Any]:
    versions = sorted(
        versions_raw,
        key=lambda v: (v.get("created_at", ""), v.get("job_id", "")),
        reverse=True,
    )
    by_id = {v["job_id"]: v for v in versions}
    done_versions = [v for v in versions if v.get("status") == "done"]

    slots: dict[str, dict[str, Any] | None] = {
        "coarse": None,
        "detail": None,
        "redecode": None,
        "textured": None,
    }

    # 1. slots.coarse: dedicated coarse_only first, else coarse sub-slot from full/detail_from_coarse*
    for v in done_versions:
        if v.get("kind") == "geo" and v.get("mode") == "coarse_only":
            m_url, _ = _resolve_slot_mesh(v, "coarse_glb", ("geometry/coarse.glb", "coarse.glb"))
            if m_url:
                slots["coarse"] = _build_slot_payload(v, slot_name="coarse", mesh_url=m_url)
                break
    if slots["coarse"] is None:
        for v in done_versions:
            if v.get("kind") == "geo" and v.get("mode") in ("full", "detail_from_coarse", "detail_from_coarse_latents"):
                m_url, _ = _resolve_slot_mesh(v, "coarse_glb", ("geometry/coarse.glb", "coarse.glb"))
                if m_url:
                    slots["coarse"] = _build_slot_payload(v, slot_name="coarse", mesh_url=m_url)
                    break

    # 2. slots.detail: highest-poly done full / detail_from_coarse* (tie-break: newest)
    best_detail: tuple[int, int, dict[str, Any], str] | None = None
    for idx_v, v in enumerate(done_versions):
        if v.get("kind") == "geo" and v.get("mode") in ("full", "detail_from_coarse", "detail_from_coarse_latents"):
            m_url, _ = _resolve_slot_mesh(
                v, "detail_glb", ("geometry/detail.glb", "detail.glb"),
            )
            if not m_url:
                m_url, _ = _resolve_slot_mesh(v, "primary_mesh", ())
            if m_url:
                fc = int(((v.get("mesh_stats") or {}).get("detail") or {}).get("faces") or 0)
                cand = (fc, -idx_v, v, m_url)
                if best_detail is None or (cand[0], cand[1]) > (best_detail[0], best_detail[1]):
                    best_detail = cand
    if best_detail is not None:
        _, _, det_v, det_url = best_detail
        slots["detail"] = _build_slot_payload(det_v, slot_name="detail", mesh_url=det_url)

    # 3. slots.redecode: newest done redecode with detail.glb (or primary_mesh)
    for v in done_versions:
        if v.get("kind") == "geo" and v.get("mode") == "redecode":
            m_url, _ = _resolve_slot_mesh(
                v, "detail_glb", ("geometry/detail.glb", "detail.glb"),
            )
            if not m_url:
                m_url, _ = _resolve_slot_mesh(v, "primary_mesh", ())
            if m_url:
                slots["redecode"] = _build_slot_payload(v, slot_name="redecode", mesh_url=m_url)
                break

    # 4. slots.textured: newest done tex with textured_mesh.glb (+ optional pbr_variants & tex_engines)
    pbr_variants: dict[str, dict[str, Any]] = {}
    tex_engines: dict[str, dict[str, Any]] = {}
    for v in done_versions:
        if v.get("kind") == "tex":
            m_url, _ = _resolve_slot_mesh(
                v, "textured_glb", ("textures/textured_mesh.glb", "textured_mesh.glb"),
            )
            if not m_url:
                continue
            cand_slot = _build_slot_payload(v, slot_name="textured", mesh_url=m_url)
            eng_key = str(cand_slot.get("tex_engine") or "kandinsky")

            norm_url, norm_p = _resolve_slot_mesh(
                v, "textured_normal_glb", ("textures/textured_normal_4k.glb", "textured_normal_4k.glb"),
            )
            hp_url, hp_p = _resolve_slot_mesh(
                v, "highpoly_textured_glb", ("textures/highpoly_textured_4k.glb", "highpoly_textured_4k.glb"),
            )
            if eng_key not in tex_engines:
                eng_variants: dict[str, dict[str, Any]] = {
                    "standard": {**cand_slot, "variant": "standard"},
                }
                if norm_url:
                    eng_variants["normal_4k"] = {
                        **cand_slot,
                        "url": norm_url,
                        "variant": "normal_4k",
                        "size_mb": round(norm_p.stat().st_size / (1024 * 1024), 2) if norm_p and norm_p.is_file() else 0,
                    }
                if hp_url:
                    hp_fc = int((v.get("highpoly_pbr_stats") or {}).get("high_faces") or (slots.get("detail") or {}).get("faces") or 0)
                    eng_variants["highpoly_4k"] = {
                        **cand_slot,
                        "url": hp_url,
                        "variant": "highpoly_4k",
                        "faces": hp_fc or cand_slot.get("faces", 0),
                        "size_mb": round(hp_p.stat().st_size / (1024 * 1024), 2) if hp_p and hp_p.is_file() else 0,
                    }
                pref = eng_variants.get("normal_4k") or eng_variants["standard"]
                tex_engines[eng_key] = {**pref, "variants": eng_variants}

            if slots["textured"] is None:
                slots["textured"] = cand_slot
                pbr_variants["standard"] = cand_slot
                if norm_url:
                    norm_slot = dict(cand_slot)
                    norm_slot["url"] = norm_url
                    norm_slot["variant"] = "normal_4k"
                    norm_slot["size_mb"] = round(norm_p.stat().st_size / (1024 * 1024), 2) if norm_p and norm_p.is_file() else 0
                    pbr_variants["normal_4k"] = norm_slot
                if hp_url:
                    hp_slot = dict(cand_slot)
                    hp_slot["url"] = hp_url
                    hp_slot["variant"] = "highpoly_4k"
                    hp_faces = int((v.get("highpoly_pbr_stats") or {}).get("high_faces") or (slots.get("detail") or {}).get("faces") or 0)
                    if hp_faces:
                        hp_slot["faces"] = hp_faces
                    hp_slot["size_mb"] = round(hp_p.stat().st_size / (1024 * 1024), 2) if hp_p and hp_p.is_file() else 0
                    pbr_variants["highpoly_4k"] = hp_slot

    # Cover priority: textured > redecode > detail > coarse > newest version
    cover_job_id = versions[0]["job_id"]
    for slot_key in ("textured", "redecode", "detail", "coarse"):
        slot = slots.get(slot_key)
        if slot and slot.get("job_id"):
            cover_job_id = slot["job_id"]
            break

    cover_job = by_id.get(cover_job_id, versions[0])
    cover_urls = cover_job.get("urls") or {}
    thumb_url = cover_urls.get("thumb") or cover_urls.get("input_image")
    thumb_source = cover_job.get("thumb_source") or ""

    reference_url = None
    for v in reversed(versions):
        u = (v.get("urls") or {}).get("input_image") or (v.get("urls") or {}).get("canvas_preview")
        if u:
            reference_url = u
            break

    tags_union = sorted({str(t).strip() for v in versions for t in (v.get("tags") or []) if str(t).strip()})
    short_hash = hashlib.sha1(f"{project}:{group_key}".encode("utf-8")).hexdigest()[:8]
    model_id = f"{project}__{short_hash}"

    created_vals = [str(v.get("created_at") or "") for v in versions if v.get("created_at")]
    updated_vals = [str(v.get("updated_at") or v.get("created_at") or "") for v in versions if (v.get("updated_at") or v.get("created_at"))]

    return {
        "model_id": model_id,
        "project": project,
        "title": _clean_model_title(cover_job, project),
        "cover_job_id": cover_job_id,
        "thumb_url": thumb_url,
        "thumb_source": thumb_source,
        "reference_url": reference_url,
        "version_count": len(versions),
        "total_size_mb": round(sum(float(v.get("disk_size_mb") or 0) for v in versions), 2),
        "favorite": any(bool(v.get("favorite")) for v in versions),
        "rating": max((int(v.get("rating") or 0) for v in versions), default=0),
        "tags": tags_union,
        "created_at": min(created_vals) if created_vals else "",
        "updated_at": max(updated_vals) if updated_vals else "",
        "slots": slots,
        "pbr_variants": pbr_variants,
        "tex_engines": tex_engines,
        "versions": versions,
    }


def _group_all_unified_models() -> list[dict[str, Any]]:
    items = list_all_items()
    if not items:
        return []

    by_id = {it["job_id"]: it for it in items}
    for it in items:
        lin = infer_job_lineage(it, by_id)
        it["parent_job_id"] = lin["parent_job_id"]
        it["stage_role"] = lin["stage_role"]

    # Partition by project first (Union-Find stays within each project)
    by_project: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        proj = str(it.get("project") or "default")
        by_project.setdefault(proj, []).append(it)

    models: list[dict[str, Any]] = []
    for project, proj_items in by_project.items():
        parent_map = {it["job_id"]: it["job_id"] for it in proj_items}
        proj_ids = set(parent_map.keys())

        def find(x: str) -> str:
            while parent_map[x] != x:
                parent_map[x] = parent_map[parent_map[x]]
                x = parent_map[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent_map[rb] = ra

        # 1. Connect via lineage (job -> parent_job_id within same project)
        for it in proj_items:
            jid = it["job_id"]
            pid = it.get("parent_job_id")
            if pid and pid in proj_ids and pid != jid:
                union(jid, pid)

        # 2. Connect via shared asset_group_id
        by_group_id: dict[str, str] = {}
        for it in proj_items:
            gid = str(it.get("asset_group_id") or "").strip()
            if gid:
                if gid in by_group_id:
                    union(it["job_id"], by_group_id[gid])
                else:
                    by_group_id[gid] = it["job_id"]

        # 3. Connect via shared input/original.* SHA-256 hash
        hashes: dict[str, str] = {}
        by_hash: dict[str, str] = {}
        for it in proj_items:
            h = _original_image_sha256(it)
            hashes[it["job_id"]] = h
            if h:
                if h in by_hash:
                    union(it["job_id"], by_hash[h])
                else:
                    by_hash[h] = it["job_id"]

        # Collect components
        components: dict[str, list[dict[str, Any]]] = {}
        for it in proj_items:
            root = find(it["job_id"])
            components.setdefault(root, []).append(it)

        for comp_items in components.values():
            # Deterministic stable group_key independent of newly added child runs
            comp_hashes = sorted({hashes.get(v["job_id"], "") for v in comp_items if hashes.get(v["job_id"], "")})
            comp_agids = sorted({str(v.get("asset_group_id") or "").strip() for v in comp_items if str(v.get("asset_group_id") or "").strip()})
            if comp_agids:
                gkey = f"ag:{comp_agids[0]}"
            elif comp_hashes:
                gkey = f"sha:{comp_hashes[0]}"
            else:
                # Oldest root job_id in component
                oldest = min(comp_items, key=lambda v: (v.get("created_at", ""), v.get("job_id", "")))
                gkey = f"root:{oldest['job_id']}"
            models.append(_build_unified_model(project, comp_items, gkey))

    return models


def list_unified_models(
    *,
    project: str = "",
    search: str = "",
    q: str = "",
    kind: str = "",
    preset: str = "",
    favorites_only: bool = False,
    favorite_only: bool = False,
    min_rating: int = 0,
    sort: str = "newest",
) -> list[dict[str, Any]]:
    models = _group_all_unified_models()
    q_low = (search or q or "").strip().lower()
    fav_only = bool(favorites_only or favorite_only)

    filtered: list[dict[str, Any]] = []
    for m in models:
        if project and project != "__all__" and m.get("project") != project:
            continue
        if fav_only and not m.get("favorite"):
            continue
        if min_rating and int(m.get("rating") or 0) < min_rating:
            continue
        versions = m.get("versions") or []
        if kind and not any(v.get("kind") == kind for v in versions):
            continue
        if preset and not any(v.get("preset") == preset for v in versions):
            continue
        if q_low:
            parts = [
                str(m.get("model_id", "")),
                str(m.get("title", "")),
                str(m.get("project", "")),
                " ".join(m.get("tags") or []),
            ]
            for v in versions:
                parts.extend([
                    str(v.get("job_id", "")),
                    str(v.get("title", "")),
                    str(v.get("preset", "")),
                    str(v.get("notes", "")),
                    " ".join(v.get("tags") or []),
                ])
            if q_low not in " ".join(parts).lower():
                continue
        filtered.append(m)

    if sort == "oldest":
        filtered.sort(key=lambda m: (m.get("created_at", ""), m.get("model_id", "")))
    elif sort == "rating":
        filtered.sort(key=lambda m: (int(m.get("rating") or 0), m.get("updated_at", "")), reverse=True)
    elif sort == "faces":
        filtered.sort(key=lambda m: (_max_faces_for_versions(m.get("versions") or []), m.get("updated_at", "")), reverse=True)
    elif sort == "duration":
        def _min_dur(m):
            durs = [float((v.get("timings") or {}).get("total") or 0.0) for v in (m.get("versions") or [])]
            return min(durs) if durs else 0.0
        filtered.sort(key=_min_dur)
    else:
        filtered.sort(key=lambda m: (m.get("updated_at", ""), m.get("created_at", ""), m.get("model_id", "")), reverse=True)

    return filtered


def find_unified_model(model_id: str) -> dict[str, Any] | None:
    for m in _group_all_unified_models():
        if m.get("model_id") == model_id:
            return m
    return None


def find_unified_model_for_job(job_id: str) -> dict[str, Any] | None:
    for m in _group_all_unified_models():
        if any(v.get("job_id") == job_id for v in (m.get("versions") or [])):
            return m
    return None


def filter_items(
    *,
    project: str = "",
    q: str = "",
    kind: str = "",
    preset: str = "",
    favorite_only: bool = False,
    min_rating: int = 0,
    sort: str = "newest",
) -> list[dict[str, Any]]:
    items = list_all_items()
    by_id = {it["job_id"]: it for it in items}
    for it in items:
        lin = infer_job_lineage(it, by_id)
        it["parent_job_id"] = lin["parent_job_id"]
        it["stage_role"] = lin["stage_role"]

    q_low = (q or "").strip().lower()
    out = []
    for it in items:
        if project and project != "__all__" and it.get("project") != project:
            continue
        if kind and it.get("kind") != kind:
            continue
        if preset and it.get("preset") != preset:
            continue
        if favorite_only and not it.get("favorite"):
            continue
        if min_rating and int(it.get("rating") or 0) < min_rating:
            continue
        if q_low:
            hay = " ".join([
                str(it.get("job_id", "")),
                str(it.get("title", "")),
                str(it.get("project", "")),
                str(it.get("preset", "")),
                str(it.get("notes", "")),
                " ".join(it.get("tags") or []),
            ]).lower()
            if q_low not in hay:
                continue
        out.append(it)

    if sort == "oldest":
        out.sort(key=lambda x: x.get("created_at", ""))
    elif sort == "rating":
        out.sort(key=lambda x: (int(x.get("rating") or 0), x.get("created_at", "")), reverse=True)
    elif sort == "faces":
        def _faces(x):
            ms = x.get("mesh_stats") or {}
            return int((ms.get("detail") or ms.get("textured") or ms.get("coarse") or {}).get("faces") or 0)
        out.sort(key=_faces, reverse=True)
    elif sort == "duration":
        out.sort(key=lambda x: float((x.get("timings") or {}).get("total") or 0.0))
    else:
        out.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return out


def rebuild_index(*, backfill_thumbs: bool = True) -> dict[str, Any]:
    with _LOCK:
        ensure_library_dirs()
        projects_dir = get_projects_dir()
        if backfill_thumbs:
            for meta_file in projects_dir.glob("*/*/metadata.json"):
                try:
                    job_dir = meta_file.parent
                    meta = load_meta(job_dir)
                    cur_src = str(meta.get("thumb_source") or "")
                    if cur_src in ("", "canvas_fallback") or not (job_dir / "preview" / "thumb.png").is_file():
                        prev_thumb = (meta.get("artifacts") or {}).get("thumb")
                        new_src = ensure_3d_thumbnail(job_dir, meta, allow_blender=False)
                        new_thumb = (meta.get("artifacts") or {}).get("thumb")
                        if new_src != cur_src or new_thumb != prev_thumb:
                            try:
                                save_meta(job_dir, meta)
                            except OSError:
                                pass
                except Exception:
                    continue

        items = list_all_items()
        projects = list_projects()
        index = {
            "schema_version": 2,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "root": str(get_library_dir()),
            "total_items": len(items),
            "total_size_mb": round(sum(float(i.get("disk_size_mb") or 0) for i in items), 2),
            "projects": projects,
            "items": [
                {
                    "job_id": i["job_id"],
                    "title": i.get("title", i["job_id"]),
                    "project": i.get("project", "default"),
                    "kind": i.get("kind"),
                    "mode": i.get("mode"),
                    "status": i.get("status"),
                    "preset": i.get("preset", ""),
                    "thumb_source": i.get("thumb_source", ""),
                    "tags": i.get("tags", []),
                    "favorite": bool(i.get("favorite")),
                    "rating": int(i.get("rating") or 0),
                    "created_at": i.get("created_at", ""),
                    "disk_size_mb": i.get("disk_size_mb", 0),
                }
                for i in items
            ],
        }
        try:
            _atomic_write_text(
                get_index_file(),
                json.dumps(index, indent=2, ensure_ascii=False) + "\n",
            )
        except OSError:
            pass
        return index


def _normalize_tags(raw: Any) -> list[str]:
    if isinstance(raw, str):
        tags = [t.strip() for t in raw.split(",") if t.strip()]
    elif isinstance(raw, list):
        tags = [str(t).strip() for t in raw if str(t).strip()]
    else:
        tags = []
    return sorted(set(tags))[:20]


def update_item_meta(job_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    job_dir = find_job_dir(job_id)
    if not job_dir:
        return None
    meta = load_meta(job_dir)
    if "title" in updates:
        meta["title"] = str(updates["title"]).strip()[:120] or job_id
    if "tags" in updates:
        meta["tags"] = _normalize_tags(updates["tags"])
    if "favorite" in updates:
        meta["favorite"] = bool(updates["favorite"])
    if "rating" in updates:
        meta["rating"] = max(0, min(5, int(updates["rating"] or 0)))
    if "notes" in updates:
        meta["notes"] = str(updates["notes"])[:2000]
    if "asset_group_id" in updates:
        meta["asset_group_id"] = str(updates["asset_group_id"] or "").strip()[:80]
    if "project" in updates and updates["project"]:
        new_slug = sanitize_slug(str(updates["project"]), "default")
        old_slug = job_dir.parent.name
        if new_slug != old_slug:
            dst_dir = get_projects_dir() / new_slug / job_id
            dst_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(job_dir), str(dst_dir))
            old_prefix = str(job_dir)
            new_prefix = str(dst_dir)
            meta_str = json.dumps(meta, ensure_ascii=False).replace(
                json.dumps(old_prefix)[1:-1], json.dumps(new_prefix)[1:-1]
            )
            meta = json.loads(meta_str)
            meta["project"] = new_slug
            job_dir = dst_dir
    save_meta(job_dir, meta)
    rebuild_index(backfill_thumbs=False)
    return decorate_item(meta, job_dir)


# Backward-compatible alias
update_item_metadata = update_item_meta


def update_model_meta(model_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    """Update model-level favorite, rating, tags (and optional notes) across versions in group."""
    model = find_unified_model(model_id)
    if not model:
        return None
    versions = model.get("versions") or []
    for v in versions:
        job_dir = find_job_dir(v["job_id"])
        if not job_dir:
            continue
        meta = load_meta(job_dir)
        if "favorite" in updates:
            meta["favorite"] = bool(updates["favorite"])
        if "rating" in updates:
            meta["rating"] = max(0, min(5, int(updates["rating"] or 0)))
        if "tags" in updates:
            meta["tags"] = _normalize_tags(updates["tags"])
        if "notes" in updates:
            meta["notes"] = str(updates["notes"])[:2000]
        save_meta(job_dir, meta)
    rebuild_index(backfill_thumbs=False)
    if versions:
        return find_unified_model_for_job(versions[0]["job_id"]) or find_unified_model(model_id)
    return find_unified_model(model_id)


def save_viewer_thumbnail(job_id: str, image_bytes: bytes, *, max_size: int = 512) -> dict[str, Any] | None:
    """Validate uploaded PNG/JPEG snapshot with PIL, save 512x512 max thumb, mark viewer_snapshot."""
    job_dir = find_job_dir(job_id)
    if not job_dir:
        return None
    with Image.open(io.BytesIO(image_bytes)) as im:
        im.load()
        if im.mode == "RGBA":
            bg = Image.new("RGBA", im.size, (17, 21, 32, 255))
            out_im = Image.alpha_composite(bg, im).convert("RGB")
        elif im.mode != "RGB":
            out_im = im.convert("RGB")
        else:
            out_im = im.copy()
        out_im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        thumb_dst = job_dir / "preview" / "thumb.png"
        thumb_dst.parent.mkdir(parents=True, exist_ok=True)
        out_im.save(thumb_dst, format="PNG", optimize=True)

    meta = load_meta(job_dir)
    arts = dict(meta.get("artifacts") or {})
    arts["thumb"] = str(thumb_dst)
    meta["artifacts"] = arts
    meta["thumb_source"] = "viewer_snapshot"
    save_meta(job_dir, meta)
    rebuild_index(backfill_thumbs=False)
    return decorate_item(meta, job_dir)


def delete_item(job_id: str) -> bool:
    job_dir = find_job_dir(job_id)
    if not job_dir:
        return False
    shutil.rmtree(job_dir)
    rebuild_index(backfill_thumbs=False)
    return True


def build_item_zip(job_id: str, dst_zip: Path, *, include_latents: bool = False) -> Path | None:
    job_dir = find_job_dir(job_id)
    if not job_dir:
        return None
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in job_dir.rglob("*"):
            if not f.is_file():
                continue
            rel = f.relative_to(job_dir)
            if not include_latents and (rel.parts[0] == "latents" or f.suffix == ".pt"):
                continue
            zf.write(f, arcname=str(Path(job_id) / rel))
    return dst_zip


def list_test_inputs() -> list[dict[str, Any]]:
    ensure_library_dirs()
    test_inputs_dir = get_test_inputs_dir()
    results = []
    if not test_inputs_dir.is_dir():
        return results
    for folder in sorted(test_inputs_dir.iterdir()):
        if not folder.is_dir():
            continue
        info_file = folder / "info.json"
        info: dict[str, Any] = {"slug": folder.name, "title": folder.name, "description": "", "recommended_presets": []}
        if info_file.is_file():
            try:
                info.update(json.loads(info_file.read_text(encoding="utf-8")))
            except Exception:
                pass
        files = []
        for img in sorted(folder.glob("*")):
            if img.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                files.append({
                    "name": img.name,
                    "path": str(img),
                    "url": file_url(str(img)),
                    "role": "hero" if "hero" in img.stem.lower() else ("turnaround" if "turnaround" in img.stem.lower() else "extra"),
                })
        hero = next((f for f in files if f["role"] == "hero"), files[0] if files else None)
        turnaround = next((f for f in files if f["role"] == "turnaround"), None)
        info["files"] = files
        info["hero"] = hero
        info["turnaround"] = turnaround
        results.append(info)
    return results
