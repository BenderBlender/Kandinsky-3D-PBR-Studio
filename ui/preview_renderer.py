"""Headless Blender 4.1.1 CPU Cycles 3D preview sheet & thumbnail renderer.

Renders a 4-view contact sheet (Front, 3/4, Side, Back) and a 384x384 3/4 thumbnail
for `.glb`/`.gltf`/`.obj`/`.ply`/`.stl` meshes using Cycles on CPU (0 VRAM) so it
never contends with the warm GPU inference worker. All temporary files are pinned
to workspace `.tmp`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = WORKSPACE_ROOT / "Kandinsky3D"
TMP_DIR = WORKSPACE_ROOT / ".tmp"
DEFAULT_BUNDLED_BLENDER = REPO_ROOT / ".local/blender/blender-4.1.1-windows-x64/blender.exe"

_BLENDER_SCRIPT = r"""
import math
import os
import sys
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
mesh_path = argv[0]
out_dir = argv[1]
mode = argv[2]
tile_size = int(argv[3])
samples = int(argv[4])
temp_dir = argv[5]

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.context.preferences.filepaths.temporary_directory = temp_dir
except Exception:
    pass

ext = os.path.splitext(mesh_path)[1].lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=mesh_path)
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=mesh_path)
elif ext == ".ply":
    bpy.ops.wm.ply_import(filepath=mesh_path)
elif ext == ".stl":
    bpy.ops.wm.stl_import(filepath=mesh_path)
else:
    raise RuntimeError(f"Unsupported mesh extension for Blender preview: {ext}")

objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not objs:
    raise RuntimeError("No mesh objects found in scene")

bpy.context.view_layer.update()
corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
lo = Vector([min(c[i] for c in corners) for i in range(3)])
hi = Vector([max(c[i] for c in corners) for i in range(3)])
center = (lo + hi) * 0.5
size = max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-6)
scale = 1.6 / size

clay_mat = None
if mode == "clay":
    clay_mat = bpy.data.materials.new("K3DClay")
    clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.72, 0.75, 0.80, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.42
        bsdf.inputs["Metallic"].default_value = 0.08

for o in objs:
    o.location -= center
    o.scale *= scale
    if mode == "clay" and clay_mat is not None:
        o.data.materials.clear()
        o.data.materials.append(clay_mat)
    elif len(o.data.materials) == 0:
        fallback_mat = bpy.data.materials.new("K3DDefault")
        fallback_mat.use_nodes = True
        bsdf = fallback_mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.72, 0.75, 0.80, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.45
        o.data.materials.append(fallback_mat)

    n_poly = len(o.data.polygons)
    if n_poly > 0:
        try:
            o.data.polygons.foreach_set("use_smooth", [True] * n_poly)
        except Exception:
            for p in o.data.polygons:
                p.use_smooth = True

bpy.context.view_layer.update()
corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
lo = Vector([min(c[i] for c in corners) for i in range(3)])
hi = Vector([max(c[i] for c in corners) for i in range(3)])
c2 = (lo + hi) * 0.5
for o in objs:
    o.location -= c2

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.use_denoising = False
scene.render.resolution_x = tile_size
scene.render.resolution_y = tile_size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

scene.world = bpy.data.worlds.new("K3DPreviewWorld")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.09, 0.11, 0.15, 1.0)
    bg.inputs["Strength"].default_value = 0.9

for name, loc, energy, color in [
    ("Key", (3.2, -3.5, 3.0), 420.0, (1.0, 0.97, 0.92)),
    ("Fill", (-3.5, -2.0, 1.5), 140.0, (0.72, 0.85, 1.0)),
    ("Rim", (0.5, 3.8, 2.8), 260.0, (0.65, 0.88, 1.0)),
]:
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = energy
    ld.color = color
    ld.size = 2.6
    lo_obj = bpy.data.objects.new(name, ld)
    lo_obj.location = Vector(loc)
    lo_obj.rotation_euler = (-lo_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lo_obj)

cam_d = bpy.data.cameras.new("K3DCam")
cam_d.lens = 50.0
cam = bpy.data.objects.new("K3DCam", cam_d)
scene.collection.objects.link(cam)
scene.camera = cam

os.makedirs(out_dir, exist_ok=True)
# 0: Front (top-left), 1: 3/4 (top-right), 2: Side (bottom-left), 3: Back (bottom-right)
angles = [(0.0, 6.0), (38.0, 12.0), (90.0, 6.0), (180.0, 10.0)]
dist = 3.1
for idx, (az, el) in enumerate(angles):
    azr, elr = math.radians(az), math.radians(el)
    cam.location = Vector((
        dist * math.sin(azr) * math.cos(elr),
        -dist * math.cos(azr) * math.cos(elr),
        dist * math.sin(elr),
    ))
    cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(out_dir, f"view_{idx}.png")
    bpy.ops.render.render(write_still=True)
"""


def _pin_temp_env(env: dict[str, str] | None = None) -> dict[str, str]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    target = env if env is not None else os.environ
    for k in ("TEMP", "TMP", "TMPDIR"):
        target[k] = str(TMP_DIR)
    if env is None:
        tempfile.tempdir = str(TMP_DIR)
    return target


def resolve_blender_path(blender_path: str | Path | None = None) -> str | None:
    """Resolve an available Blender executable without raising."""
    candidates = [
        blender_path,
        os.environ.get("BLENDER_PATH"),
        DEFAULT_BUNDLED_BLENDER,
        shutil.which("blender"),
    ]
    for cand in candidates:
        if not cand:
            continue
        p = Path(str(cand))
        if p.is_file():
            return str(p.resolve())
    return None


def _prepare_blender_input(mesh_path: Path, tmp_dir: Path) -> Path:
    """Convert non-GLTF meshes via trimesh into a temporary GLB for uniform Blender import."""
    ext = mesh_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        return mesh_path
    import trimesh

    loaded = trimesh.load(str(mesh_path), force="scene", process=False)
    dst_glb = tmp_dir / "input_mesh.glb"
    loaded.export(str(dst_glb), file_type="glb")
    return dst_glb


def render_mesh_preview(
    mesh_path: str | Path,
    sheet_path: str | Path | None = None,
    thumb_path: str | Path | None = None,
    *,
    mode: str = "clay",
    blender_path: str | Path | None = None,
    tile_size: int = 512,
    thumb_size: int = 384,
    samples: int = 16,
    timeout_seconds: float = 180.0,
) -> dict[str, Any]:
    """Render 4-view sheet and 3/4 thumbnail for a 3D mesh using Blender CPU Cycles.

    Returns a structured status dict; never raises on missing Blender or render failures.
    """
    _pin_temp_env()
    t0 = time.perf_counter()
    mode_norm = "pbr" if str(mode).lower() == "pbr" else "clay"
    src_mesh = Path(mesh_path)
    if not src_mesh.is_file():
        return {
            "ok": False,
            "available": False,
            "mode": mode_norm,
            "error": f"Mesh file not found: {src_mesh}",
        }

    blender = resolve_blender_path(blender_path)
    if not blender:
        return {
            "ok": False,
            "available": False,
            "mode": mode_norm,
            "blender_path": None,
            "error": "Blender executable not found (checked settings, BLENDER_PATH, bundled 4.1.1, PATH).",
        }

    if sheet_path is None and thumb_path is None:
        return {
            "ok": False,
            "available": True,
            "mode": mode_norm,
            "blender_path": blender,
            "error": "At least one of sheet_path or thumb_path must be specified.",
        }

    sheet_out = Path(sheet_path) if sheet_path else None
    thumb_out = Path(thumb_path) if thumb_path else None

    try:
        with tempfile.TemporaryDirectory(prefix="k3d-preview-", dir=str(TMP_DIR)) as tmp_str:
            tmp_dir = Path(tmp_str)
            script_path = tmp_dir / "render_preview.py"
            script_path.write_text(_BLENDER_SCRIPT, encoding="utf-8")

            blender_input = _prepare_blender_input(src_mesh, tmp_dir)
            render_dir = tmp_dir / "tiles"
            render_dir.mkdir(parents=True, exist_ok=True)

            env = _pin_temp_env(os.environ.copy())
            cmd = [
                blender,
                "--background",
                "--factory-startup",
                "--python",
                str(script_path),
                "--",
                str(blender_input),
                str(render_dir),
                mode_norm,
                str(int(tile_size)),
                str(int(samples)),
                str(TMP_DIR),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=float(timeout_seconds),
            )
            if proc.returncode != 0:
                diag = (proc.stderr or proc.stdout or "Blender exited non-zero").strip()[-2000:]
                return {
                    "ok": False,
                    "available": True,
                    "mode": mode_norm,
                    "blender_path": blender,
                    "error": f"Blender failed (code {proc.returncode}): {diag}",
                }

            tiles: list[Image.Image] = []
            for idx in range(4):
                tp = render_dir / f"view_{idx}.png"
                if not tp.is_file():
                    return {
                        "ok": False,
                        "available": True,
                        "mode": mode_norm,
                        "blender_path": blender,
                        "error": f"Missing rendered view tile: {tp.name}",
                    }
                with Image.open(tp) as im:
                    tiles.append(im.convert("RGB"))

            if sheet_out is not None:
                sheet_out.parent.mkdir(parents=True, exist_ok=True)
                tw, th = tiles[0].size
                sheet = Image.new("RGB", (tw * 2, th * 2))
                sheet.paste(tiles[0], (0, 0))        # Front (top-left)
                sheet.paste(tiles[1], (tw, 0))       # 3/4 (top-right)
                sheet.paste(tiles[2], (0, th))       # Side (bottom-left)
                sheet.paste(tiles[3], (tw, th))      # Back (bottom-right)
                sheet.save(sheet_out, format="PNG", optimize=True)

            if thumb_out is not None:
                thumb_out.parent.mkdir(parents=True, exist_ok=True)
                # Use tile[1] (3/4 view, matching top-right quadrant of contact sheet)
                thumb_im = tiles[1].copy()
                thumb_im.thumbnail((int(thumb_size), int(thumb_size)), Image.Resampling.LANCZOS)
                thumb_im.save(thumb_out, format="PNG", optimize=True)

        return {
            "ok": True,
            "available": True,
            "mode": mode_norm,
            "blender_path": blender,
            "sheet_path": str(sheet_out) if sheet_out else None,
            "thumb_path": str(thumb_out) if thumb_out else None,
            "thumb_source": "blender_render",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "available": True,
            "mode": mode_norm,
            "blender_path": blender,
            "error": f"Blender preview timed out after {timeout_seconds:g}s",
        }
    except Exception as exc:
        return {
            "ok": False,
            "available": True,
            "mode": mode_norm,
            "blender_path": blender,
            "error": f"{type(exc).__name__}: {exc}",
        }


# Convenient alias
render_preview_sheet = render_mesh_preview


_BLENDER_INSPECTION_SCRIPT = r"""
import math
import os
import sys
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
mesh_path = argv[0]
out_dir = argv[1]
mode = argv[2]
tile_size = int(argv[3])
samples = int(argv[4])
temp_dir = argv[5]

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.context.preferences.filepaths.temporary_directory = temp_dir
except Exception:
    pass

ext = os.path.splitext(mesh_path)[1].lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=mesh_path)
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=mesh_path)
elif ext == ".ply":
    bpy.ops.wm.ply_import(filepath=mesh_path)
elif ext == ".stl":
    bpy.ops.wm.stl_import(filepath=mesh_path)
else:
    raise RuntimeError(f"Unsupported mesh extension for Blender inspection: {ext}")

objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not objs:
    raise RuntimeError("No mesh objects found in scene")

bpy.context.view_layer.update()
corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
lo = Vector([min(c[i] for c in corners) for i in range(3)])
hi = Vector([max(c[i] for c in corners) for i in range(3)])
center = (lo + hi) * 0.5
size = max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-6)
scale = 1.6 / size

clay_mat = None
if mode == "clay":
    clay_mat = bpy.data.materials.new("K3DClay")
    clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.72, 0.75, 0.80, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.42
        bsdf.inputs["Metallic"].default_value = 0.08

parent = bpy.data.objects.new("K3DInspRoot", None)
bpy.context.scene.collection.objects.link(parent)
for o in objs:
    if o.parent is None:
        o.parent = parent
    if mode == "clay" and clay_mat is not None:
        o.data.materials.clear()
        o.data.materials.append(clay_mat)
    elif len(o.data.materials) == 0:
        fallback_mat = bpy.data.materials.new("K3DDefault")
        fallback_mat.use_nodes = True
        bsdf = fallback_mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.72, 0.75, 0.80, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.45
        o.data.materials.append(fallback_mat)
    n_poly = len(o.data.polygons)
    if n_poly > 0:
        try:
            o.data.polygons.foreach_set("use_smooth", [True] * n_poly)
        except Exception:
            pass

parent.scale = Vector((scale, scale, scale))
parent.location = -center * scale
bpy.context.view_layer.update()

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.use_denoising = False
scene.render.resolution_x = tile_size
scene.render.resolution_y = tile_size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

scene.world = bpy.data.worlds.new("K3DInspWorld")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.10, 0.12, 0.16, 1.0)
    bg.inputs["Strength"].default_value = 1.05

for name, loc, energy, color in [
    ("Key", (3.2, -3.5, 2.9), 410.0, (1.0, 0.98, 0.94)),
    ("Fill", (-3.5, -2.1, 1.3), 175.0, (0.76, 0.87, 1.0)),
    ("Rim", (0.4, 3.8, 2.6), 255.0, (0.78, 0.91, 1.0)),
    ("Under", (0.0, -2.8, -2.4), 150.0, (0.90, 0.93, 1.0)),
]:
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = energy
    ld.color = color
    ld.size = 2.7
    lo_obj = bpy.data.objects.new(name, ld)
    lo_obj.location = Vector(loc)
    lo_obj.rotation_euler = (-lo_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lo_obj)

cam_d = bpy.data.cameras.new("K3DInspCam")
cam = bpy.data.objects.new("K3DInspCam", cam_d)
scene.collection.objects.link(cam)
scene.camera = cam

os.makedirs(out_dir, exist_ok=True)
# 12 cameras: 8 around 360 deg (tight framing) + Top + Under + 2 front macro close-ups
cams = [
    (0.0,   6.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (45.0,  8.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (90.0,  6.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (135.0, 8.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (180.0, 8.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (225.0, 8.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (270.0, 6.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (315.0, 8.0, 2.55, 52.0, (0.0, 0.0, 0.0)),
    (0.0,  75.0, 2.65, 52.0, (0.0, 0.0, 0.04)),
    (-14.0,-30.0,2.45, 54.0, (0.0, 0.0, 0.04)),
    (4.0,   5.0, 1.35, 78.0, (0.0, -0.14, 0.18)),
    (0.0,   2.0, 1.45, 74.0, (0.0, -0.14,-0.22)),
]
for idx, (az, el, dist, lens, tgt) in enumerate(cams):
    cam_d.lens = lens
    t = Vector(tgt)
    azr, elr = math.radians(az), math.radians(el)
    cam.location = t + Vector((
        dist * math.sin(azr) * math.cos(elr),
        -dist * math.cos(azr) * math.cos(elr),
        dist * math.sin(elr),
    ))
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(out_dir, f"view_{idx:02d}.png")
    bpy.ops.render.render(write_still=True)
"""

_INSPECTION_LABELS = [
    "1. Фронт (0°)",
    "2. Спереди-справа (45°)",
    "3. Справа (90°)",
    "4. Сзади-справа (135°)",
    "5. Сзади (180°)",
    "6. Сзади-слева (225°)",
    "7. Слева (270°)",
    "8. Спереди-слева (315°)",
    "9. Сверху (+75°)",
    "10. Снизу / Подбородок (-30°)",
    "11. Макро: Верх / Голова",
    "12. Макро: Центр / Детали",
]


_KEY_CLOSEUP_VIEWS: list[tuple[int, str]] = [
    (0, "01_front_0deg.png"),
    (1, "02_three_quarter_45deg.png"),
    (2, "03_right_90deg.png"),
    (4, "04_back_180deg.png"),
    (6, "05_left_270deg.png"),
    (10, "06_macro_detail.png"),
]


def render_inspection_sheet(
    mesh_path: str | Path,
    sheet_path: str | Path,
    *,
    mode: str = "pbr",
    blender_path: str | Path | None = None,
    tile_size: int = 768,
    samples: int = 16,
    timeout_seconds: float = 360.0,
    closeup_dir: str | Path | None = None,
    closeup_size: int = 1024,
) -> dict[str, Any]:
    """Render a large labeled 4x3 (12-camera) 360-degree + macro QA sheet and optional native 1024px shots."""
    from PIL import ImageDraw, ImageFont

    _pin_temp_env()
    t0 = time.perf_counter()
    mode_norm = "pbr" if str(mode).lower() == "pbr" else "clay"
    src_mesh = Path(mesh_path)
    if not src_mesh.is_file():
        return {"ok": False, "mode": mode_norm, "error": f"Mesh file not found: {src_mesh}"}

    blender = resolve_blender_path(blender_path)
    if not blender:
        return {"ok": False, "mode": mode_norm, "error": "Blender executable not found."}

    sheet_out = Path(sheet_path)
    render_size = max(int(tile_size), int(closeup_size)) if closeup_dir is not None else int(tile_size)
    closeup_paths: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="k3d-inspect-", dir=str(TMP_DIR)) as tmp_str:
            tmp_dir = Path(tmp_str)
            script_path = tmp_dir / "render_inspection.py"
            script_path.write_text(_BLENDER_INSPECTION_SCRIPT, encoding="utf-8")

            blender_input = _prepare_blender_input(src_mesh, tmp_dir)
            render_dir = tmp_dir / "tiles"
            render_dir.mkdir(parents=True, exist_ok=True)

            env = _pin_temp_env(os.environ.copy())
            cmd = [
                blender,
                "-b",
                "-noaudio",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                str(script_path),
                "--",
                str(blender_input),
                str(render_dir),
                mode_norm,
                str(render_size),
                str(int(samples)),
                str(TMP_DIR),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=float(timeout_seconds),
            )
            if proc.returncode != 0:
                diag = (proc.stderr or proc.stdout or "Blender exited non-zero").strip()[-2000:]
                return {
                    "ok": False,
                    "mode": mode_norm,
                    "blender_path": blender,
                    "error": f"Blender inspection failed (code {proc.returncode}): {diag}",
                }

            hdr = 36
            cols, rows = 4, 3
            sheet = Image.new("RGB", (tile_size * cols, (tile_size + hdr) * rows), (12, 16, 24))
            draw = ImageDraw.Draw(sheet)
            font = None
            for font_name in ("seguisb.ttf", "segoeui.ttf", "arialbd.ttf"):
                try:
                    font = ImageFont.truetype(font_name, 19)
                    break
                except Exception:
                    continue
            if font is None:
                font = ImageFont.load_default()

            if closeup_dir is not None:
                cdir = Path(closeup_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                for idx, fname in _KEY_CLOSEUP_VIEWS:
                    tp = render_dir / f"view_{idx:02d}.png"
                    if tp.is_file():
                        dst_c = cdir / fname
                        shutil.copy2(tp, dst_c)
                        closeup_paths.append(str(dst_c))

            for idx, lbl in enumerate(_INSPECTION_LABELS):
                tp = render_dir / f"view_{idx:02d}.png"
                if not tp.is_file():
                    return {"ok": False, "mode": mode_norm, "error": f"Missing inspection tile: {tp.name}"}
                r, c = divmod(idx, cols)
                x0, y0 = c * tile_size, r * (tile_size + hdr)
                draw.text((x0 + 12, y0 + 7), lbl, fill=(235, 242, 250), font=font)
                with Image.open(tp) as im:
                    tile = im.convert("RGB")
                    if tile.size != (tile_size, tile_size):
                        tile = tile.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
                    sheet.paste(tile, (x0, y0 + hdr))

            sheet_out.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(sheet_out, format="PNG", optimize=True)

        return {
            "ok": True,
            "mode": mode_norm,
            "blender_path": blender,
            "sheet_path": str(sheet_out),
            "closeup_shots": closeup_paths,
            "tile_size": int(tile_size),
            "closeup_size": int(render_size) if closeup_paths else 0,
            "cameras": len(_INSPECTION_LABELS),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "mode": mode_norm, "error": f"Blender inspection timed out after {timeout_seconds:g}s"}
    except Exception as exc:
        return {"ok": False, "mode": mode_norm, "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render 3D preview contact sheet and thumbnail via Blender CPU Cycles.")
    parser.add_argument("mesh", help="Path to input mesh (.glb/.gltf/.obj/.ply/.stl)")
    parser.add_argument("--sheet", default=None, help="Output 2x2 contact sheet PNG path")
    parser.add_argument("--thumb", default=None, help="Output 3/4 thumbnail PNG path")
    parser.add_argument("--mode", choices=("clay", "pbr"), default="clay")
    parser.add_argument("--blender", default=None, help="Optional Blender executable path")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--thumb-size", type=int, default=384)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    res = render_mesh_preview(
        args.mesh,
        sheet_path=args.sheet,
        thumb_path=args.thumb,
        mode=args.mode,
        blender_path=args.blender,
        tile_size=args.tile_size,
        thumb_size=args.thumb_size,
        samples=args.samples,
        timeout_seconds=args.timeout,
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
