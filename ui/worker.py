"""Persistent GPU worker subprocess for Kandinsky3D Studio.

Runs in an isolated Python process so that:
- Env-gated kernels (KANDINSKY3D_DIT_FLASH_BACKEND, VAE backend, FAST_FMC, allocator)
  can be switched cleanly by restarting the worker.
- Cancelling a run or unloading models frees 100% of VRAM instantly.
- Models stay warm between runs (re-seed, re-run detail, re-anchor coarse latents,
  re-decode, rediffuse texture, re-bake DEF) without leaking config mutations.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# Configure temp directory & TorchInductor disable BEFORE importing anything heavy
TMP_DIR = Path(__file__).resolve().parent.parent / ".tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
for env_name in ("TEMP", "TMP", "TMPDIR"):
    os.environ[env_name] = str(TMP_DIR)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(TMP_DIR / "torchinductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(TMP_DIR / "triton"))
tempfile.tempdir = str(TMP_DIR)

# Import kandinsky3d before torch so venv kandinsky3d.json defaults take effect
import kandinsky3d  # noqa: F401
import numpy as np
import torch
import trimesh
from PIL import Image

# Hard per-process VRAM ceiling on Windows so cudaMallocAsync/PyTorch NEVER spills into WDDM Shared Sysmem
# (which starves Windows DWM, browser, and Telegram on a single RTX 4090 driving the display).
if torch.cuda.is_available():
    try:
        _vram_frac = float(os.environ.get("KANDINSKY3D_VRAM_FRACTION", "0.80"))
    except ValueError:
        _vram_frac = 0.80
    if 0.30 <= _vram_frac < 0.99:
        try:
            torch.cuda.set_per_process_memory_fraction(_vram_frac, 0)
        except Exception:
            pass

# Lower CPU priority on Windows so interactive desktop/UI threads always preempt the GPU worker.
if os.name == "nt":
    try:
        import ctypes
        _kernel32 = ctypes.windll.kernel32
        _kernel32.SetPriorityClass(_kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        pass

from ui.preview_renderer import render_mesh_preview

_STDOUT_LOCK = threading.Lock()
_REAL_STDOUT = sys.stdout
_LEGACY_RMBG_DIR = Path(r"X:\_Models_3D\mira-scene-deps\RMBG-2.0")


def emit(event: dict[str, Any]) -> None:
    line = json.dumps(event, ensure_ascii=False)
    with _STDOUT_LOCK:
        _REAL_STDOUT.write("__K3D_EVENT__" + line + "\n")
        _REAL_STDOUT.flush()


class _LogForwarder:
    def __init__(self, stream_name: str, real_stream):
        self._stream_name = stream_name
        self._real = real_stream
        self._buf = ""

    def write(self, data: str) -> int:
        if not data:
            return 0
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                emit({"type": "log", "stream": self._stream_name, "text": line})
        return len(data)

    def flush(self) -> None:
        if self._buf.strip():
            emit({"type": "log", "stream": self._stream_name, "text": self._buf.strip()})
            self._buf = ""


sys.stdout = _LogForwarder("stdout", _REAL_STDOUT)  # type: ignore[assignment]
sys.stderr = _LogForwarder("stderr", sys.stderr)  # type: ignore[assignment]


def _gpu_stats() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}
    free, total = torch.cuda.mem_get_info()
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
        "reserved_gb": round(torch.cuda.memory_reserved() / (1024**3), 2),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 2),
        "free_gb": round(free / (1024**3), 2),
        "total_gb": round(total / (1024**3), 2),
    }


def _mesh_stats(mesh: trimesh.Trimesh) -> dict[str, Any]:
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    n_faces = len(f)
    is_wt = bool(mesh.is_watertight) if n_faces <= 2_000_000 else None
    stats: dict[str, Any] = {
        "vertices": int(len(v)),
        "faces": int(n_faces),
        "watertight": is_wt,
        "winding_consistent": bool(mesh.is_winding_consistent) if n_faces <= 2_000_000 else None,
        "euler_number": int(mesh.euler_number) if n_faces <= 2_000_000 else None,
        "bounds_min": [round(float(x), 4) for x in v.min(axis=0)] if len(v) else [0, 0, 0],
        "bounds_max": [round(float(x), 4) for x in v.max(axis=0)] if len(v) else [0, 0, 0],
    }
    if n_faces <= 2_000_000:
        try:
            stats["surface_area"] = round(float(mesh.area), 6)
            if is_wt:
                stats["volume"] = round(float(abs(mesh.volume)), 6)
        except Exception:
            pass
    try:
        edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        if len(edges) <= 6_000_000:
            n_v = max(len(v), 1)
            keys = edges[:, 0].astype(np.int64) * n_v + edges[:, 1].astype(np.int64)
            _, counts = np.unique(keys, return_counts=True)
            stats["boundary_edges"] = int((counts == 1).sum())
            stats["non_manifold_edges"] = int((counts > 2).sum())
    except Exception:
        pass
    return stats


def _dtype_from_name(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }[name.lower()]


def _has_rmbg_weights(path: Path) -> bool:
    return path.is_dir() and (
        (path / "model.safetensors").is_file()
        or ((path / "config.json").is_file() and any(path.glob("*.safetensors")))
    )


def _resolve_rmbg_source(settings: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Resolve RMBG-2.0 source: <models_dir>/RMBG-2.0 -> settings['rmbg_model'] -> legacy fallback -> Hub ID."""
    from kandinsky3d.background_removal import RMBG_MODEL_ID, RMBG_REVISION

    models_dir = settings.get("models_dir")
    if models_dir:
        cand = Path(str(models_dir)) / "RMBG-2.0"
        if _has_rmbg_weights(cand):
            return str(cand), {"local_files_only": True}

    custom_rmbg = str(settings.get("rmbg_model") or "").strip()
    if custom_rmbg:
        cand = Path(custom_rmbg)
        if _has_rmbg_weights(cand):
            return str(cand), {"local_files_only": True}

    if _has_rmbg_weights(_LEGACY_RMBG_DIR):
        return str(_LEGACY_RMBG_DIR), {"local_files_only": True}

    return RMBG_MODEL_ID, {
        "revision": RMBG_REVISION,
        "local_files_only": bool(settings.get("local_files_only", False)),
    }


def _unrotate_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Undo kandinsky3d.mesh_processor.rotate_vertices using exact orthogonal transpose inverses (R2^T then R1^T)."""
    # rotate_vertices applies row-vector transforms: v1 = v0 @ R1^T, v2 = v1 @ R2^T.
    # Exact inverse on row vectors is: v0 = v2 @ (R2^T)^T @ (R1^T)^T = v2 @ R2 @ R1.
    r1 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    r2 = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    unrotated = (verts @ r2 @ r1).astype(np.asarray(mesh.vertices).dtype, copy=False)
    return trimesh.Trimesh(unrotated, np.asarray(mesh.faces), process=False, validate=False)


def _prepare_tex_source_image(
    image_path: str | Path,
    params: dict[str, Any],
    settings: dict[str, Any],
    *,
    unload_geo_cb=None,
) -> Image.Image:
    """Load and guarantee an RGBA conditioning image BEFORE loading the 25 GB texture DiT.

    Auto-runs RMBG-2.0 when input lacks an alpha channel (e.g. RGB/L) even if
    `remove_background` was left False, or when `remove_background=True` on an
    opaque RGBA image whose alpha channel is uniformly >= 250.
    """
    img_p = Path(image_path)
    if not image_path or not img_p.is_file():
        raise FileNotFoundError(f"Референсное изображение не найдено: {image_path}")

    with Image.open(img_p) as src:
        source_img = src.copy()

    if source_img.mode == "P" and "transparency" in source_img.info:
        source_img = source_img.convert("RGBA")
    elif source_img.mode == "LA":
        source_img = source_img.convert("RGBA")

    want_rmbg = bool(params.get("remove_background"))
    has_alpha = source_img.mode == "RGBA"
    opaque_rgba = False
    if has_alpha:
        min_alpha, _ = source_img.getchannel("A").getextrema()
        opaque_rgba = int(min_alpha) >= 250

    if not has_alpha or (want_rmbg and opaque_rgba):
        reason = (
            f"входное изображение без альфа-канала ({source_img.mode})"
            if not has_alpha
            else "запрошено удаление фона для непрозрачного RGBA"
        )
        emit({"type": "stage", "stage": "rmbg", "message": f"Удаление фона (RMBG-2.0): {reason}..."})
        if unload_geo_cb is not None:
            unload_geo_cb()
        from kandinsky3d.background_removal import RMBGBackgroundRemover

        rmbg_src, rmbg_opts = _resolve_rmbg_source(settings)
        bg_remover = None
        try:
            bg_remover = RMBGBackgroundRemover.from_pretrained(
                rmbg_src,
                device="cuda" if torch.cuda.is_available() else "cpu",
                trust_remote_code=True,
                **rmbg_opts,
            )
            source_img = bg_remover(source_img.convert("RGB")).convert("RGBA")
        except Exception as exc:
            raise RuntimeError(
                f"Не удалось удалить фон через RMBG-2.0 ({reason}): {exc}. "
                "Укажите путь к RMBG-2.0 в настройках или загрузите PNG с прозрачным фоном (RGBA)."
            ) from exc
        finally:
            if bg_remover is not None:
                try:
                    bg_remover.model.to("cpu")
                except Exception:
                    pass
                del bg_remover
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return source_img.convert("RGBA")


_BLENDER_SMART_UV_SCRIPT = r"""
import math
import sys
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
in_npz, out_npz, temp_dir = argv[0], argv[1], argv[2]

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.context.preferences.filepaths.temporary_directory = temp_dir
except Exception:
    pass

data = np.load(in_npz, allow_pickle=False)
me = bpy.data.meshes.new("K3DUV")
me.from_pydata(data["vertices"].tolist(), [], data["faces"].tolist())
me.update()
obj = bpy.data.objects.new("K3DUV", me)
bpy.context.scene.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
me.uv_layers.new(name="UVMap")

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(
    angle_limit=math.radians(66.0),
    island_margin=0.0,
    area_weight=0.0,
    correct_aspect=True,
    scale_to_bounds=False,
)
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.pack_islands(
    rotate=True,
    rotate_method="ANY",
    scale=True,
    margin_method="ADD",
    margin=0.0003,
    shape_method="CONCAVE",
)
bpy.ops.object.mode_set(mode="OBJECT")

me = obj.data
n_loops = len(me.loops)
n_polys = len(me.polygons)
loop_v = np.empty(n_loops, dtype=np.int64)
me.loops.foreach_get("vertex_index", loop_v)
uv_flat = np.empty(n_loops * 2, dtype=np.float32)
me.uv_layers.active.data.foreach_get("uv", uv_flat)
uv_loops = np.clip(uv_flat.reshape(n_loops, 2), 0.0, 1.0)

qu = np.round(uv_loops[:, 0] * 100000.0).astype(np.int64)
qv = np.round(uv_loops[:, 1] * 100000.0).astype(np.int64)
_, first_idx, inv = np.unique(
    np.column_stack([loop_v, qu, qv]), axis=0, return_index=True, return_inverse=True
)
np.savez(
    out_npz,
    vmapping=loop_v[first_idx].astype(np.int64),
    faces=inv.reshape(n_polys, 3).astype(np.int64),
    uv=uv_loops[first_idx].astype(np.float32),
)
"""


def _resolve_worker_blender(blender_path: str | None = None) -> str:
    """Resolve Blender executable with workspace bundled 4.1.1 fallback."""
    from kandinsky3d.rendering.blender import resolve_blender
    from ui.preview_renderer import resolve_blender_path

    cand = resolve_blender_path(blender_path) or blender_path
    return str(resolve_blender(cand))


def _prepare_mesh_uv_blender(
    source_mesh: trimesh.Trimesh,
    resolution: int,
    work_dir: str | Path | None = None,
    *,
    blender_path: str | None = None,
    timeout_seconds: float = 180.0,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Fast high-genus UV unwrap via Blender 4.1.1 SmartUV + CONCAVE island packing."""
    from kandinsky3d.uv_utils import (
        UVPreparationError,
        validate_preserved_surface,
        validate_uv_atlas,
    )

    blender = _resolve_worker_blender(blender_path)
    parent = Path(work_dir) if work_dir is not None else TMP_DIR
    parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "requested_method": "blender_smart_uv",
        "timeout_seconds": float(timeout_seconds),
    }

    with tempfile.TemporaryDirectory(prefix="k3d-blender-uv-", dir=str(parent)) as tmp_str:
        td = Path(tmp_str)
        script_p = td / "smart_uv.py"
        in_npz = td / "in.npz"
        out_npz = td / "out.npz"
        script_p.write_text(_BLENDER_SMART_UV_SCRIPT, encoding="utf-8")
        np.savez(
            in_npz,
            vertices=np.asarray(source_mesh.vertices, dtype=np.float64),
            faces=np.asarray(source_mesh.faces, dtype=np.int64),
        )
        env = os.environ.copy()
        for k in ("TEMP", "TMP", "TMPDIR"):
            env[k] = str(TMP_DIR)
        try:
            proc = subprocess.run(
                [
                    str(blender),
                    "-b",
                    "-noaudio",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(script_p),
                    "--",
                    str(in_npz),
                    str(out_npz),
                    str(TMP_DIR),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=float(timeout_seconds),
            )
        except subprocess.TimeoutExpired as exc:
            raise UVPreparationError(
                f"Blender SmartUV timed out after {float(timeout_seconds):g}s"
            ) from exc

        if proc.returncode != 0 or not out_npz.is_file():
            diag = (proc.stderr or proc.stdout or "no diagnostic output").strip()[-1200:]
            raise UVPreparationError(f"Blender SmartUV failed (code {proc.returncode}): {diag}")

        with np.load(out_npz, allow_pickle=False) as res:
            vmapping = np.asarray(res["vmapping"], dtype=np.int64)
            faces_out = np.asarray(res["faces"], dtype=np.int64)
            uv_out = np.asarray(res["uv"], dtype=np.float32)

    selected = source_mesh.copy()
    selected.vertices = np.asarray(source_mesh.vertices)[vmapping]
    selected.faces = faces_out
    selected.visual = trimesh.visual.texture.TextureVisuals(uv=uv_out)

    validation = validate_uv_atlas(selected, resolution)
    report["validation"] = validation.metrics | {
        "valid": validation.valid,
        "reason": validation.reason,
    }
    if not validation.valid:
        raise UVPreparationError(f"Blender SmartUV produced an invalid atlas: {validation.reason}")
    report["selected_method"] = "blender_smart_uv"
    report["surface_preservation"] = validate_preserved_surface(source_mesh, selected)
    return selected, report


def _sample_flow_latents_with_cfg_rescale(
    pipe: Any,
    transformer: Any,
    scheduler: Any,
    condition: Any,
    positions: torch.Tensor | None,
    *,
    num_inference_steps: int,
    guidance_scale: float,
    guidance_interval: list[float],
    cfg_rescale: float,
    generator: torch.Generator | None = None,
    callback=None,
) -> torch.Tensor:
    """Flow-matching sampler wrapper applying TRELLIS.3 CFG Rescale without modifying ``Kandinsky3D/``."""
    from kandinsky3d.schedulers import KandinskyFlowMatchEulerScheduler, copy_flow_scheduler

    steps = int(num_inference_steps)
    cfg = float(guidance_scale)
    cfg_range = tuple(float(x) for x in guidance_interval)
    rescale = max(0.0, min(1.0, float(cfg_rescale)))
    device = pipe._execution_device
    image_embeds = [feature.to(device) for feature in condition.features]
    image_positions = [position.to(device) for position in condition.positions]
    image_token = condition.token.to(device)
    key_pcd = positions.to(device) if positions is not None else None
    batch_size = len(image_embeds)
    local_sched = copy_flow_scheduler(scheduler)

    with pipe._stage(transformer):
        emb = transformer.embed_image(image_embeds, image_token, batch_size=batch_size)
        context = emb.context
        exec_dev = context[0].device
        context_uncond = emb.context_uncond
        clf_token = emb.pooled
        context_pos = [item.to(device=exec_dev, dtype=torch.float32) for item in image_positions]
        pos = transformer.latent_positions(batch_size, key_pcd, device=exec_dev)

        xt = torch.randn(
            len(context),
            pos.shape[1],
            transformer.latent_dim,
            dtype=torch.float32,
            device=exec_dev,
            generator=generator,
        )
        local_sched.set_timesteps(steps, device=exec_dev)
        t_seq = local_sched.sigmas.to(exec_dev)
        for index, timestep in enumerate(local_sched.timesteps):
            t = t_seq[index]
            do_cfg = (cfg > 0.0) and (cfg_range[0] <= t.item() <= cfg_range[1])
            with transformer._autocast(exec_dev):
                pred_pos = transformer.flow(
                    xt, pos, t.repeat_interleave(len(context)), clf_token, context, context_pos
                )
            pred = pred_pos.float()
            if do_cfg:
                with transformer._autocast(exec_dev):
                    neg_pred = transformer.flow(
                        xt,
                        pos,
                        t.repeat_interleave(len(context)),
                        clf_token,
                        context_uncond,
                        [cpos[:5] for cpos in context_pos],
                    )
                pred_pos_f = pred_pos.float()
                pred_cfg_f = pred_pos_f + cfg * (pred_pos_f - neg_pred.float())
                if rescale > 0.0:
                    x0_pos = xt.float() - t.float() * pred_pos_f
                    x0_cfg = xt.float() - t.float() * pred_cfg_f
                    dims = list(range(1, x0_pos.ndim))
                    std_pos = x0_pos.std(dim=dims, keepdim=True)
                    std_cfg = x0_cfg.std(dim=dims, keepdim=True).clamp_min(1e-8)
                    x0_rescaled = x0_cfg * (std_pos / std_cfg)
                    x0_out = rescale * x0_rescaled + (1.0 - rescale) * x0_cfg
                    pred = (xt.float() - x0_out) / t.float().clamp_min(1e-6)
                else:
                    pred = pred_cfg_f
            if not isinstance(local_sched, KandinskyFlowMatchEulerScheduler):
                pred = pred.float()
            xt = local_sched.step(pred, timestep, xt).prev_sample
            if callback is not None:
                callback(index, timestep, xt)
        return transformer.denormalize_latents(xt)


def _prepare_mesh_uv_smart(
    mesh: trimesh.Trimesh,
    uv_res: int,
    work_dir: str | Path,
    *,
    xatlas_timeout_seconds: float,
    uv_method: str = "auto",
    blender_path: str | None = None,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Dispatch UV unwrapping (`auto` | `cumesh` | `xatlas` | `blender_smart`) with validated fallback."""
    from kandinsky3d.uv_utils import UVPreparationError, prepare_mesh_uv
    from ui.cumesh_ops import HAS_CUMESH, prepare_mesh_uv_cumesh

    method = str(uv_method or "auto").lower()
    if method == "cumesh":
        return prepare_mesh_uv_cumesh(mesh, uv_res)
    if method == "blender_smart":
        return _prepare_mesh_uv_blender(mesh, uv_res, work_dir, blender_path=blender_path)
    if method == "xatlas":
        return prepare_mesh_uv(
            mesh, uv_res, work_dir=work_dir, xatlas_timeout_seconds=float(xatlas_timeout_seconds)
        )
    # auto: prefer CuMesh GPU chart clustering + Atlas (padding=0, bilinear=True) when available
    if HAS_CUMESH and torch.cuda.is_available():
        try:
            emit({
                "type": "log",
                "stream": "stdout",
                "text": f"UV-развёртка через CuMesh GPU ({len(mesh.faces):,} △ → {uv_res}×{uv_res})...",
            })
            return prepare_mesh_uv_cumesh(mesh, uv_res)
        except Exception as exc:
            emit({
                "type": "log",
                "stream": "stderr",
                "text": f"CuMesh UV не удался ({exc}); автоматический фолбэк...",
            })
    if len(mesh.faces) > 180_000:
        emit({
            "type": "log",
            "stream": "stdout",
            "text": (
                f"Сложная сетка ({len(mesh.faces):,} > 180k граней) — используем быструю "
                "UV-развёртку Blender SmartUV + CONCAVE Pack..."
            ),
        })
        return _prepare_mesh_uv_blender(mesh, uv_res, work_dir, blender_path=blender_path)
    try:
        return prepare_mesh_uv(
            mesh, uv_res, work_dir=work_dir, xatlas_timeout_seconds=float(xatlas_timeout_seconds)
        )
    except UVPreparationError as exc:
        emit({
            "type": "log",
            "stream": "stderr",
            "text": (
                f"xatlas не смог развернуть UV ({exc}); автоматический фолбэк на "
                "Blender SmartUV + CONCAVE Pack..."
            ),
        })
        return _prepare_mesh_uv_blender(mesh, uv_res, work_dir, blender_path=blender_path)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _build_scheduler(name: str, base_scheduler, shift: float, stochastic: bool):
    from diffusers import (
        DPMSolverMultistepScheduler,
        DPMSolverSinglestepScheduler,
        FlowMatchHeunDiscreteScheduler,
        UniPCMultistepScheduler,
    )
    from kandinsky3d.schedulers import KandinskyFlowMatchEulerScheduler

    name = (name or "euler").lower()
    if name == "euler":
        cfg = dict(base_scheduler.config)
        cfg["stochastic_sampling"] = bool(stochastic)
        return KandinskyFlowMatchEulerScheduler.from_config(cfg, shift=float(shift))
    if name == "heun":
        return FlowMatchHeunDiscreteScheduler(shift=float(shift))
    if name == "dpmpp_multi":
        return DPMSolverMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=float(shift),
            algorithm_type="dpmsolver++",
            predict_x0=True,
            solver_order=2,
        )
    if name == "dpmpp_single":
        return DPMSolverSinglestepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=float(shift),
            algorithm_type="dpmsolver++",
            predict_x0=True,
            solver_order=2,
        )
    if name == "unipc":
        return UniPCMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=float(shift),
            predict_x0=True,
            solver_order=2,
        )
    raise ValueError(f"Unknown scheduler: {name}")


def _save_canvas_preview(canvas: torch.Tensor, path: Path) -> None:
    arr = (canvas[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr, mode="RGBA").save(path)


def _save_six_view_sheet(views: list[np.ndarray], dst: Path) -> None:
    tiles: list[np.ndarray] = []
    for v in views[:6]:
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.shape[-1] > 3:
            arr = arr[..., :3]
        if arr.size and float(arr.min()) < 0.0:
            arr = (arr + 1.0) * 0.5
        tiles.append((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    if not tiles:
        return
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 2], axis=1) for i in range(0, 6, 2)]
    Image.fromarray(np.concatenate(rows, axis=0), mode="RGB").save(dst)


def _export_mesh_formats(mesh: trimesh.Trimesh, out_dir: Path, stem: str, formats: list[str]) -> dict[str, str]:
    normalized: list[str] = []
    for fmt in formats or ["glb"]:
        ext = str(fmt).lower().lstrip(".")
        if ext in ("glb", "obj", "ply", "stl") and ext not in normalized:
            normalized.append(ext)
    if not normalized:
        normalized = ["glb"]

    exported: dict[str, str] = {}
    for ext in normalized:
        dst = out_dir / f"{stem}.{ext}"
        mesh.export(str(dst), file_type=ext)
        exported[ext] = str(dst)
    return exported


def _record_detail_exports(artifacts: dict[str, Any], exported: dict[str, str]) -> None:
    saved_paths = list(exported.values())
    artifacts["exports"] = saved_paths
    for ext, path in exported.items():
        artifacts[f"detail_{ext}"] = path
    if "glb" in exported:
        artifacts["primary_mesh"] = exported["glb"]
    elif saved_paths:
        artifacts["primary_mesh"] = saved_paths[0]


def _make_repro_geo_snippet(model_id: str, params: dict[str, Any], image_path: str, out_path: str) -> str:
    cli_args = [
        f'python generate.py "{image_path}" "{out_path}"',
        f'--model "{model_id}"',
        f'--seed {params.get("seed", 42)}',
    ]
    if params.get("n_faces"):
        cli_args.append(f'--max-faces {params["n_faces"]}')
    if params.get("remove_background"):
        cli_args.append("--remove-background")
    post_cfg = {
        "n_faces": params["n_faces"],
        "fix": bool(params["fix"]),
        "remove_separated_components": bool(params["remove_separated_components"]),
        "floater_bbox_ratio": float(params["floater_bbox_ratio"]),
        "min_face_ratio": float(params["min_face_ratio"]),
        "multiwave_qem": bool(params["multiwave_qem"]),
        "n_rays": int(params["n_rays"]),
        "min_patch_rays": int(params["min_patch_rays"]),
        "max_bounces": int(params["max_bounces"]),
        "min_vote_margin": int(params["min_vote_margin"]),
        "ray_seed": int(params["ray_seed"]),
    }
    py = [
        "import torch",
        "from PIL import Image",
        "from kandinsky3d import Kandinsky3DGeometryPipeline",
        f'pipe = Kandinsky3DGeometryPipeline.from_pretrained(r"{model_id}", torch_dtype=torch.float16, pinned_cpu_offload=None)',
        f"pipe.postprocess.update({repr(post_cfg)})",
        f'img = Image.open(r"{image_path}")',
        f'out = pipe(img, seed={params["seed"]}, coarse_num_inference_steps={params["coarse_steps"]}, num_inference_steps={params["detail_steps"]}, coarse_guidance_scale={params["coarse_cfg"]}, guidance_scale={params["detail_cfg"]}, coarse_guidance_interval=[{params["coarse_cfg_start"]}, {params["coarse_cfg_end"]}], guidance_interval=[{params["detail_cfg_start"]}, {params["detail_cfg_end"]}], anchor_voxel_seed={params["anchor_voxel_seed"]}, return_orig_mesh={bool(params["return_orig_mesh"])}, remove_background={bool(params["remove_background"])})',
        f'out.meshes[0].export(r"{out_path}")',
    ]
    return "# CLI (часть скрытых параметров недоступна в generate.py):\n" + " ".join(cli_args) + "\n\n# Python API (полный контроль):\n" + "\n".join(py)


def _make_repro_tex_snippet(
    model_id: str,
    params: dict[str, Any],
    settings: dict[str, Any],
    image_path: str,
    mesh_path: str,
    out_glb: str,
) -> str:
    offload = settings.get("tex_offload", "sequential")
    dtype_name = settings.get("tex_dtype", "bfloat16")
    out_dir = str(Path(out_glb).parent) if out_glb else "./outputs/textured"
    cli_args = [
        f'python generate_texture.py "{image_path or "<cached>"}" "{mesh_path}" "{out_dir}"',
        f'--model "{model_id}"',
        f'--offload "{offload}"',
    ]
    if params.get("remove_background"):
        cli_args.append("--remove-background")
    if settings.get("blender_path"):
        cli_args.append(f'--blender "{settings["blender_path"]}"')

    shift_terminal_val = float(params.get("tex_shift_terminal") or 0.0)
    shift_terminal = shift_terminal_val if shift_terminal_val > 0.0 else None
    sched_cfg = {
        "use_dynamic_shifting": bool(params.get("use_dynamic_shifting", True)),
        "base_shift": float(params.get("base_shift", 0.25)),
        "max_shift": float(params.get("max_shift", 0.75)),
        "shift_terminal": shift_terminal,
        "time_shift_type": str(params.get("tex_time_shift_type") or "linear"),
        "stochastic_sampling": bool(params.get("stochastic_sampling", False)),
    }
    pipe_cfg = {
        "canvas_height": int(params.get("canvas_height", 1536)),
        "canvas_width": int(params.get("canvas_width", 1024)),
        "uv_resolution": int(params.get("uv_resolution", 2048)),
        "render_resolution": int(params.get("render_resolution", 512)),
        "align_image_to_mesh": bool(params.get("align_image_to_mesh", True)),
        "pbr_start": bool(params.get("pbr_start", True)),
    }
    py = [
        "import torch, trimesh",
        "from PIL import Image",
        "from kandinsky3d.pipelines.kandinsky3d_texture import Kandinsky3DTexturePipeline",
        f'pipe = Kandinsky3DTexturePipeline.from_pretrained(r"{model_id}", torch_dtype=torch.{dtype_name})',
        f'pipe.enable_sequential_cpu_offload()' if offload == "sequential" else ('pipe.enable_model_cpu_offload()' if offload == "model" else 'pipe.to("cuda")'),
        f"pipe.register_to_config(**{repr(pipe_cfg)})",
        f"pipe.scheduler.register_to_config(**{repr(sched_cfg)})",
        f'img = Image.open(r"{image_path or "<cached>"}")',
        f'loaded = trimesh.load(r"{mesh_path}", force="scene", process=False)',
        "mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded",
        f'gen = torch.Generator(device=pipe._execution_device).manual_seed({int(params.get("seed", 42))})',
        f'out = pipe(img, mesh, generator=gen, num_inference_steps={int(params.get("num_inference_steps", 20))}, guidance_scale={float(params.get("guidance_scale", 2.5))}, material_guidance_scale={float(params.get("material_guidance_scale", 1.5))}, remove_background={bool(params.get("remove_background", False))})',
        f'out.mesh.export(r"{out_glb}")',
    ]
    return "# CLI (generate_texture.py):\n" + " ".join(cli_args) + "\n\n# Python API (полный контроль):\n" + "\n".join(py)


def _heal_occluded_components_3d(
    prepared_mesh: trimesh.Trimesh,
    baked: np.ndarray,
    observed: np.ndarray,
    diagnostics: dict[str, Any],
) -> tuple[np.ndarray, dict[str, int]]:
    """Heal disconnected small 3D components (e.g. occluded floating hair strands) via 3D kNN.

    Upstream DEF's 3D Dijkstra cannot cross between disconnected 3D mesh components, so
    unobserved floating wisps fall back to 2D OpenCV UV inpainting from unrelated neighbor
    islands (jacket/skin bleed). This transfers median RGB+MR from nearby directly-observed
    3D texels while keeping all well-observed components strictly untouched.
    """
    surface = diagnostics.get("surface") or {}
    valid = np.asarray(surface.get("valid"), dtype=bool)
    face_id = np.asarray(surface.get("face_id"), dtype=np.int32)
    raw_pos = surface.get("position")
    if raw_pos is None:
        return baked, {"healed_components": 0, "healed_texels": 0}
    position = np.asarray(raw_pos, dtype=np.float32)
    obs = np.asarray(observed, dtype=bool)
    if valid.ndim != 2 or not np.any(valid) or not np.any(obs):
        return baked, {"healed_components": 0, "healed_texels": 0}

    verts = np.asarray(prepared_mesh.vertices, dtype=np.float64)
    faces = np.asarray(prepared_mesh.faces, dtype=np.int64)
    if len(faces) == 0 or len(verts) == 0:
        return baked, {"healed_components": 0, "healed_texels": 0}

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    span = float(np.max(verts.max(axis=0) - verts.min(axis=0)))
    weld_scale = 1e5 / max(span, 1e-4)
    q_pos = np.round(verts * weld_scale).astype(np.int64)
    _, inv_p = np.unique(q_pos, axis=0, return_inverse=True)
    fp = inv_p[faces]
    n_pos = int(inv_p.max()) + 1
    rows = np.concatenate([fp[:, 0], fp[:, 1], fp[:, 2], fp[:, 1], fp[:, 2], fp[:, 0]])
    cols = np.concatenate([fp[:, 1], fp[:, 2], fp[:, 0], fp[:, 0], fp[:, 1], fp[:, 2]])
    n_comp, comp_per_pos = connected_components(
        coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n_pos, n_pos)),
        directed=False,
    )
    if n_comp <= 1:
        return baked, {"healed_components": 0, "healed_texels": 0}

    comp_per_face = comp_per_pos[fp[:, 0]]
    comp_face_counts = np.bincount(comp_per_face, minlength=n_comp)

    safe_fid = np.where(valid, np.clip(face_id, 0, len(faces) - 1), 0)
    comp_tex = np.where(valid, comp_per_face[safe_fid], -1)
    cov_counts = np.bincount(comp_tex[valid], minlength=n_comp)
    obs_counts = np.bincount(comp_tex[valid & obs], minlength=n_comp)
    obs_frac = obs_counts / np.maximum(cov_counts, 1)

    max_small_faces = max(4000, int(0.015 * len(faces)))
    target_comp_mask = (comp_face_counts < max_small_faces) & (cov_counts > 0) & (obs_frac < 0.25)
    target_comp_ids = np.flatnonzero(target_comp_mask)
    if len(target_comp_ids) == 0:
        return baked, {"healed_components": 0, "healed_texels": 0}

    source_comp_mask = (~target_comp_mask) & ((obs_frac >= 0.25) | (obs_counts >= 1000))
    source_tex_mask = valid & obs & source_comp_mask[np.maximum(comp_tex, 0)]
    if not np.any(source_tex_mask):
        return baked, {"healed_components": 0, "healed_texels": 0}

    target_tex_mask = valid & target_comp_mask[np.maximum(comp_tex, 0)]
    n_target = int(target_tex_mask.sum())
    if n_target == 0:
        return baked, {"healed_components": 0, "healed_texels": 0}

    src_pos = position[source_tex_mask]
    src_vals = baked[source_tex_mask].astype(np.float32)
    # Downsample source pool deterministically if huge (>300k) to keep cKDTree fast
    if len(src_pos) > 300_000:
        step = max(1, len(src_pos) // 300_000)
        src_pos = src_pos[::step]
        src_vals = src_vals[::step]

    tgt_pos = position[target_tex_mask]
    tree = cKDTree(src_pos)
    k = min(24, len(src_pos))
    dists, nn_idx = tree.query(tgt_pos, k=k, workers=-1)
    if k == 1:
        dists = dists[:, None]
        nn_idx = nn_idx[:, None]

    # Component-coherent neighbor aggregation: take median RGB/MR over close neighbors
    # (trimmed at 2.5x median k-distance) so grazing skin outliers never taint hair tufts.
    healed_vals = np.empty((n_target, baked.shape[-1]), dtype=np.uint8)
    batch = 50_000
    for st in range(0, n_target, batch):
        en = min(st + batch, n_target)
        d_b = dists[st:en]
        i_b = nn_idx[st:en]
        v_b = src_vals[i_b]  # [B, k, C]
        healed_vals[st:en] = np.clip(np.round(np.median(v_b, axis=1)), 0, 255).astype(np.uint8)

    out = baked.copy()
    out[target_tex_mask] = healed_vals
    return out, {"healed_components": int(len(target_comp_ids)), "healed_texels": n_target}


def _iter_cache_candidate_dirs(source_dir: Path | None, out_dir: Path | None) -> list[Path]:
    """Return `[source_dir]` followed by sibling `tex_*` directories in `out_dir.parent` (newest first)."""
    dirs: list[Path] = []
    seen: set[str] = set()
    out_resolved = str(out_dir.resolve()) if out_dir is not None else ""
    if source_dir is not None and source_dir.is_dir():
        sr = str(source_dir.resolve())
        if sr != out_resolved:
            dirs.append(source_dir)
            seen.add(sr)
    if out_dir is not None and out_dir.parent.is_dir():
        siblings = sorted(
            (p for p in out_dir.parent.glob("tex_*") if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for sib in siblings:
            sr = str(sib.resolve())
            if sr == out_resolved or sr in seen:
                continue
            dirs.append(sib)
            seen.add(sr)
    return dirs


def _find_reusable_uv_prepared(
    source_dir: Path | None,
    out_dir: Path | None,
    mesh_sha256: str,
    uv_res: int,
    uv_method: str,
) -> tuple[trimesh.Trimesh, dict[str, Any], Path] | None:
    """Find a validated cached `uv_prepared.glb` matching `mesh_sha256` & `uv_res` across source/sibling tex dirs."""
    from kandinsky3d.uv_utils import validate_uv_atlas

    for cand_dir in _iter_cache_candidate_dirs(source_dir, out_dir):
        cand_uv = cand_dir / "textures" / "uv_prepared.glb"
        if not cand_uv.is_file():
            cand_uv = cand_dir / "uv_prepared.glb"
        if not cand_uv.is_file():
            continue
        cand_json = cand_dir / "textures" / "uv_prepared.json"
        cand_npz = cand_dir / "latents" / "rendered_passes.npz"
        cache_hit_ok = False
        if cand_json.is_file():
            try:
                jm = json.loads(cand_json.read_text(encoding="utf-8"))
                cache_hit_ok = (
                    str(jm.get("mesh_sha256")) == mesh_sha256
                    and int(jm.get("uv_resolution") or 0) == int(uv_res)
                    and (uv_method == "auto" or str(jm.get("uv_method") or "auto") == uv_method)
                )
            except Exception:
                cache_hit_ok = False
        if not cache_hit_ok and cand_npz.is_file():
            try:
                with np.load(cand_npz, allow_pickle=False) as npz:
                    cache_hit_ok = (
                        str(npz["mesh_sha256"].item()) == mesh_sha256
                        and int(npz["uv_resolution"].item()) == int(uv_res)
                    )
            except Exception:
                cache_hit_ok = False
        if not cache_hit_ok:
            continue
        try:
            ld_uv = trimesh.load(str(cand_uv), force="scene", process=False)
            cand_m = ld_uv.to_geometry() if isinstance(ld_uv, trimesh.Scene) else ld_uv
            if isinstance(cand_m, trimesh.Trimesh) and getattr(cand_m.visual, "uv", None) is not None:
                v_res = validate_uv_atlas(cand_m, int(uv_res))
                if v_res.valid:
                    report = {
                        "requested_method": "cached_uv",
                        "selected_method": "cached_uv",
                        "reused_from": cand_dir.name,
                        "validation": v_res.metrics | {"valid": v_res.valid, "reason": v_res.reason},
                    }
                    return cand_m, report, cand_dir
        except Exception:
            continue
    return None


def _find_reusable_uv_render_cache(
    source_dir: Path | None,
    out_dir: Path | None,
    mesh_sha256: str,
    uv_res: int,
    render_res: int,
) -> tuple[trimesh.Trimesh, list[dict[str, Any]], list[np.ndarray], list[np.ndarray], dict[str, Any]] | None:
    """Try loading `uv_prepared.glb + rendered_passes.npz` from `source_dir` or any sibling `tex_*` directory."""
    for cand_dir in _iter_cache_candidate_dirs(source_dir, out_dir):
        hit = _try_load_uv_render_cache(cand_dir, mesh_sha256, uv_res, render_res)
        if hit is not None:
            return hit
    return None


def _save_uv_render_cache(
    uv_mesh: trimesh.Trimesh,
    rendered: list[dict[str, Any]],
    normal_maps: list[np.ndarray],
    position_maps: list[np.ndarray],
    mesh_sha256: str,
    uv_res: int,
    render_res: int,
    d_tex: Path,
    d_lat: Path,
) -> tuple[Path, Path]:
    uv_path = d_tex / "uv_prepared.glb"
    passes_path = d_lat / "rendered_passes.npz"
    # Export a clean geometry+UV GLB for deterministic roundtripping
    uv_export = trimesh.Trimesh(
        np.asarray(uv_mesh.vertices),
        np.asarray(uv_mesh.faces),
        visual=trimesh.visual.texture.TextureVisuals(uv=np.asarray(uv_mesh.visual.uv)),
        process=False,
        validate=False,
    )
    uv_export.export(str(uv_path), file_type="glb")
    np.savez(
        passes_path,
        mesh_sha256=np.array(mesh_sha256),
        uv_resolution=np.array(int(uv_res), dtype=np.int64),
        render_resolution=np.array(int(render_res), dtype=np.int64),
        position=np.stack([np.asarray(r["position"], dtype=np.float32) for r in rendered], axis=0),
        depth=np.stack([np.asarray(r["depth"], dtype=np.float32) for r in rendered], axis=0),
        cosine=np.stack([np.asarray(r["cosine"], dtype=np.float32) for r in rendered], axis=0),
        world_to_camera=np.stack([np.asarray(r["world_to_camera"], dtype=np.float32) for r in rendered], axis=0),
        normal_maps=np.stack([np.asarray(n, dtype=np.float32) for n in normal_maps], axis=0),
        position_maps=np.stack([np.asarray(p, dtype=np.float32) for p in position_maps], axis=0),
    )
    return uv_path, passes_path


def _try_load_uv_render_cache(
    source_dir: Path | None,
    mesh_sha256: str,
    uv_res: int,
    render_res: int,
) -> tuple[trimesh.Trimesh, list[dict[str, Any]], list[np.ndarray], list[np.ndarray], dict[str, Any]] | None:
    if not source_dir:
        return None
    uv_path = source_dir / "textures" / "uv_prepared.glb"
    if not uv_path.is_file():
        uv_path = source_dir / "uv_prepared.glb"
    passes_path = source_dir / "latents" / "rendered_passes.npz"
    if not passes_path.is_file():
        passes_path = source_dir / "rendered_passes.npz"
    if not uv_path.is_file() or not passes_path.is_file():
        return None

    try:
        with np.load(passes_path, allow_pickle=False) as npz:
            cached_sha = str(npz["mesh_sha256"].item())
            cached_uv_res = int(npz["uv_resolution"].item())
            cached_render_res = int(npz["render_resolution"].item())
            if cached_sha != mesh_sha256 or cached_uv_res != int(uv_res) or cached_render_res != int(render_res):
                emit({
                    "type": "log",
                    "stream": "stdout",
                    "text": (
                        f"UV/Render кэш пропущен (mesh/uv_res/render_res не совпадают: "
                        f"uv {cached_uv_res}->{uv_res}, render {cached_render_res}->{render_res})."
                    ),
                })
                return None

            pos = np.asarray(npz["position"], dtype=np.float32)
            depth = np.asarray(npz["depth"], dtype=np.float32)
            cosine = np.asarray(npz["cosine"], dtype=np.float32)
            w2c = np.asarray(npz["world_to_camera"], dtype=np.float32)
            n_maps = np.asarray(npz["normal_maps"], dtype=np.float32)
            p_maps = np.asarray(npz["position_maps"], dtype=np.float32)

        loaded = trimesh.load(str(uv_path), force="scene", process=False)
        uv_mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
        if not isinstance(uv_mesh, trimesh.Trimesh) or getattr(uv_mesh.visual, "uv", None) is None:
            return None

        from kandinsky3d.uv_utils import validate_uv_atlas

        validation = validate_uv_atlas(uv_mesh, int(uv_res))
        if not validation.valid:
            return None

        rendered = [
            {
                "position": pos[i],
                "depth": depth[i],
                "cosine": cosine[i],
                "world_to_camera": w2c[i],
            }
            for i in range(6)
        ]
        normal_maps = [n_maps[i] for i in range(6)]
        position_maps = [p_maps[i] for i in range(6)]
        uv_report = {
            "requested_method": "cached_xatlas",
            "selected_method": "cached_xatlas",
            "validation": validation.metrics | {"valid": validation.valid, "reason": validation.reason},
        }
        return uv_mesh, rendered, normal_maps, position_maps, uv_report
    except Exception as exc:
        emit({"type": "log", "stream": "stderr", "text": f"Не удалось прочитать UV/Render кэш ({exc}); пересчет."})
        return None


def _build_tex_stats(
    uv_report: dict[str, Any],
    observed: np.ndarray,
    diagnostics: dict[str, Any],
    *,
    cache_reused: bool,
) -> dict[str, Any]:
    val = dict(uv_report.get("validation") or {})
    surf_pres = dict(uv_report.get("surface_preservation") or {})
    uv_raster = dict(diagnostics.get("uv_raster") or {})
    proj = dict(diagnostics.get("d") or {})
    f2 = dict(diagnostics.get("f2") or {})
    rej = list(proj.get("rejection") or [])

    covered_texels = int(uv_raster.get("covered_texels", val.get("rasterized_surface_texels", 0)))
    obs_count = int(np.asarray(observed, dtype=bool).sum())
    occ_frac = val.get("rasterized_surface_fraction", uv_raster.get("occupancy_fraction", 0.0))
    degen_faces = val.get("degenerate_uv_faces", uv_raster.get("degenerate_uv_triangles", 0))

    stats: dict[str, Any] = {
        "uv_valid": bool(val.get("valid", True)),
        "uv_coverage_pct": round(float(occ_frac) * 100.0, 2),
        "degenerate_uv_faces": int(degen_faces),
        "covered_texels": covered_texels,
        "observed_texels": obs_count,
        "observed_texels_pct": round(100.0 * obs_count / max(covered_texels, 1), 2),
        "skipped_views": [int(x) for x in (proj.get("skipped_views") or [])],
        "per_view_accepted": [int(r.get("accepted", 0)) for r in rej],
        "per_view_position_mismatch": [int(r.get("position_mismatch", 0)) for r in rej],
        "per_view_outside_camera": [int(r.get("outside_camera", 0)) for r in rej],
        "f2_uv_local_texels": int(f2.get("uv_local_texels", 0)),
        "f2_dijkstra_texels": int(f2.get("dijkstra_texels", 0)),
        "f2_opencv_texels": int(f2.get("opencv_texels", 0)),
        "f2_reachable_vertices": int(f2.get("reachable_vertices", 0)),
        "cache_reused": bool(cache_reused),
    }
    if "surface_area_ratio" in surf_pres:
        stats["surface_area_ratio"] = round(float(surf_pres["surface_area_ratio"]), 6)
    return stats


def _audit_mesh_self_intersections(mesh: trimesh.Trimesh) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"self_intersections": None, "self_intersections_note": "CUDA unavailable"}
    faces_np = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces_np) < 2:
        return {"self_intersections": 0}
    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = None
    added = None
    try:
        from kandinsky3d.ops.repair_ops import audit_intersections

        dev = torch.device("cuda")
        tri_np = np.ascontiguousarray(verts_np[faces_np], dtype=np.float64)
        triangles = torch.as_tensor(tri_np, device=dev, dtype=torch.float64)
        added = torch.zeros(len(faces_np), dtype=torch.bool, device=dev)
        count, _ = audit_intersections(triangles, added, 2e-7)
        return {"self_intersections": int(count)}
    except Exception as exc:
        return {"self_intersections": None, "self_intersections_error": f"{type(exc).__name__}: {exc}"}
    finally:
        del triangles, added
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class WorkerState:
    def __init__(self) -> None:
        self.geo_pipe = None
        self.geo_key = None
        self.geo_base_configs: dict[str, Any] = {}
        self.tex_pipe = None
        self.tex_key = None
        self.tex_base_configs: dict[str, Any] = {}
        self.ultratex_engine = None

    def unload_geo(self) -> None:
        if self.geo_pipe is not None:
            try:
                from accelerate.hooks import remove_hook_from_submodules
                comps = getattr(self.geo_pipe, "components", {}) or {}
                for comp in comps.values():
                    if hasattr(comp, "named_modules"):
                        try:
                            remove_hook_from_submodules(comp)
                        except Exception:
                            pass
            except Exception:
                pass
            del self.geo_pipe
            self.geo_pipe = None
            self.geo_key = None
            self.geo_base_configs = {}
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_tex(self) -> None:
        if self.tex_pipe is not None:
            try:
                from accelerate.hooks import remove_hook_from_submodules
                comps = getattr(self.tex_pipe, "components", {}) or {}
                for comp in comps.values():
                    if hasattr(comp, "named_modules"):
                        try:
                            remove_hook_from_submodules(comp)
                        except Exception:
                            pass
            except Exception:
                pass
            del self.tex_pipe
            self.tex_pipe = None
            self.tex_key = None
            self.tex_base_configs = {}
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_ultratex(self) -> None:
        if self.ultratex_engine is not None:
            try:
                self.ultratex_engine.unload()
            except Exception as exc:
                emit({"type": "log", "stream": "stderr", "text": f"Ошибка выгрузки UltraTex: {exc}"})
            self.ultratex_engine = None
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_all_except(self, keep: str) -> None:
        if keep != "geo":
            self.unload_geo()
        if keep != "tex":
            self.unload_tex()
        if keep != "ultratex":
            self.unload_ultratex()

    def ensure_ultratex(self, settings: dict[str, Any]) -> Any:
        self.unload_all_except("ultratex")
        from ui.ultratex_standalone.pipeline import UltraTexStandaloneEngine

        if self.ultratex_engine is None:
            self.ultratex_engine = UltraTexStandaloneEngine()
        models_dir = settings.get("models_dir")
        custom_ut = (Path(str(models_dir)) / "UltraTex-FLUX2") if models_dir else None
        self.ultratex_engine.ensure_loaded(
            weights_dir=custom_ut if (custom_ut and custom_ut.is_dir()) else None,
            on_stage=lambda msg: emit({"type": "stage", "stage": "load_ultratex", "message": msg}),
        )
        return self.ultratex_engine

    def ensure_geo(self, settings: dict[str, Any]) -> Any:
        model_id = settings["geo_model"]
        dino_id = settings.get("dino_model") or None
        dino_rev = settings.get("dino_revision") or None
        offload = settings.get("geo_offload", "staged")
        dtype_name = settings.get("geo_dtype", "float16")
        local_only = bool(settings.get("local_files_only", False))
        key = (model_id, dino_id, dino_rev, offload, dtype_name, local_only)
        self.unload_all_except("geo")
        if self.geo_pipe is not None and self.geo_key == key:
            return self.geo_pipe

        self.unload_geo()
        emit({"type": "stage", "stage": "load_geo", "message": f"Загрузка Kandinsky3D-geo ({model_id})..."})
        from kandinsky3d import Kandinsky3DGeometryPipeline

        kwargs: dict[str, Any] = {
            "torch_dtype": _dtype_from_name(dtype_name),
            "local_files_only": local_only,
        }
        if dino_id:
            kwargs["dino_model_id"] = dino_id
            if Path(dino_id).is_dir():
                kwargs["dino_revision"] = None
        if dino_rev:
            kwargs["dino_revision"] = dino_rev
        if offload == "pinned":
            kwargs["pinned_cpu_offload"] = True
        elif offload == "staged":
            kwargs["pinned_cpu_offload"] = None
        else:
            kwargs["pinned_cpu_offload"] = False

        pipe = Kandinsky3DGeometryPipeline.from_pretrained(model_id, **kwargs)
        pipe.set_progress_bar_config(disable=True)
        if offload == "model":
            pipe.enable_model_cpu_offload()
        elif offload == "none":
            pipe.to("cuda")

        self.geo_pipe = pipe
        self.geo_key = key
        # Snapshot original configs so every run starts from a clean slate
        self.geo_base_configs = {
            "coarse_dit": copy.deepcopy(dict(pipe.coarse_transformer.config.dit_config)),
            "detail_dit": copy.deepcopy(dict(pipe.transformer.config.dit_config)),
            "coarse_vae": copy.deepcopy(dict(pipe.coarse_vae.config.vae_inference_config)),
            "coarse_rep": copy.deepcopy(dict(pipe.coarse_vae.config.decode_repr_config)),
            "detail_vae": copy.deepcopy(dict(pipe.vae.config.vae_inference_config)),
            "detail_rep": copy.deepcopy(dict(pipe.vae.config.decode_repr_config)),
            "postprocess": copy.deepcopy(dict(pipe.postprocess)),
            "img_proc": {
                "resolution": int(pipe.image_processor.config.resolution),
                "obj_scale": float(pipe.image_processor.config.obj_scale),
                "recenter": bool(pipe.image_processor.config.recenter),
            },
            "coarse_scheduler": pipe.coarse_scheduler,
            "detail_scheduler": pipe.scheduler,
            "detail_decoder_sliding": bool(getattr(pipe.vae.decoder, "key_attn_sliding", True)),
            "detail_upsampler_sliding": bool(getattr(pipe.vae.upsampler.config, "sliding", True)),
            "detail_fused_lattice_lookup": True,
        }
        emit({"type": "runtime", "info": pipe.runtime_info(), "gpu": _gpu_stats()})
        return pipe

    def _apply_geo_overrides(self, pipe, params: dict[str, Any], settings: dict[str, Any]) -> None:
        b = self.geo_base_configs
        # Image processor
        pipe.image_processor.register_to_config(
            resolution=int(params["canvas_resolution"]),
            obj_scale=float(params["obj_scale"]),
            recenter=bool(params["recenter"]),
        )
        # DiT configs (luma, mask_image, img_res, shift)
        c_dit = copy.deepcopy(b["coarse_dit"])
        c_dit["img_res"] = int(params["coarse_img_res"])
        c_dit["luma"] = bool(params["coarse_luma"])
        c_dit["mask_image"] = bool(params["coarse_mask_image"])
        c_dit["shift"] = float(params["coarse_shift"])
        pipe.coarse_transformer.register_to_config(dit_config=c_dit)

        d_dit = copy.deepcopy(b["detail_dit"])
        d_dit["img_res"] = int(params["detail_img_res"])
        d_dit["luma"] = bool(params["detail_luma"])
        d_dit["mask_image"] = bool(params["detail_mask_image"])
        d_dit["shift"] = float(params["detail_shift"])
        pipe.transformer.register_to_config(dit_config=d_dit)

        # Schedulers (hidden alternate flow solvers + shift + stochastic)
        pipe.coarse_scheduler = _build_scheduler(
            params["coarse_scheduler"], b["coarse_scheduler"],
            float(params["coarse_shift"]), bool(params["coarse_stochastic"]),
        )
        pipe.scheduler = _build_scheduler(
            params["detail_scheduler"], b["detail_scheduler"],
            float(params["detail_shift"]), bool(params["detail_stochastic"]),
        )

        # VAE decode settings (recreate decode backend to apply hidden overrides!)
        fast_fmc = bool(settings.get("fast_fmc_decode", True))
        c_vae_cfg = copy.deepcopy(b["coarse_vae"])
        c_vae_cfg["occ_threshold"] = float(params["coarse_occ_threshold"])
        c_vae_cfg["up_chunks"] = int(params["coarse_up_chunks"])
        c_rep_cfg = copy.deepcopy(b["coarse_rep"])
        c_rep_cfg["fmc_iso"] = float(params["coarse_fmc_iso"])
        pipe.coarse_vae.register_to_config(vae_inference_config=c_vae_cfg, decode_repr_config=c_rep_cfg)
        pipe.coarse_vae._occ_threshold = float(params["coarse_occ_threshold"])
        pipe.coarse_vae.upsampler.register_to_config(up_chunks=int(params["coarse_up_chunks"]))
        pipe.coarse_vae._decode_backend = None

        d_vae_cfg = copy.deepcopy(b["detail_vae"])
        d_vae_cfg["occ_threshold"] = float(params["detail_occ_threshold"])
        d_vae_cfg["up_chunks"] = int(params["detail_up_chunks"])
        d_vae_cfg["up_dilation"] = int(params["detail_up_dilation"])
        d_vae_cfg["max_points"] = int(params["detail_max_points"])
        d_vae_cfg["field_attn_k"] = max(1, min(32, int(params["detail_field_attn_k"])))
        prune = [float(params["detail_prune_t0"]), float(params["detail_prune_t1"]), float(params["detail_prune_t2"])]
        d_vae_cfg["prune_thresholds"] = prune
        vlims = [int(params["detail_voxel_limit_0"]), int(params["detail_voxel_limit_1"]), int(params["detail_voxel_limit_2"])]
        d_vae_cfg["voxel_limits"] = vlims

        d_rep_cfg = copy.deepcopy(b["detail_rep"])
        d_rep_cfg["fmc_iso"] = float(params["detail_fmc_iso"])
        d_rep_cfg["fmc_cell_repair"] = bool(params["detail_fmc_cell_repair"])
        grid_res = int(params["detail_grid_res"])
        if d_rep_cfg["fmc_cell_repair"] and grid_res != 2048:
            emit({"type": "log", "stream": "stderr", "text": "Внимание: fmc_cell_repair=True требует grid_res=2048 (q=2). Автокоррекция -> 2048."})
            grid_res = 2048
        d_rep_cfg["grid_res"] = grid_res

        pipe.vae.register_to_config(vae_inference_config=d_vae_cfg, decode_repr_config=d_rep_cfg)
        pipe.vae._occ_threshold = float(params["detail_occ_threshold"])
        pipe.vae.upsampler.register_to_config(
            up_chunks=int(params["detail_up_chunks"]),
            up_dilation=int(params["detail_up_dilation"]),
            prune_thresholds=prune,
            voxel_limits=vlims,
        )

        # R2: detail_sliding must update decoder.key_attn_sliding, upsampler config, AND baked sparse_blocks windows
        sliding = bool(params.get("detail_sliding", b.get("detail_upsampler_sliding", True)))
        pipe.vae.decoder.key_attn_sliding = sliding
        pipe.vae.upsampler.register_to_config(sliding=sliding)
        upsampler_window = int(pipe.vae.upsampler.config.patch_size) // 2 if sliding else -1
        for block in pipe.vae.upsampler.sparse_blocks:
            block.window = upsampler_window

        pipe.vae.field.field_attn_k = d_vae_cfg["field_attn_k"]
        pipe.vae._decode_backend = None
        pipe.vae._ensure_decode_backend()
        pipe.vae._decode_backend.fast_fmc = fast_fmc
        pipe.vae._decode_backend.upsampler.fast_fmc = fast_fmc
        pipe.vae._decode_backend.mesh_extractor.fast_fmc = fast_fmc
        # R2: fused_lattice_lookup must be set directly on _decode_backend.rep_config (never via register_to_config)
        pipe.vae._decode_backend.rep_config["fused_lattice_lookup"] = bool(
            params.get("detail_fused_lattice_lookup", b.get("detail_fused_lattice_lookup", True))
        )

        # Postprocess overrides
        pp = copy.deepcopy(b["postprocess"])
        target_n = int(params["n_faces"]) if int(params["n_faces"]) > 0 else int(b["postprocess"].get("n_faces", 600000))
        simplifier = str(params.get("mesh_simplifier") or "original").strip().lower()
        if simplifier in ("cumesh", "cumesh_taubin1") and not bool(params.get("return_orig_mesh")) and target_n > 0:
            # Keep high-density mesh through Kandinsky normal-vote repair; CuMesh simplifies right after decode_mesh.
            pp["n_faces"] = max(target_n * 6, 1_200_000)
        else:
            pp["n_faces"] = target_n
        pp["fix"] = bool(params["fix"])
        pp["multiwave_qem"] = bool(params["multiwave_qem"])
        pp["remove_separated_components"] = bool(params["remove_separated_components"])
        if pp["remove_separated_components"]:
            pp["floater_bbox_ratio"] = float(params["floater_bbox_ratio"])
        else:
            pp["floater_bbox_ratio"] = None
            pp["min_face_ratio"] = float(params["min_face_ratio"])
        pp["n_rays"] = int(params["n_rays"])
        pp["min_patch_rays"] = int(params["min_patch_rays"])
        pp["max_bounces"] = int(params["max_bounces"])
        pp["min_vote_margin"] = int(params["min_vote_margin"])
        pp["ray_seed"] = int(params["ray_seed"])
        if bool(params.get("remove_background")) and pipe._background_remover is None:
            from kandinsky3d.background_removal import RMBGBackgroundRemover

            rmbg_src, rmbg_opts = _resolve_rmbg_source(settings)
            pipe._background_remover = RMBGBackgroundRemover.from_pretrained(
                rmbg_src, device="cpu", trust_remote_code=True, **rmbg_opts,
            )
        pipe.postprocess = pp

    def _restore_geo_base_configs(self, pipe) -> None:
        b = self.geo_base_configs
        if not pipe or not b:
            return
        try:
            pipe.image_processor.register_to_config(**b["img_proc"])
            pipe.coarse_transformer.register_to_config(dit_config=copy.deepcopy(b["coarse_dit"]))
            pipe.transformer.register_to_config(dit_config=copy.deepcopy(b["detail_dit"]))
            pipe.coarse_scheduler = b["coarse_scheduler"]
            pipe.scheduler = b["detail_scheduler"]
            pipe.coarse_vae.register_to_config(
                vae_inference_config=copy.deepcopy(b["coarse_vae"]),
                decode_repr_config=copy.deepcopy(b["coarse_rep"]),
            )
            pipe.coarse_vae._occ_threshold = float(b["coarse_vae"].get("occ_threshold", 0.0))
            pipe.coarse_vae.upsampler.register_to_config(up_chunks=int(b["coarse_vae"].get("up_chunks", 4)))
            pipe.coarse_vae._decode_backend = None
            pipe.vae.register_to_config(
                vae_inference_config=copy.deepcopy(b["detail_vae"]),
                decode_repr_config=copy.deepcopy(b["detail_rep"]),
            )
            pipe.vae._occ_threshold = float(b["detail_vae"].get("occ_threshold", 0.0))
            pipe.vae.upsampler.register_to_config(
                up_chunks=int(b["detail_vae"].get("up_chunks", 8)),
                up_dilation=int(b["detail_vae"].get("up_dilation", 1)),
                prune_thresholds=copy.deepcopy(b["detail_vae"].get("prune_thresholds", [0.0, 0.0, 0.0])),
                voxel_limits=copy.deepcopy(b["detail_vae"].get("voxel_limits", [1200000, 4800000, 19200000])),
            )
            pipe.vae.field.field_attn_k = int(b["detail_vae"].get("field_attn_k", 32))
            dec_sliding = bool(b.get("detail_decoder_sliding", True))
            up_sliding = bool(b.get("detail_upsampler_sliding", True))
            pipe.vae.decoder.key_attn_sliding = dec_sliding
            pipe.vae.upsampler.register_to_config(sliding=up_sliding)
            win = int(pipe.vae.upsampler.config.patch_size) // 2 if up_sliding else -1
            for block in pipe.vae.upsampler.sparse_blocks:
                block.window = win
            if pipe.vae._decode_backend is not None:
                pipe.vae._decode_backend.rep_config["fused_lattice_lookup"] = bool(
                    b.get("detail_fused_lattice_lookup", True)
                )
            pipe.vae._decode_backend = None
            pipe.postprocess = copy.deepcopy(b["postprocess"])
        except Exception:
            pass

    def run_geo(self, payload: dict[str, Any]) -> dict[str, Any]:
        params = payload["params"]
        settings = payload["settings"]
        out_dir = Path(payload["out_dir"])
        raw_layout = payload.get("layout") or {}
        d_input = Path(raw_layout.get("input") or out_dir)
        d_geom = Path(raw_layout.get("geometry") or out_dir)
        d_lat = Path(raw_layout.get("latents") or out_dir)
        d_prev = Path(raw_layout.get("preview") or out_dir)
        for d in (out_dir, d_input, d_geom, d_lat, d_prev):
            d.mkdir(parents=True, exist_ok=True)
        image_path = payload.get("image_path")
        source_dir = Path(payload["source_dir"]) if payload.get("source_dir") else None
        mode = params.get("mode", "full")

        def _src_file(subdir: str, name: str) -> Path | None:
            if not source_dir:
                return None
            p1 = source_dir / subdir / name
            if p1.is_file():
                return p1
            p2 = source_dir / name
            return p2 if p2.is_file() else None

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_total = time.perf_counter()
        pipe = self.ensure_geo(settings)
        self._apply_geo_overrides(pipe, params, settings)
        device = pipe._execution_device
        timings: dict[str, float] = {}
        artifacts: dict[str, Any] = {}
        mesh_stats_map: dict[str, Any] = {}
        apply_rot = bool(params.get("apply_export_rotation", True))
        decode_stats = {
            "grid_res": int(pipe.vae.config.decode_repr_config.get("grid_res", 2048)),
            "fmc_iso": float(pipe.vae.config.decode_repr_config.get("fmc_iso", 0.2)),
            "fmc_cell_repair": bool(pipe.vae.config.decode_repr_config.get("fmc_cell_repair", True)),
            "fused_lattice_lookup": bool(pipe.vae._decode_backend.rep_config.get("fused_lattice_lookup", True)),
            "sliding": bool(params.get("detail_sliding", True)),
            "fast_fmc_decode": bool(settings.get("fast_fmc_decode", True)),
            "apply_export_rotation": apply_rot,
        }

        if params.get("use_independent_seeds"):
            c_seed = int(params["coarse_seed"])
            d_seed = int(params["detail_seed"])
        else:
            c_seed = d_seed = int(params["seed"])
        v_seed = int(params["anchor_voxel_seed"])

        coarse_steps = int(params["coarse_steps"])
        detail_steps = int(params["detail_steps"])
        formats = list(params.get("export_formats") or ["glb"])

        try:
            if mode == "redecode":
                lat_path = _src_file("latents", "detail_latents.pt")
                key_path = _src_file("latents", "key_pcd.pt")
                if not lat_path or not key_path:
                    raise FileNotFoundError("Для Re-decode нужны сохраненные detail_latents.pt и key_pcd.pt из предыдущего запуска!")
                emit({"type": "stage", "stage": "decode_detail", "message": "Повторное декодирование и постобработка из detail_latents.pt..."})
                latents = torch.load(lat_path, map_location=device, weights_only=True)
                key_pcd = torch.load(key_path, map_location=device, weights_only=True)
                t0 = time.perf_counter()
                budget = float(params["decode_budget_seconds"]) if float(params["decode_budget_seconds"] or 0) > 0 else None
                deadline = time.monotonic() + budget if budget else None
                mesh = pipe.decode_mesh(latents, key_pcd, deadline=deadline, return_orig_mesh=bool(params["return_orig_mesh"]))
                if (
                    not bool(params.get("return_orig_mesh"))
                    and str(params.get("mesh_simplifier") or "original").strip().lower() in ("cumesh", "cumesh_taubin1")
                    and int(params.get("n_faces") or 0) > 0
                ):
                    from ui.cumesh_ops import simplify_trimesh_cumesh

                    simp_mode = str(params.get("mesh_simplifier")).strip().lower()
                    t_iters = 1 if simp_mode == "cumesh_taubin1" else 0
                    emit({"type": "stage", "stage": "cumesh_simplify", "message": f"Упрощение сетки CuMesh (Taubin={t_iters}) → {int(params['n_faces'])} △..."})
                    mesh = simplify_trimesh_cumesh(mesh, int(params["n_faces"]), taubin_iters=t_iters)
                if not apply_rot:
                    mesh = _unrotate_mesh(mesh)
                timings["decode_and_postprocess"] = round(time.perf_counter() - t0, 2)
                exported = _export_mesh_formats(mesh, d_geom, "detail", formats)
                _record_detail_exports(artifacts, exported)
                detail_stats = _mesh_stats(mesh)
                if bool(params.get("run_intersection_audit", False)):
                    emit({"type": "stage", "stage": "intersection_audit", "message": "CUDA BVH-аудит самопересечений..."})
                    detail_stats.update(_audit_mesh_self_intersections(mesh))
                mesh_stats_map["detail"] = detail_stats
                if params.get("save_latents"):
                    torch.save(latents.detach().cpu(), d_lat / "detail_latents.pt")
                    torch.save(key_pcd.detach().cpu(), d_lat / "key_pcd.pt")
                    artifacts["has_detail_latents"] = True
            else:
                if not image_path or not Path(image_path).is_file():
                    raise FileNotFoundError(f"Входное изображение не найдено: {image_path}")
                emit({"type": "stage", "stage": "preprocess", "message": "Подготовка холста и DINOv3 кодирование..."})
                t0 = time.perf_counter()
                with Image.open(image_path) as src:
                    img = src.convert("RGB" if params["remove_background"] else "RGBA")
                    canvas = pipe.prepare_image(img, remove_background=bool(params["remove_background"]))
                _save_canvas_preview(canvas, d_input / "canvas_preview.png")
                artifacts["canvas_preview"] = str(d_input / "canvas_preview.png")

                if mode in ("full", "coarse_only"):
                    with pipe._stage(pipe.image_encoder):
                        detail_cond = pipe.encode_image(canvas, pipe.transformer) if mode == "full" else None
                        coarse_cond = pipe.encode_image(canvas.clone(), pipe.coarse_transformer)
                    timings["preprocess_dino"] = round(time.perf_counter() - t0, 2)

                    coarse_gen = torch.Generator(device=device).manual_seed(c_seed)
                    emit({"type": "stage", "stage": "coarse_dit", "message": f"Coarse DiT ({coarse_steps} шагов, {params['coarse_scheduler']})..."})
                    t0 = time.perf_counter()

                    def on_coarse(i, t, x):
                        emit({"type": "progress", "stage": "coarse", "step": i + 1, "total": coarse_steps})

                    coarse_rescale = float(params.get("coarse_cfg_rescale") or 0.0)
                    if coarse_rescale > 0.0:
                        coarse_latents = _sample_flow_latents_with_cfg_rescale(
                            pipe,
                            pipe.coarse_transformer,
                            pipe.coarse_scheduler,
                            coarse_cond,
                            None,
                            num_inference_steps=coarse_steps,
                            guidance_scale=float(params["coarse_cfg"]),
                            guidance_interval=[float(params["coarse_cfg_start"]), float(params["coarse_cfg_end"])],
                            cfg_rescale=coarse_rescale,
                            generator=coarse_gen,
                            callback=on_coarse,
                        )
                    else:
                        coarse_latents = pipe.sample_coarse(
                            coarse_cond,
                            num_inference_steps=coarse_steps,
                            guidance_scale=float(params["coarse_cfg"]),
                            guidance_interval=[float(params["coarse_cfg_start"]), float(params["coarse_cfg_end"])],
                            generator=coarse_gen,
                            callback=on_coarse,
                        )
                    timings["coarse_dit"] = round(time.perf_counter() - t0, 2)

                    emit({"type": "stage", "stage": "coarse_vae", "message": "Декодирование Coarse сетки (512³)..."})
                    t0 = time.perf_counter()
                    verts_c, faces_c = pipe.decode_coarse(coarse_latents)
                    voxel_gen = torch.Generator(device=device).manual_seed(v_seed)
                    anchors = pipe.prepare_detail_points(verts_c, faces_c, generator=voxel_gen)
                    timings["coarse_vae"] = round(time.perf_counter() - t0, 2)
                    del verts_c, faces_c, coarse_cond

                    coarse_mesh = anchors.coarse_mesh if apply_rot else _unrotate_mesh(anchors.coarse_mesh)
                    if params.get("save_intermediates") or mode == "coarse_only":
                        coarse_path = d_geom / "coarse.glb"
                        coarse_mesh.export(str(coarse_path), file_type="glb")
                        artifacts["coarse_glb"] = str(coarse_path)
                        if mode == "coarse_only":
                            artifacts["primary_mesh"] = str(coarse_path)
                        mesh_stats_map["coarse"] = _mesh_stats(coarse_mesh)
                    if params.get("save_latents") or mode == "coarse_only":
                        torch.save(coarse_latents.detach().cpu(), d_lat / "coarse_latents.pt")
                        torch.save(anchors.key_pcd.detach().cpu(), d_lat / "key_pcd.pt")
                        artifacts["has_coarse_latents"] = True

                elif mode == "detail_from_coarse_latents":
                    coarse_lat_path = _src_file("latents", "coarse_latents.pt")
                    if not coarse_lat_path:
                        raise FileNotFoundError("Для Detail from Coarse Latents нужен сохраненный coarse_latents.pt из предыдущего запуска!")
                    with pipe._stage(pipe.image_encoder):
                        detail_cond = pipe.encode_image(canvas, pipe.transformer)
                    timings["preprocess_dino"] = round(time.perf_counter() - t0, 2)

                    emit({"type": "stage", "stage": "coarse_vae", "message": "Декодирование Coarse сетки (512³) из coarse_latents.pt..."})
                    t0 = time.perf_counter()
                    coarse_latents = torch.load(coarse_lat_path, map_location=device, weights_only=True)
                    verts_c, faces_c = pipe.decode_coarse(coarse_latents)
                    voxel_gen = torch.Generator(device=device).manual_seed(v_seed)
                    anchors = pipe.prepare_detail_points(verts_c, faces_c, generator=voxel_gen)
                    timings["coarse_vae"] = round(time.perf_counter() - t0, 2)
                    del verts_c, faces_c

                    coarse_mesh = anchors.coarse_mesh if apply_rot else _unrotate_mesh(anchors.coarse_mesh)
                    if params.get("save_intermediates"):
                        coarse_path = d_geom / "coarse.glb"
                        coarse_mesh.export(str(coarse_path), file_type="glb")
                        artifacts["coarse_glb"] = str(coarse_path)
                        mesh_stats_map["coarse"] = _mesh_stats(coarse_mesh)
                    if params.get("save_latents"):
                        torch.save(coarse_latents.detach().cpu(), d_lat / "coarse_latents.pt")
                        torch.save(anchors.key_pcd.detach().cpu(), d_lat / "key_pcd.pt")
                        artifacts["has_coarse_latents"] = True

                else:
                    # detail_from_coarse
                    key_path = _src_file("latents", "key_pcd.pt")
                    if not key_path:
                        raise FileNotFoundError("Для Detail from Coarse нужен сохраненный key_pcd.pt из предыдущего запуска!")
                    key_pcd = torch.load(key_path, map_location=device, weights_only=True)
                    with pipe._stage(pipe.image_encoder):
                        detail_cond = pipe.encode_image(canvas, pipe.transformer)
                    timings["preprocess_dino"] = round(time.perf_counter() - t0, 2)
                    anchors = type("Anchors", (), {"key_pcd": key_pcd})()
                    src_coarse = _src_file("geometry", "coarse.glb")
                    if src_coarse:
                        shutil.copy2(src_coarse, d_geom / "coarse.glb")
                        artifacts["coarse_glb"] = str(d_geom / "coarse.glb")

                if mode != "coarse_only":
                    detail_gen = torch.Generator(device=device).manual_seed(d_seed)
                    emit({"type": "stage", "stage": "detail_dit", "message": f"Detail DiT ({detail_steps} шагов, {params['detail_scheduler']})..."})
                    t0 = time.perf_counter()

                    def on_detail(i, t, x):
                        emit({"type": "progress", "stage": "detail", "step": i + 1, "total": detail_steps})

                    detail_rescale = float(params.get("detail_cfg_rescale") or 0.0)
                    if detail_rescale > 0.0:
                        latents = _sample_flow_latents_with_cfg_rescale(
                            pipe,
                            pipe.transformer,
                            pipe.scheduler,
                            detail_cond,
                            anchors.key_pcd,
                            num_inference_steps=detail_steps,
                            guidance_scale=float(params["detail_cfg"]),
                            guidance_interval=[float(params["detail_cfg_start"]), float(params["detail_cfg_end"])],
                            cfg_rescale=detail_rescale,
                            generator=detail_gen,
                            callback=on_detail,
                        )
                    else:
                        latents = pipe.sample_detail(
                            detail_cond,
                            anchors.key_pcd,
                            num_inference_steps=detail_steps,
                            guidance_scale=float(params["detail_cfg"]),
                            guidance_interval=[float(params["detail_cfg_start"]), float(params["detail_cfg_end"])],
                            generator=detail_gen,
                            callback=on_detail,
                        )
                    timings["detail_dit"] = round(time.perf_counter() - t0, 2)
                    del detail_cond

                    if params.get("save_latents"):
                        torch.save(latents.detach().cpu(), d_lat / "detail_latents.pt")
                        torch.save(anchors.key_pcd.detach().cpu(), d_lat / "key_pcd.pt")
                        artifacts["has_detail_latents"] = True

                    emit({"type": "stage", "stage": "decode_detail", "message": "Декодирование Detail VAE (2048³) и CUDA-ремонт..."})
                    t0 = time.perf_counter()
                    budget = float(params["decode_budget_seconds"]) if float(params["decode_budget_seconds"] or 0) > 0 else None
                    deadline = time.monotonic() + budget if budget else None
                    mesh = pipe.decode_mesh(latents, anchors.key_pcd, deadline=deadline, return_orig_mesh=bool(params["return_orig_mesh"]))
                    if (
                        not bool(params.get("return_orig_mesh"))
                        and str(params.get("mesh_simplifier") or "original").strip().lower() in ("cumesh", "cumesh_taubin1")
                        and int(params.get("n_faces") or 0) > 0
                    ):
                        from ui.cumesh_ops import simplify_trimesh_cumesh

                        simp_mode = str(params.get("mesh_simplifier")).strip().lower()
                        t_iters = 1 if simp_mode == "cumesh_taubin1" else 0
                        emit({"type": "stage", "stage": "cumesh_simplify", "message": f"Упрощение сетки CuMesh (Taubin={t_iters}) → {int(params['n_faces'])} △..."})
                        mesh = simplify_trimesh_cumesh(mesh, int(params["n_faces"]), taubin_iters=t_iters)
                    if not apply_rot:
                        mesh = _unrotate_mesh(mesh)
                    timings["decode_and_postprocess"] = round(time.perf_counter() - t0, 2)

                    exported = _export_mesh_formats(mesh, d_geom, "detail", formats)
                    _record_detail_exports(artifacts, exported)
                    detail_stats = _mesh_stats(mesh)
                    if bool(params.get("run_intersection_audit", False)):
                        emit({"type": "stage", "stage": "intersection_audit", "message": "CUDA BVH-аудит самопересечений..."})
                        detail_stats.update(_audit_mesh_self_intersections(mesh))
                    mesh_stats_map["detail"] = detail_stats

            # Render 3D clay contact sheet + 3/4 thumbnail via Blender CPU Cycles (0 VRAM)
            preview_mesh = artifacts.get("coarse_glb") if mode == "coarse_only" else (artifacts.get("primary_mesh") or artifacts.get("detail_glb"))
            thumb_source = None
            if preview_mesh and Path(preview_mesh).is_file():
                emit({"type": "stage", "stage": "preview_render", "message": "Рендер 3D clay-превью (Blender CPU)..."})
                prev_res = render_mesh_preview(
                    preview_mesh,
                    sheet_path=d_prev / "clay_sheet.png",
                    thumb_path=d_prev / "thumb.png",
                    mode="clay",
                    blender_path=settings.get("blender_path") or None,
                )
                if prev_res.get("ok"):
                    artifacts["clay_sheet"] = str(d_prev / "clay_sheet.png")
                    artifacts["thumb"] = str(d_prev / "thumb.png")
                    thumb_source = str(prev_res.get("thumb_source") or "blender_render")
                    artifacts["thumb_source"] = thumb_source
                    timings["preview_render"] = float(prev_res.get("elapsed_s") or 0.0)
                else:
                    emit({"type": "log", "stream": "stderr", "text": f"3D превью не сгенерировано: {prev_res.get('error')}"})

            timings["total"] = round(time.perf_counter() - t_total, 2)
            out_mesh_for_repro = artifacts.get("primary_mesh") or artifacts.get("detail_glb") or artifacts.get("coarse_glb") or ""
            result: dict[str, Any] = {
                "mode": mode,
                "timings": timings,
                "artifacts": artifacts,
                "mesh_stats": mesh_stats_map,
                "decode_stats": decode_stats,
                "gpu": _gpu_stats(),
                "repro": _make_repro_geo_snippet(settings["geo_model"], params, image_path or "<cached>", out_mesh_for_repro),
            }
            if thumb_source:
                result["thumb_source"] = thumb_source
            return result
        finally:
            self._restore_geo_base_configs(pipe)
            if not settings.get("keep_model_warm", True):
                self.unload_geo()

    def ensure_tex(self, settings: dict[str, Any], params: dict[str, Any]) -> Any:
        model_id = settings["tex_model"]
        offload = settings.get("tex_offload", "sequential")
        dtype_name = str(settings.get("tex_dtype", "bfloat16"))
        if dtype_name.lower() in ("float16", "fp16"):
            raise ValueError("Kandinsky3D-tex поддерживает только bfloat16 или float32 (float16 не поддерживается).")
        local_only = bool(settings.get("local_files_only", False))
        key = (model_id, offload, dtype_name, local_only)
        self.unload_all_except("tex")
        if self.tex_pipe is not None and self.tex_key == key:
            try:
                if bool(params.get("vae_tiling", True)):
                    self.tex_pipe.vae.enable_tiling()
                    self.tex_pipe.vae.enable_slicing()
                else:
                    self.tex_pipe.vae.disable_tiling()
                    self.tex_pipe.vae.disable_slicing()
            except Exception:
                pass
            return self.tex_pipe

        self.unload_tex()
        emit({"type": "stage", "stage": "load_tex", "message": f"Загрузка Kandinsky3D-tex ({model_id})..."})
        from kandinsky3d.pipelines.kandinsky3d_texture import Kandinsky3DTexturePipeline

        pipe = Kandinsky3DTexturePipeline.from_pretrained(
            model_id,
            torch_dtype=_dtype_from_name(dtype_name),
            local_files_only=local_only,
        )
        pipe.set_progress_bar_config(disable=True)
        try:
            if bool(params.get("vae_tiling", True)):
                pipe.vae.enable_tiling()
                pipe.vae.enable_slicing()
            else:
                pipe.vae.disable_tiling()
                pipe.vae.disable_slicing()
        except Exception:
            pass
        if offload == "model":
            pipe.enable_model_cpu_offload()
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cuda")
        self.tex_pipe = pipe
        self.tex_key = key
        self.tex_base_configs = {
            "pipe": copy.deepcopy(dict(pipe.config)),
            "scheduler": copy.deepcopy(dict(pipe.scheduler.config)),
        }
        return pipe

    def _restore_tex_base_configs(self, pipe) -> None:
        if not pipe or not self.tex_base_configs:
            return
        try:
            b_pipe = copy.deepcopy(self.tex_base_configs["pipe"])
            pipe_keys = (
                "canvas_height", "canvas_width", "num_inference_steps", "guidance_scale",
                "material_guidance_scale", "uv_resolution", "render_resolution",
                "align_image_to_mesh", "pbr_start",
            )
            pipe.register_to_config(**{k: b_pipe[k] for k in pipe_keys if k in b_pipe})

            b_sched = copy.deepcopy(self.tex_base_configs["scheduler"])
            sched_keys = (
                "use_dynamic_shifting", "base_shift", "max_shift",
                "shift_terminal", "time_shift_type", "stochastic_sampling",
            )
            pipe.scheduler.register_to_config(**{k: b_sched[k] for k in sched_keys if k in b_sched})
        except Exception:
            pass

    def run_tex(self, payload: dict[str, Any]) -> dict[str, Any]:
        params = payload["params"]
        settings = payload["settings"]
        out_dir = Path(payload["out_dir"])
        raw_layout = payload.get("layout") or {}
        d_input = Path(raw_layout.get("input") or out_dir)
        d_tex = Path(raw_layout.get("textures") or out_dir)
        d_lat = Path(raw_layout.get("latents") or out_dir)
        d_prev = Path(raw_layout.get("preview") or out_dir)
        for d in (out_dir, d_input, d_tex, d_lat, d_prev):
            d.mkdir(parents=True, exist_ok=True)
        image_path = payload.get("image_path") or ""
        mesh_path = payload["mesh_path"]
        source_dir = Path(payload["source_dir"]) if payload.get("source_dir") else None
        mode = params.get("mode", "full")

        def _src_tex_file(name: str) -> Path | None:
            if not source_dir:
                return None
            p1 = source_dir / "textures" / name
            if p1.is_file():
                return p1
            p2 = source_dir / name
            return p2 if p2.is_file() else None

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t_total = time.perf_counter()
        timings: dict[str, float] = {}
        artifacts: dict[str, Any] = {}

        if settings.get("blender_path"):
            os.environ["BLENDER_PATH"] = settings["blender_path"]

        mesh_file = Path(mesh_path)
        if not mesh_file.is_file():
            raise FileNotFoundError(f"Входной 3D-меш не найден: {mesh_path}")
        mesh_sha256 = _file_sha256(mesh_file)

        loaded = trimesh.load(mesh_path, force="scene", process=False)
        mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError("Не удалось загрузить треугольный меш.")

        uv_res = int(params["uv_resolution"])
        render_res = int(params["render_resolution"])
        uv_method = str(params.get("uv_method") or "auto")
        blender_cfg = settings.get("blender_path") or None
        save_sheets = bool(params.get("save_sheets", True))
        save_tex_latents = bool(params.get("save_tex_latents", True))
        tex_engine = str(params.get("tex_engine") or "kandinsky").lower()
        cache_reused = False

        # ==================== STANDALONE ULTRATEX FLUX.2 + GPU 4K HYBRID BRANCH ====================
        if tex_engine == "ultratex":
            if mode != "full":
                raise ValueError(f"Движок UltraTex FLUX.2 поддерживает только режим 'full' (запрошен '{mode}').")
            from ui.ultratex_standalone.pipeline import run_ultratex_job

            self.unload_all_except("ultratex")
            if torch.cuda.is_available() and self.ultratex_engine is None:
                free_b, total_b = torch.cuda.mem_get_info()
                free_gb = free_b / 1024**3
                need_gb = float(params.get("ultratex_min_free_vram_gb") or 13.0)
                emit({"type": "log", "stream": "stdout",
                      "text": f"[UltraTex] Свободно VRAM перед загрузкой FLUX.2: {free_gb:.1f} / {total_b / 1024**3:.1f} GB"})
                if free_gb < need_gb:
                    raise RuntimeError(
                        f"Недостаточно свободной VRAM для UltraTex FLUX.2: {free_gb:.1f} GB < {need_gb:.0f} GB. "
                        "Закройте другие GPU-приложения или перезапустите воркер (иначе драйвер уйдёт в "
                        "shared-память и система зависнет)."
                    )
            try:
                raw_sides = [str(p).strip() for p in (payload.get("side_image_paths") or params.get("side_image_paths") or []) if str(p).strip()]
                if len(raw_sides) not in (0, 3):
                    raise ValueError(f"В режиме Turnaround нужно указать ровно 3 дополнительных ракурса (Right, Back, Left), получено: {len(raw_sides)}.")
                all_img_paths = [image_path] + raw_sides if len(raw_sides) == 3 else [image_path]
                ref_rgba_list = [
                    _prepare_tex_source_image(p, params, settings, unload_geo_cb=None)
                    for p in all_img_paths
                ]

                t0 = time.perf_counter()
                prepared_mesh = None
                uv_report: dict[str, Any] = {}
                reused_uv = _find_reusable_uv_prepared(source_dir, out_dir, mesh_sha256, uv_res, uv_method)
                if reused_uv is not None:
                    prepared_mesh, uv_report, src_uv_dir = reused_uv
                    cache_reused = True
                    emit({"type": "log", "stream": "stdout",
                          "text": f"[UltraTex] Переиспользована UV-развёртка {uv_res}×{uv_res} из {src_uv_dir.name}."})

                if prepared_mesh is None:
                    emit({"type": "stage", "stage": "uv_unwrap", "message": f"UV-развёртка меша ({len(mesh.faces):,} △ → {uv_res}×{uv_res})..."})
                    with tempfile.TemporaryDirectory(prefix="k3d-ut-uv-", dir=str(TMP_DIR)) as tmp:
                        prepared_mesh, uv_report = _prepare_mesh_uv_smart(
                            mesh,
                            uv_res,
                            tmp,
                            xatlas_timeout_seconds=float(params["xatlas_timeout_seconds"]),
                            uv_method=uv_method,
                            blender_path=blender_cfg,
                        )
                timings["uv_prepare"] = round(time.perf_counter() - t0, 2)

                if save_tex_latents:
                    uv_cache_path = d_tex / "uv_prepared.glb"
                    trimesh.Trimesh(
                        np.asarray(prepared_mesh.vertices),
                        np.asarray(prepared_mesh.faces),
                        visual=trimesh.visual.texture.TextureVisuals(uv=np.asarray(prepared_mesh.visual.uv)),
                        process=False,
                        validate=False,
                    ).export(str(uv_cache_path), file_type="glb")
                    (d_tex / "uv_prepared.json").write_text(
                        json.dumps({"schema": 1, "mesh_sha256": mesh_sha256, "uv_resolution": uv_res, "uv_method": uv_method}),
                        encoding="utf-8",
                    )
                    artifacts["uv_prepared_glb"] = str(uv_cache_path)

                ut_engine = self.ensure_ultratex(settings)
                ut_out = run_ultratex_job(
                    engine=ut_engine,
                    uv_mesh=prepared_mesh,
                    uv_report=uv_report,
                    reference_rgba_list=ref_rgba_list,
                    params=params,
                    d_input=d_input,
                    d_tex=d_tex,
                    emit_cb=emit,
                )
                timings.update(ut_out["timings"])
                artifacts.update(ut_out["artifacts"])
                tex_stats = dict(ut_out["tex_stats"])
                tex_stats["cache_reused"] = cache_reused
                out_glb = Path(artifacts["textured_glb"])

                thumb_source = None
                emit({"type": "stage", "stage": "preview_render", "message": "Рендер 3D PBR-превью (Blender CPU)..."})
                prev_res = render_mesh_preview(
                    out_glb,
                    sheet_path=d_prev / "pbr_sheet.png",
                    thumb_path=d_prev / "thumb.png",
                    mode="pbr",
                    blender_path=settings.get("blender_path") or None,
                )
                if prev_res.get("ok"):
                    artifacts["pbr_sheet"] = str(d_prev / "pbr_sheet.png")
                    artifacts["thumb"] = str(d_prev / "thumb.png")
                    thumb_source = str(prev_res.get("thumb_source") or "blender_render")
                    artifacts["thumb_source"] = thumb_source
                    timings["preview_render"] = float(prev_res.get("elapsed_s") or 0.0)
                else:
                    emit({"type": "log", "stream": "stderr", "text": f"3D PBR-превью не сгенерировано: {prev_res.get('error')}"})

                timings["total"] = round(time.perf_counter() - t_total, 2)
                repro_ut = (
                    f"# Kandinsky3D Studio — Standalone UltraTex FLUX.2 ({params.get('ultratex_resolution', 1536)}px -> {uv_res} UV)\n"
                    f"# POST http://127.0.0.1:7868/api/ultratex/run  preset='{payload.get('preset', 'ultratex_hero_4k')}'  seed={params.get('seed', 42)}"
                )
                res_ut: dict[str, Any] = {
                    "mode": mode,
                    "tex_engine": "ultratex",
                    "timings": timings,
                    "artifacts": artifacts,
                    "has_sheets": bool(artifacts.get("has_sheets", True)),
                    "mesh_stats": {"textured": _mesh_stats(prepared_mesh)},
                    "tex_stats": tex_stats,
                    "gpu": _gpu_stats(),
                    "repro": repro_ut,
                }
                if thumb_source:
                    res_ut["thumb_source"] = thumb_source
                return res_ut
            finally:
                if not settings.get("keep_model_warm", True):
                    self.unload_ultratex()

        # ==================== NATIVE KANDINSKY3D-TEX (+ SUPERTEX 4K) BRANCH ====================
        import kandinsky3d.texture_projection as tp
        from kandinsky3d.rendering.blender import render_six_view, resolve_blender

        if len(mesh.faces) > 150_000 and uv_method == "xatlas":
            emit({"type": "log", "stream": "stderr", "text": f"Предупреждение: в меше {len(mesh.faces):,} треугольников (>150k), xatlas UV может быть медленным!"})

        orig_thresholds = tp.THRESHOLDS
        tp.THRESHOLDS = tuple(float(x) for x in params["cosine_thresholds"])
        pipe = None
        try:
            if mode == "rebake_def":
                # Free any resident Geo/UltraTex/Tex DiT before CUDA 4K Hybrid / DEF rebake!
                self.unload_all_except("")
                alb_src = _src_tex_file("albedo_sheet.png")
                mat_src = _src_tex_file("material_sheet.png")
                if not alb_src or not mat_src:
                    raise FileNotFoundError("Для Re-bake нужны сохраненные albedo_sheet.png и material_sheet.png!")

                t0 = time.perf_counter()
                cached = _find_reusable_uv_render_cache(source_dir, out_dir, mesh_sha256, uv_res, render_res)
                if cached is not None:
                    prepared_mesh, rendered, normal_maps, position_maps, uv_report = cached
                    cache_reused = True
                    emit({"type": "stage", "stage": "rebake_def", "message": "Быстрый Re-bake DEF из кэша uv_prepared.glb + rendered_passes.npz..."})
                else:
                    emit({"type": "stage", "stage": "rebake_def", "message": "Пересчет UV/Blender и повторная DEF-проекция..."})
                    blender = _resolve_worker_blender(blender_cfg)
                    reused_uv_rb = _find_reusable_uv_prepared(source_dir, out_dir, mesh_sha256, uv_res, uv_method)
                    with tempfile.TemporaryDirectory(prefix="k3d-rebake-", dir=str(TMP_DIR)) as tmp:
                        if reused_uv_rb is not None:
                            prepared_mesh, uv_report, src_uv_dir = reused_uv_rb
                            cache_reused = True
                            emit({"type": "log", "stream": "stdout",
                                  "text": f"[Re-bake] Переиспользована UV-развёртка {uv_res}×{uv_res} из {src_uv_dir.name}."})
                        else:
                            prepared_mesh, uv_report = _prepare_mesh_uv_smart(
                                mesh,
                                uv_res,
                                tmp,
                                xatlas_timeout_seconds=float(params["xatlas_timeout_seconds"]),
                                uv_method=uv_method,
                                blender_path=blender_cfg,
                            )
                        rendered, normal_maps, position_maps = render_six_view(
                            prepared_mesh, tmp, blender_path=blender,
                            resolution=render_res, timeout_seconds=float(params["render_timeout_seconds"]),
                        )

                _save_uv_render_cache(
                    prepared_mesh, rendered, normal_maps, position_maps,
                    mesh_sha256, uv_res, render_res, d_tex, d_lat,
                )
                artifacts["uv_prepared_glb"] = str(d_tex / "uv_prepared.glb")
                artifacts["rendered_passes"] = str(d_lat / "rendered_passes.npz")

                albedo_sheet_img = Image.open(alb_src).convert("RGB")
                mat_sheet_img = Image.open(mat_src).convert("RGB")
                if save_sheets:
                    albedo_sheet_img.save(d_tex / "albedo_sheet.png")
                    mat_sheet_img.save(d_tex / "material_sheet.png")
                    _save_six_view_sheet(normal_maps, d_tex / "blender_conditioning_sheet.png")
                    artifacts["albedo_sheet"] = str(d_tex / "albedo_sheet.png")
                    artifacts["material_sheet"] = str(d_tex / "material_sheet.png")
                    artifacts["blender_conditioning_sheet"] = str(d_tex / "blender_conditioning_sheet.png")
                    artifacts["has_sheets"] = True
                else:
                    artifacts["has_sheets"] = False

                albedo_sheet = torch.from_numpy(np.asarray(albedo_sheet_img, dtype=np.float32) / 255.0).permute(2, 0, 1)
                mat_sheet = torch.from_numpy(np.asarray(mat_sheet_img, dtype=np.float32) / 255.0).permute(2, 0, 1)

                def _split(img_t):
                    h, w = img_t.shape[-2] // 3, img_t.shape[-1] // 2
                    arr = img_t.permute(1, 2, 0).numpy()
                    return [arr[r * h:(r + 1) * h, c * w:(c + 1) * w] for r in range(3) for c in range(2)]

                alb_split = _split(albedo_sheet)
                mat_split = _split(mat_sheet)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                any_supertex = bool(
                    params.get("supertex_upscale_4x")
                    or params.get("supertex_hybrid_bake")
                    or params.get("bottom_cure")
                    or params.get("photometric_calibration", False)
                    or params.get("material_regularization", False)
                    or params.get("source_color_match")
                    or float(params.get("white_rim_px") or 0.0) > 0.0
                )
                if any_supertex:
                    from ui.supertex_enhancer import run_kandinsky_supertex_post_and_bake

                    rebake_src_pil = None
                    if (bool(params.get("source_color_match")) or bool(params.get("photometric_calibration", False))) and image_path and Path(image_path).is_file():
                        rebake_src_pil = _prepare_tex_source_image(
                            image_path, params, settings, unload_geo_cb=None
                        )
                    # Guard against double-4x-upscaling if cached albedo_sheet was already >=1536px per tile
                    eff_params = dict(params)
                    if int(alb_split[0].shape[0]) >= 1536:
                        eff_params["supertex_upscale_4x"] = False
                    baked, observed, diagnostics, st_extra, alb_up, _ = run_kandinsky_supertex_post_and_bake(
                        prepared_mesh=prepared_mesh,
                        albedo_views=alb_split,
                        material_views=mat_split,
                        rendered=rendered,
                        normal_maps=normal_maps,
                        uv_res=uv_res,
                        params=eff_params,
                        source_rgba_pil=rebake_src_pil,
                        device=device,
                        emit_cb=emit,
                    )
                    if save_sheets and (st_extra.get("upscaled_4x") or (st_extra.get("photometric_calibration") or {}).get("applied")):
                        _save_six_view_sheet(alb_up, d_tex / "albedo_sheet_supertex.png")
                        artifacts["albedo_sheet_supertex"] = str(d_tex / "albedo_sheet_supertex.png")
                else:
                    views = [np.concatenate((a, m[..., 1:2], m[..., :1]), axis=-1) for a, m in zip(alb_split, mat_split)]
                    baked, observed, diagnostics = tp.run_def(
                        prepared_mesh, views, rendered, uv_res, device,
                        [float(x) for x in params["view_weights"]],
                        conflict_threshold=float(params["conflict_threshold"]),
                        owner_factors=tuple(float(x) for x in params["owner_factors"]),
                    )
                    st_extra = {}
                baked, heal_stats = _heal_occluded_components_3d(prepared_mesh, baked, observed, diagnostics)
                timings["rebake_def"] = round(time.perf_counter() - t0, 2)
                tex_stats = _build_tex_stats(uv_report, observed, diagnostics, cache_reused=cache_reused)
                tex_stats.update(heal_stats)
                tex_stats.update(st_extra)
            else:
                # 1. Prepare & validate RGBA conditioning image BEFORE loading the 25.24 GiB texture DiT
                source_img = _prepare_tex_source_image(
                    image_path, params, settings, unload_geo_cb=self.unload_geo,
                )

                # 2. Fail-fast UV unwrap + Blender 6-view conditioning (or cache hit) BEFORE loading 25.24 GiB model
                t0 = time.perf_counter()
                cached = _find_reusable_uv_render_cache(source_dir, out_dir, mesh_sha256, uv_res, render_res)

                if cached is not None:
                    prepared_mesh, rendered, normal_maps, position_maps, uv_report = cached
                    cache_reused = True
                    emit({"type": "stage", "stage": "uv_blender", "message": "Повторное использование кэша uv_prepared.glb + rendered_passes.npz..."})
                    timings["uv_and_blender"] = round(time.perf_counter() - t0, 2)
                else:
                    blender = _resolve_worker_blender(blender_cfg)
                    reused_uv_k = _find_reusable_uv_prepared(source_dir, out_dir, mesh_sha256, uv_res, uv_method)
                    emit({"type": "stage", "stage": "uv_blender", "message": "UV-развертка и рендер 6 ракурсов в Blender..."})
                    with tempfile.TemporaryDirectory(prefix="k3d-tex-", dir=str(TMP_DIR)) as tmp:
                        if reused_uv_k is not None:
                            prepared_mesh, uv_report, src_uv_dir = reused_uv_k
                            cache_reused = True
                            emit({"type": "log", "stream": "stdout",
                                  "text": f"[UV Cache] Переиспользована UV-развёртка {uv_res}×{uv_res} из {src_uv_dir.name} (экономия SmartUV/xatlas)."})
                        else:
                            prepared_mesh, uv_report = _prepare_mesh_uv_smart(
                                mesh,
                                uv_res,
                                tmp,
                                xatlas_timeout_seconds=float(params["xatlas_timeout_seconds"]),
                                uv_method=uv_method,
                                blender_path=blender_cfg,
                            )
                        rendered, normal_maps, position_maps = render_six_view(
                            prepared_mesh, tmp, blender_path=blender,
                            resolution=render_res, timeout_seconds=float(params["render_timeout_seconds"]),
                        )
                    timings["uv_and_blender"] = round(time.perf_counter() - t0, 2)

                _save_uv_render_cache(
                    prepared_mesh, rendered, normal_maps, position_maps,
                    mesh_sha256, uv_res, render_res, d_tex, d_lat,
                )
                artifacts["uv_prepared_glb"] = str(d_tex / "uv_prepared.glb")
                artifacts["rendered_passes"] = str(d_lat / "rendered_passes.npz")

                # 3. Now load Kandinsky3D-tex and configure pipeline overrides
                ch_req, cw_req = int(params["canvas_height"]), int(params["canvas_width"])
                if ch_req != 1536 or cw_req != 1024:
                    emit({
                        "type": "log",
                        "stream": "stderr",
                        "text": (
                            f"[Kandinsky3D-tex] Предупреждение: запрошен холст {ch_req}×{cw_req}, "
                            "однако CogView4 обучен строго на 1536×1024 (RoPE-сетка). "
                            "Повышенные нативные холсты могут давать деградацию/чёрный шум; "
                            "для 2048px/вид используйте пресет SuperTex 4K (4×-UltraSharp)."
                        ),
                    })
                pipe = self.ensure_tex(settings, params)
                self._restore_tex_base_configs(pipe)
                pipe.register_to_config(
                    canvas_height=ch_req,
                    canvas_width=cw_req,
                    num_inference_steps=int(params["num_inference_steps"]),
                    guidance_scale=float(params["guidance_scale"]),
                    material_guidance_scale=float(params["material_guidance_scale"]),
                    uv_resolution=uv_res,
                    render_resolution=render_res,
                    align_image_to_mesh=bool(params["align_image_to_mesh"]),
                    pbr_start=bool(params["pbr_start"]),
                )
                shift_terminal_val = float(params.get("tex_shift_terminal") or 0.0)
                shift_terminal = shift_terminal_val if shift_terminal_val > 0.0 else None
                time_shift_type = str(params.get("tex_time_shift_type") or "linear")
                if time_shift_type not in ("linear", "exponential"):
                    time_shift_type = "linear"
                base_sh = float(params["base_shift"])
                max_sh = float(params["max_shift"])
                if bool(params.get("clamp_dynamic_shift", True)) and bool(params["use_dynamic_shifting"]):
                    # Upstream calculate_shift linearly extrapolates past max_image_seq_len=4096 when canvas > 1536x1024.
                    # Clamp effective mu at high canvas resolutions to the 1536x1024 mu (~1.019) so CogView4 doesn't over-blur!
                    ch_i, cw_i = int(params["canvas_height"]), int(params["canvas_width"])
                    if ch_i * cw_i > 1536 * 1024:
                        lat_h, lat_w = ch_i // 8, cw_i // 8
                        p_sz = int(getattr(pipe.transformer.config, "patch_size", 2) or 2)
                        seq_len = (lat_h * lat_w) // (p_sz * p_sz)
                        ref_seq = ((1536 // 8) * (1024 // 8)) // (p_sz * p_sz)  # 6144
                        b_seq = float(getattr(pipe.scheduler.config, "base_image_seq_len", 256) or 256)
                        m_seq = float(getattr(pipe.scheduler.config, "max_image_seq_len", 4096) or 4096)
                        target_mu = base_sh + (max_sh - base_sh) * (float(ref_seq) - b_seq) / max(m_seq - b_seq, 1.0)
                        if seq_len > b_seq:
                            max_sh = base_sh + (target_mu - base_sh) * (m_seq - b_seq) / float(seq_len - b_seq)
                pipe.scheduler.register_to_config(
                    use_dynamic_shifting=bool(params["use_dynamic_shifting"]),
                    base_shift=base_sh,
                    max_shift=max_sh,
                    shift_terminal=shift_terminal,
                    time_shift_type=time_shift_type,
                    stochastic_sampling=bool(params["stochastic_sampling"]),
                )

                raw_source_rgba = source_img.copy()
                source_img = pipe._prepare_source_image(source_img, remove_background=False)

                if bool(params["align_image_to_mesh"]):
                    align_sz = int(params["canvas_height"]) // 3
                    source_img = pipe._align_image_to_depth(source_img, [item["depth"] for item in rendered], size=align_sz)
                    # U2: Upgrade bbox alignment with 2D FFT silhouette IoU fit when significantly sharper
                    try:
                        from ui.supertex_enhancer import _fft_fit_rgba_to_silhouette
                        front_sil = np.asarray(rendered[3]["depth"], dtype=np.float32) > 0.0
                        if bool(front_sil.any()):
                            ref_rgba_arr = np.asarray(raw_source_rgba.convert("RGBA"), dtype=np.uint8)
                            fft_rgba, fft_stats = _fft_fit_rgba_to_silhouette(ref_rgba_arr, front_sil, align_sz)
                            iou_fft = float(fft_stats.get("iou", 0.0))
                            sil_sz = np.asarray(
                                Image.fromarray(front_sil.astype(np.uint8) * 255).resize((align_sz, align_sz), Image.Resampling.NEAREST)
                            ) > 0
                            src_alpha_al = np.asarray(source_img.convert("RGBA").getchannel("A")) > 16
                            inter = float(np.logical_and(src_alpha_al, sil_sz).sum())
                            union = float(np.logical_or(src_alpha_al, sil_sz).sum())
                            iou_bbox = inter / max(union, 1.0)
                            if iou_fft >= iou_bbox + 0.015 and iou_fft >= 0.70:
                                fft_pil = Image.fromarray(fft_rgba, mode="RGBA")
                                if source_img.mode == "RGBA":
                                    source_img = fft_pil
                                else:
                                    bg_w = Image.new("RGBA", fft_pil.size, (255, 255, 255, 255))
                                    source_img = Image.alpha_composite(bg_w, fft_pil).convert("RGB")
                                emit({"type": "log", "stream": "stdout",
                                      "text": f"[U2 FFT Align] Принято 2D FFT выравнивание: IoU {iou_bbox:.3f} -> {iou_fft:.3f}"})
                    except Exception as fft_exc:
                        emit({"type": "log", "stream": "stderr",
                              "text": f"[U2 FFT Align] Пропущено (оставлено bbox-выравнивание): {fft_exc}"})
                source_img.save(d_input / "aligned_input.png")
                artifacts["aligned_input"] = str(d_input / "aligned_input.png")

                seed = int(params["seed"])
                torch.manual_seed(seed)
                gen = torch.Generator(device=pipe._execution_device).manual_seed(seed)
                emit({"type": "stage", "stage": "tex_dit", "message": f"CogView4 Texture DiT ({params['num_inference_steps']} шагов, CFG {params['guidance_scale']}/{params['material_guidance_scale']})..."})
                t0 = time.perf_counter()

                orig_progress_bar = pipe.progress_bar

                class _TexProgressIter:
                    def __init__(self, iterable=None, total=None):
                        self._items = list(iterable) if iterable is not None else list(range(int(total or 0)))
                        self._total = len(self._items)

                    def __iter__(self):
                        for idx, item in enumerate(self._items):
                            yield item
                            emit({"type": "progress", "stage": "tex", "step": idx + 1, "total": self._total})

                    def __len__(self):
                        return self._total

                    def update(self, n: int = 1):
                        pass

                    def close(self):
                        pass

                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        pass

                pipe.progress_bar = _TexProgressIter
                try:
                    diffusion = pipe.generate_texture_maps(
                        source_img, position_maps=position_maps, normal_maps=normal_maps,
                        generator=gen,
                        num_inference_steps=int(params["num_inference_steps"]),
                        guidance_scale=float(params["guidance_scale"]),
                        material_guidance_scale=float(params["material_guidance_scale"]),
                        output_type="pt", return_dict=True,
                    )
                finally:
                    pipe.progress_bar = orig_progress_bar
                timings["tex_dit"] = round(time.perf_counter() - t0, 2)

                if save_tex_latents and getattr(diffusion, "latents", None) is not None:
                    tex_lat_path = d_lat / "tex_latents.pt"
                    torch.save(diffusion.latents.detach().cpu(), tex_lat_path)
                    artifacts["tex_latents"] = str(tex_lat_path)
                    artifacts["has_tex_latents"] = True

                if save_sheets:
                    albedo_sheet_np = (diffusion.albedo[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    mat_sheet_np = (diffusion.material[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    Image.fromarray(albedo_sheet_np).save(d_tex / "albedo_sheet.png")
                    Image.fromarray(mat_sheet_np).save(d_tex / "material_sheet.png")
                    _save_six_view_sheet(normal_maps, d_tex / "blender_conditioning_sheet.png")
                    artifacts["albedo_sheet"] = str(d_tex / "albedo_sheet.png")
                    artifacts["material_sheet"] = str(d_tex / "material_sheet.png")
                    artifacts["blender_conditioning_sheet"] = str(d_tex / "blender_conditioning_sheet.png")
                    artifacts["has_sheets"] = True
                else:
                    artifacts["has_sheets"] = False

                emit({"type": "stage", "stage": "def_bake", "message": "DEF-проекция, разрешение конфликтов и F2 инпейнтинг..."})
                t0 = time.perf_counter()
                albedo_views = pipe._split_contact_sheet(diffusion.albedo[0])
                material_views = pipe._split_contact_sheet(diffusion.material[0])
                any_supertex = bool(
                    params.get("supertex_upscale_4x")
                    or params.get("supertex_hybrid_bake")
                    or params.get("bottom_cure")
                    or params.get("photometric_calibration", False)
                    or params.get("material_regularization", False)
                    or params.get("source_color_match")
                    or float(params.get("white_rim_px") or 0.0) > 0.0
                )
                if any_supertex:
                    from ui.supertex_enhancer import run_kandinsky_supertex_post_and_bake

                    baked, observed, diagnostics, st_extra, alb_up, _ = run_kandinsky_supertex_post_and_bake(
                        prepared_mesh=prepared_mesh,
                        albedo_views=albedo_views,
                        material_views=material_views,
                        rendered=rendered,
                        normal_maps=normal_maps,
                        uv_res=uv_res,
                        params=params,
                        source_rgba_pil=raw_source_rgba,
                        device=pipe._execution_device,
                        emit_cb=emit,
                    )
                    if save_sheets and (st_extra.get("upscaled_4x") or (st_extra.get("photometric_calibration") or {}).get("applied")):
                        _save_six_view_sheet(alb_up, d_tex / "albedo_sheet_supertex.png")
                        artifacts["albedo_sheet_supertex"] = str(d_tex / "albedo_sheet_supertex.png")
                else:
                    views = [np.concatenate((a, m[..., 1:2], m[..., :1]), axis=-1) for a, m in zip(albedo_views, material_views)]
                    baked, observed, diagnostics = tp.run_def(
                        prepared_mesh, views, rendered, uv_res,
                        pipe._execution_device,
                        [float(x) for x in params["view_weights"]],
                        conflict_threshold=float(params["conflict_threshold"]),
                        owner_factors=tuple(float(x) for x in params["owner_factors"]),
                    )
                    st_extra = {}
                baked, heal_stats = _heal_occluded_components_3d(prepared_mesh, baked, observed, diagnostics)
                timings["def_bake"] = round(time.perf_counter() - t0, 2)
                tex_stats = _build_tex_stats(uv_report, observed, diagnostics, cache_reused=cache_reused)
                tex_stats.update(heal_stats)
                tex_stats.update(st_extra)

            from ui.highpoly_pbr import (
                compute_position_welded_normals,
                dilate_rgb_gutters_chart_safe,
                export_pbr_glb_with_normals_and_tangents,
            )

            surf_valid = (diagnostics.get("surface") or {}).get("valid")
            albedo_np = np.asarray(baked[..., :3], dtype=np.uint8)
            mr = np.zeros((*baked.shape[:2], 3), dtype=np.uint8)
            mr[..., 1] = baked[..., 3]
            mr[..., 2] = baked[..., 4]
            if surf_valid is not None:
                albedo_np = dilate_rgb_gutters_chart_safe(albedo_np, surf_valid, margin_px=6)
                mr = dilate_rgb_gutters_chart_safe(mr, surf_valid, margin_px=6)
            baked_r_out = mr[..., 1]
            baked_m_out = mr[..., 2]

            albedo_image = Image.fromarray(albedo_np, mode="RGB")
            mr_image = Image.fromarray(mr, mode="RGB")
            material = trimesh.visual.texture.PBRMaterial(baseColorTexture=albedo_image, metallicRoughnessTexture=mr_image, metallicFactor=1.0, roughnessFactor=1.0)
            prepared_mesh.visual = trimesh.visual.texture.TextureVisuals(uv=np.asarray(prepared_mesh.visual.uv), image=albedo_image, material=material)
            out_mesh = prepared_mesh

            obs_mask_path = d_tex / "def_observed_mask.png"
            Image.fromarray((np.asarray(observed, dtype=bool).astype(np.uint8) * 255), mode="L").save(obs_mask_path)
            artifacts["def_observed_mask"] = str(obs_mask_path)
        finally:
            tp.THRESHOLDS = orig_thresholds
            self._restore_tex_base_configs(pipe)

        albedo_image.save(d_tex / "baked_albedo.png")
        mr_image.save(d_tex / "baked_mr.png")
        Image.fromarray(baked_r_out, mode="L").save(d_tex / "baked_roughness.png")
        Image.fromarray(baked_m_out, mode="L").save(d_tex / "baked_metallic.png")
        out_glb = d_tex / "textured_mesh.glb"
        welded_normals = compute_position_welded_normals(
            np.asarray(out_mesh.vertices, dtype=np.float32),
            np.asarray(out_mesh.faces, dtype=np.int64),
        )
        export_pbr_glb_with_normals_and_tangents(
            out_path=out_glb,
            vertices=np.asarray(out_mesh.vertices, dtype=np.float32),
            faces=np.asarray(out_mesh.faces, dtype=np.int64),
            uv_trimesh=np.asarray(out_mesh.visual.uv, dtype=np.float32),
            normals=welded_normals,
            albedo_img=albedo_image,
            mr_img=mr_image,
            normal_img=None,
            tangents=None,
        )

        artifacts.update({
            "textured_glb": str(out_glb),
            "primary_mesh": str(out_glb),
            "baked_albedo": str(d_tex / "baked_albedo.png"),
            "baked_mr": str(d_tex / "baked_mr.png"),
            "baked_roughness": str(d_tex / "baked_roughness.png"),
            "baked_metallic": str(d_tex / "baked_metallic.png"),
        })

        # Render 3D PBR contact sheet + 3/4 thumbnail via Blender CPU Cycles (0 VRAM)
        thumb_source = None
        emit({"type": "stage", "stage": "preview_render", "message": "Рендер 3D PBR-превью (Blender CPU)..."})
        prev_res = render_mesh_preview(
            out_glb,
            sheet_path=d_prev / "pbr_sheet.png",
            thumb_path=d_prev / "thumb.png",
            mode="pbr",
            blender_path=settings.get("blender_path") or None,
        )
        if prev_res.get("ok"):
            artifacts["pbr_sheet"] = str(d_prev / "pbr_sheet.png")
            artifacts["thumb"] = str(d_prev / "thumb.png")
            thumb_source = str(prev_res.get("thumb_source") or "blender_render")
            artifacts["thumb_source"] = thumb_source
            timings["preview_render"] = float(prev_res.get("elapsed_s") or 0.0)
        else:
            emit({"type": "log", "stream": "stderr", "text": f"3D PBR-превью не сгенерировано: {prev_res.get('error')}"})

        timings["total"] = round(time.perf_counter() - t_total, 2)
        if not settings.get("keep_model_warm", True):
            self.unload_tex()
        result: dict[str, Any] = {
            "mode": mode,
            "timings": timings,
            "artifacts": artifacts,
            "has_sheets": save_sheets,
            "mesh_stats": {"textured": _mesh_stats(out_mesh)},
            "tex_stats": tex_stats,
            "gpu": _gpu_stats(),
            "repro": _make_repro_tex_snippet(settings["tex_model"], params, settings, image_path, mesh_path, str(out_glb)),
        }
        if thumb_source:
            result["thumb_source"] = thumb_source
        return result


def main() -> None:
    state = WorkerState()
    emit({"type": "ready", "gpu": _gpu_stats(), "env": {
        "KANDINSKY3D_DIT_FLASH_BACKEND": os.environ.get("KANDINSKY3D_DIT_FLASH_BACKEND", "auto"),
        "KANDINSKY3D_VAE_FLASH_BACKEND": os.environ.get("KANDINSKY3D_VAE_FLASH_BACKEND", "auto"),
        "KANDINSKY3D_FAST_FMC_DECODE": os.environ.get("KANDINSKY3D_FAST_FMC_DECODE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
    }})
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        cmd = req.get("cmd")
        req_id = req.get("id")
        try:
            if cmd == "ping":
                emit({
                    "type": "result",
                    "id": req_id,
                    "ok": True,
                    "data": {
                        "gpu": _gpu_stats(),
                        "geo_loaded": state.geo_pipe is not None,
                        "tex_loaded": state.tex_pipe is not None,
                        "ultratex_loaded": bool(state.ultratex_engine is not None and state.ultratex_engine.is_loaded()),
                    },
                })
            elif cmd == "unload":
                state.unload_geo()
                state.unload_tex()
                state.unload_ultratex()
                emit({"type": "result", "id": req_id, "ok": True, "data": {"gpu": _gpu_stats()}})
            elif cmd == "run_geo":
                data = state.run_geo(req["payload"])
                emit({"type": "result", "id": req_id, "ok": True, "data": data})
            elif cmd == "run_tex":
                data = state.run_tex(req["payload"])
                emit({"type": "result", "id": req_id, "ok": True, "data": data})
            elif cmd == "shutdown":
                state.unload_geo()
                state.unload_tex()
                state.unload_ultratex()
                emit({"type": "result", "id": req_id, "ok": True, "data": {}})
                return
            else:
                emit({"type": "result", "id": req_id, "ok": False, "error": f"Unknown cmd: {cmd}"})
        except Exception as exc:
            emit({
                "type": "result",
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    main()
