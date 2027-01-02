"""FastAPI backend for Kandinsky3D Studio (Unified Library v2, Agent API & Preset Matrix)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ui.config import (
    AGENT_RUNTIME_RULES,
    DEFAULT_GEO_PARAMS,
    DEFAULT_TEX_PARAMS,
    GEO_PRESETS,
    HF_REPOS,
    HIDDEN_SETTINGS_AUDIT,
    LEGACY_OUTPUTS_DIR,
    MESH_POSTPROCESS_PRESETS,
    MESH_POSTPROCESS_PRESET_ALIASES,
    PRESET_SELECTION_GUIDE,
    REPO_ROOT,
    TEX_PRESETS,
    TMP_DIR,
    UNBAKE_RELIEF_PRESETS,
    WORKSPACE_ROOT,
    load_studio_settings,
    pin_runtime_env,
    save_studio_settings,
)
from ui import library as lib

pin_runtime_env()

STATIC_DIR = Path(__file__).resolve().parent / "static"
VENV_PYTHON = WORKSPACE_ROOT / ".venv" / "Scripts" / "python.exe"
if not VENV_PYTHON.is_file():
    VENV_PYTHON = Path(sys.executable)

app = FastAPI(title="Kandinsky3D Studio")


@app.middleware("http")
async def _no_stale_ui_cache(request: Request, call_next):
    response = await call_next(request)
    p = request.url.path
    if p == "/" or (p.startswith("/static/") and not p.startswith("/static/vendor/")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_ALLOWED_ATTENTION_BACKENDS = {"kandi", "sdpa", "fa2", "fa3", "auto"}


def _detect_blenders() -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    candidates = [
        ("Рекомендованный (bundled 4.1.1)", REPO_ROOT / ".local/blender/blender-4.1.1-windows-x64/blender.exe"),
        ("Blender 5.2 (system)", Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")),
        ("Blender 5.0.1 (D:)", Path(r"D:\blender-5.0.1-windows-x64\blender.exe")),
    ]
    env_b = os.environ.get("BLENDER_PATH")
    if env_b:
        candidates.insert(0, ("BLENDER_PATH", Path(env_b)))
    which_b = shutil.which("blender")
    if which_b:
        candidates.append(("PATH", Path(which_b)))
    for label, p in candidates:
        sp = str(p)
        if sp not in seen and p.is_file():
            seen.add(sp)
            found.append({"label": label, "path": sp})
    return found


def _drive_free_space() -> list[dict[str, Any]]:
    drives = []
    for letter in ("C", "D", "E", "M", "Q", "R", "X"):
        root = f"{letter}:\\"
        if os.path.exists(root):
            try:
                usage = shutil.disk_usage(root)
                drives.append({
                    "drive": f"{letter}:",
                    "free_gb": round(usage.free / (1024**3), 1),
                    "total_gb": round(usage.total / (1024**3), 1),
                })
            except Exception:
                pass
    return drives


def _nvidia_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return {"available": False}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "available": True,
            "name": parts[0],
            "mem_used_mb": float(parts[1]),
            "mem_total_mb": float(parts[2]),
            "util_pct": float(parts[3]),
            "temp_c": float(parts[4]),
            "power_w": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else 0.0,
        }
    except Exception:
        return {"available": False}


def _hf_token_present() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    for p in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path(os.environ.get("HF_HOME", "")) / "token",
    ):
        try:
            if p.is_file() and p.read_text(encoding="utf-8").strip():
                return True
        except Exception:
            pass
    return False


def _repo_local_path(key: str, settings: dict[str, Any]) -> Path:
    repo_id = HF_REPOS[key]["id"]
    return Path(settings["models_dir"]) / repo_id.split("/")[-1]


def _check_models_status(settings: dict[str, Any]) -> dict[str, Any]:
    status = {}
    for key, info in HF_REPOS.items():
        local_dir = _repo_local_path(key, settings)
        if key == "dino" and settings.get("dino_model"):
            cand = Path(settings["dino_model"])
            if cand.is_dir():
                local_dir = cand
        if key == "rmbg" and not (local_dir / "model.safetensors").is_file():
            rmbg_cfg = settings.get("rmbg_model")
            if rmbg_cfg and (Path(rmbg_cfg) / "model.safetensors").is_file():
                local_dir = Path(rmbg_cfg)
            else:
                fallback_rmbg = Path(r"X:\_Models_3D\mira-scene-deps\RMBG-2.0")
                if (fallback_rmbg / "model.safetensors").is_file():
                    local_dir = fallback_rmbg
        if key == "ultratex":
            req_files = (
                "flux-2-klein-base-9b-fp8.safetensors",
                "flux2-vae.safetensors",
                "ultratex_flux2.safetensors",
                "ultratex_flux2_mr.safetensors",
                "ultratex_flux2_decoder.pt",
                "ultratex-empty-flux2.pt",
            )
            exists = local_dir.is_dir() and all((local_dir / rf).is_file() for rf in req_files)
        elif key == "upscale":
            exists = local_dir.is_dir() and (local_dir / "4x-UltraSharp.pth").is_file()
        else:
            exists = local_dir.is_dir() and (
                any(local_dir.glob("*.json"))
                or (local_dir / "model_index.json").is_file()
                or (local_dir / "config.json").is_file()
            )
        size_gb = 0.0
        has_weights = False
        if local_dir.is_dir():
            for f in local_dir.rglob("*"):
                if f.is_file():
                    size_gb += f.stat().st_size / (1024**3)
                    if f.suffix in (".safetensors", ".bin", ".pth", ".pt"):
                        has_weights = True
        status[key] = {
            **info,
            "local_dir": str(local_dir),
            "downloaded": bool(exists and has_weights),
            "local_size_gb": round(size_gb, 2),
        }
    return status


def _read_kandinsky_defaults() -> dict[str, Any]:
    cfg_path = WORKSPACE_ROOT / ".venv" / "kandinsky3d.json"
    if cfg_path.is_file():
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


class EventBroker:
    def __init__(self) -> None:
        self._subscribers: list[asyncio.Queue] = []
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.recent_logs: list[dict[str, Any]] = []

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(self, event: dict[str, Any]) -> None:
        event.setdefault("ts", time.time())
        if event.get("type") in ("log", "stage", "job_done", "job_error", "tool_output"):
            self.recent_logs.append(event)
            if len(self.recent_logs) > 400:
                self.recent_logs = self.recent_logs[-400:]
        with self._lock:
            subs = list(self._subscribers)
        if self._loop is None:
            return
        for q in subs:
            try:
                self._loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception:
                pass

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)


BROKER = EventBroker()


class WorkerManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.env_signature: tuple | None = None
        self.busy = False
        self.current_job: dict[str, Any] | None = None
        self._response_q: queue.Queue = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._worker_env: dict[str, str] = {}
        self.models_loaded: dict[str, bool] = {"geo": False, "tex": False, "ultratex": False}
        self.last_engine: str | None = None

    def _load_msvc_env(self) -> dict[str, str]:
        if hasattr(self, "_msvc_env_cache"):
            return self._msvc_env_cache
        cache: dict[str, str] = {}
        vcvars_candidates = [
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        ]
        vcvars = next((p for p in vcvars_candidates if Path(p).is_file()), None)
        if vcvars:
            try:
                cmd = f'call "{vcvars}" >nul && set'
                out = subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL, timeout=15)
                for line in out.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        if k.upper() in (
                            "PATH",
                            "INCLUDE",
                            "LIB",
                            "LIBPATH",
                            "VCTOOLSINSTALLDIR",
                            "WINDOWSSDKDIR",
                            "WINDOWSSDKVERSION",
                            "WINDOWSSDKVER",
                            "UCRTVERSION",
                            "UNIVERSALCRTSDKDIR",
                            "VCTOOLSVERSION",
                        ):
                            cache[k] = v
            except Exception:
                pass
        self._msvc_env_cache = cache
        return cache

    def _build_env(self, settings: dict[str, Any]) -> tuple[dict[str, str], tuple]:
        env = os.environ.copy()
        for k, v in self._load_msvc_env().items():
            env[k] = v
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["TEMP"] = str(TMP_DIR)
        env["TMP"] = str(TMP_DIR)
        env["TMPDIR"] = str(TMP_DIR)
        env["TORCHINDUCTOR_CACHE_DIR"] = str(TMP_DIR / "torchinductor")
        env["TRITON_CACHE_DIR"] = str(TMP_DIR / "triton")
        env["PYTHONPATH"] = str(WORKSPACE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["KANDINSKY3D_LIBRARY_DIR"] = str(lib.get_library_dir())
        hf_cache = Path(settings["models_dir"]) / "_hf_cache"
        env["HF_HOME"] = str(hf_cache)
        env["HF_TOKEN_PATH"] = str(Path.home() / ".cache" / "huggingface" / "token")
        env["TORCH_HOME"] = str(hf_cache / "torch")
        if settings.get("dit_backend") and settings["dit_backend"] != "default":
            env["KANDINSKY3D_DIT_FLASH_BACKEND"] = str(settings["dit_backend"])
        if settings.get("vae_backend") and settings["vae_backend"] != "default":
            env["KANDINSKY3D_VAE_FLASH_BACKEND"] = str(settings["vae_backend"])
        if settings.get("allocator"):
            env["PYTORCH_CUDA_ALLOC_CONF"] = str(settings["allocator"])
        env["KANDINSKY3D_FAST_FMC_DECODE"] = "1" if settings.get("fast_fmc_decode", True) else "0"
        if settings.get("librepair_disable_prebuilt"):
            env["LIBREPAIR_DISABLE_PREBUILT"] = "1"
        else:
            env.pop("LIBREPAIR_DISABLE_PREBUILT", None)
        if settings.get("libmesh_ptxas_verbose"):
            env["LIBMESH_PTXAS_VERBOSE"] = "1"
        else:
            env.pop("LIBMESH_PTXAS_VERBOSE", None)
        if settings.get("flex_gemm_autotune_cache"):
            env["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = str(settings["flex_gemm_autotune_cache"])
        if settings.get("blender_path"):
            env["BLENDER_PATH"] = str(settings["blender_path"])
        else:
            bundled = REPO_ROOT / ".local/blender/blender-4.1.1-windows-x64/blender.exe"
            if bundled.is_file():
                env["BLENDER_PATH"] = str(bundled)

        sig = (
            env.get("KANDINSKY3D_DIT_FLASH_BACKEND"),
            env.get("KANDINSKY3D_VAE_FLASH_BACKEND"),
            env.get("PYTORCH_CUDA_ALLOC_CONF"),
            env.get("KANDINSKY3D_FAST_FMC_DECODE"),
            env.get("LIBREPAIR_DISABLE_PREBUILT"),
            env.get("LIBMESH_PTXAS_VERBOSE"),
            env.get("FLEX_GEMM_AUTOTUNE_CACHE_PATH"),
            env.get("HF_HOME"),
        )
        return env, sig

    def _stdout_loop(self, proc: subprocess.Popen) -> None:
        prefix = "__K3D_EVENT__"
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith(prefix):
                try:
                    ev = json.loads(line[len(prefix):])
                except Exception:
                    BROKER.publish({"type": "log", "stream": "stdout", "text": line})
                    continue
                if ev.get("type") == "ready":
                    self._worker_env = ev.get("env", {})
                    self._ready_event.set()
                    BROKER.publish(ev)
                elif ev.get("type") == "result":
                    self._response_q.put(ev)
                else:
                    BROKER.publish(ev)
            else:
                BROKER.publish({"type": "log", "stream": "stdout", "text": line})
        self._ready_event.set()

    def _stderr_loop(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            line = line.rstrip("\r\n")
            if line.strip():
                BROKER.publish({"type": "log", "stream": "stderr", "text": line})

    def ensure_started(self, settings: dict[str, Any]) -> None:
        env, sig = self._build_env(settings)
        with self._lock:
            alive = self.proc is not None and self.proc.poll() is None
            if alive and self.env_signature == sig:
                return
            if alive:
                self._kill_locked()
            self._ready_event.clear()
            while not self._response_q.empty():
                try:
                    self._response_q.get_nowait()
                except queue.Empty:
                    break
            BROKER.publish({"type": "stage", "stage": "worker_start", "message": "Запуск GPU-воркера..."})
            self.proc = subprocess.Popen(
                [str(VENV_PYTHON), "-u", str(Path(__file__).resolve().parent / "worker.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(WORKSPACE_ROOT),
                env=env,
            )
            self.env_signature = sig
            self._reader_thread = threading.Thread(target=self._stdout_loop, args=(self.proc,), daemon=True)
            self._stderr_thread = threading.Thread(target=self._stderr_loop, args=(self.proc,), daemon=True)
            self._reader_thread.start()
            self._stderr_thread.start()

        if not self._ready_event.wait(timeout=120):
            raise RuntimeError("GPU-воркер не ответил в течение 120 секунд.")
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("GPU-воркер завершился при старте. Проверьте лог.")

    def _kill_locked(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
            self.proc = None
            self.env_signature = None
            self.models_loaded = {"geo": False, "tex": False, "ultratex": False}

    def kill(self) -> None:
        with self._lock:
            self._kill_locked()
            self.busy = False
            self.current_job = None
        BROKER.publish({"type": "stage", "stage": "worker_stopped", "message": "GPU-воркер остановлен, VRAM освобождена."})

    def send_command(self, cmd: str, payload: dict[str, Any] | None, settings: dict[str, Any], timeout: float = 3600.0) -> dict[str, Any]:
        self.ensure_started(settings)
        req_id = uuid.uuid4().hex
        msg = json.dumps({"id": req_id, "cmd": cmd, "payload": payload or {}}, ensure_ascii=False)
        with self._lock:
            if self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
                raise RuntimeError("GPU-воркер не запущен.")
            self.proc.stdin.write(msg + "\n")
            self.proc.stdin.flush()

        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError("GPU-воркер был прерван или упал.")
            try:
                ev = self._response_q.get(timeout=0.5)
                if ev.get("id") == req_id:
                    return ev
            except queue.Empty:
                continue
        raise TimeoutError(f"Команда {cmd} превысила таймаут {timeout}s")

    def status(self) -> dict[str, Any]:
        alive = self.proc is not None and self.proc.poll() is None
        return {
            "alive": alive,
            "busy": self.busy,
            "current_job": self.current_job,
            "worker_env": self._worker_env,
            "models_loaded": self.models_loaded,
        }


WORKER = WorkerManager()
_TOOL_RUNNING = False
_THUMB_RENDER_RUNNING = False
_THUMB_RENDER_LOCK = threading.Lock()


def _effective_settings(raw: dict[str, Any]) -> dict[str, Any]:
    s = dict(raw)
    for key, field in (("geo", "geo_model"), ("tex", "tex_model")):
        if s.get(field) == HF_REPOS[key]["id"]:
            local = _repo_local_path(key, s)
            if (local / "model_index.json").is_file():
                s[field] = str(local)
    if not s.get("dino_model"):
        local_dino = _repo_local_path("dino", s)
        if (local_dino / "config.json").is_file() and any(local_dino.glob("*.safetensors")):
            s["dino_model"] = str(local_dino)
    if not s.get("rmbg_model"):
        local_rmbg = _repo_local_path("rmbg", s)
        if (local_rmbg / "model.safetensors").is_file():
            s["rmbg_model"] = str(local_rmbg)
    return s


def _resolve_test_input(slug: str) -> dict[str, Any]:
    slug_clean = (slug or "").strip()
    for item in lib.list_test_inputs():
        if item.get("slug") == slug_clean:
            return item
    raise HTTPException(400, f"Тестовый вход '{slug_clean}' не найден в library/test_inputs.")


def _resolve_source_image_from_job(job_dir: Path | None) -> str:
    if not job_dir or not job_dir.is_dir():
        return ""
    meta_file = job_dir / "metadata.json"
    if meta_file.is_file():
        try:
            src_meta = lib.load_meta(job_dir)
            img = src_meta.get("image_path") or ""
            if img and Path(img).is_file():
                return img
        except Exception:
            pass
    orig = next((job_dir / "input").glob("original.*"), None)
    if orig and orig.is_file():
        return str(orig)
    return ""


def _resolve_source_mesh_from_job(job_dir: Path | None, *, mode: str = "full") -> str:
    if not job_dir or not job_dir.is_dir():
        return ""
    src_meta: dict[str, Any] = {}
    meta_file = job_dir / "metadata.json"
    if meta_file.is_file():
        try:
            src_meta = lib.load_meta(job_dir)
        except Exception:
            src_meta = {}
    arts = src_meta.get("artifacts") or {}
    candidates: list[str | Path] = []

    # For rebake_def / rediffuse_tex from a prior tex job, prioritize the original
    # untextured input mesh so sha256(mesh_path) matches rendered_passes.npz['mesh_sha256'].
    if mode in ("rebake_def", "rediffuse_tex") and src_meta.get("kind") == "tex":
        if src_meta.get("mesh_path"):
            candidates.append(src_meta["mesh_path"])
        parent_mesh_jid = (src_meta.get("source_mesh_job_id") or src_meta.get("source_job_id") or "").strip()
        if parent_mesh_jid:
            parent_dir = lib.find_job_dir(parent_mesh_jid)
            if parent_dir and parent_dir != job_dir:
                resolved_parent_mesh = _resolve_source_mesh_from_job(parent_dir, mode="full")
                if resolved_parent_mesh:
                    candidates.append(resolved_parent_mesh)

    # Prefer detail_glb -> coarse_glb -> primary_mesh -> explicit mesh_path -> textured_glb
    for key in ("detail_glb", "coarse_glb", "primary_mesh"):
        if arts.get(key):
            candidates.append(arts[key])
    candidates.extend([
        job_dir / "geometry" / "detail.glb",
        job_dir / "geometry" / "coarse.glb",
    ])
    if src_meta.get("mesh_path"):
        candidates.append(src_meta["mesh_path"])
    if arts.get("textured_glb"):
        candidates.append(arts["textured_glb"])
    candidates.append(job_dir / "textures" / "textured_mesh.glb")

    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.is_file():
            return str(p)
    return ""


def _create_geo_job_record(
    params: dict[str, Any],
    settings: dict[str, Any],
    image_path: str,
    source_job_id: str,
    project: str,
    title: str,
    preset_key: str,
    tags: list[str],
    asset_group_id: str = "",
) -> tuple[str, dict[str, Path], dict[str, Any], str, str]:
    mode = params.get("mode", "full")
    job_id = f"geo_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    layout = lib.create_asset_layout(project, job_id)
    source_dir = str(lib.find_job_dir(source_job_id)) if source_job_id else ""

    saved_input_path = image_path
    if image_path and Path(image_path).is_file():
        dst_in = layout["input"] / f"original{Path(image_path).suffix.lower() or '.png'}"
        try:
            shutil.copy2(image_path, dst_in)
            saved_input_path = str(dst_in)
        except Exception:
            pass

    meta = {
        "schema_version": 2,
        "job_id": job_id,
        "title": title or (f"{Path(image_path).stem} [{preset_key or mode}]" if image_path else job_id),
        "project": lib.sanitize_slug(project, "default"),
        "preset": preset_key,
        "asset_group_id": asset_group_id,
        "tags": sorted(set(tags)),
        "favorite": False,
        "rating": 0,
        "notes": "",
        "kind": "geo",
        "mode": mode,
        "status": "running",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_path": saved_input_path,
        "source_job_id": source_job_id,
        "params": params,
        "settings_snapshot": settings,
        "artifacts": {},
        "timings": {},
        "mesh_stats": {},
    }
    lib.save_meta(layout["root"], meta)
    return job_id, layout, meta, saved_input_path, source_dir


def _run_geo_job_worker(
    job_id: str,
    layout: dict[str, Path],
    meta: dict[str, Any],
    params: dict[str, Any],
    settings: dict[str, Any],
    saved_input_path: str,
    source_dir: str,
) -> dict[str, Any]:
    mode = params.get("mode", "full")
    preset_key = meta.get("preset", "")
    WORKER.current_job = {"job_id": job_id, "kind": "geo", "mode": mode, "preset": preset_key}

    try:
        if (
            getattr(WORKER, "last_engine", None) == "ultratex"
            and WORKER.proc is not None and WORKER.proc.poll() is None
        ):
            with WORKER._lock:
                WORKER._kill_locked()
        WORKER.last_engine = "geo"
        WORKER.models_loaded = {"geo": True, "tex": False, "ultratex": False}
        res = WORKER.send_command("run_geo", {
            "params": params,
            "settings": settings,
            "out_dir": str(layout["root"]),
            "layout": {k: str(v) for k, v in layout.items()},
            "image_path": saved_input_path,
            "source_dir": source_dir,
        }, settings)
        if res.get("ok"):
            data = res["data"]
            meta.update({
                "status": "done",
                "timings": data.get("timings", {}),
                "artifacts": data.get("artifacts", {}),
                "mesh_stats": data.get("mesh_stats", {}),
                "decode_stats": data.get("decode_stats", {}),
                "gpu": data.get("gpu", {}),
                "repro": data.get("repro", ""),
            })
            meta = lib.organize_job_outputs(layout, meta)
            WORKER.models_loaded = {"geo": bool(settings.get("keep_model_warm", True)), "tex": False, "ultratex": False}
            lib.save_meta(layout["root"], meta)
            lib.rebuild_index(backfill_thumbs=False)
            decorated = lib.decorate_item(meta, layout["root"])
            BROKER.publish({"type": "job_done", "job": decorated})
            return decorated
        meta.update({"status": "error", "error": res.get("error"), "traceback": res.get("traceback")})
        lib.save_meta(layout["root"], meta)
        lib.rebuild_index(backfill_thumbs=False)
        BROKER.publish({"type": "job_error", "job_id": job_id, "error": res.get("error"), "traceback": res.get("traceback")})
        return meta
    except Exception as exc:
        meta.update({"status": "error", "error": str(exc)})
        lib.save_meta(layout["root"], meta)
        lib.rebuild_index(backfill_thumbs=False)
        BROKER.publish({"type": "job_error", "job_id": job_id, "error": str(exc)})
        return meta


def _execute_geo_job(
    params: dict[str, Any],
    settings: dict[str, Any],
    image_path: str,
    source_job_id: str,
    project: str,
    title: str,
    preset_key: str,
    tags: list[str],
    asset_group_id: str = "",
) -> dict[str, Any]:
    job_id, layout, meta, saved_input_path, source_dir = _create_geo_job_record(
        params, settings, image_path, source_job_id, project, title, preset_key, tags, asset_group_id
    )
    return _run_geo_job_worker(job_id, layout, meta, params, settings, saved_input_path, source_dir)


@app.on_event("startup")
async def _startup() -> None:
    BROKER.set_loop(asyncio.get_running_loop())
    lib.ensure_library_dirs()
    lib.migrate_legacy_outputs()
    lib.rebuild_index(backfill_thumbs=True)


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/bootstrap")
def bootstrap():
    settings = load_studio_settings()
    return {
        "settings": settings,
        "defaults_geo": DEFAULT_GEO_PARAMS,
        "defaults_tex": DEFAULT_TEX_PARAMS,
        "presets_geo": GEO_PRESETS,
        "presets_tex": TEX_PRESETS,
        "presets_postprocess": MESH_POSTPROCESS_PRESETS,
        "presets_unbake": UNBAKE_RELIEF_PRESETS,
        "selection_guide": PRESET_SELECTION_GUIDE,
        "hidden_audit": HIDDEN_SETTINGS_AUDIT,
        "blenders": _detect_blenders(),
        "drives": _drive_free_space(),
        "models": _check_models_status(settings),
        "hf_token_present": _hf_token_present(),
        "gpu": _nvidia_telemetry(),
        "worker": WORKER.status(),
        "kandinsky3d_json": _read_kandinsky_defaults(),
        "library_root": str(lib.get_library_dir()),
        "projects": lib.list_projects(),
        "test_inputs": lib.list_test_inputs(),
        "recent_logs": BROKER.recent_logs[-80:],
    }


@app.get("/api/status")
def status():
    settings = load_studio_settings()
    import psutil
    vm = psutil.virtual_memory()
    return {
        "gpu": _nvidia_telemetry(),
        "ram": {
            "used_gb": round(vm.used / (1024**3), 1),
            "total_gb": round(vm.total / (1024**3), 1),
            "pct": vm.percent,
        },
        "worker": WORKER.status(),
        "cumesh": _cumesh_status(),
        "drives": _drive_free_space(),
        "hf_token_present": _hf_token_present(),
        "models": _check_models_status(settings),
    }


@app.post("/api/settings")
def update_settings(body: dict[str, Any]):
    saved = save_studio_settings(body)
    return {"settings": saved, "models": _check_models_status(saved)}


def _inspect_image_alpha(path: str | Path) -> tuple[bool | None, bool | None]:
    """Return `(has_alpha_channel, has_real_transparency)` for an image file, or `(None, None)`."""
    p = Path(path) if path else None
    if not p or not p.is_file():
        return None, None
    try:
        from PIL import Image

        with Image.open(p) as im:
            has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
            if not has_alpha:
                return False, False
            rgba = im.convert("RGBA") if im.mode != "RGBA" else im
            min_a, _ = rgba.getchannel("A").getextrema()
            return True, int(min_a) < 250
    except Exception:
        return None, None


def _job_used_remove_background(job_dir: Path | None, _depth: int = 0) -> bool:
    if not job_dir or not job_dir.is_dir() or _depth > 4:
        return False
    meta_file = job_dir / "metadata.json"
    if not meta_file.is_file():
        return False
    try:
        meta = lib.load_meta(job_dir)
    except Exception:
        return False
    if bool((meta.get("params") or {}).get("remove_background")):
        return True
    parent_jid = str(meta.get("source_job_id") or (meta.get("params") or {}).get("source_job_id") or "").strip()
    if parent_jid:
        parent_dir = lib.find_job_dir(parent_jid)
        if parent_dir and parent_dir != job_dir:
            return _job_used_remove_background(parent_dir, _depth + 1)
    return False


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    lib.ensure_library_dirs()
    ext = Path(file.filename or "file.bin").suffix.lower() or ".bin"
    uid = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
    dst = lib.get_uploads_dir() / uid
    content = await file.read()
    dst.write_bytes(content)
    has_alpha, has_trans = _inspect_image_alpha(dst) if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp") else (None, None)
    return {
        "path": str(dst),
        "filename": file.filename,
        "url": f"/api/library/files/uploads/{uid}",
        "size": len(content),
        "has_alpha": has_alpha,
        "has_transparency": has_trans,
    }


@app.get("/api/library/files/{name:path}")
def serve_library_file(name: str):
    lib_dir = lib.get_library_dir().resolve()
    p = (lib_dir / name).resolve()
    if not str(p).startswith(str(lib_dir)) or not p.is_file():
        raise HTTPException(404)
    media = "model/gltf-binary" if p.suffix.lower() == ".glb" else None
    return FileResponse(p, media_type=media)


@app.get("/api/outputs/{name:path}")
def serve_legacy_output(name: str):
    p = (LEGACY_OUTPUTS_DIR / name).resolve()
    if not str(p).startswith(str(LEGACY_OUTPUTS_DIR.resolve())) or not p.is_file():
        raise HTTPException(404)
    media = "model/gltf-binary" if p.suffix.lower() == ".glb" else None
    return FileResponse(p, media_type=media)


@app.get("/api/events")
async def events():
    q = BROKER.subscribe()

    async def gen():
        try:
            yield ": connected\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            BROKER.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ==================== AGENT & PRESETS DISCOVERY API (R4) ====================
@app.get("/api/presets")
def api_presets():
    return {
        "presets_geo": GEO_PRESETS,
        "presets_tex": TEX_PRESETS,
        "presets_postprocess": MESH_POSTPROCESS_PRESETS,
        "presets_unbake": UNBAKE_RELIEF_PRESETS,
        "defaults_geo": DEFAULT_GEO_PARAMS,
        "defaults_tex": DEFAULT_TEX_PARAMS,
        "selection_guide": PRESET_SELECTION_GUIDE,
    }


def _parse_skill_frontmatter(skill_md: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    try:
        text = skill_md.read_text(encoding="utf-8")
    except OSError:
        return meta
    if not text.startswith("---"):
        return meta
    parts = text.split("---", 2)
    if len(parts) < 3:
        return meta
    for raw_line in parts[1].splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        val = v.strip().strip('"').strip("'")
        if val.startswith("[") and val.endswith("]"):
            meta[k.strip()] = [item.strip().strip('"').strip("'") for item in val[1:-1].split(",") if item.strip()]
        else:
            meta[k.strip()] = val
    return meta


def _discover_knowledge_base_and_memory() -> dict[str, Any]:
    kb_root = WORKSPACE_ROOT / "knowledge_base"
    skills: list[dict[str, Any]] = []
    if kb_root.is_dir():
        for entry in sorted(kb_root.iterdir()):
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            skill_md = entry / "SKILL.md"
            if not skill_md.is_file():
                continue
            fm = _parse_skill_frontmatter(skill_md)
            pdf_path = entry / "README_RU.pdf"
            skills.append({
                "folder": entry.name,
                "name": fm.get("name", entry.name),
                "description": fm.get("description", ""),
                "version": fm.get("version", ""),
                "updated": fm.get("updated", ""),
                "status": fm.get("status", ""),
                "agents": fm.get("agents", []),
                "skill_md": str(skill_md),
                "readme_pdf": str(pdf_path) if pdf_path.is_file() else None,
            })

    cfg_path = WORKSPACE_ROOT / "tools" / "funes_pro_config.json"
    memory_info: dict[str, Any] = {
        "installed": cfg_path.is_file(),
        "config_path": str(cfg_path),
        "cli_script": str(WORKSPACE_ROOT / "tools" / "funes_pro.py"),
        "search_bat": str(WORKSPACE_ROOT / "search_project_memory.bat"),
        "skill_md": str(WORKSPACE_ROOT / ".agents" / "skills" / "kandinsky3d-geo-funes" / "SKILL.md"),
    }
    if cfg_path.is_file():
        try:
            fcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(fcfg, dict):
                funes_dir = Path(str(fcfg.get("funes_dir") or (WORKSPACE_ROOT / "work" / "funes")))
                models_dir = Path(str(fcfg.get("models_dir") or (funes_dir / "models")))
                try:
                    models_dir.resolve().relative_to(funes_dir.resolve())
                    shared_engine = False
                except ValueError:
                    shared_engine = True
                memory_info.update({
                    "slug": fcfg.get("slug"),
                    "rules_file": fcfg.get("rules_file"),
                    "embedding_model": fcfg.get("embedding_model"),
                    "funes_dir": str(funes_dir),
                    "shared_engine": shared_engine,
                    "chunks_lance_exists": (funes_dir / "home" / "memory" / "chunks.lance").exists(),
                    "models_ready_exists": (funes_dir / "state" / "models_ready.json").is_file(),
                    "mcp_servers": {
                        "agy": f"{fcfg.get('slug')}-funes_funes",
                        "codex": f"{str(fcfg.get('slug') or '').replace('-', '_')}_funes",
                        "claude": f"{fcfg.get('slug')}-funes",
                    },
                })
        except (OSError, json.JSONDecodeError):
            memory_info["config_error"] = True

    index_md = kb_root / "INDEX.md"
    guide_pdf = kb_root / "00_Knowledge_Base_Guide_RU.pdf"
    how_to_add = kb_root / "HOW_TO_ADD_SKILL.md"
    return {
        "knowledge_base": {
            "ok": kb_root.is_dir(),
            "root": str(kb_root),
            "index_md": str(index_md) if index_md.is_file() else None,
            "guide_pdf": str(guide_pdf) if guide_pdf.is_file() else None,
            "how_to_add_md": str(how_to_add) if how_to_add.is_file() else None,
            "skill_count": len(skills),
            "skills": skills,
        },
        "project_memory": memory_info,
    }


@app.get("/api/knowledge-base")
def api_knowledge_base():
    info = _discover_knowledge_base_and_memory()
    return {
        "ok": True,
        **info["knowledge_base"],
        "project_memory": info["project_memory"],
    }


@app.get("/api/root-agents.md")
def api_root_agents_md():
    md_path = WORKSPACE_ROOT / "AGENTS.md"
    if not md_path.is_file():
        raise HTTPException(404, "AGENTS.md не найден.")
    return PlainTextResponse(md_path.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")


@app.get("/api/capabilities")
@app.get("/api/agent-manifest")
def api_capabilities():
    settings = load_studio_settings()
    kb_mem = _discover_knowledge_base_and_memory()
    return {
        "service": {
            "name": "Kandinsky3D Studio",
            "version": "2.0",
            "target_url": AGENT_RUNTIME_RULES["target_url"],
            "library_root": str(lib.get_library_dir()),
            "workspace_root": str(WORKSPACE_ROOT),
        },
        "knowledge_base": kb_mem["knowledge_base"],
        "project_memory": kb_mem["project_memory"],
        "cumesh": _cumesh_status(),
        "mcp_servers": [
            {
                "name": "kandinsky3d-studio",
                "script": "tools/kandinsky3d_studio_mcp.py",
                "transport": "stdio",
                "scope": "project-local",
                "description": "Control Kandinsky3D Studio HTTP API & CuMesh GPU tools (geo, tex, ultratex, unbake_relief, mesh_postprocess, 12-cam QA, unload).",
            },
            {
                "name": "kandinsky3d-geo-funes",
                "script": "tools/funes_pro_mcp.py",
                "transport": "stdio",
                "scope": "project-local",
                "description": "Historical session archive ONLY (Funes-Pro, offline CPU). Subordinate to AGENTS.md.",
            },
        ],
        "runtime_invariants": AGENT_RUNTIME_RULES,
        "disk_and_vram_rules": {
            **AGENT_RUNTIME_RULES["vram_invariants"],
            "temp_and_cache_policy": AGENT_RUNTIME_RULES["temp_and_cache_policy"],
            "drives": _drive_free_space(),
        },
        "models": _check_models_status(settings),
        "blenders": _detect_blenders(),
        "kandinsky3d_json": _read_kandinsky_defaults(),
        "presets": {
            "geo": {
                k: {
                    "label": v.get("label"),
                    "tier": v.get("tier"),
                    "target_faces": v.get("target_faces"),
                    "estimated_time_rtx4090": v.get("estimated_time_rtx4090"),
                    "peak_vram_gb": v.get("peak_vram_gb"),
                    "workflow_modes": v.get("workflow_modes"),
                    "recommended_for": v.get("recommended_for"),
                    "description": v.get("description"),
                    "params": v.get("params"),
                }
                for k, v in GEO_PRESETS.items()
            },
            "tex": {
                k: {
                    "label": v.get("label"),
                    "tier": v.get("tier"),
                    "uv_res": v.get("uv_res"),
                    "render_res": v.get("render_res"),
                    "estimated_time_rtx4090": v.get("estimated_time_rtx4090"),
                    "peak_vram_gb": v.get("peak_vram_gb"),
                    "workflow_modes": v.get("workflow_modes"),
                    "recommended_for": v.get("recommended_for"),
                    "description": v.get("description"),
                    "params": v.get("params"),
                }
                for k, v in TEX_PRESETS.items()
            },
            "selection_guide": PRESET_SELECTION_GUIDE,
            "postprocess": MESH_POSTPROCESS_PRESETS,
            "unbake": UNBAKE_RELIEF_PRESETS,
        },
        "endpoints": {
            "discovery": [
                {"method": "GET", "path": "/api/capabilities", "alias": "/api/agent-manifest"},
                {"method": "GET", "path": "/api/knowledge-base"},
                {"method": "GET", "path": "/api/presets"},
                {"method": "GET", "path": "/api/root-agents.md"},
                {"method": "GET", "path": "/api/agents.md"},
                {"method": "GET", "path": "/api/status"},
                {"method": "GET", "path": "/api/bootstrap"},
            ],
            "generation": [
                {
                    "method": "POST",
                    "path": "/api/geo/run",
                    "body_fields": ["preset", "test_input_slug", "image_path", "source_job_id", "project", "title", "tags", "params"],
                    "returns": "{ ok: true, job_id }",
                },
                {
                    "method": "POST",
                    "path": "/api/tex/run",
                    "body_fields": ["preset", "test_input_slug", "image_path", "side_image_paths", "mesh_path", "source_job_id", "source_mesh_job_id", "project", "title", "tags", "params"],
                    "returns": "{ ok: true, job_id }",
                },
                {
                    "method": "POST",
                    "path": "/api/ultratex/run",
                    "body_fields": ["preset", "test_input_slug", "image_path", "side_image_paths", "mesh_path", "source_job_id", "source_mesh_job_id", "project", "title", "tags", "params"],
                    "returns": "{ ok: true, job_id }",
                },
                {
                    "method": "POST",
                    "path": "/api/tex/unbake_relief",
                    "body_fields": ["job_id", "preset", "solver", "max_levels", "edge_threshold", "normal_scale", "displacement_weight"],
                    "returns": "{ ok: true, job_id, unbake_relief }",
                },
                {
                    "method": "POST",
                    "path": "/api/mesh/postprocess",
                    "body_fields": ["job_id", "preset", "mode", "target_faces", "remesh_resolution", "project_back", "taubin_iters"],
                    "returns": "{ ok: true, job_id, postprocess }",
                },
                {"method": "POST", "path": "/api/worker/unload"},
                {"method": "POST", "path": "/api/worker/stop"},
            ],
            "library": [
                {"method": "GET", "path": "/api/library/models"},
                {"method": "GET", "path": "/api/library/items/{job_id}", "alias": "/api/jobs/{job_id}"},
                {"method": "PATCH", "path": "/api/library/models/{model_id}"},
                {"method": "PATCH", "path": "/api/library/items/{job_id}"},
                {"method": "POST", "path": "/api/library/items/{job_id}/thumbnail"},
                {"method": "POST", "path": "/api/library/items/{job_id}/render_preview"},
                {"method": "POST", "path": "/api/library/render_missing_thumbs"},
            ],
            "tools": [
                {"method": "POST", "path": "/api/tools/check_env"},
                {"method": "POST", "path": "/api/tools/benchmark", "body_fields": ["save", "set_backends"]},
            ],
        },
        "workflows": PRESET_SELECTION_GUIDE.get("workflows", {}),
        "hidden_settings_audit": HIDDEN_SETTINGS_AUDIT,
    }


@app.get("/api/agents.md")
def api_agents_md():
    md_path = WORKSPACE_ROOT / "README_AGENTS.md"
    if not md_path.is_file():
        raise HTTPException(404, "README_AGENTS.md не найден.")
    return PlainTextResponse(md_path.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")


# ==================== LIBRARY API (v2 + Unified Models) ====================
@app.get("/api/jobs")
def list_jobs_compat():
    return {"jobs": lib.list_all_items()}


@app.get("/api/library/models")
def library_models(
    project: str = "",
    search: str = "",
    q: str = "",
    kind: str = "",
    preset: str = "",
    favorites_only: bool = False,
    favorite_only: bool = False,
    min_rating: int = 0,
    sort: str = "newest",
):
    models = lib.list_unified_models(
        project=project,
        search=search or q,
        kind=kind,
        preset=preset,
        favorites_only=favorites_only or favorite_only,
        min_rating=min_rating,
        sort=sort,
    )
    return {
        "root": str(lib.get_library_dir()),
        "projects": lib.list_projects(),
        "models": models,
        "test_inputs": lib.list_test_inputs(),
    }


@app.get("/api/library/items")
def library_items(
    project: str = "",
    q: str = "",
    kind: str = "",
    preset: str = "",
    favorite_only: bool = False,
    min_rating: int = 0,
    sort: str = "newest",
):
    return {
        "root": str(lib.get_library_dir()),
        "projects": lib.list_projects(),
        "items": lib.filter_items(
            project=project, q=q, kind=kind, preset=preset,
            favorite_only=favorite_only, min_rating=min_rating, sort=sort,
        ),
        "test_inputs": lib.list_test_inputs(),
    }


@app.get("/api/library/items/{job_id}")
@app.get("/api/jobs/{job_id}")
def library_get_item(job_id: str):
    job_dir = lib.find_job_dir(job_id)
    if not job_dir or not (job_dir / "metadata.json").is_file():
        raise HTTPException(404, "Запуск не найден.")
    meta = lib.load_meta(job_dir)
    item = lib.decorate_item(meta, job_dir)
    all_items = {it["job_id"]: it for it in lib.list_all_items()}
    lin = lib.infer_job_lineage(item, all_items)
    item["parent_job_id"] = lin["parent_job_id"]
    item["stage_role"] = lin["stage_role"]
    model = lib.find_unified_model_for_job(job_id)
    return {
        "item": item,
        "model": model,
        "model_id": model["model_id"] if model else None,
    }


@app.get("/api/library/projects")
def library_projects():
    return {"projects": lib.list_projects(), "root": str(lib.get_library_dir())}


@app.post("/api/library/projects")
def library_create_project(body: dict[str, Any]):
    name = (body.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "Введите имя проекта.")
    return {"project": lib.create_project(name), "projects": lib.list_projects()}


@app.patch("/api/library/items/{job_id}")
def library_patch_item(job_id: str, body: dict[str, Any]):
    updated = lib.update_item_meta(job_id, body)
    if not updated:
        raise HTTPException(404, "Запуск не найден.")
    return {
        "item": updated,
        "model": lib.find_unified_model_for_job(job_id),
        "projects": lib.list_projects(),
    }


@app.patch("/api/library/models/{model_id}")
def library_patch_model(model_id: str, body: dict[str, Any]):
    updated = lib.update_model_meta(model_id, body)
    if not updated:
        raise HTTPException(404, "Модель не найдена.")
    return {"ok": True, "model": updated, "projects": lib.list_projects()}


@app.post("/api/library/items/{job_id}/thumbnail")
async def library_upload_thumbnail(job_id: str, request: Request):
    if not lib.find_job_dir(job_id):
        raise HTTPException(404, "Запуск не найден.")

    ctype = (request.headers.get("content-type") or "").lower()
    image_bytes: bytes | None = None
    if "multipart/form-data" in ctype:
        form = await request.form()
        up = form.get("file")
        if up is None or not hasattr(up, "read"):
            raise HTTPException(400, "Поле 'file' обязательно для multipart/form-data.")
        image_bytes = await up.read()
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(400, f"Ожидался JSON или multipart/form-data: {exc}") from exc
        b64 = str((body or {}).get("image_base64") or "").strip()
        if not b64:
            raise HTTPException(400, "Поле 'image_base64' обязательно.")
        if "," in b64 and b64.lower().startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(400, f"Некорректный base64: {exc}") from exc

    if not image_bytes:
        raise HTTPException(400, "Пустое изображение.")
    try:
        item = lib.save_viewer_thumbnail(job_id, image_bytes, max_size=512)
    except Exception as exc:
        raise HTTPException(400, f"Некорректное изображение: {exc}") from exc

    if not item:
        raise HTTPException(404, "Запуск не найден.")
    return {
        "ok": True,
        "item": item,
        "model": lib.find_unified_model_for_job(job_id),
    }


def _render_single_preview_sync(job_id: str, settings: dict[str, Any]) -> dict[str, Any] | None:
    job_dir = lib.find_job_dir(job_id)
    if not job_dir or not (job_dir / "metadata.json").is_file():
        return None
    meta = lib.load_meta(job_dir)
    # Allow explicit re-render even if thumb_source was canvas_fallback
    if meta.get("thumb_source") != "viewer_snapshot":
        lib.ensure_3d_thumbnail(job_dir, meta, allow_blender=True, settings=settings)
        lib.save_meta(job_dir, meta)
        lib.rebuild_index(backfill_thumbs=False)
    return lib.decorate_item(meta, job_dir)


@app.post("/api/library/items/{job_id}/render_preview")
async def library_render_preview(job_id: str):
    if not lib.find_job_dir(job_id):
        raise HTTPException(404, "Запуск не найден.")
    settings = _effective_settings(load_studio_settings())
    item = await asyncio.to_thread(_render_single_preview_sync, job_id, settings)
    if not item:
        raise HTTPException(404, "Запуск не найден.")
    return {
        "ok": True,
        "item": item,
        "model": lib.find_unified_model_for_job(job_id),
    }


def _render_single_inspection_sync(job_id: str, settings: dict[str, Any]) -> dict[str, Any]:
    from ui.preview_renderer import render_inspection_sheet

    job_dir = lib.find_job_dir(job_id)
    if not job_dir or not (job_dir / "metadata.json").is_file():
        raise FileNotFoundError(f"Запуск '{job_id}' не найден.")
    meta = lib.load_meta(job_dir)
    mesh_p = lib._resolve_primary_glb(job_dir, meta)
    if mesh_p is None or not mesh_p.is_file():
        raise FileNotFoundError("У этого запуска нет .glb меша для 12-камерного осмотра.")
    mode = "pbr" if meta.get("kind") == "tex" else "clay"
    out_sheet = job_dir / "preview" / "inspection_sheet.png"
    closeup_dir = job_dir / "preview" / "closeup_shots"
    res = render_inspection_sheet(
        mesh_p,
        out_sheet,
        mode=mode,
        blender_path=settings.get("blender_path") or None,
        tile_size=768,
        closeup_dir=closeup_dir,
        closeup_size=1024,
    )
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "Не удалось отрендерить лист осмотра 12 камер.")
    arts = dict(meta.get("artifacts") or {})
    arts["inspection_sheet"] = str(out_sheet)
    if res.get("closeup_shots"):
        arts["closeup_shots"] = res["closeup_shots"]
    meta["artifacts"] = arts
    lib.save_meta(job_dir, meta)
    lib.rebuild_index(backfill_thumbs=False)
    return {
        "item": lib.decorate_item(meta, job_dir),
        "elapsed_s": res.get("elapsed_s", 0.0),
        "cameras": res.get("cameras", 12),
        "closeup_shots": res.get("closeup_shots", []),
    }


@app.post("/api/library/items/{job_id}/render_inspection")
async def library_render_inspection(job_id: str):
    if not lib.find_job_dir(job_id):
        raise HTTPException(404, "Запуск не найден.")
    settings = _effective_settings(load_studio_settings())
    try:
        out = await asyncio.to_thread(_render_single_inspection_sync, job_id, settings)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc
    return {
        "ok": True,
        "item": out["item"],
        "elapsed_s": out["elapsed_s"],
        "cameras": out["cameras"],
        "closeup_shots": out.get("closeup_shots", []),
        "model": lib.find_unified_model_for_job(job_id),
    }


@app.post("/api/library/render_missing_thumbs")
async def library_render_missing_thumbs(body: dict[str, Any] | None = Body(default=None)):
    global _THUMB_RENDER_RUNNING
    body = body or {}
    force_blender = bool(body.get("force_blender", False))
    sync_mode = bool(body.get("sync", False))
    settings = _effective_settings(load_studio_settings())

    all_items = lib.list_all_items()
    candidates: list[str] = []
    for it in all_items:
        src = str(it.get("thumb_source") or "")
        if src == "viewer_snapshot":
            continue
        if force_blender or src in ("", "canvas_fallback"):
            candidates.append(it["job_id"])

    def _run_batch() -> dict[str, Any]:
        global _THUMB_RENDER_RUNNING
        updated_ids: list[str] = []
        try:
            for idx, jid in enumerate(candidates, 1):
                BROKER.publish({
                    "type": "tool_output",
                    "tool": "render_thumbs",
                    "text": f"[{idx}/{len(candidates)}] 3D-превью для {jid}...",
                })
                res_item = _render_single_preview_sync(jid, settings)
                if res_item:
                    updated_ids.append(jid)
            BROKER.publish({
                "type": "tool_output",
                "tool": "render_thumbs",
                "text": f"=== Обновлено 3D-миниатюр: {len(updated_ids)} ===",
                "done": True,
            })
            return {"updated": updated_ids}
        finally:
            with _THUMB_RENDER_LOCK:
                _THUMB_RENDER_RUNNING = False

    with _THUMB_RENDER_LOCK:
        if _THUMB_RENDER_RUNNING:
            raise HTTPException(409, "Генерация 3D-миниатюр уже выполняется.")
        _THUMB_RENDER_RUNNING = True

    if sync_mode:
        res = await asyncio.to_thread(_run_batch)
        return {"ok": True, "started": len(candidates) > 0, "queued": len(candidates), "job_ids": candidates, **res}

    if not candidates:
        with _THUMB_RENDER_LOCK:
            _THUMB_RENDER_RUNNING = False
        return {"ok": True, "started": False, "queued": 0, "job_ids": []}

    threading.Thread(target=_run_batch, daemon=True).start()
    return {"ok": True, "started": True, "queued": len(candidates), "job_ids": candidates}


@app.delete("/api/library/items/{job_id}")
@app.delete("/api/jobs/{job_id}")
def library_delete_item(job_id: str):
    if not lib.delete_item(job_id):
        raise HTTPException(404, "Запуск не найден.")
    return {"ok": True, "projects": lib.list_projects()}


@app.post("/api/library/reindex")
def library_reindex():
    return {"index": lib.rebuild_index(backfill_thumbs=True)}


@app.get("/api/library/items/{job_id}/zip")
def library_zip_item(job_id: str, include_latents: bool = False):
    dst = TMP_DIR / f"{job_id}.zip"
    built = lib.build_item_zip(job_id, dst, include_latents=include_latents)
    if not built:
        raise HTTPException(404, "Запуск не найден.")
    return FileResponse(built, filename=f"{job_id}.zip", media_type="application/zip")


@app.get("/api/library/test_inputs")
def library_test_inputs():
    return {"test_inputs": lib.list_test_inputs()}


@app.post("/api/open_folder")
def open_folder(body: dict[str, Any]):
    lib_dir = lib.get_library_dir()
    path = Path(body.get("path") or lib_dir).resolve()
    if not path.exists():
        path = lib_dir
    if path.is_file():
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        subprocess.Popen(["explorer", str(path)])
    return {"ok": True}


# ==================== GEO / BATCH / TEX RUNS ====================
@app.post("/api/geo/run")
def run_geo(body: dict[str, Any]):
    if WORKER.busy:
        raise HTTPException(409, "Воркер уже выполняет задачу.")

    raw_body_params = dict(body.get("params") or {})
    preset_key = (body.get("preset") or "").strip()
    if preset_key and preset_key not in GEO_PRESETS:
        raise HTTPException(400, f"Неизвестный geo-пресет: '{preset_key}'.")

    preset_params = dict(GEO_PRESETS[preset_key]["params"]) if preset_key else {}
    params = {**DEFAULT_GEO_PARAMS, **preset_params, **raw_body_params}

    settings = _effective_settings(load_studio_settings())
    mode = params.get("mode", "full")
    tex_engine_req = str(params.get("tex_engine") or "kandinsky").lower()
    if tex_engine_req == "ultratex" and mode != "full":
        raise HTTPException(400, f"Движок UltraTex FLUX.2 поддерживает только режим 'full' (запрошен '{mode}').")
    image_path = str(body.get("image_path") or "").strip()
    source_job_id = str(params.get("source_job_id") or body.get("source_job_id") or "").strip()
    params["source_job_id"] = source_job_id
    project = body.get("project") or settings.get("default_project") or "default"
    title = body.get("title") or ""
    tags = list(body.get("tags") or [])
    asset_group_id = str(body.get("asset_group_id") or "").strip()

    if not image_path and body.get("test_input_slug"):
        ti = _resolve_test_input(str(body["test_input_slug"]))
        hero = ti.get("hero") or {}
        image_path = str(hero.get("path") or "")
        if (
            image_path
            and Path(image_path).stem.lower().endswith("_rgba")
            and "remove_background" not in raw_body_params
        ):
            params["remove_background"] = False

    if mode in ("detail_from_coarse", "detail_from_coarse_latents", "redecode"):
        if not source_job_id:
            raise HTTPException(400, "Выберите исходный запуск с сохраненными латентами.")
        src_dir = lib.find_job_dir(source_job_id)
        if not src_dir:
            raise HTTPException(400, f"Исходный запуск '{source_job_id}' не найден.")
        if not image_path:
            image_path = _resolve_source_image_from_job(src_dir)
        if "remove_background" not in raw_body_params and _job_used_remove_background(src_dir):
            params["remove_background"] = True

    if mode != "redecode" and (not image_path or not Path(image_path).is_file()):
        raise HTTPException(400, "Загрузите входное изображение (PNG/JPG) или укажите test_input_slug.")

    job_id, layout, meta, saved_input_path, source_dir = _create_geo_job_record(
        params, settings, image_path, source_job_id, project, title, preset_key, tags, asset_group_id
    )
    WORKER.busy = True
    WORKER.current_job = {"job_id": job_id, "kind": "geo", "mode": mode, "preset": preset_key}

    def _bg():
        try:
            _run_geo_job_worker(job_id, layout, meta, params, settings, saved_input_path, source_dir)
        finally:
            WORKER.busy = False
            WORKER.current_job = None

    threading.Thread(target=_bg, daemon=True).start()
    return {"ok": True, "job_id": job_id}


@app.post("/api/geo/batch_presets")
def run_geo_batch_presets(body: dict[str, Any]):
    if WORKER.busy:
        raise HTTPException(409, "Воркер уже выполняет задачу.")
    preset_keys = [k for k in (body.get("presets") or []) if k in GEO_PRESETS]
    if not preset_keys:
        raise HTTPException(400, "Выберите хотя бы один пресет для тест-матрицы.")
    image_path = str(body.get("image_path") or "").strip()
    if not image_path and body.get("test_input_slug"):
        ti = _resolve_test_input(str(body["test_input_slug"]))
        image_path = str((ti.get("hero") or {}).get("path") or "")
    if not image_path or not Path(image_path).is_file():
        raise HTTPException(400, "Выберите входное изображение.")
    project = body.get("project") or Path(image_path).parent.name or "benchmark"
    base_params = {**DEFAULT_GEO_PARAMS, **(body.get("params") or {})}
    settings = _effective_settings(load_studio_settings())

    WORKER.busy = True

    def _bg():
        try:
            total = len(preset_keys)
            for idx, key in enumerate(preset_keys, 1):
                preset = GEO_PRESETS[key]
                p = {**base_params, **preset["params"]}
                BROKER.publish({
                    "type": "stage",
                    "stage": "batch",
                    "message": f"Тест-матрица [{idx}/{total}]: {preset['label']}",
                })
                res = _execute_geo_job(
                    p, settings, image_path, "", project,
                    f"{project} — {preset['label']}", key, ["benchmark", key, preset.get("tier", "").lower()],
                )
                if res.get("status") == "error" and "токен" in str(res.get("error", "")).lower():
                    break
        finally:
            WORKER.busy = False
            WORKER.current_job = None

    threading.Thread(target=_bg, daemon=True).start()
    return {"ok": True, "count": len(preset_keys), "presets": preset_keys}


@app.post("/api/tex/run")
def run_tex(body: dict[str, Any]):
    if WORKER.busy:
        raise HTTPException(409, "Воркер уже выполняет задачу.")

    raw_body_params = dict(body.get("params") or {})
    preset_key = (body.get("preset") or "").strip()
    if preset_key and preset_key not in TEX_PRESETS:
        raise HTTPException(400, f"Неизвестный tex-пресет: '{preset_key}'.")

    preset_params = dict(TEX_PRESETS[preset_key]["params"]) if preset_key else {}
    params = {**DEFAULT_TEX_PARAMS, **preset_params, **raw_body_params}

    settings = _effective_settings(load_studio_settings())
    mode = params.get("mode", "full")
    tex_engine_req = str(params.get("tex_engine") or "kandinsky").lower()
    if tex_engine_req == "ultratex" and mode != "full":
        raise HTTPException(400, f"Движок UltraTex FLUX.2 поддерживает только режим 'full' (запрошен '{mode}').")
    image_path = str(body.get("image_path") or "").strip()
    mesh_path = str(body.get("mesh_path") or "").strip()
    source_job_id = str(params.get("source_job_id") or body.get("source_job_id") or "").strip()
    source_mesh_job_id = str(
        body.get("source_mesh_job_id") or params.get("source_mesh_job_id") or source_job_id
    ).strip()
    params["source_job_id"] = source_job_id

    ref_job_id = source_job_id or source_mesh_job_id
    source_dir_path = lib.find_job_dir(ref_job_id) if ref_job_id else None
    source_dir = str(source_dir_path) if source_dir_path else ""

    if not image_path and body.get("test_input_slug"):
        ti = _resolve_test_input(str(body["test_input_slug"]))
        image_path = str((ti.get("hero") or {}).get("path") or "")
        if (
            image_path
            and Path(image_path).stem.lower().endswith("_rgba")
            and "remove_background" not in raw_body_params
        ):
            params["remove_background"] = False

    if source_dir_path:
        if not mesh_path:
            mesh_path = _resolve_source_mesh_from_job(source_dir_path, mode=mode)
        if not image_path:
            image_path = _resolve_source_image_from_job(source_dir_path)

    if mode != "rebake_def" and "remove_background" not in raw_body_params and image_path:
        has_alpha_ch, has_real_trans = _inspect_image_alpha(image_path)
        if has_alpha_ch is False:
            params["remove_background"] = True
        elif source_dir_path and has_real_trans is False and _job_used_remove_background(source_dir_path):
            params["remove_background"] = True

    project = body.get("project") or settings.get("default_project") or "default"
    title = body.get("title") or ""
    tags = list(body.get("tags") or [])
    asset_group_id = str(body.get("asset_group_id") or "").strip()

    if not mesh_path or not Path(mesh_path).is_file():
        raise HTTPException(400, "Загрузите или выберите 3D-меш (GLB/OBJ/PLY) или укажите source_job_id.")
    if mode != "rebake_def" and (not image_path or not Path(image_path).is_file()):
        raise HTTPException(400, "Загрузите референсное изображение или укажите source_job_id / test_input_slug.")

    job_id = f"tex_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    layout = lib.create_asset_layout(project, job_id)
    saved_input_path = image_path
    if image_path and Path(image_path).is_file():
        dst_in = layout["input"] / f"original{Path(image_path).suffix.lower() or '.png'}"
        try:
            shutil.copy2(image_path, dst_in)
            saved_input_path = str(dst_in)
        except Exception:
            pass

    raw_side_paths = body.get("side_image_paths") if "side_image_paths" in body else (params.get("side_image_paths") or [])
    if not isinstance(raw_side_paths, list):
        raise HTTPException(400, "Поле 'side_image_paths' должно быть списком путей.")
    cleaned_sides = [str(sp or "").strip() for sp in raw_side_paths if str(sp or "").strip()]
    if len(cleaned_sides) not in (0, 3):
        raise HTTPException(400, "Для режима Turnaround (4 стороны) передайте ровно 3 дополнительных изображения [Right, Back, Left] (или пустой список для 1 вида).")
    saved_side_paths: list[str] = []
    for s_idx, sp_str in enumerate(cleaned_sides, start=1):
        if not Path(sp_str).is_file():
            raise HTTPException(400, f"Файл бокового ракурса Turnaround не найден: {sp_str}")
        dst_s = layout["input"] / f"side_{s_idx}{Path(sp_str).suffix.lower() or '.png'}"
        try:
            shutil.copy2(sp_str, dst_s)
            saved_side_paths.append(str(dst_s))
        except Exception:
            saved_side_paths.append(sp_str)
    params["side_image_paths"] = saved_side_paths

    tex_engine_tag = str(params.get("tex_engine") or "kandinsky").lower()
    extra_tags = ["pbr"]
    is_supertex_job = bool(
        tex_engine_tag != "ultratex"
        and (
            params.get("supertex_upscale_4x")
            or params.get("supertex_hybrid_bake")
            or params.get("bottom_cure")
            or params.get("source_color_match")
            or float(params.get("white_rim_px") or 0.0) > 0.0
        )
    )
    if tex_engine_tag == "ultratex":
        extra_tags.append("ultratex")
    elif is_supertex_job:
        extra_tags.append("supertex")

    default_title_prefix = "UltraTex" if tex_engine_tag == "ultratex" else ("SuperTex" if "supertex" in extra_tags else "Tex")
    meta = {
        "schema_version": 2,
        "job_id": job_id,
        "title": title or f"{default_title_prefix} {Path(mesh_path).stem} [{preset_key or mode}]",
        "project": lib.sanitize_slug(project, "default"),
        "preset": preset_key,
        "asset_group_id": asset_group_id,
        "tags": sorted(set(tags + extra_tags)),
        "favorite": False,
        "rating": 0,
        "notes": "",
        "kind": "tex",
        "mode": mode,
        "status": "running",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_path": saved_input_path,
        "side_image_paths": saved_side_paths,
        "mesh_path": mesh_path,
        "source_job_id": source_job_id,
        "source_mesh_job_id": source_mesh_job_id,
        "params": params,
        "settings_snapshot": settings,
        "artifacts": {},
        "timings": {},
        "mesh_stats": {},
        "tex_stats": {},
    }
    lib.save_meta(layout["root"], meta)
    WORKER.busy = True
    WORKER.current_job = {"job_id": job_id, "kind": "tex", "tex_engine": tex_engine_tag, "mode": mode, "preset": preset_key}

    def _bg():
        try:
            # VRAM safety: switching to/from UltraTex FLUX.2 always gets a FRESH worker process.
            prev_engine = getattr(WORKER, "last_engine", None)
            if (
                WORKER.proc is not None and WORKER.proc.poll() is None
                and prev_engine is not None and prev_engine != tex_engine_tag
                and "ultratex" in (prev_engine, tex_engine_tag)
            ):
                BROKER.publish({"type": "stage", "stage": "worker_restart",
                                "message": f"Смена движка {prev_engine} → {tex_engine_tag}: перезапуск GPU-воркера для чистой VRAM..."})
                with WORKER._lock:
                    WORKER._kill_locked()
            WORKER.last_engine = tex_engine_tag
            WORKER.models_loaded = {
                "geo": False,
                "tex": tex_engine_tag != "ultratex",
                "ultratex": tex_engine_tag == "ultratex",
            }
            res = WORKER.send_command("run_tex", {
                "preset": preset_key,
                "params": params,
                "settings": settings,
                "out_dir": str(layout["root"]),
                "layout": {k: str(v) for k, v in layout.items()},
                "image_path": saved_input_path,
                "side_image_paths": saved_side_paths,
                "mesh_path": mesh_path,
                "source_dir": source_dir,
            }, settings)
            if res.get("ok"):
                data = res["data"]
                meta.update({
                    "timings": data.get("timings", {}),
                    "artifacts": data.get("artifacts", {}),
                    "mesh_stats": data.get("mesh_stats", {}),
                    "tex_stats": data.get("tex_stats", {}),
                    "gpu": data.get("gpu", {}),
                    "repro": data.get("repro", ""),
                })
                lib.organize_job_outputs(layout, meta)
                keep_warm = bool(settings.get("keep_model_warm", True))
                if mode == "rebake_def":
                    WORKER.models_loaded = {"geo": False, "tex": False, "ultratex": False}
                else:
                    WORKER.models_loaded = {
                        "geo": False,
                        "tex": keep_warm and (tex_engine_tag != "ultratex"),
                        "ultratex": keep_warm and (tex_engine_tag == "ultratex"),
                    }

                # Optional post-PBR High-Poly relief / Self-HighPoly AO+Cavity recovery BEFORE marking status='done'!
                want_norm = bool(params.get("bake_normal_from_highpoly", True))
                want_ao_cavity = bool(params.get("bake_ao_cavity", True))
                want_hp = bool(params.get("export_highpoly_pbr", False))
                if want_norm or want_hp or want_ao_cavity:
                    lib.save_meta(layout["root"], meta)  # still status='running' while enhancing
                    low_fc = int(((meta.get("mesh_stats") or {}).get("textured") or {}).get("faces") or 0)
                    hp_cand, _, _ = _find_highpoly_sculpt_for_tex_job(
                        job_id, min_faces=max(int(low_fc * 1.35), 180_000)
                    )
                    has_hp = hp_cand is not None and hp_cand.is_file()
                    want_self_ao = (not has_hp) and want_ao_cavity and low_fc >= 250_000
                    if (has_hp and (want_norm or want_hp)) or want_self_ao:
                        # Unload warm DiT from worker GPU before running 1.5M-face CUDA Normal/AO baker in server!
                        if WORKER.proc is not None and WORKER.proc.poll() is None:
                            try:
                                WORKER.send_command("unload", {}, settings, timeout=60)
                                WORKER.models_loaded = {"geo": False, "tex": False, "ultratex": False}
                            except Exception:
                                pass
                        try:
                            _enhance_tex_job_with_highpoly_sync(
                                job_id=job_id,
                                bake_normal=want_norm if has_hp else False,
                                transfer_highpoly=want_hp if has_hp else False,
                                render_comparison=False,
                                settings=settings,
                            )
                            meta.update(lib.load_meta(layout["root"]))
                        except Exception as hp_exc:
                            BROKER.publish({
                                "type": "log",
                                "stream": "stderr",
                                "text": f"[High-Poly PBR] Пропущено авто-улучшение: {hp_exc}",
                            })

                meta["status"] = "done"
                lib.save_meta(layout["root"], meta)
                lib.rebuild_index(backfill_thumbs=False)
                BROKER.publish({"type": "job_done", "job": lib.decorate_item(meta, layout["root"])})
            else:
                meta.update({"status": "error", "error": res.get("error"), "traceback": res.get("traceback")})
                lib.save_meta(layout["root"], meta)
                lib.rebuild_index(backfill_thumbs=False)
                BROKER.publish({"type": "job_error", "job_id": job_id, "error": res.get("error"), "traceback": res.get("traceback")})
        except Exception as exc:
            meta.update({"status": "error", "error": str(exc)})
            lib.save_meta(layout["root"], meta)
            lib.rebuild_index(backfill_thumbs=False)
            BROKER.publish({"type": "job_error", "job_id": job_id, "error": str(exc)})
        finally:
            WORKER.busy = False
            WORKER.current_job = None

    threading.Thread(target=_bg, daemon=True).start()
    return {"ok": True, "job_id": job_id}


@app.post("/api/ultratex/run")
def run_ultratex(body: dict[str, Any]):
    """Dedicated endpoint for Standalone UltraTex FLUX.2 + GPU 4K Hybrid texturing."""
    merged_body = dict(body or {})
    if not (merged_body.get("preset") or "").strip():
        merged_body["preset"] = "ultratex_hero_4k"
    p_in = dict(merged_body.get("params") or {})
    p_in["tex_engine"] = "ultratex"
    merged_body["params"] = p_in
    return run_tex(merged_body)


def _find_highpoly_sculpt_for_tex_job(tex_job_id: str, min_faces: int = 200_000) -> tuple[Path | None, str, int]:
    model = lib.find_unified_model_for_job(tex_job_id)
    if not model:
        return None, "", 0
    best_path: Path | None = None
    best_jid = ""
    best_faces = 0
    for v in model.get("versions") or []:
        if v.get("kind") != "geo" or v.get("status") != "done":
            continue
        faces = int(((v.get("mesh_stats") or {}).get("detail") or {}).get("faces") or 0)
        if faces < min_faces:
            continue
        v_dir = lib.find_job_dir(v["job_id"])
        if not v_dir:
            continue
        cand = lib.resolve_subdir_file(v_dir, "geometry", "detail.glb")
        if cand and cand.is_file() and faces > best_faces:
            best_path = cand
            best_jid = v["job_id"]
            best_faces = faces
    return best_path, best_jid, best_faces


def _enhance_tex_job_with_highpoly_sync(
    *,
    job_id: str,
    bake_normal: bool = True,
    transfer_highpoly: bool = True,
    render_comparison: bool = False,
    high_job_id: str = "",
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from ui.highpoly_pbr import (
        bake_high_to_low_normal_map,
        bake_self_highpoly_ao_cavity,
        render_macro_comparison_sheet,
        transfer_pbr_to_highpoly_mesh,
    )

    job_dir = lib.find_job_dir(job_id)
    if not job_dir or not (job_dir / "metadata.json").is_file():
        raise FileNotFoundError(f"Tex-запуск '{job_id}' не найден.")
    meta = lib.load_meta(job_dir)
    if meta.get("kind") != "tex":
        raise ValueError(f"Запуск '{job_id}' не является PBR-текстурированием.")

    low_glb = lib.resolve_subdir_file(job_dir, "textures", "textured_mesh.glb")
    albedo_p = lib.resolve_subdir_file(job_dir, "textures", "baked_albedo.png")
    mr_p = lib.resolve_subdir_file(job_dir, "textures", "baked_mr.png")
    if not (low_glb and albedo_p and mr_p):
        raise FileNotFoundError("В папке запуска отсутствуют textured_mesh.glb / baked_albedo.png / baked_mr.png.")

    low_faces = int(((meta.get("mesh_stats") or {}).get("textured") or {}).get("faces") or 0)
    high_path: Path | None = None
    src_high_jid = high_job_id.strip()
    high_faces = 0
    if src_high_jid:
        hdir = lib.find_job_dir(src_high_jid)
        if hdir:
            high_path = lib.resolve_subdir_file(hdir, "geometry", "detail.glb")
            hmeta = lib.load_meta(hdir) if (hdir / "metadata.json").is_file() else {}
            high_faces = int(((hmeta.get("mesh_stats") or {}).get("detail") or {}).get("faces") or 0)
    if high_path is None:
        high_path, src_high_jid, high_faces = _find_highpoly_sculpt_for_tex_job(
            job_id, min_faces=max(int(low_faces * 1.35), 180_000)
        )
    want_ao_cavity = bool((meta.get("params") or {}).get("bake_ao_cavity", True))
    d_tex = job_dir / "textures"
    d_prev = job_dir / "preview"
    d_tex.mkdir(parents=True, exist_ok=True)
    d_prev.mkdir(parents=True, exist_ok=True)

    arts = dict(meta.get("artifacts") or {})
    hp_stats = dict(meta.get("highpoly_pbr_stats") or {})
    out_norm_png = d_tex / "baked_normal.png"
    out_ao_png = d_tex / "baked_ao.png"
    out_cavity_png = d_tex / "baked_cavity.png"
    out_orm_png = d_tex / "baked_orm.png"
    out_alb_cav_png = d_tex / "baked_albedo_cavity.png"
    out_norm_glb = d_tex / "textured_normal_4k.glb"
    out_hp_glb = d_tex / "highpoly_textured_4k.glb"

    if high_path is None or not high_path.is_file():
        if low_faces >= 250_000 and want_ao_cavity and not high_job_id.strip():
            uv_target = int((meta.get("params") or {}).get("uv_resolution") or 0) or None
            lbl_k = f"{(uv_target // 1024)}K" if uv_target else "native"
            BROKER.publish({
                "type": "stage",
                "stage": "self_highpoly_orm",
                "message": f"Запекание {lbl_k} Self-AO + Cavity прямо на High-Poly ({low_faces:,} △)...",
            })
            self_orm = bake_self_highpoly_ao_cavity(
                mesh_glb_path=low_glb,
                albedo_path=albedo_p,
                mr_path=mr_p,
                out_ao_png=out_ao_png,
                out_cavity_png=out_cavity_png,
                out_orm_png=out_orm_png,
                out_glb_path=low_glb,
                uv_resolution=uv_target,
                chunk_texels=262_144,
            )
            if out_ao_png.is_file():
                arts["baked_ao"] = str(out_ao_png)
            if out_cavity_png.is_file():
                arts["baked_cavity"] = str(out_cavity_png)
            if out_orm_png.is_file():
                arts["baked_orm"] = str(out_orm_png)
            hp_stats["mode"] = "self_highpoly"
            hp_stats["self_highpoly_orm"] = self_orm
            hp_stats["high_faces"] = low_faces
            if meta.get("thumb_source") != "viewer_snapshot":
                from ui.preview_renderer import render_mesh_preview

                eff_settings = settings or _effective_settings(load_studio_settings())
                BROKER.publish({
                    "type": "stage",
                    "stage": "preview_render",
                    "message": "Обновление PBR-превью с Self-AO/Cavity...",
                })
                prev_res = render_mesh_preview(
                    low_glb,
                    sheet_path=d_prev / "pbr_sheet.png",
                    thumb_path=d_prev / "thumb.png",
                    mode="pbr",
                    blender_path=eff_settings.get("blender_path") or None,
                )
                if prev_res.get("ok"):
                    arts["pbr_sheet"] = str(d_prev / "pbr_sheet.png")
                    arts["thumb"] = str(d_prev / "thumb.png")
                    meta["thumb_source"] = "pbr_sheet_34"
            meta["artifacts"] = arts
            meta["highpoly_pbr_stats"] = hp_stats
            lib.save_meta(job_dir, meta)
            lib.rebuild_index(backfill_thumbs=False)
            return lib.decorate_item(meta, job_dir)
        raise FileNotFoundError("Для этой модели не найден High-Poly скульпт (>180k граней) для переноса микрорельефа.")

    hp_stats["source_highpoly_job_id"] = src_high_jid
    ao_baked_this_run = False

    if bake_normal:
        BROKER.publish({
            "type": "stage",
            "stage": "normal_bake_4k",
            "message": f"Запекание 4K Normal + AO/Cavity с High-Poly ({high_faces:,} △ → {low_faces:,} △)...",
        })
        m1 = bake_high_to_low_normal_map(
            high_mesh_path=high_path,
            low_tex_glb_path=low_glb,
            albedo_path=albedo_p,
            mr_path=mr_p,
            out_normal_png=out_norm_png,
            out_glb_path=out_norm_glb,
            bake_ao_cavity=want_ao_cavity,
            out_ao_png=out_ao_png if want_ao_cavity else None,
            out_cavity_png=out_cavity_png if want_ao_cavity else None,
            out_orm_png=out_orm_png if want_ao_cavity else None,
            out_albedo_cavity_png=out_alb_cav_png if want_ao_cavity else None,
        )
        arts["baked_normal"] = str(out_norm_png)
        arts["textured_normal_glb"] = str(out_norm_glb)
        if want_ao_cavity and out_ao_png.is_file():
            arts["baked_ao"] = str(out_ao_png)
            ao_baked_this_run = True
        else:
            arts.pop("baked_ao", None)
        if want_ao_cavity and out_cavity_png.is_file():
            arts["baked_cavity"] = str(out_cavity_png)
        else:
            arts.pop("baked_cavity", None)
        if want_ao_cavity and out_orm_png.is_file():
            arts["baked_orm"] = str(out_orm_png)
        else:
            arts.pop("baked_orm", None)
        hp_stats["method1_normal_4k"] = m1
        hp_stats["high_faces"] = m1["high_faces"]

    if transfer_highpoly:
        BROKER.publish({
            "type": "stage",
            "stage": "highpoly_uv_transfer",
            "message": f"Бесшовный перенос 4K PBR UV на High-Poly ({high_faces:,} △)...",
        })
        use_ao_for_hp = bool(want_ao_cavity and (ao_baked_this_run or (not bake_normal and out_orm_png.is_file())))
        alb_for_hp = out_alb_cav_png if (use_ao_for_hp and out_alb_cav_png.is_file()) else albedo_p
        mr_for_hp = out_orm_png if (use_ao_for_hp and out_orm_png.is_file()) else mr_p
        m2 = transfer_pbr_to_highpoly_mesh(
            high_mesh_path=high_path,
            low_tex_glb_path=low_glb,
            albedo_path=alb_for_hp,
            mr_path=mr_for_hp,
            out_glb_path=out_hp_glb,
            has_occlusion=use_ao_for_hp,
        )
        arts["highpoly_textured_glb"] = str(out_hp_glb)
        hp_stats["method2_highpoly_4k"] = m2
        hp_stats["high_faces"] = m2["high_faces"]

    if render_comparison and out_norm_glb.is_file() and out_hp_glb.is_file():
        BROKER.publish({
            "type": "stage",
            "stage": "macro_compare_render",
            "message": "Рендер 2×3 макро-сравнения методов в Blender Cycles...",
        })
        eff_settings = settings or _effective_settings(load_studio_settings())
        cmp_sheet = d_prev / "macro_comparison_sheet.png"
        cmp_res = render_macro_comparison_sheet(
            base_125k_glb=low_glb,
            normal_4k_glb=out_norm_glb,
            highpoly_15m_glb=out_hp_glb,
            out_sheet_path=cmp_sheet,
            blender_path=eff_settings.get("blender_path") or None,
        )
        arts["macro_comparison_sheet"] = str(cmp_sheet)
        hp_stats["macro_comparison"] = cmp_res

    best_preview_glb = out_norm_glb if out_norm_glb.is_file() else (out_hp_glb if out_hp_glb.is_file() else None)
    if best_preview_glb is not None and meta.get("thumb_source") != "viewer_snapshot":
        from ui.preview_renderer import render_mesh_preview

        eff_settings = settings or _effective_settings(load_studio_settings())
        BROKER.publish({
            "type": "stage",
            "stage": "preview_render",
            "message": "Обновление гладкого 3D PBR-превью и обложки...",
        })
        prev_res = render_mesh_preview(
            best_preview_glb,
            sheet_path=d_prev / "pbr_sheet.png",
            thumb_path=d_prev / "thumb.png",
            mode="pbr",
            blender_path=eff_settings.get("blender_path") or None,
        )
        if prev_res.get("ok"):
            arts["pbr_sheet"] = str(d_prev / "pbr_sheet.png")
            arts["thumb"] = str(d_prev / "thumb.png")
            meta["thumb_source"] = "pbr_sheet_34"

    meta["artifacts"] = arts
    meta["highpoly_pbr_stats"] = hp_stats
    lib.save_meta(job_dir, meta)
    lib.rebuild_index(backfill_thumbs=False)
    return lib.decorate_item(meta, job_dir)


def _cumesh_status() -> dict[str, Any]:
    from ui.cumesh_ops import CUMESH_FEATURES, CUMESH_VERSION, HAS_CUMESH

    return {
        "available": bool(HAS_CUMESH),
        "version": CUMESH_VERSION if HAS_CUMESH else "",
        "features": list(CUMESH_FEATURES) if HAS_CUMESH else [],
    }


@app.post("/api/tex/unbake_relief")
def tex_unbake_relief(body: dict[str, Any]):
    """Recover high-poly relief geometry from a tex job's UV mesh + 4K tangent normal map."""
    from ui.cumesh_ops import HAS_CUMESH, unbake_normal_map_to_mesh
    from ui.preview_renderer import render_mesh_preview

    if not HAS_CUMESH:
        raise HTTPException(503, "CuMesh не установлен в этом окружении.")
    if WORKER.busy:
        raise HTTPException(409, "GPU-воркер занят другой задачей.")

    job_id = str(body.get("job_id") or "").strip()
    if not job_id:
        raise HTTPException(400, "Укажите 'job_id' PBR-запуска.")
    job_dir = lib.find_job_dir(job_id)
    if not job_dir or not (job_dir / "metadata.json").is_file():
        raise HTTPException(404, f"Запуск '{job_id}' не найден.")
    meta = lib.load_meta(job_dir)
    if meta.get("kind") != "tex":
        raise HTTPException(400, f"Запуск '{job_id}' не является PBR-текстурированием.")

    low_glb = lib.resolve_subdir_file(job_dir, "textures", "textured_mesh.glb")
    norm_png = lib.resolve_subdir_file(job_dir, "textures", "baked_normal.png")
    if not low_glb or not low_glb.is_file():
        raise HTTPException(404, "В запуске отсутствует textured_mesh.glb.")
    if not norm_png or not norm_png.is_file():
        raise HTTPException(404, "В запуске отсутствует baked_normal.png (сначала выполните Метод 1).")

    preset_key = str(body.get("preset") or "").strip()
    if preset_key:
        if preset_key not in UNBAKE_RELIEF_PRESETS:
            raise HTTPException(400, f"Неизвестный пресет Unbake: '{preset_key}'.")
        p_cfg = UNBAKE_RELIEF_PRESETS[preset_key]
        if not p_cfg.get("enabled", True):
            raise HTTPException(
                400,
                "Выбран режим 'keep_original_sharp' (без Unbake — исходная резкая сетка + 4K Normal). Выберите пресет unbake_* для выдавливания.",
            )
    else:
        p_cfg = {}

    solver = str(body.get("solver") or p_cfg.get("solver") or "gn").strip().lower()
    if solver not in ("gn", "pcg"):
        raise HTTPException(400, "solver должен быть 'gn' или 'pcg'.")
    max_levels = int(body.get("max_levels") if body.get("max_levels") not in (None, "") else p_cfg.get("max_levels", 2))
    raw_thr = body.get("edge_threshold")
    edge_threshold = float(raw_thr) if raw_thr not in (None, "", 0) else None
    normal_scale = float(
        body.get("normal_scale") if body.get("normal_scale") not in (None, "") else p_cfg.get("normal_scale", 1.0)
    )
    displacement_weight = float(
        body.get("displacement_weight")
        if body.get("displacement_weight") not in (None, "")
        else p_cfg.get("displacement_weight", 12.0)
    )
    settings = _effective_settings(load_studio_settings())

    WORKER.busy = True
    WORKER.current_job = {"job_id": job_id, "kind": "unbake_relief"}
    try:
        if WORKER.proc is not None and WORKER.proc.poll() is None:
            try:
                WORKER.send_command("unload", {}, settings, timeout=60)
                WORKER.models_loaded = {"geo": False, "tex": False, "ultratex": False}
            except Exception:
                pass
        d_geom = job_dir / "geometry"
        d_prev = job_dir / "preview"
        d_geom.mkdir(parents=True, exist_ok=True)
        d_prev.mkdir(parents=True, exist_ok=True)
        out_glb = d_geom / "unbaked_relief.glb"
        stats = unbake_normal_map_to_mesh(
            low_glb,
            norm_png,
            out_glb,
            solver=solver,
            edge_threshold=edge_threshold,
            max_levels=max_levels,
            normal_scale=normal_scale,
            displacement_weight=displacement_weight,
        )
        if preset_key:
            stats["preset"] = preset_key
        arts = dict(meta.get("artifacts") or {})
        arts["unbaked_relief_glb"] = str(out_glb)
        sheet_p = d_prev / "unbaked_clay_sheet.png"
        prev_res = render_mesh_preview(
            out_glb,
            sheet_path=sheet_p,
            thumb_path=None,
            mode="clay",
            blender_path=settings.get("blender_path") or None,
        )
        if prev_res.get("ok") and sheet_p.is_file():
            arts["unbaked_clay_sheet"] = str(sheet_p)
        hp_stats = dict(meta.get("highpoly_pbr_stats") or {})
        hp_stats["unbake_relief"] = stats
        meta["artifacts"] = arts
        meta["highpoly_pbr_stats"] = hp_stats
        lib.save_meta(job_dir, meta)
        lib.rebuild_index(backfill_thumbs=False)
        decorated = lib.decorate_item(meta, job_dir)
        BROKER.publish({"type": "job_done", "job": decorated})
        return {"ok": True, "job_id": job_id, "unbake_relief": stats, "item": decorated}
    except Exception as exc:
        raise HTTPException(500, f"Ошибка обратного запекания: {exc}") from exc
    finally:
        WORKER.busy = False
        WORKER.current_job = None


@app.post("/api/mesh/postprocess")
def mesh_postprocess(body: dict[str, Any]):
    """Run CuMesh GPU repair / Taubin / QEM or narrow-band Dual Contouring into a derived Geo job."""
    from ui.cumesh_ops import HAS_CUMESH, postprocess_mesh_cumesh
    from ui.preview_renderer import render_mesh_preview

    if not HAS_CUMESH:
        raise HTTPException(503, "CuMesh не установлен в этом окружении.")
    if WORKER.busy:
        raise HTTPException(409, "GPU-воркер занят другой задачей.")

    src_job_id = str(body.get("job_id") or "").strip()
    if not src_job_id:
        raise HTTPException(400, "Укажите 'job_id' исходного запуска.")
    src_dir = lib.find_job_dir(src_job_id)
    if not src_dir or not (src_dir / "metadata.json").is_file():
        raise HTTPException(404, f"Запуск '{src_job_id}' не найден.")
    src_meta = lib.load_meta(src_dir)
    src_glb = (
        lib.resolve_subdir_file(src_dir, "geometry", "detail.glb")
        or lib.resolve_subdir_file(src_dir, "geometry", "unbaked_relief.glb")
        or lib.resolve_subdir_file(src_dir, "geometry", "coarse.glb")
        or lib.resolve_subdir_file(src_dir, "textures", "textured_mesh.glb")
    )
    if not src_glb or not src_glb.is_file():
        raise HTTPException(404, f"В запуске '{src_job_id}' не найден входной 3D-меш.")

    preset_key = str(body.get("preset") or "").strip()
    if preset_key:
        preset_key = MESH_POSTPROCESS_PRESET_ALIASES.get(preset_key, preset_key)
        if preset_key not in MESH_POSTPROCESS_PRESETS:
            raise HTTPException(400, f"Неизвестный пресет постобработки: '{preset_key}'.")
        pp_cfg = MESH_POSTPROCESS_PRESETS[preset_key]
    else:
        pp_cfg = {}

    pp_mode = str(body.get("mode") or pp_cfg.get("mode") or "repair").strip().lower()
    if pp_mode not in ("kandinsky_qem", "repair", "remesh_dc"):
        raise HTTPException(400, "mode должен быть 'kandinsky_qem', 'repair' или 'remesh_dc'.")
    target_faces = int(body.get("target_faces") or 0)
    remesh_resolution = int(
        body.get("remesh_resolution")
        if body.get("remesh_resolution") not in (None, "")
        else pp_cfg.get("remesh_resolution", 384)
    )
    remesh_band = float(body.get("remesh_band") if body.get("remesh_band") is not None else 1.5)
    project_back = float(body.get("project_back") if body.get("project_back") is not None else 0.6)
    taubin_iters = int(
        body.get("taubin_iters")
        if body.get("taubin_iters") not in (None, "")
        else pp_cfg.get("taubin_iters", 0)
    )
    max_hole_perimeter = float(body.get("max_hole_perimeter") if body.get("max_hole_perimeter") is not None else 0.05)
    min_component_area_ratio = float(
        body.get("min_component_area_ratio") if body.get("min_component_area_ratio") is not None else 0.0005
    )
    render_preview = bool(body.get("render_preview", True))
    settings = _effective_settings(load_studio_settings())

    project = lib.sanitize_slug(src_meta.get("project") or "default", "default")
    asset_group_id = src_meta.get("asset_group_id") or src_job_id
    new_job_id = f"geo_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    layout = lib.create_asset_layout(project, new_job_id)

    WORKER.busy = True
    WORKER.current_job = {"job_id": new_job_id, "kind": "mesh_postprocess"}
    try:
        if WORKER.proc is not None and WORKER.proc.poll() is None:
            try:
                WORKER.send_command("unload", {}, settings, timeout=60)
                WORKER.models_loaded = {"geo": False, "tex": False, "ultratex": False}
            except Exception:
                pass
        out_glb = layout["geometry"] / "detail.glb"
        stats = postprocess_mesh_cumesh(
            src_glb,
            out_glb,
            mode=pp_mode,
            target_faces=target_faces,
            remesh_resolution=remesh_resolution,
            remesh_band=remesh_band,
            project_back=project_back,
            taubin_iters=taubin_iters,
            max_hole_perimeter=max_hole_perimeter,
            min_component_area_ratio=min_component_area_ratio,
        )
        if preset_key:
            stats["preset"] = preset_key
        arts: dict[str, Any] = {"detail_glb": str(out_glb), "primary_mesh": str(out_glb)}
        if render_preview:
            prev_res = render_mesh_preview(
                out_glb,
                sheet_path=layout["preview"] / "clay_sheet.png",
                thumb_path=layout["preview"] / "thumb.png",
                mode="clay",
                blender_path=settings.get("blender_path") or None,
            )
            if prev_res.get("ok"):
                arts["clay_sheet"] = str(layout["preview"] / "clay_sheet.png")
                arts["thumb"] = str(layout["preview"] / "thumb.png")

        eff_preset = preset_key or f"cumesh_{pp_mode}"
        new_meta = {
            "schema_version": 2,
            "job_id": new_job_id,
            "title": str(body.get("title") or f"{src_meta.get('title', src_job_id)} [{eff_preset}]"),
            "project": project,
            "preset": eff_preset,
            "asset_group_id": asset_group_id,
            "tags": sorted(set((src_meta.get("tags") or []) + ["postprocess", pp_mode] + ([preset_key] if preset_key else []))),
            "favorite": False,
            "rating": 0,
            "notes": "",
            "kind": "geo",
            "mode": f"cumesh_{pp_mode}",
            "status": "done",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "image_path": src_meta.get("image_path") or "",
            "source_job_id": src_job_id,
            "params": {
                "mode": f"cumesh_{pp_mode}",
                "target_faces": target_faces,
                "remesh_resolution": remesh_resolution,
                "remesh_band": remesh_band,
                "project_back": project_back,
                "taubin_iters": taubin_iters,
                "max_hole_perimeter": max_hole_perimeter,
                "min_component_area_ratio": min_component_area_ratio,
                "render_preview": render_preview,
            },
            "artifacts": arts,
            "timings": {"total": stats["total_s"], "gpu": stats["gpu_s"]},
            "mesh_stats": {"detail": stats["output"]},
            "postprocess_stats": stats,
        }
        lib.save_meta(layout["root"], new_meta)
        lib.rebuild_index(backfill_thumbs=False)
        decorated = lib.decorate_item(new_meta, layout["root"])
        BROKER.publish({"type": "job_done", "job": decorated})
        return {"ok": True, "job_id": new_job_id, "postprocess": stats, "item": decorated}
    except Exception as exc:
        raise HTTPException(500, f"Ошибка CuMesh постобработки: {exc}") from exc
    finally:
        WORKER.busy = False
        WORKER.current_job = None


@app.post("/api/tex/enhance_highpoly")
def enhance_tex_highpoly(body: dict[str, Any]):
    if WORKER.busy:
        raise HTTPException(409, "GPU-воркер занят другой задачей.")
    job_id = str(body.get("job_id") or "").strip()
    if not job_id:
        raise HTTPException(400, "Укажите 'job_id' PBR-запуска.")
    if not lib.find_job_dir(job_id):
        raise HTTPException(404, f"Запуск '{job_id}' не найден.")

    bake_normal = bool(body.get("bake_normal", True))
    transfer_highpoly = bool(body.get("transfer_highpoly", True))
    render_comparison = bool(body.get("render_comparison", False))
    high_job_id = str(body.get("high_job_id") or "").strip()
    if not (bake_normal or transfer_highpoly):
        raise HTTPException(400, "Выберите хотя бы один метод (bake_normal или transfer_highpoly).")

    settings = _effective_settings(load_studio_settings())
    WORKER.busy = True
    WORKER.current_job = {"job_id": job_id, "kind": "tex_enhance"}

    def _bg():
        try:
            if WORKER.proc is not None and WORKER.proc.poll() is None:
                try:
                    WORKER.send_command("unload", {}, settings, timeout=60)
                    WORKER.models_loaded = {"geo": False, "tex": False, "ultratex": False}
                except Exception:
                    pass
            item = _enhance_tex_job_with_highpoly_sync(
                job_id=job_id,
                bake_normal=bake_normal,
                transfer_highpoly=transfer_highpoly,
                render_comparison=render_comparison,
                high_job_id=high_job_id,
                settings=settings,
            )
            BROKER.publish({"type": "job_done", "job": item})
        except Exception as exc:
            BROKER.publish({"type": "job_error", "job_id": job_id, "error": str(exc)})
        finally:
            WORKER.busy = False
            WORKER.current_job = None

    threading.Thread(target=_bg, daemon=True).start()
    return {"ok": True, "job_id": job_id}


@app.post("/api/worker/unload")
def worker_unload():
    if WORKER.busy:
        WORKER.kill()
        return {"ok": True, "restarted": True}
    if WORKER.proc is not None and WORKER.proc.poll() is None:
        settings = load_studio_settings()
        WORKER.send_command("unload", {}, settings, timeout=60)
        WORKER.models_loaded = {"geo": False, "tex": False, "ultratex": False}
    return {"ok": True}


@app.post("/api/worker/stop")
def worker_stop():
    WORKER.kill()
    return {"ok": True}


@app.post("/api/tools/check_env")
def run_check_env():
    global _TOOL_RUNNING
    if _TOOL_RUNNING or WORKER.busy:
        raise HTTPException(409, "Сейчас уже выполняется другая GPU-задача.")
    _TOOL_RUNNING = True
    settings = load_studio_settings()
    env, _ = WORKER._build_env(settings)

    def _bg():
        global _TOOL_RUNNING
        try:
            BROKER.publish({"type": "tool_output", "tool": "check_env", "text": "=== Запуск check_environment.py ==="})
            p = subprocess.Popen(
                [str(VENV_PYTHON), "-u", str(REPO_ROOT / "check_environment.py")],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=str(REPO_ROOT),
            )
            assert p.stdout is not None
            for line in p.stdout:
                BROKER.publish({"type": "tool_output", "tool": "check_env", "text": line.rstrip()})
            rc = p.wait()
            BROKER.publish({"type": "tool_output", "tool": "check_env", "text": f"=== Завершено (код {rc}) ===", "done": True, "rc": rc})
        finally:
            _TOOL_RUNNING = False

    threading.Thread(target=_bg, daemon=True).start()
    return {"ok": True}


@app.post("/api/tools/benchmark")
def run_benchmark(body: dict[str, Any] | None = Body(default=None)):
    global _TOOL_RUNNING
    if _TOOL_RUNNING or WORKER.busy:
        raise HTTPException(409, "Сейчас уже выполняется другая GPU-задача.")
    body = body or {}
    save = bool(body.get("save", False))
    set_backends = body.get("set_backends")

    args = [str(VENV_PYTHON), "-u", str(REPO_ROOT / "benchmark_attention.py")]
    if set_backends is not None:
        if isinstance(set_backends, dict):
            pair = [str(set_backends.get("dit") or "").strip(), str(set_backends.get("vae") or "").strip()]
        elif isinstance(set_backends, (list, tuple)) and len(set_backends) == 2:
            pair = [str(set_backends[0]).strip(), str(set_backends[1]).strip()]
        else:
            raise HTTPException(400, "set_backends должен быть списком [dit, vae] или объектом {dit, vae}.")
        for b in pair:
            if b not in _ALLOWED_ATTENTION_BACKENDS:
                raise HTTPException(400, f"Недопустимый backend '{b}'. Разрешены: {sorted(_ALLOWED_ATTENTION_BACKENDS)}")
        args.extend(["--set", pair[0], pair[1]])
    elif save:
        args.append("--save")

    _TOOL_RUNNING = True
    settings = load_studio_settings()
    env, _ = WORKER._build_env(settings)

    def _bg():
        global _TOOL_RUNNING
        try:
            BROKER.publish({"type": "tool_output", "tool": "benchmark", "text": f"=== Запуск {' '.join(args[2:])} ==="})
            p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=str(REPO_ROOT))
            assert p.stdout is not None
            for line in p.stdout:
                BROKER.publish({"type": "tool_output", "tool": "benchmark", "text": line.rstrip()})
            rc = p.wait()
            BROKER.publish({"type": "tool_output", "tool": "benchmark", "text": f"=== Завершено (код {rc}) ===", "done": True, "rc": rc})
        finally:
            _TOOL_RUNNING = False

    threading.Thread(target=_bg, daemon=True).start()
    return {"ok": True}


@app.post("/api/hf/login")
def hf_login(body: dict[str, Any]):
    token = (body.get("token") or "").strip()
    if not token:
        raise HTTPException(400, "Введите Hugging Face token.")
    env = os.environ.copy()
    env["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
    code = "import sys; from huggingface_hub import login; login(token=sys.stdin.read().strip(), add_to_git_credential=False); print('OK')"
    p = subprocess.run([str(VENV_PYTHON), "-c", code], input=token, text=True, capture_output=True, env=env, timeout=30)
    if p.returncode != 0:
        raise HTTPException(400, "Ошибка авторизации HF: " + (p.stderr or p.stdout).strip()[-400:])
    return {"ok": True, "hf_token_present": True}


@app.post("/api/hf/download")
def hf_download(body: dict[str, Any]):
    global _TOOL_RUNNING
    if _TOOL_RUNNING:
        raise HTTPException(409, "Уже идет загрузка/проверка.")
    key = body.get("key")
    if key not in HF_REPOS:
        raise HTTPException(400, "Неизвестная модель.")
    if HF_REPOS[key].get("local_only"):
        raise HTTPException(400, f"Модель '{key}' поставляется локально в папке models/ и не скачивается с HF Hub.")
    settings = load_studio_settings()
    info = HF_REPOS[key]
    target_dir = _repo_local_path(key, settings)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(target_dir.parent)
    free_gb = usage.free / (1024**3)
    if free_gb < info["size_gb"] + 1.0:
        raise HTTPException(
            400,
            f"Недостаточно места на диске {target_dir.drive}: свободно {free_gb:.1f} GB, нужно ~{info['size_gb'] + 1.0:.1f} GB. Измените папку моделей (например на R:).",
        )

    _TOOL_RUNNING = True
    ignore = ["assets/**", "onnx/**", "pytorch_model.bin"] if key != "dino" else []
    rev = info.get("revision")

    def _bg():
        global _TOOL_RUNNING
        try:
            BROKER.publish({"type": "tool_output", "tool": "download", "text": f"=== Загрузка {info['id']} -> {target_dir} ==="})
            script = (
                "import os, sys, json; "
                "from huggingface_hub import snapshot_download; "
                "cfg = json.loads(sys.stdin.read()); "
                "path = snapshot_download(cfg['id'], revision=cfg.get('rev'), local_dir=cfg['dir'], ignore_patterns=cfg.get('ignore') or None); "
                "print('DOWNLOADED:', path)"
            )
            env = os.environ.copy()
            env["TEMP"] = str(TMP_DIR)
            env["TMP"] = str(TMP_DIR)
            env["HF_HOME"] = str(Path(settings["models_dir"]) / "_hf_cache")
            env["HF_TOKEN_PATH"] = str(Path.home() / ".cache" / "huggingface" / "token")
            p = subprocess.Popen(
                [str(VENV_PYTHON), "-u", "-c", script],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, env=env,
            )
            assert p.stdin is not None and p.stdout is not None
            p.stdin.write(json.dumps({"id": info["id"], "rev": rev, "dir": str(target_dir), "ignore": ignore}))
            p.stdin.close()
            for line in p.stdout:
                BROKER.publish({"type": "tool_output", "tool": "download", "text": line.rstrip()})
            rc = p.wait()
            BROKER.publish({"type": "tool_output", "tool": "download", "text": f"=== Завершено (код {rc}) ===", "done": True, "rc": rc, "key": key})
        finally:
            _TOOL_RUNNING = False

    threading.Thread(target=_bg, daemon=True).start()
    return {"ok": True, "target_dir": str(target_dir)}
