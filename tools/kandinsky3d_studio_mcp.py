#!/usr/bin/env python3
"""Project-local stdio MCP server for Kandinsky3D Studio HTTP API + TRELLIS.3 CuMesh GPU.

Pure Python standard library (zero external MCP package dependency).
Talks to ``KANDINSKY3D_STUDIO_URL`` (default: ``http://127.0.0.1:7868``).
Supports both LF-delimited JSON-RPC 2.0 and Content-Length framed stdio MCP clients.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = REPO_ROOT / ".tmp"
if TMP_ROOT.is_dir() or REPO_ROOT.is_dir():
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    for _k in ("TEMP", "TMP", "TMPDIR"):
        os.environ[_k] = str(TMP_ROOT)
    tempfile.tempdir = str(TMP_ROOT)

DEFAULT_STUDIO_URL = "http://127.0.0.1:7868"
SERVER_INFO = {"name": "kandinsky3d-studio", "version": "1.0.0"}
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _base_url() -> str:
    return (os.environ.get("KANDINSKY3D_STUDIO_URL") or DEFAULT_STUDIO_URL).strip().rstrip("/")


def _http_json(
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> Any:
    url = _base_url() + path
    if params:
        clean = {k: v for k, v in params.items() if v is not None and v != ""}
        if clean:
            url += "?" + urllib.parse.urlencode(clean)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {method} {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Не удалось подключиться к Kandinsky3D Studio ({_base_url()}): {exc.reason}. "
            "Запустите start_studio.bat."
        ) from exc


def _wait_job(job_id: str, timeout_sec: float = 600.0) -> dict[str, Any]:
    deadline = time.time() + max(5.0, float(timeout_sec))
    last: dict[str, Any] = {}
    while time.time() < deadline:
        res = _http_json(f"/api/library/items/{urllib.parse.quote(job_id)}", timeout=30.0)
        item = res.get("item", res) if isinstance(res, dict) else {"raw": res}
        last = item
        status = str(item.get("status") or "").lower()
        if status == "done":
            return {"ok": True, "job_id": job_id, "status": "done", "item": item}
        if status == "error":
            return {
                "ok": False,
                "job_id": job_id,
                "status": "error",
                "error": item.get("error") or "Job failed",
                "item": item,
            }
        time.sleep(2.0)
    return {
        "ok": False,
        "job_id": job_id,
        "status": "timeout",
        "error": f"Таймаут ожидания задачи {job_id} ({timeout_sec:.0f}с).",
        "item": last,
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "k3d_status",
        "description": "Статус Kandinsky3D Studio: GPU/VRAM (nvidia-smi), занятость воркера, загруженные модели, доступность CuMesh GPU и диски.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "k3d_capabilities",
        "description": "Машиночитаемый манифест Studio (/api/capabilities): инварианты RTX 4090, пресеты, эндпоинты, CuMesh, MCP-серверы, база знаний.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "k3d_list_presets",
        "description": "Список всех Geo и Tex/UltraTex пресетов с рекомендациями по выбору (/api/presets).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "k3d_list_models",
        "description": "Список объединённых 3D-моделей библиотеки (/api/library/models) или подробная карточка одного запуска (если задан job_id).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Фильтр по слагу проекта."},
                "job_id": {"type": "string", "description": "Если указан — вернёт карточку конкретного запуска /api/library/items/{job_id}."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "k3d_run_geo",
        "description": (
            "Запуск генерации 3D-геометрии, redecode или detail_from_coarse_latents (/api/geo/run). "
            "По умолчанию coarse_cfg_rescale=detail_cfg_rescale=0.0 (макс. микрорельеф и резкость). "
            "Для сглаживания/стилизации выберите пресеты 'stylized_mild_cfg' (Rescale 0.35) или 'stylized_smooth_cfg' (Rescale 0.65)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "Ключ пресета Geo (например draft_fast, for_texture_100k [Original], for_texture_100k_cumesh [CuMesh], balanced_cumesh, hard_surface_armor, ultra_print, redecode_for_tex_100k, redecode_for_tex_100k_cumesh, stylized_mild_cfg, stylized_smooth_cfg)."},
                "project": {"type": "string"},
                "title": {"type": "string"},
                "image_path": {"type": "string"},
                "test_input_slug": {"type": "string"},
                "source_job_id": {"type": "string"},
                "mode": {"type": "string", "enum": ["full", "coarse_only", "detail_from_coarse_latents", "redecode"]},
                "n_faces": {"type": "integer", "minimum": 1000},
                "mesh_simplifier": {"type": "string", "enum": ["original", "cumesh", "cumesh_taubin1"], "description": "original = исходная резкая структура (дефолт); cumesh / cumesh_taubin1 = более аккуратный меш (чуть сглаживает)."},
                "seed": {"type": "integer"},
                "coarse_cfg_rescale": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "0.0 = выкл. (резко, по умолчанию); 0.35-0.70 = сглаживание/стилизация."},
                "detail_cfg_rescale": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "0.0 = выкл. (резко, по умолчанию); 0.35-0.70 = сглаживание/стилизация."},
                "wait": {"type": "boolean", "default": False},
                "timeout_sec": {"type": "number", "default": 600.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "k3d_run_tex",
        "description": "Запуск PBR-текстурирования Kandinsky / SuperTex 4K (/api/tex/run). При uv_method='auto' первой запускается CuMesh GPU UV.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "Ключ пресета Tex (tex_supertex_4k, tex_balanced_2k, tex_hero_2k, tex_ultra_4k, tex_rebake_def и т.д.)."},
                "project": {"type": "string"},
                "title": {"type": "string"},
                "source_job_id": {"type": "string"},
                "image_path": {"type": "string"},
                "mesh_path": {"type": "string"},
                "uv_method": {"type": "string", "enum": ["auto", "cumesh", "xatlas", "blender_smart"]},
                "bake_normal_from_highpoly": {"type": "boolean"},
                "export_highpoly_pbr": {"type": "boolean"},
                "wait": {"type": "boolean", "default": False},
                "timeout_sec": {"type": "number", "default": 600.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "k3d_run_ultratex",
        "description": "Запуск автономного PBR-движка UltraTex FLUX.2 9B FP8 (/api/ultratex/run), 1 вид или 4 стороны Turnaround [Right, Back, Left].",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "ultratex_fast_1k, ultratex_hero_4k, ultratex_max_2k, ultratex_ultra_8k."},
                "project": {"type": "string"},
                "title": {"type": "string"},
                "source_job_id": {"type": "string"},
                "image_path": {"type": "string"},
                "side_image_paths": {"type": "array", "items": {"type": "string"}},
                "mesh_path": {"type": "string"},
                "uv_method": {"type": "string", "enum": ["auto", "cumesh", "xatlas", "blender_smart"]},
                "bake_normal_from_highpoly": {"type": "boolean"},
                "export_highpoly_pbr": {"type": "boolean"},
                "wait": {"type": "boolean", "default": False},
                "timeout_sec": {"type": "number", "default": 900.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "k3d_enhance_highpoly",
        "description": "Перенос микрорельефа с High-Poly 1.5M на готовый PBR-запуск (/api/tex/enhance_highpoly): Метод 1 (4K Normal + AO/Cavity) и/или Метод 2 (1.5M UV).",
        "inputSchema": {
            "type": "object",
            "required": ["job_id"],
            "properties": {
                "job_id": {"type": "string"},
                "high_job_id": {"type": "string"},
                "bake_normal": {"type": "boolean", "default": True},
                "transfer_highpoly": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "k3d_unbake_relief",
        "description": (
            "Опционально (выкл. по умолчанию): обратное запекание 4K Normal Map в 3D-рельеф (/api/tex/unbake_relief). "
            "ВНИМАНИЕ: на уже детальных 125k моделях слегка смягчает острые фаски — по умолчанию лучше оставлять исходную сетку + Метод 1/2."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["job_id"],
            "properties": {
                "job_id": {"type": "string", "description": "ID PBR-запуска с baked_normal.png."},
                "preset": {"type": "string", "enum": ["unbake_gn_crisp_1lvl", "unbake_gn_smooth", "unbake_pcg_coarse"]},
                "solver": {"type": "string", "enum": ["gn", "pcg"]},
                "max_levels": {"type": "integer", "minimum": 1, "maximum": 4},
                "edge_threshold": {"type": "number", "minimum": 0.0},
                "normal_scale": {"type": "number"},
                "displacement_weight": {"type": "number"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "k3d_mesh_postprocess",
        "description": (
            "Прямое упрощение и ремонт любого 3D-меша без .pt латентов (/api/mesh/postprocess). "
            "По умолчанию 'original' (исходная структура, макс. мелких деталей). "
            "Отдельные пресеты 'CuMesh' (аккуратный меш, −64% UV-швов, чуть сглаживает микрокромки): "
            "'cumesh_taubin0', 'cumesh_taubin1', 'cumesh_taubin2', 'cumesh_remesh_dc' (384³)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["job_id"],
            "properties": {
                "job_id": {"type": "string", "description": "ID исходного запуска с 3D-мешем."},
                "preset": {"type": "string", "enum": ["original", "cumesh_taubin0", "cumesh_taubin1", "cumesh_taubin2", "cumesh_remesh_dc", "sharp_kandinsky_qem", "cumesh_uv_clean", "cumesh_mild_taubin1", "cumesh_smooth_taubin"]},
                "mode": {"type": "string", "enum": ["kandinsky_qem", "repair", "remesh_dc"]},
                "target_faces": {"type": "integer", "minimum": 0, "default": 0},
                "taubin_iters": {"type": "integer", "minimum": 0, "maximum": 50},
                "remesh_resolution": {"type": "integer", "minimum": 64, "maximum": 768},
                "project_back": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.6},
                "max_hole_perimeter": {"type": "number", "minimum": 0.0, "default": 0.05},
                "render_preview": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "k3d_visual_qa_and_vram",
        "description": "0-VRAM 12-камерный осмотр 360° + Макро в Blender CPU Cycles ('render_inspection_12cam': крупный лист tile_size=768 + 6 отдельных 1024×1024 кадров в preview/closeup_shots/) или полная очистка VRAM ('unload_vram'). ОБЯЗАТЕЛЬНО показывайте 3D крупно с разных ракурсов (0°, 45°, ±90°, 180°, макро).",
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["render_inspection_12cam", "unload_vram"]},
                "job_id": {"type": "string", "description": "Обязателен для render_inspection_12cam."},
            },
            "additionalProperties": False,
        },
    },
]


def _pick(args: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: args[k] for k in keys if k in args and args[k] is not None}


def _call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "k3d_status":
        return _http_json("/api/status", timeout=20.0)
    if name == "k3d_capabilities":
        return _http_json("/api/capabilities", timeout=20.0)
    if name == "k3d_list_presets":
        return _http_json("/api/presets", timeout=20.0)
    if name == "k3d_list_models":
        jid = str(args.get("job_id") or "").strip()
        if jid:
            return _http_json(f"/api/library/items/{urllib.parse.quote(jid)}", timeout=30.0)
        return _http_json("/api/library/models", params={"project": args.get("project")}, timeout=30.0)
    if name == "k3d_run_geo":
        params = _pick(args, ("mode", "n_faces", "mesh_simplifier", "seed", "coarse_cfg_rescale", "detail_cfg_rescale", "source_job_id"))
        body = _pick(args, ("preset", "project", "title", "image_path", "test_input_slug", "source_job_id"))
        if params:
            body["params"] = params
        res = _http_json("/api/geo/run", method="POST", payload=body, timeout=60.0)
        if args.get("wait") and isinstance(res, dict) and res.get("job_id"):
            return _wait_job(str(res["job_id"]), float(args.get("timeout_sec") or 600.0))
        return res
    if name == "k3d_run_tex":
        params = _pick(args, ("uv_method", "bake_normal_from_highpoly", "export_highpoly_pbr"))
        body = _pick(args, ("preset", "project", "title", "source_job_id", "image_path", "mesh_path"))
        if params:
            body["params"] = params
        res = _http_json("/api/tex/run", method="POST", payload=body, timeout=60.0)
        if args.get("wait") and isinstance(res, dict) and res.get("job_id"):
            return _wait_job(str(res["job_id"]), float(args.get("timeout_sec") or 600.0))
        return res
    if name == "k3d_run_ultratex":
        params = _pick(args, ("uv_method", "bake_normal_from_highpoly", "export_highpoly_pbr"))
        body = _pick(args, ("preset", "project", "title", "source_job_id", "image_path", "side_image_paths", "mesh_path"))
        if params:
            body["params"] = params
        res = _http_json("/api/ultratex/run", method="POST", payload=body, timeout=60.0)
        if args.get("wait") and isinstance(res, dict) and res.get("job_id"):
            return _wait_job(str(res["job_id"]), float(args.get("timeout_sec") or 900.0))
        return res
    if name == "k3d_enhance_highpoly":
        body = _pick(args, ("job_id", "high_job_id", "bake_normal", "transfer_highpoly"))
        return _http_json("/api/tex/enhance_highpoly", method="POST", payload=body, timeout=60.0)
    if name == "k3d_unbake_relief":
        body = _pick(args, ("job_id", "preset", "solver", "max_levels", "edge_threshold", "normal_scale", "displacement_weight"))
        return _http_json("/api/tex/unbake_relief", method="POST", payload=body, timeout=300.0)
    if name == "k3d_mesh_postprocess":
        body = _pick(
            args,
            (
                "job_id",
                "preset",
                "mode",
                "target_faces",
                "taubin_iters",
                "remesh_resolution",
                "project_back",
                "max_hole_perimeter",
                "render_preview",
            ),
        )
        return _http_json("/api/mesh/postprocess", method="POST", payload=body, timeout=300.0)
    if name == "k3d_visual_qa_and_vram":
        action = str(args.get("action") or "").strip()
        if action == "unload_vram":
            return _http_json("/api/worker/unload", method="POST", payload={}, timeout=60.0)
        if action == "render_inspection_12cam":
            jid = str(args.get("job_id") or "").strip()
            if not jid:
                raise ValueError("Для render_inspection_12cam необходимо указать job_id.")
            return _http_json(
                f"/api/library/items/{urllib.parse.quote(jid)}/render_inspection",
                method="POST",
                payload={},
                timeout=300.0,
            )
        raise ValueError(f"Неизвестный action: {action}")
    raise ValueError(f"Неизвестный инструмент MCP: {name}")


def _read_message() -> tuple[dict[str, Any] | None, bool]:
    """Return ``(msg, use_content_length_framing)`` or ``(None, False)`` on EOF."""
    while True:
        raw_line = sys.stdin.buffer.readline()
        if not raw_line:
            return None, False
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = sys.stdin.buffer.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = sys.stdin.buffer.read(length)
            return json.loads(body.decode("utf-8")), True
        return json.loads(stripped.decode("utf-8")), False


def _write_message(msg: dict[str, Any], use_content_length: bool) -> None:
    payload = json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        sys.stdout.buffer.write(header + payload)
    else:
        sys.stdout.buffer.write(payload + b"\n")
    sys.stdout.buffer.flush()


def _handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = str(req.get("method") or "")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    # Notifications have no id and expect no response.
    if req_id is None:
        return None

    if method == "initialize":
        req_ver = str(params.get("protocolVersion") or "")
        proto = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[-1]
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
                "instructions": (
                    "Kandinsky3D Studio MCP (RTX 4090). Use k3d_status before heavy GPU jobs. "
                    "TRELLIS.3/CuMesh Group A (ZERO detail loss, always ON): uv_method='cumesh'/'auto', GPU BVH in Method 1, X-Ray. "
                    "Group B (separate Original vs CuMesh presets): Original defaults keep max fine detail (postprocess 'original', "
                    "mesh_simplifier='original', CFG Rescale=0.0, Unbake=off). CuMesh presets ('for_texture_100k_cumesh', 'balanced_cumesh', "
                    "'cumesh_taubin0', 'cumesh_taubin1', 'cumesh_taubin2', 'cumesh_remesh_dc') give cleaner UV topology & -64% seams but slightly soften micro-edges. "
                    "MANDATORY 3D QA RULE: compare simplifiers at EQUAL polygon counts, render/show LARGE close-up viewport shots (>=1024px/angle, "
                    "high-contrast MatCap RedWax/Terracotta/Wire/PBR/UV/X-Ray) from multiple angles, never rely on tiny thumbnails. Always obey AGENTS.md."
                ),
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            out = _call_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    while True:
        try:
            req, framed = _read_message()
        except Exception as exc:
            _write_message(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                False,
            )
            continue
        if req is None:
            return 0
        resp = _handle_request(req)
        if resp is not None:
            _write_message(resp, framed)


if __name__ == "__main__":
    raise SystemExit(main())
