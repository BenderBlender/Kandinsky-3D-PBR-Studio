#!/usr/bin/env python3
"""Project-local Hugging Face Funes memory engine & CLI (Funes-Pro).

Designed to run both inside the `funes_pro` package and as a standalone
`tools/funes_pro.py` file installed into any local project directory.

Guarantees:
- Strict environment isolation (`FUNES_HOME`, `HF_HOME`, `HF_HUB_CACHE`,
  `TEMP`/`TMP`/`TMPDIR`, `DO_NOT_TRACK=1`, `FUNES_NO_TELEMETRY=1`,
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, `HF_HUB_OFFLINE=1` after cache warm-up,
  and stripping leaked Hugging Face tokens).
- Optional `--shared-engine` support so multiple projects share one binary and
  offline model cache while keeping separate Lance indexes and spools.
- Pure Python 3.10+ stdlib, zero GPU/VRAM usage, zero hardlinks/symlinks.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any, Iterator
from urllib.parse import unquote
import uuid

if os.name == "nt":
    import msvcrt
else:
    import fcntl

MULTILINGUAL_MODEL_ID = "intfloat/multilingual-e5-small"
ENGLISH_MODEL_ID = "BAAI/bge-small-en-v1.5"
DEFAULT_RULES_FILE = "AGENTS.md"
CONFIG_FILENAME = "funes_pro_config.json"

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_AGY_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\r?\n?([\s\S]*?)\r?\n?</USER_REQUEST>")
_CODEX_HOOK_PROMPT_RE = re.compile(
    r'\A\s*<hook_prompt hook_run_id="[^"]*">[\s\S]*</hook_prompt>\s*\Z'
)
_HIT_HEADER_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2})([^\]]*)\] (agy|codex|claude|claude_code) ")
_RFC3339_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:?\d{2})$"
)
_DATA_URI_RE = re.compile(
    r"data:[A-Za-z0-9.+/-]+(?:;[A-Za-z0-9.=+-]+)*;base64,[A-Za-z0-9+/=]{100,}"
)
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9-]+")


def sanitize_slug(raw: str) -> str:
    s = _SLUG_INVALID_RE.sub("-", raw.strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)[:24].strip("-")
    return s or "project"


def slug_to_toml_key(slug: str) -> str:
    key = re.sub(r"[^a-z0-9_]+", "_", slug.strip().lower()).strip("_")
    return key or "project"


def normalize_path_for_match(raw: str) -> str:
    if not raw:
        return ""
    s = raw.strip()
    if s.lower().startswith("file:///"):
        s = unquote(s[8:])
    elif s.lower().startswith("file://"):
        s = unquote(s[7:])
    s = s.replace("\\", "/")
    if s.startswith("//?/"):
        s = s[4:]
    # Strip extra leading slash before Windows drive letter (e.g. /m:/...).
    if len(s) >= 3 and s[0] == "/" and s[1].isalpha() and s[2] == ":":
        s = s[1:]
    s = re.sub(r"/{2,}", "/", s).rstrip("/")
    return s.lower() if os.name == "nt" or (len(s) >= 2 and s[1] == ":") else s


@dataclass(frozen=True)
class FunesConfig:
    project_name: str
    slug: str
    project_root: Path
    extra_roots: tuple[str, ...]
    rules_file: str
    extra_rules_hint: str
    funes_dir: Path
    engine_bin: Path
    models_dir: Path
    temp_dir: Path
    embedding_model: str
    multilingual: bool
    python_exe: str

    @property
    def rules_path(self) -> Path:
        p = Path(self.rules_file)
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def funes_home(self) -> Path:
        return self.funes_dir / "home"

    @property
    def hub_cache(self) -> Path:
        return self.models_dir / "hub"

    @property
    def state_dir(self) -> Path:
        return self.funes_dir / "state"

    @property
    def cwds_dir(self) -> Path:
        return self.state_dir / "cwds"

    @property
    def index_lock_path(self) -> Path:
        return self.state_dir / "index.lock"

    @property
    def models_ready_path(self) -> Path:
        return self.state_dir / "models_ready.json"

    @property
    def shared_models_ready_path(self) -> Path:
        return self.models_dir.parent / "state" / "models_ready.json"

    @property
    def spool_agy(self) -> Path:
        return self.funes_home / "spool" / "agy"

    @property
    def spool_codex(self) -> Path:
        return self.funes_home / "spool" / "codex"

    @property
    def spool_claude(self) -> Path:
        return self.funes_home / "spool" / "claude"

    @property
    def allowed_roots(self) -> tuple[str, ...]:
        roots = [normalize_path_for_match(str(self.project_root))]
        for extra in self.extra_roots:
            norm = normalize_path_for_match(extra)
            if norm and norm not in roots:
                roots.append(norm)
        return tuple(r for r in roots if r)

    @property
    def is_shared_engine(self) -> bool:
        try:
            self.models_dir.resolve().relative_to(self.funes_dir.resolve())
            return False
        except ValueError:
            return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "1.1.1",
            "project_name": self.project_name,
            "slug": self.slug,
            "project_root": str(self.project_root),
            "extra_roots": list(self.extra_roots),
            "rules_file": self.rules_file,
            "extra_rules_hint": self.extra_rules_hint,
            "funes_dir": str(self.funes_dir),
            "engine_bin": str(self.engine_bin),
            "models_dir": str(self.models_dir),
            "temp_dir": str(self.temp_dir),
            "embedding_model": self.embedding_model,
            "multilingual": self.multilingual,
            "python_exe": self.python_exe,
        }


def default_config(project_root: Path | None = None) -> FunesConfig:
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    funes_dir = root / "work" / "funes"
    bin_name = "funes.exe" if os.name == "nt" else "funes"
    return FunesConfig(
        project_name=root.name or "Project",
        slug=sanitize_slug(root.name or "project"),
        project_root=root,
        extra_roots=(),
        rules_file=DEFAULT_RULES_FILE,
        extra_rules_hint="",
        funes_dir=funes_dir,
        engine_bin=funes_dir / "bin" / bin_name,
        models_dir=funes_dir / "models",
        temp_dir=funes_dir / "tmp",
        embedding_model=MULTILINGUAL_MODEL_ID,
        multilingual=True,
        python_exe=sys.executable,
    )


def find_config_path(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    env_p = os.environ.get("FUNES_PRO_CONFIG")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    here = Path(__file__).resolve().parent
    candidates = (
        here / CONFIG_FILENAME,
        here.parent / "tools" / CONFIG_FILENAME,
        Path.cwd() / "tools" / CONFIG_FILENAME,
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_config(config_path: str | Path | None = None) -> FunesConfig:
    path = find_config_path(config_path)
    if path is None:
        return default_config()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config JSON object in {path}")
    project_root = Path(data["project_root"]) if data.get("project_root") else path.parent.parent
    funes_dir = Path(data["funes_dir"]) if data.get("funes_dir") else (project_root / "work" / "funes")
    bin_name = "funes.exe" if os.name == "nt" else "funes"
    multilingual = bool(data.get("multilingual", True))
    default_model = MULTILINGUAL_MODEL_ID if multilingual else ENGLISH_MODEL_ID
    extra_roots = tuple(str(x) for x in data.get("extra_roots", []) if isinstance(x, str) and x.strip())
    return FunesConfig(
        project_name=str(data.get("project_name") or project_root.name or "Project"),
        slug=sanitize_slug(str(data.get("slug") or project_root.name or "project")),
        project_root=project_root,
        extra_roots=extra_roots,
        rules_file=str(data.get("rules_file") or DEFAULT_RULES_FILE),
        extra_rules_hint=str(data.get("extra_rules_hint") or ""),
        funes_dir=funes_dir,
        engine_bin=Path(data["engine_bin"]) if data.get("engine_bin") else (funes_dir / "bin" / bin_name),
        models_dir=Path(data["models_dir"]) if data.get("models_dir") else (funes_dir / "models"),
        temp_dir=Path(data["temp_dir"]) if data.get("temp_dir") else (funes_dir / "tmp"),
        embedding_model=str(data.get("embedding_model") or default_model),
        multilingual=multilingual,
        python_exe=str(data.get("python_exe") or sys.executable),
    )


def get_tmp_dir(cfg: FunesConfig) -> Path:
    cfg.temp_dir.mkdir(parents=True, exist_ok=True)
    return cfg.temp_dir


def ensure_runtime_dirs(cfg: FunesConfig) -> None:
    for d in (
        cfg.funes_home,
        cfg.spool_agy,
        cfg.spool_codex,
        cfg.spool_claude,
        cfg.hub_cache,
        cfg.state_dir,
        cfg.cwds_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)
    if not cfg.is_shared_engine:
        cfg.engine_bin.parent.mkdir(parents=True, exist_ok=True)
    get_tmp_dir(cfg)


def models_ready_exists(cfg: FunesConfig) -> bool:
    if cfg.models_ready_path.is_file():
        return True
    if cfg.is_shared_engine and cfg.shared_models_ready_path.is_file():
        return True
    return False


def build_funes_env(cfg: FunesConfig, allow_online: bool = False) -> dict[str, str]:
    ensure_runtime_dirs(cfg)
    tmp_dir = str(get_tmp_dir(cfg))
    env = os.environ.copy()
    env.update(
        {
            "FUNES_HOME": str(cfg.funes_home),
            "HF_HOME": str(cfg.models_dir),
            "HF_HUB_CACHE": str(cfg.hub_cache),
            "HUGGINGFACE_HUB_CACHE": str(cfg.hub_cache),
            "TEMP": tmp_dir,
            "TMP": tmp_dir,
            "TMPDIR": tmp_dir,
            "DO_NOT_TRACK": "1",
            "FUNES_NO_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "NO_COLOR": "1",
            "PYTHONUTF8": "1",
        }
    )
    if not allow_online and models_ready_exists(cfg):
        env["HF_HUB_OFFLINE"] = "1"
    else:
        env.pop("HF_HUB_OFFLINE", None)
    # Strip any leaked tokens so local-only funes never sends implicit auth headers.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        env.pop(key, None)
    return env


def is_allowed_workspace_path(raw: str | None, cfg: FunesConfig) -> bool:
    if not raw or not isinstance(raw, str):
        return False
    norm = normalize_path_for_match(raw)
    if not norm:
        return False
    for root in cfg.allowed_roots:
        if norm == root or norm.startswith(root + "/"):
            return True
    return False


def get_rules_date(cfg: FunesConfig) -> str:
    try:
        ts = cfg.rules_path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
    except OSError:
        return datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")


def _rules_label(cfg: FunesConfig) -> str:
    hint = f" {cfg.extra_rules_hint.strip()}" if cfg.extra_rules_hint.strip() else ""
    return f"{cfg.rules_file}{hint}"


def build_freshness_banner(cfg: FunesConfig, rules_date: str | None = None) -> str:
    rd = rules_date or get_rules_date(cfg)
    hint = f" {cfg.extra_rules_hint.strip()}" if cfg.extra_rules_hint.strip() else ""
    return (
        f"[⚠ PROJECT ARCHIVE GUARD | Актуальные правила проекта {cfg.project_name}: "
        f"{cfg.rules_file} (обновлён {rd}){hint}. Ниже — архив прошлых чатов: берите отсюда "
        "контекст, причины решений и тупики, но НЕ устаревшие настройки.]\n"
    )


def apply_freshness_guard(text: str, cfg: FunesConfig, rules_date: str | None = None) -> str:
    if not text:
        return text
    rd = rules_date or get_rules_date(cfg)
    tag = f"⚠ СТАРШЕ {cfg.rules_file}"
    out_lines: list[str] = []
    for line in text.splitlines():
        m = _HIT_HEADER_RE.match(line)
        if m and m.group(1) < rd:
            date_part, rest_bracket, harness = m.group(1), m.group(2), m.group(3)
            prefix = f"[{date_part}{rest_bracket} {tag}] {harness} "
            line = prefix + line[m.end() :]
        out_lines.append(line)
    sep = "\n" if text.endswith("\n") else ""
    return build_freshness_banner(cfg, rd) + "\n".join(out_lines) + sep


def normalize_utc_z(raw: Any, fallback: str) -> str:
    if isinstance(raw, str):
        s = raw.strip()
        m = _RFC3339_RE.match(s)
        if m:
            date_s, time_s, frac_s, tz_s = m.groups()
            if tz_s == "Z":
                iso = f"{date_s}T{time_s}{frac_s or ''}+00:00"
            else:
                if ":" not in tz_s:
                    tz_s = tz_s[:3] + ":" + tz_s[3:]
                iso = f"{date_s}T{time_s}{frac_s or ''}{tz_s}"
            try:
                dt = datetime.fromisoformat(iso).astimezone(timezone.utc)
                if dt.microsecond:
                    frac = f".{dt.microsecond:06d}".rstrip("0")
                    return dt.strftime(f"%Y-%m-%dT%H:%M:%S{frac}Z")
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                pass
    return fallback


def file_mtime_utc_z(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
    except OSError:
        ts = time.time()
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_id(raw: str) -> str:
    cleaned = raw.replace(":", "_").replace("\n", "").replace("\r", "").strip()
    return cleaned or "unknown"


def _is_non_blank(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def resolve_agy_transcript_path(path: Path) -> Path:
    if path.name == "transcript.jsonl":
        full = path.with_name("transcript_full.jsonl")
        if full.is_file():
            return full
    return path


def convert_agy_transcript(
    transcript_path: Path,
    session_id: str,
    cwd: str,
    harness: str = "agy",
) -> list[str]:
    src = resolve_agy_transcript_path(transcript_path)
    sid = sanitize_id(session_id)
    last_ts = file_mtime_utc_z(src)
    lines: list[str] = []
    pending: dict[int, str | None] = {}
    seen: dict[str, int] = {}

    for step in _read_jsonl_records(src):
        step_idx = step.get("step_index")
        if isinstance(step_idx, bool) or not isinstance(step_idx, (int, float)):
            continue
        idx_int = int(step_idx)
        key = str(idx_int)
        pending_tool = pending.pop(idx_int, None)
        step_type = step.get("type")
        model: str | None = None
        blocks: list[dict[str, Any]] = []

        if step_type == "USER_INPUT":
            role = "user" if step.get("source") == "USER_EXPLICIT" else "system"
            content = step.get("content")
            if isinstance(content, str):
                m = _AGY_USER_REQUEST_RE.search(content)
                text = m.group(1) if m else content
                if _is_non_blank(text):
                    blocks.append({"block_type": "text", "text": text})
        elif step_type == "PLANNER_RESPONSE":
            role = "assistant"
            thinking = step.get("thinking")
            if _is_non_blank(thinking):
                blocks.append({"block_type": "thinking", "text": thinking})
            content = step.get("content")
            if _is_non_blank(content):
                blocks.append({"block_type": "text", "text": content})
            calls = step.get("tool_calls")
            if isinstance(calls, list):
                offset = 1
                for call in calls:
                    if not isinstance(call, dict):
                        continue
                    call_name = call.get("name") if isinstance(call.get("name"), str) else None
                    pending[idx_int + offset] = call_name
                    offset += 1
                    args_val = call.get("args")
                    blk: dict[str, Any] = {
                        "block_type": "tool_use",
                        "text": _compact_json(args_val if args_val is not None else {}),
                    }
                    if call_name:
                        blk["tool_name"] = call_name
                    blocks.append(blk)
            raw_model = step.get("model")
            if _is_non_blank(raw_model):
                model = raw_model.strip()
        elif step_type == "GENERIC":
            role = "tool"
            content = step.get("content")
            text = content if _is_non_blank(content) else step.get("error")
            if _is_non_blank(text):
                blk = {"block_type": "tool_result", "text": text}
                if pending_tool:
                    blk["tool_name"] = pending_tool
                status = step.get("status")
                if status == "ERROR":
                    blk["is_error"] = True
                elif status == "DONE":
                    blk["is_error"] = False
                blocks.append(blk)
        else:
            role = "system"
            content = step.get("content")
            text = content if _is_non_blank(content) else step.get("error")
            if _is_non_blank(text):
                blocks.append({"block_type": "text", "text": text})

        if not blocks:
            continue

        n = seen.get(key, 0) + 1
        seen[key] = n
        turn_uuid = sanitize_id(f"{sid}-{key}-{n}" if n > 1 else f"{sid}-{key}")
        ts = normalize_utc_z(step.get("created_at"), last_ts)
        last_ts = ts

        turn: dict[str, Any] = {
            "format": 1,
            "session_id": sid,
            "turn_uuid": turn_uuid,
            "seq": len(lines),
            "ts": ts,
            "role": role,
            "blocks": blocks,
            "harness": harness,
        }
        if _is_non_blank(cwd):
            turn["cwd"] = cwd
        if model:
            turn["model"] = model
        lines.append(_compact_json(turn))

    return lines


def _is_codex_hook_prompt(payload: dict[str, Any]) -> bool:
    if payload.get("role") != "user":
        return False
    content = payload.get("content")
    if not isinstance(content, list) or not content:
        return False
    for elem in content:
        if not isinstance(elem, dict) or elem.get("type") != "input_text":
            return False
        text = elem.get("text")
        if not isinstance(text, str) or not _CODEX_HOOK_PROMPT_RE.match(text):
            return False
    return True


def _codex_payload_to_item(payload: dict[str, Any]) -> dict[str, Any] | None:
    pt = payload.get("type")
    blocks: list[dict[str, Any]] = []
    role = ""

    if pt == "message":
        if _is_codex_hook_prompt(payload):
            role = "system"
        elif isinstance(payload.get("role"), str):
            role = payload["role"]
        content = payload.get("content")
        if isinstance(content, str):
            if _is_non_blank(content):
                blocks.append({"block_type": "text", "text": content})
        elif isinstance(content, list):
            for elem in content:
                if not isinstance(elem, dict):
                    continue
                if elem.get("type") not in ("input_text", "output_text"):
                    continue
                text = elem.get("text")
                if _is_non_blank(text):
                    blocks.append({"block_type": "text", "text": text})
    elif pt == "reasoning":
        role = "assistant"
        summary = payload.get("summary")
        if isinstance(summary, list):
            parts = [
                elem["text"]
                for elem in summary
                if isinstance(elem, dict)
                and elem.get("type") == "summary_text"
                and isinstance(elem.get("text"), str)
            ]
            text = "\n".join(parts)
            if _is_non_blank(text):
                blocks.append({"block_type": "thinking", "text": text})
    elif pt in ("function_call", "custom_tool_call"):
        role = "assistant"
        if "arguments" in payload:
            raw_args = payload["arguments"]
        elif "input" in payload:
            raw_args = payload["input"]
        else:
            raw_args = None
        args_text = raw_args if isinstance(raw_args, str) else "{}"
        blk: dict[str, Any] = {"block_type": "tool_use", "text": args_text}
        if isinstance(payload.get("name"), str):
            blk["tool_name"] = payload["name"]
        if isinstance(payload.get("call_id"), str):
            blk["tool_use_id"] = payload["call_id"]
        blocks.append(blk)
    elif pt in ("function_call_output", "custom_tool_call_output"):
        role = "tool"
        out = payload.get("output")
        if isinstance(out, str):
            text = out
        elif out is None:
            text = ""
        else:
            text = _compact_json(out)
        if _is_non_blank(text):
            blk = {"block_type": "tool_result", "text": text}
            if isinstance(payload.get("call_id"), str):
                blk["tool_use_id"] = payload["call_id"]
            blocks.append(blk)
    else:
        return None

    if not blocks or not role:
        return None
    return {"role": role, "blocks": blocks}


def read_codex_session_meta(rollout_path: Path, max_lines: int = 15) -> tuple[str | None, str | None]:
    sid: str | None = None
    cwd: str | None = None
    try:
        with rollout_path.open("r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("type") == "session_meta":
                    p = rec.get("payload")
                    if isinstance(p, dict):
                        if sid is None and isinstance(p.get("id"), str):
                            sid = p["id"]
                        if cwd is None and isinstance(p.get("cwd"), str):
                            cwd = p["cwd"]
                        if sid is not None and cwd is not None:
                            break
    except OSError:
        return None, None
    return sid, cwd


def convert_codex_rollout(rollout_path: Path, harness: str = "codex") -> tuple[str | None, list[str]]:
    recs = _read_jsonl_records(rollout_path)
    sid: str | None = None
    cwd: str | None = None
    for r in recs:
        if r.get("type") != "session_meta" or not isinstance(r.get("payload"), dict):
            continue
        p = r["payload"]
        if sid is None and isinstance(p.get("id"), str):
            sid = p["id"]
        if cwd is None and isinstance(p.get("cwd"), str):
            cwd = p["cwd"]
    sid = sanitize_id(sid or rollout_path.stem)

    items: list[dict[str, Any]] = []
    model: str | None = None
    last_ts = file_mtime_utc_z(rollout_path)

    for r in recs:
        rtype = r.get("type")
        if rtype == "turn_context":
            model = None
            p = r.get("payload")
            if isinstance(p, dict) and _is_non_blank(p.get("model")):
                model = p["model"].strip()
            continue
        if rtype != "response_item" or not isinstance(r.get("payload"), dict):
            continue
        item = _codex_payload_to_item(r["payload"])
        if item is None:
            continue
        ts = normalize_utc_z(r.get("timestamp"), last_ts)
        last_ts = ts
        item["ts"] = ts
        if item["role"] == "assistant" and model:
            item["model"] = model
        items.append(item)

    tool_names: dict[str, str] = {}
    for item in items:
        for blk in item["blocks"]:
            if blk["block_type"] == "tool_use" and blk.get("tool_use_id") and blk.get("tool_name"):
                tool_names[blk["tool_use_id"]] = blk["tool_name"]

    lines: list[str] = []
    for seq, item in enumerate(items):
        blocks: list[dict[str, Any]] = []
        for blk in item["blocks"]:
            if (
                blk["block_type"] == "tool_result"
                and "tool_name" not in blk
                and blk.get("tool_use_id") in tool_names
            ):
                blk = dict(blk)
                blk["tool_name"] = tool_names[blk["tool_use_id"]]
            blocks.append(blk)
        turn: dict[str, Any] = {
            "format": 1,
            "session_id": sid,
            "turn_uuid": sanitize_id(f"{sid}-{seq}"),
            "seq": seq,
            "ts": item["ts"],
            "role": item["role"],
            "blocks": blocks,
            "harness": harness,
        }
        if _is_non_blank(cwd):
            turn["cwd"] = cwd
        if item.get("model"):
            turn["model"] = item["model"]
        lines.append(_compact_json(turn))

    return cwd, lines


def _is_claude_marker(text: Any) -> bool:
    return isinstance(text, str) and text.startswith("[Request interrupted")


def _is_claude_harness_written(rec: dict[str, Any], msg: dict[str, Any] | None) -> bool:
    if rec.get("isMeta") is True or rec.get("isCompactSummary") is True:
        return True
    origin = rec.get("origin")
    if isinstance(origin, dict):
        kind = origin.get("kind")
        if isinstance(kind, str) and kind and kind != "human":
            return True
    if msg is None:
        return False
    content = msg.get("content")
    if isinstance(content, str):
        return _is_claude_marker(content)
    if isinstance(content, list) and content:
        for elem in content:
            if not isinstance(elem, dict) or elem.get("type") != "text":
                return False
            if not _is_claude_marker(elem.get("text")):
                return False
        return True
    return False


def _claude_content_to_blocks(content: Any) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if isinstance(content, str):
        if _is_non_blank(content):
            blocks.append({"block_type": "text", "text": content})
        return blocks
    if not isinstance(content, list):
        return blocks
    for elem in content:
        if not isinstance(elem, dict):
            continue
        et = elem.get("type")
        if et in ("text", "thinking"):
            val = elem.get(et)
            if _is_non_blank(val):
                blocks.append({"block_type": et, "text": val})
        elif et == "tool_use":
            args_val = elem["input"] if "input" in elem else {}
            blk: dict[str, Any] = {
                "block_type": "tool_use",
                "text": _compact_json(args_val),
            }
            if isinstance(elem.get("name"), str):
                blk["tool_name"] = elem["name"]
            if isinstance(elem.get("id"), str):
                blk["tool_use_id"] = elem["id"]
            blocks.append(blk)
        elif et == "tool_result":
            raw_c = elem.get("content")
            if isinstance(raw_c, str):
                text = raw_c
            elif isinstance(raw_c, list):
                parts: list[str] = []
                for part in raw_c:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            tval = part.get("text")
                            parts.append(tval if isinstance(tval, str) else "")
                    elif isinstance(part, str):
                        parts.append(part)
                text = "\n".join(parts)
            else:
                text = ""
            if _is_non_blank(text):
                blk = {"block_type": "tool_result", "text": text}
                if isinstance(elem.get("tool_use_id"), str):
                    blk["tool_use_id"] = elem["tool_use_id"]
                if isinstance(elem.get("is_error"), bool):
                    blk["is_error"] = elem["is_error"]
                blocks.append(blk)
    return blocks


def read_claude_session_meta(
    transcript_path: Path, max_lines: int = 25
) -> tuple[str | None, str | None]:
    sid: str | None = sanitize_id(transcript_path.stem)
    cwd: str | None = None
    try:
        with transcript_path.open("r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and _is_non_blank(rec.get("cwd")):
                    cwd = str(rec["cwd"])
                    break
    except OSError:
        return sid, None
    return sid, cwd


def convert_claude_transcript(
    transcript_path: Path, harness: str = "claude"
) -> tuple[str | None, list[str]]:
    recs = _read_jsonl_records(transcript_path)
    sid = sanitize_id(transcript_path.stem)
    cwd: str | None = None
    for r in recs:
        if _is_non_blank(r.get("cwd")):
            cwd = str(r["cwd"])
            break

    asked_ids: set[str] = set()
    for r in recs:
        msg = r.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        for elem in msg["content"]:
            if (
                isinstance(elem, dict)
                and elem.get("type") == "tool_use"
                and elem.get("name") == "AskUserQuestion"
                and isinstance(elem.get("id"), str)
            ):
                asked_ids.add(elem["id"])

    items: list[dict[str, Any]] = []
    last_ts = file_mtime_utc_z(transcript_path)

    for r in recs:
        rt = r.get("type")
        answered = False
        model: str | None = None
        if rt in ("user", "assistant"):
            msg_raw = r.get("message")
            msg = msg_raw if isinstance(msg_raw, dict) else None
            role = rt
            if msg is not None and isinstance(msg.get("role"), str):
                role = msg["role"]
            if msg is not None and _is_non_blank(msg.get("model")):
                model = str(msg["model"])
            if rt == "user":
                if _is_claude_harness_written(r, msg):
                    role = "system"
            elif r.get("isApiErrorMessage") is True or (
                msg is not None and msg.get("model") == "<synthetic>"
            ):
                role = "system"
            content = msg.get("content") if msg is not None else None
            t_res = r.get("toolUseResult")
            if isinstance(t_res, dict) and isinstance(t_res.get("answers"), dict) and t_res["answers"]:
                answered = True
        elif rt == "attachment":
            att = r.get("attachment")
            if (
                not isinstance(att, dict)
                or att.get("type") != "queued_command"
                or att.get("commandMode") != "prompt"
            ):
                continue
            origin = att.get("origin")
            if origin is not None and not (isinstance(origin, dict) and origin.get("kind") == "human"):
                continue
            role = "user"
            content = att.get("prompt")
        else:
            continue

        blocks = _claude_content_to_blocks(content)
        if answered:
            blocks = [
                {"block_type": "text", "text": blk["text"]}
                if blk["block_type"] == "tool_result" and blk.get("tool_use_id") in asked_ids
                else blk
                for blk in blocks
            ]
        if not blocks:
            continue
        if role == "user" and any(blk["block_type"] == "tool_result" for blk in blocks):
            role = "tool"

        ts = normalize_utc_z(r.get("timestamp"), last_ts)
        last_ts = ts
        turn_uuid = str(r.get("uuid")) if isinstance(r.get("uuid"), str) else ""
        parent_uuid = str(r.get("parentUuid")) if _is_non_blank(r.get("parentUuid")) else None
        items.append(
            {
                "role": role,
                "blocks": blocks,
                "ts": ts,
                "turn_uuid": turn_uuid or sanitize_id(f"{sid}-{len(items)}"),
                "parent_uuid": parent_uuid,
                "model": model if role == "assistant" else None,
            }
        )

    tool_names: dict[str, str] = {}
    for item in items:
        for blk in item["blocks"]:
            if blk["block_type"] == "tool_use" and blk.get("tool_use_id") and blk.get("tool_name"):
                tool_names[blk["tool_use_id"]] = blk["tool_name"]

    lines: list[str] = []
    for seq, item in enumerate(items):
        blocks: list[dict[str, Any]] = []
        for blk in item["blocks"]:
            if (
                blk["block_type"] == "tool_result"
                and "tool_name" not in blk
                and blk.get("tool_use_id") in tool_names
            ):
                blk = dict(blk)
                blk["tool_name"] = tool_names[blk["tool_use_id"]]
            blocks.append(blk)
        turn: dict[str, Any] = {
            "format": 1,
            "session_id": sid,
            "turn_uuid": sanitize_id(item["turn_uuid"]),
            "seq": seq,
            "ts": item["ts"],
            "role": item["role"],
            "blocks": blocks,
            "harness": harness,
        }
        if _is_non_blank(cwd):
            turn["cwd"] = cwd
        if item.get("parent_uuid"):
            turn["parent_uuid"] = item["parent_uuid"]
        if item.get("model"):
            turn["model"] = item["model"]
        lines.append(_compact_json(turn))

    return cwd, lines


def write_turns_atomic(dest_path: Path, lines: list[str], mtime_ns: int | None = None) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Suffix MUST NOT end with `.jsonl` (funes rejects unknown `.jsonl` files inside a turns dir).
    tmp_path = dest_path.parent / f".{dest_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    payload = ("\n".join(lines) + "\n") if lines else ""
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
        if mtime_ns is not None:
            os.utime(tmp_path, ns=(mtime_ns, mtime_ns))
        for attempt in range(5):
            try:
                os.replace(tmp_path, dest_path)
                return
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.03 * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@contextmanager
def file_lock(lock_path: Path, retries: int = 0, delay_s: float = 1.0) -> Iterator[bool]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    acquired = False
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        for attempt in range(retries + 1):
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if attempt < retries:
                    time.sleep(delay_s)
        yield acquired
    finally:
        if fd is not None:
            if acquired:
                try:
                    if os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass


def run_funes(
    cfg: FunesConfig,
    args: list[str],
    *,
    allow_online: bool = False,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    if not cfg.engine_bin.is_file():
        raise FileNotFoundError(f"funes binary not found at {cfg.engine_bin}")
    env = build_funes_env(cfg, allow_online=allow_online)
    return subprocess.run(
        [str(cfg.engine_bin), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=CREATE_NO_WINDOW,
        timeout=timeout,
    )


def _user_home() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("USERPROFILE", Path.home()))
    return Path.home()


def _find_agy_transcript(sid: str) -> Path | None:
    home = _user_home()
    for surface in ("antigravity", "antigravity-ide", "antigravity-cli"):
        logs_dir = home / ".gemini" / surface / "brain" / sid / ".system_generated" / "logs"
        for name in ("transcript_full.jsonl", "transcript.jsonl"):
            p = logs_dir / name
            if p.is_file():
                return p
    return None


def _extract_first_allowed_uri(workspace_uris_raw: Any, cfg: FunesConfig) -> str | None:
    if not workspace_uris_raw:
        return None
    items: list[Any]
    if isinstance(workspace_uris_raw, str):
        try:
            parsed = json.loads(workspace_uris_raw)
            items = parsed if isinstance(parsed, list) else [workspace_uris_raw]
        except json.JSONDecodeError:
            items = [workspace_uris_raw]
    elif isinstance(workspace_uris_raw, list):
        items = workspace_uris_raw
    else:
        return None
    for item in items:
        if isinstance(item, str) and is_allowed_workspace_path(item, cfg):
            norm = item.strip()
            if norm.lower().startswith("file:///"):
                decoded = unquote(norm[8:])
                if os.name == "nt" and len(decoded) >= 2 and decoded[1] == ":":
                    decoded = decoded[0].upper() + decoded[1:]
                    return decoded.replace("/", "\\")
                if not decoded.startswith("/") and not (len(decoded) >= 2 and decoded[1] == ":"):
                    decoded = "/" + decoded
                return decoded
            return norm
    return None


def discover_project_sessions(
    cfg: FunesConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (agy_sessions, codex_sessions, claude_sessions) filtered strictly to `cfg.allowed_roots`."""
    home = _user_home()
    agy_found: dict[str, dict[str, Any]] = {}

    for surface in ("antigravity", "antigravity-ide", "antigravity-cli"):
        db_path = home / ".gemini" / surface / "conversation_summaries.db"
        if not db_path.is_file():
            continue
        db_uri = "file:" + db_path.as_posix() + "?mode=ro"
        try:
            conn = sqlite3.connect(db_uri, uri=True, timeout=5.0)
            try:
                cur = conn.cursor()
                cols = [row[1] for row in cur.execute("PRAGMA table_info(conversation_summaries)").fetchall()]
                if "conversation_id" not in cols or "workspace_uris" not in cols:
                    continue
                for cid, w_uris in cur.execute(
                    "SELECT conversation_id, workspace_uris FROM conversation_summaries"
                ).fetchall():
                    if not cid or cid in agy_found:
                        continue
                    matched_cwd = _extract_first_allowed_uri(w_uris, cfg)
                    if not matched_cwd:
                        continue
                    tr = _find_agy_transcript(cid)
                    if tr is not None:
                        agy_found[cid] = {
                            "session_id": cid,
                            "cwd": matched_cwd,
                            "path": tr,
                        }
            finally:
                conn.close()
        except sqlite3.Error as exc:
            print(f"[warn] could not read {db_path}: {exc}", file=sys.stderr)

    # Also honor live hook cwd records.
    if cfg.cwds_dir.is_dir():
        for rec_file in cfg.cwds_dir.glob("*.txt"):
            sid = rec_file.stem
            if sid in agy_found:
                continue
            try:
                lines = rec_file.read_text(encoding="utf-8", errors="replace").splitlines()
                recorded_cwd = lines[0].strip() if lines else ""
            except OSError:
                continue
            if is_allowed_workspace_path(recorded_cwd, cfg):
                tr = _find_agy_transcript(sid)
                if tr is not None:
                    agy_found[sid] = {"session_id": sid, "cwd": recorded_cwd, "path": tr}

    codex_found: list[dict[str, Any]] = []
    sessions_root = home / ".codex" / "sessions"
    if sessions_root.is_dir():
        for rollout in sorted(sessions_root.rglob("rollout-*.jsonl")):
            sid, cwd = read_codex_session_meta(rollout)
            if is_allowed_workspace_path(cwd, cfg):
                codex_found.append(
                    {
                        "session_id": sid or rollout.stem,
                        "cwd": cwd,
                        "path": rollout,
                    }
                )

    claude_found: list[dict[str, Any]] = []
    claude_cfg_env = os.environ.get("CLAUDE_CONFIG_DIR")
    claude_projects = (Path(claude_cfg_env) if claude_cfg_env else (home / ".claude")) / "projects"
    if claude_projects.is_dir():
        for dirpath, dirnames, filenames in os.walk(claude_projects, followlinks=False):
            # Never follow symlinks/reparse points.
            dirnames[:] = sorted(
                d for d in dirnames if not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                if not fname.endswith(".jsonl") or fname == "journal.jsonl":
                    continue
                fpath = Path(dirpath) / fname
                if fpath.is_symlink():
                    continue
                sid, cwd = read_claude_session_meta(fpath)
                if is_allowed_workspace_path(cwd, cfg):
                    claude_found.append(
                        {
                            "session_id": sid or fpath.stem,
                            "cwd": cwd,
                            "path": fpath,
                        }
                    )

    return (
        sorted(agy_found.values(), key=lambda x: str(x["session_id"])),
        codex_found,
        claude_found,
    )


def _model_cache_summary(cfg: FunesConfig) -> dict[str, Any]:
    if not cfg.hub_cache.is_dir():
        return {"dirs": [], "total_bytes": 0}
    dirs = sorted(
        p.name for p in cfg.hub_cache.iterdir() if p.is_dir() and p.name.startswith("models--")
    )
    total_bytes = sum(
        p.stat().st_size for p in cfg.hub_cache.rglob("*") if p.is_file() and not p.is_symlink()
    )
    return {"dirs": dirs, "total_bytes": total_bytes}


def get_locked_embedding_model(cfg: FunesConfig) -> str | None:
    """Read the locked embedding_model string from the Lance dataset manifest metadata."""
    vdir = cfg.funes_home / "memory" / "chunks.lance" / "_versions"
    if not vdir.is_dir():
        return None
    manifests = sorted(vdir.glob("*.manifest"))
    if not manifests:
        return None
    # Lance writes descending u64 version numbers so the smallest filename is the newest manifest.
    for mpath in (manifests[0], manifests[-1]):
        try:
            data = mpath.read_bytes()
        except OSError:
            continue
        for cand in (MULTILINGUAL_MODEL_ID, ENGLISH_MODEL_ID):
            if cand.encode("utf-8") in data:
                return cand
    return None


def make_bootstrap_turn_lines(cfg: FunesConfig) -> list[str]:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sid = sanitize_id(f"{cfg.slug}-bootstrap")
    turn = {
        "format": 1,
        "session_id": sid,
        "turn_uuid": f"{sid}-0",
        "seq": 0,
        "ts": ts,
        "role": "system",
        "cwd": str(cfg.project_root),
        "harness": "agy",
        "blocks": [
            {
                "block_type": "text",
                "text": (
                    f"Project memory initialized for {cfg.project_name}. "
                    f"Active rules live in {cfg.rules_file}."
                ),
            }
        ],
    }
    return [_compact_json(turn)]


def cmd_check_sample(cfg: FunesConfig) -> int:
    agy_list, codex_list, claude_list = discover_project_sessions(cfg)
    print(f"DISCOVERED: agy={len(agy_list)} codex={len(codex_list)} claude={len(claude_list)}")
    sample_dir = get_tmp_dir(cfg) / "check_sample"
    if sample_dir.exists():
        for old in sample_dir.iterdir():
            if old.is_file():
                old.unlink()
    sample_dir.mkdir(parents=True, exist_ok=True)
    wrote = 0
    if agy_list:
        s = agy_list[0]
        lines = convert_agy_transcript(s["path"], s["session_id"], s["cwd"])
        write_turns_atomic(
            sample_dir / f"agy_{s['session_id']}.funes.jsonl", lines, s["path"].stat().st_mtime_ns
        )
        print(f"SAMPLE_AGY: {s['session_id']} turns={len(lines)} src={s['path'].name}")
        wrote += 1
    if codex_list:
        s = codex_list[0]
        cwd, lines = convert_codex_rollout(s["path"])
        write_turns_atomic(
            sample_dir / f"codex_{s['path'].stem}.funes.jsonl", lines, s["path"].stat().st_mtime_ns
        )
        print(f"SAMPLE_CODEX: {s['session_id']} turns={len(lines)} cwd={cwd}")
        wrote += 1
    if claude_list:
        s = claude_list[0]
        cwd, lines = convert_claude_transcript(s["path"])
        write_turns_atomic(
            sample_dir / f"claude_{sanitize_id(s['path'].stem)}.funes.jsonl",
            lines,
            s["path"].stat().st_mtime_ns,
        )
        print(f"SAMPLE_CLAUDE: {s['session_id']} turns={len(lines)} cwd={cwd}")
        wrote += 1
    if wrote == 0:
        write_turns_atomic(sample_dir / f"{cfg.slug}_bootstrap.funes.jsonl", make_bootstrap_turn_lines(cfg))
        print("SAMPLE_BOOTSTRAP: 1 synthetic turn (0 prior sessions discovered)")
    res = run_funes(cfg, ["index", "--check", str(sample_dir)], allow_online=False, timeout=60)
    print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return res.returncode


def cmd_seed(
    cfg: FunesConfig,
    allow_online: bool = True,
    skip_if_ready: bool = False,
    full: bool = False,
    passes: int = 3,
) -> int:
    ensure_runtime_dirs(cfg)
    agy_list, codex_list, claude_list = discover_project_sessions(cfg)
    print(
        f"DISCOVERED_SESSIONS[{cfg.slug}]: "
        f"agy={len(agy_list)} codex={len(codex_list)} claude={len(claude_list)}"
    )
    expected_model = MULTILINGUAL_MODEL_ID if cfg.multilingual else ENGLISH_MODEL_ID

    with file_lock(cfg.index_lock_path, retries=5, delay_s=1.0) as locked:
        if not locked:
            print("ERROR: index lock busy", file=sys.stderr)
            return 2

        # Stage A: Lock expected embedding model and warm cross-encoder reranker cache.
        if not cfg.models_ready_path.is_file() or not skip_if_ready:
            locked_model = get_locked_embedding_model(cfg)
            if locked_model == expected_model:
                print(f"STAGE_A: {expected_model} already locked in Lance manifest.")
            else:
                if locked_model is not None:
                    print(
                        f"ERROR: memory already locked with unexpected model {locked_model!r}",
                        file=sys.stderr,
                    )
                    return 3
                bootstrap_dir = get_tmp_dir(cfg) / "bootstrap_one"
                bootstrap_dir.mkdir(parents=True, exist_ok=True)
                for old in bootstrap_dir.iterdir():
                    if old.is_file():
                        old.unlink()

                if agy_list:
                    first = agy_list[0]
                    lines = convert_agy_transcript(first["path"], first["session_id"], first["cwd"])
                    bootstrap_file = bootstrap_dir / f"{sanitize_id(first['session_id'])}.funes.jsonl"
                    mtime_ns: int | None = first["path"].stat().st_mtime_ns
                elif codex_list:
                    first = codex_list[0]
                    _, lines = convert_codex_rollout(first["path"])
                    bootstrap_file = bootstrap_dir / f"{first['path'].stem}.funes.jsonl"
                    mtime_ns = first["path"].stat().st_mtime_ns
                elif claude_list:
                    first = claude_list[0]
                    _, lines = convert_claude_transcript(first["path"])
                    bootstrap_file = bootstrap_dir / f"{sanitize_id(first['path'].stem)}.funes.jsonl"
                    mtime_ns = first["path"].stat().st_mtime_ns
                else:
                    lines = make_bootstrap_turn_lines(cfg)
                    bootstrap_file = bootstrap_dir / f"{cfg.slug}-bootstrap.funes.jsonl"
                    mtime_ns = None
                    print("STAGE_A: 0 prior sessions found — using clean bootstrap turn.")

                if not lines:
                    lines = make_bootstrap_turn_lines(cfg)
                    bootstrap_file = bootstrap_dir / f"{cfg.slug}-bootstrap.funes.jsonl"
                    mtime_ns = None

                write_turns_atomic(bootstrap_file, lines, mtime_ns)
                idx_flags = ["index"] + (["--multilingual"] if cfg.multilingual else []) + ["--yes", str(bootstrap_file)]
                print(f"STAGE_A: locking {expected_model} on {bootstrap_file.name} ({len(lines)} turns)...")
                r1 = run_funes(cfg, idx_flags, allow_online=allow_online, timeout=600)
                print(r1.stdout, end="")
                if r1.stderr:
                    print(r1.stderr, end="", file=sys.stderr)
                if r1.returncode != 0:
                    return r1.returncode
                locked_model = get_locked_embedding_model(cfg)
                if locked_model != expected_model:
                    print(
                        f"ERROR: expected {expected_model} in Lance manifest, got {locked_model!r}!",
                        file=sys.stderr,
                    )
                    return 3

            print("STAGE_A: warming cross-encoder reranker cache...")
            rc = run_funes(
                cfg,
                ["recall", f"memory initialization check {cfg.project_name}", "-k", "3", "--candidates", "15"],
                allow_online=allow_online,
                timeout=300,
            )
            print(rc.stdout[:1200])
            if rc.stderr:
                print(rc.stderr, end="", file=sys.stderr)
            if rc.returncode != 0:
                return rc.returncode

            cache_info = _model_cache_summary(cfg)
            if len(cache_info["dirs"]) < 2:
                print(
                    f"WARNING: expected >=2 cached model repos in {cfg.hub_cache}, found {cache_info['dirs']}",
                    file=sys.stderr,
                )
            cfg.models_ready_path.write_text(
                json.dumps(
                    {
                        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "embedding_model": expected_model,
                        "hub_cache": str(cfg.hub_cache),
                        "shared_engine": cfg.is_shared_engine,
                        "cached_models": cache_info["dirs"],
                        "cache_bytes": cache_info["total_bytes"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"MODELS_READY: {cache_info['dirs']} ({cache_info['total_bytes']} bytes)")

        # Stage B: Offline bulk conversion & indexing (HF_HUB_OFFLINE=1 enforced).
        agy_converted = 0
        agy_turns = 0
        for s in agy_list:
            lines = convert_agy_transcript(s["path"], s["session_id"], s["cwd"])
            if not lines:
                continue
            dest = cfg.spool_agy / f"{sanitize_id(s['session_id'])}.funes.jsonl"
            write_turns_atomic(dest, lines, s["path"].stat().st_mtime_ns)
            agy_converted += 1
            agy_turns += len(lines)

        codex_converted = 0
        codex_turns = 0
        for s in codex_list:
            _, lines = convert_codex_rollout(s["path"])
            if not lines:
                continue
            dest = cfg.spool_codex / f"{s['path'].stem}.funes.jsonl"
            write_turns_atomic(dest, lines, s["path"].stat().st_mtime_ns)
            codex_converted += 1
            codex_turns += len(lines)

        claude_converted = 0
        claude_turns = 0
        for s in claude_list:
            _, lines = convert_claude_transcript(s["path"])
            if not lines:
                continue
            dest = cfg.spool_claude / f"{sanitize_id(s['path'].stem)}.funes.jsonl"
            write_turns_atomic(dest, lines, s["path"].stat().st_mtime_ns)
            claude_converted += 1
            claude_turns += len(lines)

        print(
            f"STAGE_B_CONVERTED: agy={agy_converted} ({agy_turns} turns), "
            f"codex={codex_converted} ({codex_turns} turns), "
            f"claude={claude_converted} ({claude_turns} turns)"
        )
        if agy_converted == 0 and codex_converted == 0 and claude_converted == 0:
            print("STAGE_B_SKIPPED: no prior sessions to bulk-index yet.")
            return 0

        for harness_name, count in (
            ("agy", agy_converted),
            ("codex", codex_converted),
            ("claude", claude_converted),
        ):
            if count == 0:
                continue
            if full:
                print(f"STAGE_B_INDEX[{harness_name}] (full)...")
                ri = run_funes(
                    cfg, ["index", "--harness", harness_name, "--yes"], allow_online=False, timeout=3600
                )
                print(ri.stdout, end="")
                if ri.stderr:
                    print(ri.stderr, end="", file=sys.stderr)
                if ri.returncode != 0:
                    return ri.returncode
            else:
                n_passes = max(1, passes)
                for p_idx in range(1, n_passes + 1):
                    print(f"STAGE_B_INDEX[{harness_name}] budgeted pass {p_idx}/{n_passes}...")
                    ri = run_funes(
                        cfg, ["index", "--harness", harness_name], allow_online=False, timeout=1800
                    )
                    print(ri.stdout, end="")
                    if ri.stderr:
                        print(ri.stderr, end="", file=sys.stderr)
                    if ri.returncode != 0:
                        return ri.returncode

        print("STAGE_B_COMPACT...")
        rcmp = run_funes(cfg, ["compact"], allow_online=False, timeout=300)
        print(rcmp.stdout, end="")
        if rcmp.stderr:
            print(rcmp.stderr, end="", file=sys.stderr)
        return rcmp.returncode


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_export(cfg: FunesConfig, dest_dir: Path) -> int:
    """Export elided `.funes.jsonl` text spools into `dest_dir` for private backup."""
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    elided_count = 0
    total_bytes = 0

    for harness_name, spool_dir in (
        ("agy", cfg.spool_agy),
        ("codex", cfg.spool_codex),
        ("claude", cfg.spool_claude),
    ):
        if not spool_dir.is_dir():
            continue
        out_dir = dest_dir / harness_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(spool_dir.glob("*.funes.jsonl")):
            raw = src.read_text(encoding="utf-8", errors="replace")
            cleaned, n = _DATA_URI_RE.subn("[elided-base64-data-uri]", raw)
            elided_count += n
            dst = out_dir / src.name
            tmp = out_dir / f".{src.name}.tmp.{os.getpid()}"
            tmp.write_text(cleaned, encoding="utf-8", newline="\n")
            os.replace(tmp, dst)
            sz = dst.stat().st_size
            total_bytes += sz
            exported.append(
                {
                    "harness": harness_name,
                    "file": f"{harness_name}/{src.name}",
                    "bytes": sz,
                    "sha256": _sha256_file(dst),
                }
            )
            if sz > 50 * 1024 * 1024:
                print(
                    f"[warn] {src.name} is {sz / (1024 * 1024):.1f} MB (>50 MB GitHub file limit)",
                    file=sys.stderr,
                )

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project_name": cfg.project_name,
        "slug": cfg.slug,
        "embedding_model": get_locked_embedding_model(cfg) or cfg.embedding_model,
        "file_count": len(exported),
        "total_bytes": total_bytes,
        "elided_data_uris": elided_count,
        "files": exported,
    }
    (dest_dir / "EXPORT_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"EXPORTED: files={len(exported)} total_bytes={total_bytes} "
        f"elided_data_uris={elided_count} dest={dest_dir}"
    )
    return 0


def cmd_doctor(cfg: FunesConfig) -> int:
    ensure_runtime_dirs(cfg)
    locked = get_locked_embedding_model(cfg)
    chunks_exists = (cfg.funes_home / "memory" / "chunks.lance").exists()
    models_ready_matches = True
    models_ready_hub: str | None = None
    mr_check_path = (
        cfg.models_ready_path
        if cfg.models_ready_path.is_file()
        else (cfg.shared_models_ready_path if cfg.is_shared_engine and cfg.shared_models_ready_path.is_file() else None)
    )
    if mr_check_path is not None:
        try:
            mr_data = json.loads(mr_check_path.read_text(encoding="utf-8"))
            if isinstance(mr_data, dict):
                raw_hub = mr_data.get("hub_cache")
                if isinstance(raw_hub, str) and raw_hub.strip():
                    models_ready_hub = raw_hub
                    models_ready_matches = normalize_path_for_match(raw_hub) == normalize_path_for_match(
                        str(cfg.hub_cache)
                    )
                if mr_check_path == cfg.models_ready_path and "shared_engine" in mr_data:
                    models_ready_matches = models_ready_matches and (mr_data.get("shared_engine") is cfg.is_shared_engine)
        except (OSError, json.JSONDecodeError):
            models_ready_matches = False

    checks: dict[str, Any] = {
        "project_name": cfg.project_name,
        "slug": cfg.slug,
        "project_root": str(cfg.project_root),
        "shared_engine": cfg.is_shared_engine,
        "engine_bin": str(cfg.engine_bin),
        "engine_bin_exists": cfg.engine_bin.is_file(),
        "models_dir": str(cfg.models_dir),
        "models_ready_exists": models_ready_exists(cfg),
        "models_ready_hub_cache": models_ready_hub,
        "models_ready_matches_config": models_ready_matches,
        "chunks_lance_exists": chunks_exists,
        "locked_embedding_model": locked,
        "expected_embedding_model": cfg.embedding_model,
        "userprofile_dot_funes_exists": (_user_home() / ".funes").exists(),
        "rules_file": cfg.rules_file,
        "rules_date": get_rules_date(cfg),
        "temp_dir": str(get_tmp_dir(cfg)),
        "hub_cache": _model_cache_summary(cfg),
    }
    if cfg.engine_bin.is_file():
        v = run_funes(cfg, ["--version"], allow_online=False, timeout=15)
        checks["funes_version"] = v.stdout.strip()
        st = run_funes(cfg, ["status"], allow_online=False, timeout=30)
        checks["status"] = (st.stdout or st.stderr).strip()
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    model_ok = (locked is None) or (locked == cfg.embedding_model)
    ok = (
        checks["engine_bin_exists"]
        and checks["models_ready_exists"]
        and checks["models_ready_matches_config"]
        and checks["chunks_lance_exists"]
        and model_ok
        and not checks["userprofile_dot_funes_exists"]
    )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Funes-Pro project-local memory CLI")
    parser.add_argument("--config", help="Path to funes_pro_config.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Check installation, isolation, and index health")
    sub.add_parser("check-sample", help="Convert sample session(s) and run funes index --check")

    p_seed = sub.add_parser("seed", help="Lock embedding model and seed project-only sessions")
    p_seed.add_argument("--offline-only", action="store_true")
    p_seed.add_argument("--skip-if-ready", action="store_true")
    p_seed.add_argument("--full", action="store_true", help="Embed all chunks to completion (--yes)")
    p_seed.add_argument("--passes", type=int, default=3, help="Budgeted 60s passes per harness")

    p_index = sub.add_parser("index", help="Run funes index under lock (budgeted 60s pass by default)")
    p_index.add_argument("--harness", choices=("agy", "codex", "claude"))
    p_index.add_argument("--full", action="store_true", help="Pass --yes to embed all pending chunks")

    p_status = sub.add_parser("status", help="Show memory status")
    p_status.add_argument("--raw", action="store_true")

    p_recall = sub.add_parser("recall", help="Search project memory")
    p_recall.add_argument("query")
    p_recall.add_argument("-k", type=int, default=8)
    p_recall.add_argument("--candidates", type=int, default=30)
    p_recall.add_argument("--oneline", action="store_true")
    p_recall.add_argument("--type", dest="block_type", choices=("text", "thinking", "tool_use", "tool_result"))
    p_recall.add_argument("--role", choices=("user", "assistant", "tool", "system"))
    p_recall.add_argument("--harness", choices=("agy", "codex", "claude"))
    p_recall.add_argument("--since")
    p_recall.add_argument("--until")
    p_recall.add_argument("--raw", action="store_true")

    p_get = sub.add_parser("get", help="Read surrounding turns of a session")
    p_get.add_argument("session_id")
    p_get.add_argument("--from", dest="from_seq", type=int)
    p_get.add_argument("--to", dest="to_seq", type=int)
    p_get.add_argument("--raw", action="store_true")

    p_sessions = sub.add_parser("sessions", help="List indexed project sessions")
    p_sessions.add_argument("--limit", type=int, default=20)
    p_sessions.add_argument("--offset", type=int, default=0)

    p_scan = sub.add_parser("scan", help="Literal scan inside a session")
    p_scan.add_argument("needle")
    p_scan.add_argument("session_id", nargs="?", help="Optional session ID (positional)")
    p_scan.add_argument("--session-id", dest="session_id_opt", help="Optional session ID (alias)")
    p_scan.add_argument("--raw", action="store_true")

    p_sketch = sub.add_parser("sketch", help="Digest one session")
    p_sketch.add_argument("session_id")
    p_sketch.add_argument("--raw", action="store_true")

    sub.add_parser("compact", help="Compact Lance dataset under lock")

    p_export = sub.add_parser("export", help="Export elided .funes.jsonl spools for private backup")
    p_export.add_argument("dest_dir")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "doctor":
        return cmd_doctor(cfg)
    if args.cmd == "check-sample":
        return cmd_check_sample(cfg)
    if args.cmd == "seed":
        return cmd_seed(
            cfg,
            allow_online=not args.offline_only,
            skip_if_ready=args.skip_if_ready,
            full=args.full,
            passes=args.passes,
        )
    if args.cmd == "index":
        with file_lock(cfg.index_lock_path, retries=3, delay_s=1.5) as locked:
            if not locked:
                print("index busy (another worker holds lock)", file=sys.stderr)
                return 0
            if args.harness:
                fargs = ["index", "--harness", args.harness] + (["--yes"] if args.full else [])
            else:
                fargs = ["index"] + (["--yes"] if args.full else [])
            r = run_funes(cfg, fargs, allow_online=False, timeout=3600 if args.full else 1800)
            sys.stdout.write(r.stdout)
            sys.stderr.write(r.stderr)
            return r.returncode
    if args.cmd == "status":
        r = run_funes(cfg, ["status"], allow_online=False, timeout=60)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        return r.returncode
    if args.cmd == "recall":
        fargs = ["recall", args.query, "-k", str(args.k), "--candidates", str(args.candidates)]
        if args.oneline:
            fargs.append("--oneline")
        if args.block_type:
            fargs += ["--type", args.block_type]
        if args.role:
            fargs += ["--role", args.role]
        if args.harness:
            fargs += ["--harness", args.harness]
        if args.since:
            fargs += ["--since", args.since]
        if args.until:
            fargs += ["--until", args.until]
        r = run_funes(cfg, fargs, allow_online=False, timeout=120)
        out = r.stdout if args.raw or r.returncode != 0 else apply_freshness_guard(r.stdout, cfg)
        sys.stdout.write(out)
        sys.stderr.write(r.stderr)
        return r.returncode
    if args.cmd == "get":
        fargs = ["get", args.session_id]
        if args.from_seq is not None:
            fargs += ["--from", str(args.from_seq)]
        if args.to_seq is not None:
            fargs += ["--to", str(args.to_seq)]
        r = run_funes(cfg, fargs, allow_online=False, timeout=60)
        out = r.stdout if args.raw or r.returncode != 0 else apply_freshness_guard(r.stdout, cfg)
        sys.stdout.write(out)
        sys.stderr.write(r.stderr)
        return r.returncode
    if args.cmd == "sessions":
        r = run_funes(
            cfg,
            ["sessions", "--limit", str(args.limit), "--offset", str(args.offset)],
            allow_online=False,
            timeout=60,
        )
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        return r.returncode
    if args.cmd == "scan":
        fargs = ["scan", args.needle]
        sid = args.session_id or args.session_id_opt
        if sid:
            fargs.append(sid)
        r = run_funes(cfg, fargs, allow_online=False, timeout=60)
        out = r.stdout if args.raw or r.returncode != 0 else apply_freshness_guard(r.stdout, cfg)
        sys.stdout.write(out)
        sys.stderr.write(r.stderr)
        return r.returncode
    if args.cmd == "sketch":
        r = run_funes(cfg, ["sketch", args.session_id], allow_online=False, timeout=60)
        out = r.stdout if args.raw or r.returncode != 0 else apply_freshness_guard(r.stdout, cfg)
        sys.stdout.write(out)
        sys.stderr.write(r.stderr)
        return r.returncode
    if args.cmd == "compact":
        with file_lock(cfg.index_lock_path, retries=3, delay_s=1.5) as locked:
            if not locked:
                print("compact busy (another worker holds lock)", file=sys.stderr)
                return 0
            r = run_funes(cfg, ["compact"], allow_online=False, timeout=300)
            sys.stdout.write(r.stdout)
            sys.stderr.write(r.stderr)
            return r.returncode
    if args.cmd == "export":
        return cmd_export(cfg, Path(args.dest_dir))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
