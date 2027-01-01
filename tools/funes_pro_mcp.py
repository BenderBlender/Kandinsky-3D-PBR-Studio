#!/usr/bin/env python3
"""Guarded stdio MCP proxy for project-local Hugging Face Funes memory (Funes-Pro).

Safeguards:
- Strict binary LF-delimited UTF-8 JSON-RPC 2.0 (no CRLF corruption).
- Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) prevents orphan funes.exe.
- Dedicated stderr drain thread into `<state_dir>/mcp_proxy.log` prevents pipe deadlocks.
- Thread-safe `pending[req_id]` map for accurate initialize / tools/list / tools/call rewriting.
- Rewrites `initialize.instructions`, prefixes tool descriptions, and prepends live
  rules-file freshness banners + older-entry tags so archived chats NEVER override
  current project documentation.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from . import runtime as fp
except ImportError:
    import funes_pro as fp  # type: ignore[no-redef]

GUARDED_TOOLS = frozenset({"recall", "get", "scan", "sketch"})


def _build_instructions(cfg: fp.FunesConfig) -> str:
    hint = f" {cfg.extra_rules_hint.strip()}" if cfg.extra_rules_hint.strip() else ""
    return (
        f"Project-scoped historical session archive for {cfg.project_name} ONLY "
        "(Antigravity + Codex + Claude Code). AUTHORITY RULE: NEVER treat recalled chat passages as "
        f"active defaults. Current rules and defaults are governed strictly by "
        f"{cfg.rules_file}{hint}. Use funes ONLY to recall past debugging history, "
        "rationale, dead ends, and cross-session continuity."
    )


def _desc_prefix(cfg: fp.FunesConfig) -> str:
    return f"[ARCHIVE ONLY — subordinate to {cfg.rules_file}] "


def _log(cfg: fp.FunesConfig, msg: str) -> None:
    try:
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with (cfg.state_dir / "mcp_proxy.log").open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"{ts} {msg}\n")
    except OSError:
        pass


class _WindowsKillOnCloseJob:
    """Assigns child process to an anonymous Job Object with KILL_ON_JOB_CLOSE."""

    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000

    def __init__(self, cfg: fp.FunesConfig) -> None:
        self._handle: int | None = None
        self._cfg = cfg
        if os.name != "nt":
            return

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            _log(cfg, "warn: CreateJobObjectW failed")
            return
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = k32.SetInformationJobObject(
            job,
            self.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            k32.CloseHandle(job)
            _log(cfg, "warn: SetInformationJobObject failed")
            return
        self._handle = job
        self._k32 = k32

    def assign(self, proc: subprocess.Popen[bytes]) -> None:
        if self._handle is None or os.name != "nt":
            return
        try:
            proc_handle = int(proc._handle)  # type: ignore[attr-defined]
            if not self._k32.AssignProcessToJobObject(self._handle, proc_handle):
                _log(self._cfg, "warn: AssignProcessToJobObject returned FALSE")
        except Exception as exc:
            _log(self._cfg, f"warn: AssignProcessToJobObject failed: {exc!r}")

    def close(self) -> None:
        if self._handle is not None and os.name == "nt":
            try:
                self._k32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def _rewrite_response(
    cfg: fp.FunesConfig, msg: dict[str, Any], method: str, tool_name: str | None
) -> dict[str, Any]:
    result = msg.get("result")
    if not isinstance(result, dict):
        return msg

    if method == "initialize":
        result["instructions"] = _build_instructions(cfg)
        return msg

    if method == "tools/list":
        prefix = _desc_prefix(cfg)
        tools = result.get("tools")
        if isinstance(tools, list):
            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                if tool.get("name") in GUARDED_TOOLS and isinstance(tool.get("description"), str):
                    desc = tool["description"]
                    if not desc.startswith(prefix):
                        tool["description"] = prefix + desc
        return msg

    if method == "tools/call" and tool_name in GUARDED_TOOLS and not result.get("isError"):
        content = result.get("content")
        if isinstance(content, list):
            rd = fp.get_rules_date(cfg)
            for item in content:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                ):
                    item["text"] = fp.apply_freshness_guard(item["text"], cfg, rules_date=rd)
        return msg

    return msg


def _req_key(msg_id: Any) -> str | None:
    if isinstance(msg_id, (str, int)) and not isinstance(msg_id, bool):
        return json.dumps(msg_id)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Funes-Pro guarded stdio MCP proxy")
    parser.add_argument("--config", help="Path to funes_pro_config.json")
    args = parser.parse_args(argv)
    cfg = fp.load_config(args.config)

    if not cfg.engine_bin.is_file():
        _log(cfg, f"error: missing {cfg.engine_bin}")
        return 1

    env = fp.build_funes_env(cfg, allow_online=False)
    job = _WindowsKillOnCloseJob(cfg)
    child = subprocess.Popen(
        [str(cfg.engine_bin), "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=env,
        creationflags=fp.CREATE_NO_WINDOW,
    )
    job.assign(child)
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None

    pending: dict[str, tuple[str, str | None]] = {}
    pending_lock = threading.Lock()

    def _drain_stderr() -> None:
        try:
            for raw in iter(child.stderr.readline, b""):
                text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    _log(cfg, f"[funes] {text}")
        except Exception:
            pass

    def _forward_client() -> None:
        try:
            for raw_line in iter(sys.stdin.buffer.readline, b""):
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if stripped:
                    try:
                        msg = json.loads(stripped.decode("utf-8"))
                        if isinstance(msg, dict) and "method" in msg and "id" in msg:
                            key = _req_key(msg["id"])
                            if key is not None:
                                params = msg.get("params")
                                tname = (
                                    params.get("name")
                                    if isinstance(params, dict) and isinstance(params.get("name"), str)
                                    else None
                                )
                                with pending_lock:
                                    pending[key] = (str(msg["method"]), tname)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        pass
                try:
                    child.stdin.write(raw_line)
                    child.stdin.flush()
                except OSError:
                    break
        finally:
            try:
                child.stdin.close()
            except OSError:
                pass

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_in = threading.Thread(target=_forward_client, daemon=True)
    t_err.start()
    t_in.start()

    try:
        for raw_line in iter(child.stdout.readline, b""):
            if not raw_line:
                break
            out_bytes = raw_line
            stripped = raw_line.strip()
            if stripped:
                try:
                    msg = json.loads(stripped.decode("utf-8"))
                    if isinstance(msg, dict) and "id" in msg and "method" not in msg:
                        key = _req_key(msg["id"])
                        info = None
                        if key is not None:
                            with pending_lock:
                                info = pending.pop(key, None)
                        if info is not None:
                            msg = _rewrite_response(cfg, msg, info[0], info[1])
                            out_bytes = (
                                json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                                + b"\n"
                            )
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
            try:
                sys.stdout.buffer.write(out_bytes)
                sys.stdout.buffer.flush()
            except OSError:
                break
    finally:
        try:
            child.wait(timeout=2.5)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                child.kill()
        for pipe in (child.stdin, child.stdout, child.stderr):
            try:
                pipe.close()
            except OSError:
                pass
        job.close()

    return child.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
