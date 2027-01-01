#!/usr/bin/env python3
"""Project-local Stop hook & detached background indexer (Funes-Pro).

CRITICAL schema difference verified against Antigravity & Codex CLI 0.180+:
- Antigravity (--harness agy) expects:     {"decision":"stop"}
- Codex 0.180 (--harness codex) expects:   {}  ("stop" is rejected by BlockDecisionWire enum)
- Claude Code (--harness claude) expects:  empty stdout (exit 0)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from . import runtime as fp
except ImportError:
    import funes_pro as fp  # type: ignore[no-redef]

DETACHED_FLAGS = (0x00000008 | 0x00000200 | 0x08000000) if os.name == "nt" else 0


def _log(cfg: fp.FunesConfig, msg: str) -> None:
    try:
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with (cfg.state_dir / "hook.log").open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"{ts} {msg}\n")
    except OSError:
        pass


def _find_codex_rollout(event: dict) -> Path | None:
    tp = event.get("transcript_path")
    if isinstance(tp, str) and tp:
        p = Path(tp)
        if p.is_file():
            return p
    sid = event.get("session_id")
    if isinstance(sid, str) and sid:
        sessions_root = fp._user_home() / ".codex" / "sessions"
        if sessions_root.is_dir():
            for p in sessions_root.rglob("rollout-*.jsonl"):
                if p.name.endswith(f"-{sid}.jsonl") or f"-{sid}_" in p.name:
                    return p
    return None


def _extract_agy_session_and_path(event: dict) -> tuple[str | None, Path | None, str]:
    cwd = ""
    if isinstance(event.get("cwd"), str) and event["cwd"].strip():
        cwd = event["cwd"].strip()
    elif isinstance(event.get("workspacePaths"), list):
        for wp in event["workspacePaths"]:
            if isinstance(wp, str) and wp.strip():
                cwd = wp.strip()
                break

    sid = event.get("conversationId") if isinstance(event.get("conversationId"), str) else None
    tp_raw = event.get("transcriptPath")
    tr_path: Path | None = None
    if isinstance(tp_raw, str) and tp_raw.strip():
        cand = fp.resolve_agy_transcript_path(Path(tp_raw.strip()))
        if cand.is_file():
            tr_path = cand
            if not sid and cand.parent.name == "logs" and cand.parent.parent.name == ".system_generated":
                sid = cand.parent.parent.parent.name
    return sid, tr_path, cwd


def _run_worker(cfg: fp.FunesConfig, payload_path: Path, harness: str) -> int:
    try:
        raw = payload_path.read_text(encoding="utf-8", errors="replace")
        try:
            event = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            _log(cfg, f"[{harness}] worker: invalid payload JSON")
            return 0
        if not isinstance(event, dict):
            return 0

        if not cfg.engine_bin.is_file() or not fp.models_ready_exists(cfg):
            _log(cfg, f"[{harness}] worker: skipped (funes binary or models_ready.json missing)")
            return 0

        if harness == "agy":
            sid, tr_path, event_cwd = _extract_agy_session_and_path(event)
            if not fp.is_allowed_workspace_path(event_cwd, cfg):
                _log(cfg, f"[agy] skip outside-project cwd={event_cwd!r} sid={sid}")
                return 0
            if not tr_path or not sid:
                _log(cfg, f"[agy] skip missing transcript sid={sid}")
                return 0
            cfg.cwds_dir.mkdir(parents=True, exist_ok=True)
            (cfg.cwds_dir / f"{fp.sanitize_id(sid)}.txt").write_text(event_cwd + "\n", encoding="utf-8")
            lines = fp.convert_agy_transcript(tr_path, sid, event_cwd, harness="agy")
            if not lines:
                return 0
            dest = cfg.spool_agy / f"{fp.sanitize_id(sid)}.funes.jsonl"
            fp.write_turns_atomic(dest, lines, tr_path.stat().st_mtime_ns)
            _log(cfg, f"[agy] converted sid={sid} turns={len(lines)}")
        elif harness == "codex":
            rollout = _find_codex_rollout(event)
            if rollout is None:
                _log(cfg, "[codex] skip missing rollout")
                return 0
            rollout_cwd, lines = fp.convert_codex_rollout(rollout, harness="codex")
            effective_cwd = rollout_cwd or (event.get("cwd") if isinstance(event.get("cwd"), str) else "")
            if not fp.is_allowed_workspace_path(effective_cwd, cfg):
                _log(cfg, f"[codex] skip outside-project cwd={effective_cwd!r} file={rollout.name}")
                return 0
            if not lines:
                return 0
            dest = cfg.spool_codex / f"{rollout.stem}.funes.jsonl"
            fp.write_turns_atomic(dest, lines, rollout.stat().st_mtime_ns)
            _log(cfg, f"[codex] converted file={rollout.stem} turns={len(lines)}")
        else:
            tp_raw = ""
            if event.get("hook_event_name") == "SubagentStop" and isinstance(
                event.get("agent_transcript_path"), str
            ) and event["agent_transcript_path"].strip():
                tp_raw = event["agent_transcript_path"].strip()
            elif isinstance(event.get("transcript_path"), str):
                tp_raw = event["transcript_path"].strip()
            if not tp_raw:
                _log(cfg, "[claude] skip missing transcript_path")
                return 0
            tr_path = Path(tp_raw)
            if not tr_path.is_file():
                _log(cfg, f"[claude] skip non-existent transcript={tp_raw!r}")
                return 0
            claude_cwd, lines = fp.convert_claude_transcript(tr_path, harness="claude")
            effective_cwd = claude_cwd or (event.get("cwd") if isinstance(event.get("cwd"), str) else "")
            if not fp.is_allowed_workspace_path(effective_cwd, cfg):
                _log(cfg, f"[claude] skip outside-project cwd={effective_cwd!r} file={tr_path.name}")
                return 0
            if not lines:
                return 0
            dest = cfg.spool_claude / f"{fp.sanitize_id(tr_path.stem)}.funes.jsonl"
            fp.write_turns_atomic(dest, lines, tr_path.stat().st_mtime_ns)
            _log(cfg, f"[claude] converted file={tr_path.stem} turns={len(lines)}")

        with fp.file_lock(cfg.index_lock_path, retries=3, delay_s=1.5) as locked:
            if not locked:
                _log(cfg, f"[{harness}] index lock busy; will catch up next turn")
                return 0
            # Never pass --yes in automated hook runs: budgeted 60s pass writes all owed rows
            # + BM25 index immediately and prioritizes Tier::Text cleanly before finalize().
            # Budget is checked between whole-session fills, so allow 1800s for large backlogs.
            res = fp.run_funes(cfg, ["index", "--harness", harness], allow_online=False, timeout=1800)
            _log(
                cfg,
                f"[{harness}] index rc={res.returncode} "
                f"out={res.stdout.strip()!r} err={res.stderr.strip()[:300]!r}",
            )
        return 0
    except Exception as exc:  # pragma: no cover - defensive hook logging
        _log(cfg, f"[{harness}] worker EXCEPTION: {exc!r}")
        return 0
    finally:
        try:
            payload_path.unlink(missing_ok=True)
        except OSError:
            pass


def _emit_stop_response(harness: str) -> None:
    if harness == "agy":
        sys.stdout.buffer.write(b'{"decision":"stop"}\n')
        sys.stdout.buffer.flush()
    elif harness == "codex":
        sys.stdout.buffer.write(b"{}\n")
        sys.stdout.buffer.flush()
    # Claude Code accepts empty stdout with exit 0.


def _handle_hook(cfg: fp.FunesConfig, harness: str, config_path: str | None) -> int:
    try:
        raw_bytes = sys.stdin.buffer.read(2 * 1024 * 1024)
        tmp_dir = fp.get_tmp_dir(cfg)
        payload_path = tmp_dir / f"hook-{harness}-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
        payload_path.write_bytes(raw_bytes)
        env = fp.build_funes_env(cfg, allow_online=False)
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).resolve()),
            "--harness",
            harness,
            "--worker",
            str(payload_path),
        ]
        if config_path:
            cmd += ["--config", str(config_path)]
        popen_kwargs: dict = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
            "cwd": str(tmp_dir),
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = DETACHED_FLAGS
        else:
            popen_kwargs["start_new_session"] = True
        subprocess.Popen(cmd, **popen_kwargs)
    except Exception as exc:
        _log(cfg, f"[{harness}] hook launch EXCEPTION: {exc!r}")
    _emit_stop_response(harness)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Funes-Pro Stop hook")
    p.add_argument("--config", help="Path to funes_pro_config.json")
    p.add_argument("--harness", choices=("agy", "codex", "claude"), required=True)
    p.add_argument("--worker", help="Internal detached worker payload path")
    args = p.parse_args(argv)
    cfg = fp.load_config(args.config)
    if args.worker:
        return _run_worker(cfg, Path(args.worker), args.harness)
    return _handle_hook(cfg, args.harness, args.config)


if __name__ == "__main__":
    raise SystemExit(main())
