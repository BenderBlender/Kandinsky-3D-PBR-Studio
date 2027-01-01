---
name: kandinsky3d-geo-funes
description: Project-local historical session memory for Kandinsky3D-geo (Antigravity + Codex + Claude Code, offline CPU). Use ONLY to recall past debugging history, rationale, dead ends, or work done in another chat/harness — NEVER for active project defaults or rules (which live strictly in AGENTS.md and (см. также knowledge_base/INDEX.md и README_AGENTS.md)).
---

# `kandinsky3d-geo-funes` — Project-Local Memory (`Kandinsky3D-geo` Only)

## Ironclad Authority Rule

- **ACTIVE RULES & DEFAULTS:** ALWAYS read [`AGENTS.md`](../../../AGENTS.md) and (см. также knowledge_base/INDEX.md и README_AGENTS.md).
- **ARCHIVED HISTORY ONLY:** `funes` is an append-only archive of past chats. Older discussions may cite superseded approaches. Every recall result includes a freshness banner and tags older entries with `⚠ СТАРШЕ AGENTS.md`.

## How to Query

### Via MCP (preferred when connected)
- Antigravity: `kandinsky3d-geo-funes_funes` · Codex: `kandinsky3d_geo_funes` · Claude Code: `kandinsky3d-geo-funes`
- Tools: `recall`, `get`, `sessions`, `scan`, `sketch`, `status`
- Tips:
  - For past conclusions/decisions: pass `role: "assistant"`, `block_type: "text"`.
  - Use `oneline: true` first to save context, then drill into a hit with `get(session_id, from, to)`.
  - Filter by harness when handing off between agents: `harness: "codex"`, `"agy"`, or `"claude"`.

### Via CLI Fallback (offline CPU)
```powershell
C:\Python310\python.exe -B -X utf8 "M:\Neyrosety\Kandinsky3D-geo\tools\funes_pro.py" recall "your query" --role assistant --type text
C:\Python310\python.exe -B -X utf8 "M:\Neyrosety\Kandinsky3D-geo\tools\funes_pro.py" get <session_id> --from 0 --to 20
C:\Python310\python.exe -B -X utf8 "M:\Neyrosety\Kandinsky3D-geo\tools\funes_pro.py" scan "exact_phrase" <session_id>
C:\Python310\python.exe -B -X utf8 "M:\Neyrosety\Kandinsky3D-geo\tools\funes_pro.py" doctor
```

## Storage & Isolation
- Local index, spools, and state: `M:\Neyrosety\Kandinsky3D-geo\work\funes` (`gitignored`).
- Engine binary: `M:\Neyrosety\Kandinsky3D-geo\work\funes\bin\funes.exe` · Model cache: `M:\Neyrosety\Kandinsky3D-geo\work\funes\models`.
- Never modifies global IDE configs or `~/.funes`.
- Auto-indexed on `Stop` hook for `Kandinsky3D-geo` sessions only (zero GPU/VRAM, zero cloud push).
