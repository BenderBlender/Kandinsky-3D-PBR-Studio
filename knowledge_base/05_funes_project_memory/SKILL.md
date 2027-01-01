---
name: funes-project-memory
description: Автономная проектно-локальная память Kandinsky3D-geo на базе BenderBlender/Funes-Pro v1.1.1 (huggingface/funes v1.16.0, Antigravity + Codex + Claude Code, RU+EN, offline CPU, 0 VRAM, без записей на C:). Используйте, когда нужно вспомнить прошлые отладки, причины решений, сиды и предысторию между сессиями — НЕ для действующих правил (они живут в AGENTS.md, knowledge_base/INDEX.md и README_AGENTS.md).
version: "1.0"
updated: "2027-01-01"
agents: [neon, astra, studio]
status: active
---

# `05_funes_project_memory` — Локальная память `Kandinsky3D-geo` (`Funes-Pro`)

Эта система даёт **Antigravity**, **Codex CLI** и **Claude Code** единый локальный архив прошлых переписок **строго внутри `M:\Neyrosety\Kandinsky3D-geo\work\funes\`** — без глобальных правок на `C:`, без облака, без видеопамяти (CPU-эмбеддинги `intfloat/multilingual-e5-small` + GTE reranker) и с автоматической защитой от устаревших настроек.

> **Железный закон приоритета:**
> Действующие пресеты, ограничения 24 GB VRAM (`sequential`/`bfloat16`, `staged`/`float16`), правила дисков и HTTP API живут **ТОЛЬКО** в корневом [`AGENTS.md`](../../AGENTS.md), [`knowledge_base/INDEX.md`](../INDEX.md) и [`README_AGENTS.md`](../../README_AGENTS.md).
> `funes` — это архив прошлых чатов (причины решений, тупики, отладки и преемственность). Записи старше `AGENTS.md` помечаются `⚠ СТАРШЕ AGENTS.md`.

---

## Архитектура и расположение

| Компонент | Путь | Назначение |
|---|---|---|
| Бинарник `funes 1.16.0` | `work\funes\bin\funes.exe` | Проверенный по SHA-256 релиз (`shared_engine: false`, `gitignored`) |
| База памяти и спулы | `work\funes\home\` | `memory\chunks.lance\`, `spool\{agy,codex,claude}\`, `state.json` |
| Локальные модели (offline) | `work\funes\models\hub\` | `intfloat/multilingual-e5-small` + `gte-reranker-modernbert-base` (`~2.03 GB`) |
| Состояние и замки | `work\funes\state\` | `models_ready.json`, `index.lock`, `hook.log`, `mcp_proxy.log`, `cwds\` |
| CLI / Hook / MCP-прокси | `tools\funes_pro.py`, `funes_pro_hook.py`, `funes_pro_mcp.py` | Конвертеры, изоляция env, Job Object (`KILL_ON_JOB_CLOSE`), плашка свежести |
| Быстрый поиск для человека | [`search_project_memory.bat`](../../search_project_memory.bat) | Двойной клик или `search_project_memory.bat "запрос"` |
| Подключение Antigravity | `.agents\plugins\kandinsky3d-geo-funes\` + `.agents\plugins.json` | MCP **`kandinsky3d-geo-funes_funes`** + `Stop`-хук |
| Подключение Codex CLI | `.codex\config.toml` + `.codex\hooks.json` | MCP **`kandinsky3d_geo_funes`** + `Stop`-хук |
| Подключение Claude Code | `.mcp.json` + `.claude\settings.local.json` + `.claude\rules\` | MCP **`kandinsky3d-geo-funes`** + `Stop`/`SubagentStop` |
| Единый скилл | [`.agents\skills\kandinsky3d-geo-funes\SKILL.md`](../../.agents/skills/kandinsky3d-geo-funes/SKILL.md) | Единственная копия скилла (без дубля внутри плагина) |

---

## Быстрый порядок работы

1. **Поиск прошлых решений (MCP или CLI):**
   ```powershell
   C:\Python310\python.exe -B -X utf8 M:\Neyrosety\Kandinsky3D-geo\tools\funes_pro.py recall "ваш запрос" --role assistant --type text
   ```
   Или через MCP-инструменты `recall`, `get`, `sessions`, `scan`, `sketch`, `status`.
2. **Диагностика здоровья и изоляции:**
   ```powershell
   C:\Python310\python.exe -B -X utf8 M:\Neyrosety\Kandinsky3D-geo\tools\funes_pro.py doctor
   ```
3. **Приватный экспорт текстовых спулов (без моделей 2 GB и base64-картинок):**
   ```powershell
   C:\Python310\python.exe -B -X utf8 M:\Neyrosety\Kandinsky3D-geo\tools\funes_pro.py export "M:\Backups\Kandinsky3D_Funes"
   ```

---

## Навигация по документам скилла

- **[`AGENTS.md`](AGENTS.md)** · **[`README.md`](README.md)** · **[`roles/NEON_ROLE.md`](roles/NEON_ROLE.md)** · **[`roles/ASTRA_ROLE.md`](roles/ASTRA_ROLE.md)**
- **[`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md)** — схема потоков, 7 защит аудита `Funes-Pro` и нюанс `--yes` vs бюджетные проходы по 60 с.
- **[`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md)** — реальные измеренные факты установки (`34` сессии, `27 119` чанков, `score=0.965`).
- **[`templates/memory_queries.json`](templates/memory_queries.json)** · **[`reference_code/memory_healthcheck.py`](reference_code/memory_healthcheck.py)** · **[`examples/README.md`](examples/README.md)** · **[`README_RU.pdf`](README_RU.pdf)**.
