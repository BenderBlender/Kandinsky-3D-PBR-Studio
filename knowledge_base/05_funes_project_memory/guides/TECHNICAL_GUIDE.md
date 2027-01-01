# Техническое руководство (`05_funes_project_memory`)

## 1. Схема потоков данных (`Funes-Pro v1.1.1` + `funes 1.16.0`)

```text
Antigravity Stop ({"decision":"stop"}) | Codex Stop ({}) | Claude Stop/SubagentStop (empty)
                                  │
                                  ▼
tools/funes_pro_hook.py --harness agy|codex|claude  (< 200 мс, detached DEVNULL)
                                  │  фильтр cwd строго по M:\Neyrosety\Kandinsky3D-geo
                                  ▼
work/funes/home/spool/{agy,codex,claude}/*.funes.jsonl  (атомарная запись)
                                  │  OS file lock: work/funes/state/index.lock
                                  ▼
funes.exe index --harness <h>  (бюджетный проход 60 с без --yes; BM25 + Tier::Text сразу)
                                  │
                                  ▼
work/funes/home/memory/chunks.lance/  (intfloat/multilingual-e5-small + GTE reranker)
                                  │
                                  ▼
tools/funes_pro_mcp.py  (Job Object KILL_ON_JOB_CLOSE, binary LF UTF-8, stderr -> log)
  + [ARCHIVE ONLY — subordinate to AGENTS.md] + баннер свежести + ⚠ СТАРШЕ AGENTS.md
```

## 2. Семь защит аудита `Funes-Pro`

1. **Разные JSON-схемы `Stop`-хуков:** `agy` → `{"decision":"stop"}`, `codex` → `{}`, `claude` → пустой `stdout` (`exit 0`).
2. **Единственный `SKILL.md`:** хранится только в `.agents\skills\kandinsky3d-geo-funes\SKILL.md`, без дубля внутри плагина.
3. **Строгая изоляция env:** `FUNES_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `TEMP`/`TMP`/`TMPDIR`, `DO_NOT_TRACK=1`, `FUNES_NO_TELEMETRY=1`, `HF_HUB_OFFLINE=1` (после прогрева), удаление утекших `HF_TOKEN`.
4. **URL-кодированные пути Antigravity 2.0 (`file:///m%3A/...`):** read-only чтение `conversation_summaries.db` (`?mode=ro`), `unquote()` и точная граница пути.
5. **Охрана актуальных правил (`AGENTS.md`):** подмена `initialize.instructions`, префикс описаний инструментов, баннер с датой `AGENTS.md` и тег `⚠ СТАРШЕ AGENTS.md`.
6. **Ноль зомби-процессов и deadlock'ов:** анонимный Windows Job Object (`KILL_ON_JOB_CLOSE`) и выделенный поток слива `stderr` в `work\funes\state\mcp_proxy.log`.
7. **Блокировка многоязычной модели и ловушка `--yes`:** `doctor` читает бинарный Lance `.manifest` (`intfloat/multilingual-e5-small`). Флаг `--yes` (`--full-seed`) на большом журнале инструментов (`Tier::ToolResult`) держит `store.lock` и работает 20–30 мин на CPU (при буферизованном `stdout` это выглядит как «зависание»). Поэтому для повседневной работы используются **бюджетные проходы по 60 с** без `--yes`.
