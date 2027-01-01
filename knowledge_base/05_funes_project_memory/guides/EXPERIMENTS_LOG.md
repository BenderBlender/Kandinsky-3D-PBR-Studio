# Журнал проверенных экспериментов (`05_funes_project_memory`)

### 2027-01-01 · Первичная автономная установка `Funes-Pro v1.1.1` (`funes 1.16.0`)
- **Команда:** `C:\Python310\python.exe -B -X utf8 M:\Neyrosety\Funes-Pro\install_project.py --project-dir M:\Neyrosety\Kandinsky3D-geo --project-name Kandinsky3D-geo --slug kandinsky3d-geo --rules-file AGENTS.md --temp-dir M:\Neyrosety\Kandinsky3D-geo\work\funes\tmp --full-seed`
- **Режим:** строго автономный (`shared_engine: false`, `engine_bin` и `models_dir` внутри `M:\Neyrosety\Kandinsky3D-geo\work\funes\`).
- **Версия движка:** `funes 1.16.0` (`218,995,200` байт, SHA-256 `FF5060E7DA2E60285D91F678E0B7744732F13266A2D78E921E032A0FE8BFB2F3`, проверен по `SHA256SUMS` из HF bucket).
- **Локальные модели (offline):** `intfloat/multilingual-e5-small` + `Alibaba-NLP/gte-reranker-modernbert-base` — **`2,179,489,154` байт** (`2.03 GiB`), `models_ready_matches_config: true`.
- **Обнаруженные и загруженные сессии:** `34` сессии Antigravity (`27,119` чанков в `chunks.lance` — `107.26 MB`, `217` файлов; `0` Codex, `0` Claude).
- **Результат `tools\funes_pro.py doctor`:** **`exit 0`**, `locked_embedding_model: "intfloat/multilingual-e5-small"`, `userprofile_dot_funes_exists: false`.
- **Живой тест поиска (`recall`):** запрос `"UltraTex FLUX.2 8K" --role assistant --type text --oneline -k 5` вернул точные попадания из `1cd0ac7e` (`score=0.965`, `0.950`, `0.949`) с баннером `[⚠ PROJECT ARCHIVE GUARD | Актуальные правила проекта Kandinsky3D-geo: AGENTS.md (обновлён 2027-01-01)...]`.
- **Важный практический вывод (`--full-seed`):** `12,482` приоритетных чанка (`text`, `thinking`, `tool_use`) + BM25 проиндексировались сразу, а хвост из `14,637` сырых `tool_result` (включая `11.2 MB` сессию `1cd0ac7e`) на CPU занимает 20+ мин при буферизованном `stdout` (`subprocess.PIPE`), поэтому выглядит как зависание. Переведено на штатные бюджетные 60-секундные проходы в фоне.
