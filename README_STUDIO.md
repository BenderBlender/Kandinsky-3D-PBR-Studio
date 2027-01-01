# Kandinsky3D Studio — Локальная 3D-студия (Windows + RTX 4090)

Установлено в `M:\Neyrosety\Kandinsky3D-geo\` с полной изоляцией временных файлов и кэшей от диска `C:`.

## Быстрый старт и остановка UI
Запуск студии:
- `M:\Neyrosety\Kandinsky3D-geo\start_studio.bat` (или `start_ui.bat` / `start_ui.ps1`; поддерживаются флаги `--no-browser` и `--detached`)
- Автоматически откроется `http://127.0.0.1:7868` после готовности сервера

Остановка студии и освобождение VRAM:
- `M:\Neyrosety\Kandinsky3D-geo\stop_studio.bat` (штатно останавливает GPU-воркер, Uvicorn на порту `7868` и фоновые процессы bundled Blender; для скриптов поддерживается `--no-wait`)

## Структура проекта
- `Kandinsky3D\` — чистый апстрим-репозиторий `https://github.com/ai-forever/Kandinsky3D` (не модифицируется)
- `.venv\` — Python 3.12 + PyTorch `2.7.1+cu128` + Triton Windows + FlexGEMM + `kandinsky3d-ops` (SM 8.9 для RTX 4090) + FastAPI/Uvicorn
- `Kandinsky3D\.local\blender\blender-4.1.1-windows-x64\blender.exe` — Blender 4.1.1 для 6-view рендера текстур и CPU Cycles 3D-миниатюр (`0` VRAM)
- `ui\` — Веб-интерфейс (FastAPI + изолированный GPU-воркер + офлайн Three.js `0.170.0` 3D-вьюер + единая библиотека моделей)
- `library\` — структурированная библиотека моделей (`projects/`, `test_inputs/`, `uploads/`, `index.json`)
- `.tmp\` — все временные файлы (`TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`)
- `README_AGENTS.md` — точка входа и справочник HTTP API для AI-агентов
- `AGENTS.md` / `CLAUDE.md` — корневые правила проекта (лимит `< 24 KB`), роутер базы знаний и локальной памяти
- `knowledge_base\` — база знаний проекта ([`INDEX.md`](knowledge_base/INDEX.md), печатный каталог [`00_Knowledge_Base_Guide_RU.pdf`](knowledge_base/00_Knowledge_Base_Guide_RU.pdf), 5 скиллов, шаблон и сборщик PDF `_build_pdfs.mjs`)
- `work\funes\` (`gitignored`) — автономная локальная память сессий `Funes-Pro` (RU+EN, offline CPU, поиск через [`search_project_memory.bat`](search_project_memory.bat) или `tools\funes_pro.py`)
- `KANDINSKY3D_AUDIT.md` — подробный отчёт R2-аудита пакета `kandinsky3d==0.1.1`

## Модели и Hugging Face Token
1. `ai-forever/Kandinsky3D-geo` (`13.67 GiB`, открытый) — `geo_offload="staged"`, `geo_dtype="float16"`
2. `ai-forever/Kandinsky3D-tex` (`25.24 GiB`, открытый — CogView4 + xatlas + Blender + DEF-проекция) — на RTX 4090 24 GB используется `tex_offload="sequential"` (~10.3 GB VRAM) и `bfloat16`
3. `facebook/dinov3-vith16plus-pretrain-lvd1689m` (`~3.2 GiB`, **gated: manual** — обязателен для геометрии)
4. `briaai/RMBG-2.0` (`~0.9 GiB`, **gated: auto** — опционально для RGB-входов без альфа-канала; поддерживается настройка `rmbg_model`)

Управление путями и загрузкой весов доступно во вкладке **«Runtime & Модели»**.

## Ключевые возможности Studio
- **Единая база моделей (Tripo-style):** все запуски геометрии (`Coarse`, `Detail`), `Re-decode` и PBR-текстурирования (`Textured`) группируются в единую карточку проекта/модели с историей версий, параметрами и настоящими 3D-миниатюрами (`clay_sheet.png` / `pbr_sheet.png` / снимки из вьюера).
- **Раздельные режимы геометрии:** `full` (`Coarse + Detail`), `coarse_only` (превью 512³), `detail_from_coarse` (из `key_pcd.pt`), `detail_from_coarse_latents` (повторный выбор опорных точек и `coarse_fmc_iso` из `coarse_latents.pt`), `redecode` (быстрый подбор `fmc_iso`, `prune_thresholds`, ремонта и `n_faces` без пересчёта DiT).
- **Продвинутое PBR-текстурирование и кэширование:** `full`, `rediffuse_tex` (новый seed/CFG без повторного `xatlas` и Blender 6-view), ускоренный `rebake_def` (5–15 с при совпадении `uv_prepared.glb` + `rendered_passes.npz`), диагностика UV-атласа и DEF (`tex_stats`), `tex_shift_terminal` / `tex_time_shift_type`, прогресс-бар DiT по шагам.
- **Расширенный 3D-просмотрщик (Three.js `0.170.0`):** режимы `PBR`, `Clay`, `Wireframe`, `Normals`, `MatCap` (процедурные материалы), `UV-сетка`, управление освещением/экспозицией/окружением/фоном, A/B сравнение версий и снятие 3D-превью прямо в карточку библиотеки.
- **Пресеты и API для агентов:** `/api/capabilities`, `/api/presets`, `/api/agents.md`, подробный R2-аудит (`detail_fused_lattice_lookup`, `detail_sliding`, `run_intersection_audit`, `apply_export_rotation` и др.).
- **Изолированный GPU-воркер:** `TORCH_COMPILE_DISABLE=1`, проброс `vcvars64.bat`, переключение attention-бэкенда (`kandi`/`sdpa`/`auto`) через `benchmark_attention.py --set`, сброс VRAM и аварийная остановка.
