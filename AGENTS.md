# `Kandinsky3D-geo` (Kandinsky3D Studio v4.0) — Инструкция для агентов

Корневой файл правил проекта **`M:\Neyrosety\Kandinsky3D-geo`**. Все действующие стандарты, пресеты, ограничения видеопамяти RTX 4090 (24 GB), правила дисков и точки входа HTTP API живут **здесь**, в **[`knowledge_base/INDEX.md`](knowledge_base/INDEX.md)** и в **[`README_AGENTS.md`](README_AGENTS.md)**.

---

## 1. База знаний проекта (`knowledge_base/`)

Переиспользуемые конвейеры, роли агентов, проверенные пресеты, шаблоны JSON/REST, эталонные скрипты и журналы замеров живут в **[`knowledge_base/`](knowledge_base/INDEX.md)**:

- **[`knowledge_base/INDEX.md`](knowledge_base/INDEX.md)** — официальный реестр всех скиллов проекта (печатный PDF-каталог: **[`knowledge_base/00_Knowledge_Base_Guide_RU.pdf`](knowledge_base/00_Knowledge_Base_Guide_RU.pdf)**).
- **[`knowledge_base/01_geometry_sculpt_and_redecode/SKILL.md`](knowledge_base/01_geometry_sculpt_and_redecode/SKILL.md)** — генерация геометрии `Kandinsky3D-geo` (`2048³` Sparse Marching Cubes), матрица 14 пресетов, поэтапные режимы (`coarse_only` → `detail_from_coarse_latents` → `redecode` за `8–18 с`), полая hard-surface топология и R2-настройки (`detail_fused_lattice_lookup`, `detail_sliding`, `apply_export_rotation`).
- **[`knowledge_base/02_dual_engine_pbr_texturing/SKILL.md`](knowledge_base/02_dual_engine_pbr_texturing/SKILL.md)** — выбор и настройка двух PBR-движков v4.0: **`SuperTex 4K`** (`tex_supertex_4k`: CogView4 + `4x-UltraSharp` + `SH9 De-lit` по `Front` index `3` + «Сторож низа» CIE Lab + регуляризатор PBR + быстрый `rebake_def`) и автономный **`UltraTex FLUX.2 9B FP8`** (`ultratex_fast_1k` / `ultratex_hero_4k` / `ultratex_max_2k` / `ultratex_ultra_8k` `8192²`, 1 вид или 4 стороны `Turnaround`).
- **[`knowledge_base/03_highpoly_relief_normal_ao_uv/SKILL.md`](knowledge_base/03_highpoly_relief_normal_ao_uv/SKILL.md)** — перенос микрорельефа `1.5M △ → 4K/8K PBR` (`ui/highpoly_pbr.py`): **Метод 1** (`textured_normal_4k.glb`: 4K OpenGL `+Y` Normal + Lengyel `TANGENT` на `100k–125k △`), **Метод 2** (`highpoly_textured_4k.glb`: seam-safe перенос 4K/8K UV на полные `1.5M △`, `0` растянутых граней), 26-лучевой **4K AO/Cavity** и `ORM` / `occlusionTexture`.
- **[`knowledge_base/04_visual_qa_12cam_and_studio_api/SKILL.md`](knowledge_base/04_visual_qa_12cam_and_studio_api/SKILL.md)** — неслепой визуальный контроль (0-VRAM Blender 4.1.1 CPU Cycles листы и осмотр **12 камер `360° + Макро`**), режимы офлайн Three.js `0.170.0` вьюера (`Flat Color`, `PBR`, `Clay`, `MatCap`, `Normals`, `AO`, `UV`, A/B split), единая библиотека `ui/library.py` и REST-автоматизация.
- **[`knowledge_base/05_funes_project_memory/SKILL.md`](knowledge_base/05_funes_project_memory/SKILL.md)** — автономная локальная память сессий `Funes-Pro` (`work/funes/`, Antigravity + Codex + Claude Code, RU/EN, offline CPU).
- **[`knowledge_base/HOW_TO_ADD_SKILL.md`](knowledge_base/HOW_TO_ADD_SKILL.md)** — обязательный стандарт добавления нового скилла (`NN_<slug>` + пересборка PDF через `node knowledge_base/_build_pdfs.mjs`).

---

## 2. Локальная память проекта (`kandinsky3d-geo-funes`, Funes-Pro)

- **Скилл памяти:** **[`.agents/skills/kandinsky3d-geo-funes/SKILL.md`](.agents/skills/kandinsky3d-geo-funes/SKILL.md)**
- **CLI / поиск вручную:** `C:\Python310\python.exe -B -X utf8 tools\funes_pro.py recall "<запрос>" --role assistant --type text` или **[`search_project_memory.bat`](search_project_memory.bat)**
- **Хранилище:** строго автономно в `M:\Neyrosety\Kandinsky3D-geo\work\funes\` (`gitignored`, без `--shared-engine`, без изменений `~/.gemini/config/`, `~/.codex/` и без `~/.funes`).
- **Никогда** не запускай `funes.exe` напрямую вне `tools/funes_pro.py` (иначе создаётся `C:\Users\Djonny_Work\.funes\install-id`).

> **Железное правило приоритета:**
> Действующие пресеты, ограничения VRAM, пути и API берутся **ТОЛЬКО** из `AGENTS.md`, `knowledge_base/INDEX.md` и `README_AGENTS.md`. `funes` — это архив прошлых переписок (причины решений, тупики, отладки, сиды и преемственность между агентами). Записи старше этого файла помечены `⚠ СТАРШЕ AGENTS.md` и не могут переопределять текущие правила.

---

## 3. Обязательные инварианты среды (Windows + RTX 4090 24 GB)

1. **Ноль записей на диск `C:`:** все временные файлы и кэши компиляторов удерживаются в `M:\Neyrosety\Kandinsky3D-geo\.tmp` (`TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`), а веса и HF-кэш — в `models/` (`models/_hf_cache/`).
2. **`TORCH_COMPILE_DISABLE=1` и MSVC `vcvars64.bat`:** предотвращает зависание TorchInductor на `get_time_encoding`; `WorkerManager._load_msvc_env()` сам пробрасывает окружение MSVC в GPU-воркер.
3. **Правила 24 GB VRAM (RTX 4090):**
   - `Kandinsky3D-geo`: `geo_offload="staged"` (`pinned_cpu_offload=None`, `~15.6 GB`), `geo_dtype="float16"`.
   - `Kandinsky3D-tex` (`25.24 GiB`): строго `tex_offload="sequential"` (`~10.3 GB`; `"model"` вызывает OOM на 24 GB) и `tex_dtype="bfloat16"` (никогда `float16`).
   - `UltraTex FLUX.2 9B FP8`: VRAM-мьютекс `unload_all_except` / `ensure_ultratex` (`KANDINSKY3D_VRAM_FRACTION=0.80`), освобождает `~14 GB` перед 8K-запеканием.
4. **Проверка занятости GPU перед любой задачей:** перед запуском генерации или CUDA-тестов проверь `nvidia-smi` и `GET http://127.0.0.1:7868/api/status`. Не останавливай работающий сервер `7868` (`stop_studio.bat`) и не запускай параллельную GPU-нагрузку при активном рендере владельца.
5. **Неизменность апстрима и изоляция тестов:** никогда не редактируй `Kandinsky3D/`. Для изолированных тестов задавай `KANDINSKY3D_LIBRARY_DIR` в `.tmp/`.
6. **Без жёстких и символических ссылок:** для копирования файлов используй байтовое копирование (`shutil.copy2` / `Copy-Item`).
7. **Простой русский язык в отчётах:** объясняй владельцу причины, риски и изменения простым, самодостаточным русским языком со ссылками `file:///`.

---

## 4. Актуальные дефолты и правила выбора (Studio v4.0)

- **Геометрия (`POST /api/geo/run`):** для разведки силуэта — `draft_fast` (`50k △`) или `coarse_preview` (`512³`); под текстурирование — `for_texture_100k` или `redecode_for_tex_100k` (`8–18 с` без пересчёта DiT); для брони и механики — `hard_surface_armor` (`800k △`, `fmc_iso=0.15`); для лиц/органики — `hero_sculpt_face` (`1.0M △`); для максимума — `ultra_print` (`1.5M △`, `run_intersection_audit=True`).
- **Выбор PBR-движка:**
  - **`SuperTex 4K`** (`POST /api/tex/run`, `preset="tex_supertex_4k"`): экономия VRAM (`~11–14 GB`), быстрые итерации `rebake_def` (`5–15 с` на кэше UV+Blender), SH9 De-lit строго по каноническому виду **`Front` (`index 3`, не `0`)**.
  - **`UltraTex FLUX.2 9B FP8`** (`POST /api/ultratex/run`): максимальная детализация и точность к референсу (1 вид или 4 стороны `side_image_paths: [Right, Back, Left]`), `ultratex_fast_1k` (`1024`), `ultratex_hero_4k` (`1536`, 2-й проход `+45°/+15°`), `ultratex_max_2k` (`2048`), `ultratex_ultra_8k` (`8192²` UV).
- **Перенос микрорельефа `1.5M → 4K/8K`:** по умолчанию для игр/веба/Blender — **Метод 1** (`textured_normal_4k.glb`, лёгкий меш + 4K Normal + Lengyel `TANGENT` + 4K AO/Cavity/ORM); для макро/кино/печати — **Метод 2** (`highpoly_textured_4k.glb`, перенос UV на полные `1.5M △`).
- **Обязательная визуальная проверка:** проверяй модели через 0-VRAM листы Blender 4.1.1 CPU Cycles и `POST /api/library/items/{job_id}/render_inspection` (`12` камер `360° + Макро`), а также `Flat Color` (без искажения освещением) и `UV`-сетку во вьюере.

---

## 5. Быстрые точки входа Studio HTTP API (`http://127.0.0.1:7868`)

Подробный справочник контрактов и Python-рецептов — **[`README_AGENTS.md`](README_AGENTS.md)**.

| Эндпоинт | Назначение |
|---|---|
| `GET /api/capabilities` (`/api/agent-manifest`) | Машиночитаемый манифест студии, инварианты, пресеты, `knowledge_base`, `project_memory` |
| `GET /api/knowledge-base` | Реестр скиллов `knowledge_base/` и статус локальной памяти `Funes-Pro` |
| `GET /api/presets` | Все Geo / Tex пресеты и `PRESET_SELECTION_GUIDE` |
| `GET /api/root-agents.md` | Этот файл `AGENTS.md` (`text/markdown`) |
| `GET /api/agents.md` | Подробный API-справочник `README_AGENTS.md` (`text/markdown`) |
| `GET /api/status` | Телеметрия `nvidia-smi`, состояние GPU-воркера, загруженные модели, диски |
