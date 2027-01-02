# База знаний проекта (`knowledge_base/`)

Здесь собраны переиспользуемые **скиллы-проекты** для **Kandinsky3D Studio v4.0 (`M:\Neyrosety\Kandinsky3D-geo`)** — проверенные конвейеры, матрицы пресетов, роли для агентов, готовые JSON/REST шаблоны, эталонные скрипты и журналы реальных замеров на RTX 4090 (24 GB).

> Для людей: откройте готовый печатный справочник **[`00_Knowledge_Base_Guide_RU.pdf`](00_Knowledge_Base_Guide_RU.pdf)** или `README_RU.pdf` внутри интересующего скилла.

---

## Зачем эта папка

1. Перед новой 3D-генерацией или отладкой вы даёте агенту ссылку на [`knowledge_base/`](INDEX.md) или сразу на нужный скилл (например, [`02_dual_engine_pbr_texturing`](02_dual_engine_pbr_texturing/SKILL.md)).
2. Агент за одно чтение понимает **инварианты 24 GB VRAM, изоляцию диска `C:`, точные параметры пресетов, баги апстрима и проверенные рецепты** — и не повторяет уже решённые ошибки.
3. После каждого нового эксперимента результаты (точные `job_id`, метрики `metadata.json`, время, VRAM и выводы после визуального осмотра) дописываются в `guides/EXPERIMENTS_LOG.md`.

---

## Карта директории

```text
knowledge_base/
├── 00_Knowledge_Base_Guide_RU.pdf        # Визуальный A4 PDF-гид по всей базе (для людей)
├── README.md                             # Этот обзор
├── AGENTS.md                             # Авто-инструкция для агентов при входе в папку
├── INDEX.md                              # Официальный каталог скиллов со статусом и датами
├── HOW_TO_ADD_SKILL.md                   # Стандарт создания нового скилла
├── _build_pdfs.mjs                       # Автономный сборщик PDF (Node 24 + Chrome CDP, CPU)
├── _pdf_src/                             # HTML-исходники PDF-гайдов
├── _template_project_skill/              # Пустой шаблон нового скилла
├── 01_geometry_sculpt_and_redecode/      # Скилл #01: Геометрия 2048³, 14 пресетов, redecode 8–18 с
├── 02_dual_engine_pbr_texturing/         # Скилл #02: SuperTex 4K + UltraTex FLUX.2 9B FP8 (до 8K)
├── 03_highpoly_relief_normal_ao_uv/      # Скилл #03: Normal 4K, UV 1.5M, 4K AO/Cavity/ORM
├── 04_visual_qa_12cam_and_studio_api/    # Скилл #04: 12 камер 360°+Макро, Three.js, REST API
└── 05_funes_project_memory/              # Скилл #05: Локальная память Funes-Pro (work/funes/)
└── 06_trellis3_cumesh_and_presets/       # Скилл #06: CuMesh и пресеты Original vs CuMesh
```

---

## Быстрые команды для человека (скопируйте в чат)

### 1. Применить существующий скилл к новой 3D-модели
> «Работаем по базе знаний [`M:\Neyrosety\Kandinsky3D-geo\knowledge_base`](file:///M:/Neyrosety/Kandinsky3D-geo/knowledge_base). Прочитай [`02_dual_engine_pbr_texturing/SKILL.md`](file:///M:/Neyrosety/Kandinsky3D-geo/knowledge_base/02_dual_engine_pbr_texturing/SKILL.md) и роль Неона, затем предложи оптимальный пресет и проверь `nvidia-smi` и `/api/status` перед запуском GPU.»

### 2. Создать новый скилл-проект
> «Создай новый скилл в [`M:\Neyrosety\Kandinsky3D-geo\knowledge_base`](file:///M:/Neyrosety/Kandinsky3D-geo/knowledge_base) строго по стандарту [`HOW_TO_ADD_SKILL.md`](file:///M:/Neyrosety/Kandinsky3D-geo/knowledge_base/HOW_TO_ADD_SKILL.md) на базе шаблона [`_template_project_skill`](file:///M:/Neyrosety/Kandinsky3D-geo/knowledge_base/_template_project_skill). Тема: **[тема]**. Тяжёлые `.glb`/`.pt`/веса оставь в `library/` и `models/`, компактные превью (< 2 МБ) положи в `examples/`, обнови `INDEX.md`, пересобери `README_RU.pdf` и `00_Knowledge_Base_Guide_RU.pdf`.»

---

## Активные скиллы

- **[`01_geometry_sculpt_and_redecode`](01_geometry_sculpt_and_redecode/SKILL.md)** (`active`, v1.0) — Скульпты до `1.5M △`, матрица 14 Geo-пресетов, `coarse_only` → `detail_from_coarse_latents` → `redecode` (`8–18 с`), полые механизмы (`Motoruota 1931`), DINOv3 grayscale и R2-настройки. [PDF](01_geometry_sculpt_and_redecode/README_RU.pdf).
- **[`02_dual_engine_pbr_texturing`](02_dual_engine_pbr_texturing/SKILL.md)** (`active`, v1.0) — Dual-Engine v4.0: `SuperTex 4K` (`tex_offload="sequential"`, `4x-UltraSharp`, `SH9 De-lit` `Front=3`, «Сторож низа», `rebake_def`) и `UltraTex FLUX.2 9B FP8` (до `8192²` UV, 2-проход `+45°/+15°`, 4 стороны `Turnaround`). [PDF](02_dual_engine_pbr_texturing/README_RU.pdf).
- **[`03_highpoly_relief_normal_ao_uv`](03_highpoly_relief_normal_ao_uv/SKILL.md)** (`active`, v1.0) — Движок `ui/highpoly_pbr.py`: Метод 1 (4K OpenGL Normal + Lengyel `TANGENT`), Метод 2 (seam-safe перенос UV на `1.5M △`, `0` растяжений), 26-лучевой 4K AO/Cavity, `ORM` и glTF `occlusionTexture`. [PDF](03_highpoly_relief_normal_ao_uv/README_RU.pdf).
- **[`04_visual_qa_12cam_and_studio_api`](04_visual_qa_12cam_and_studio_api/SKILL.md)** (`active`, v1.0) — Blender 4.1.1 CPU Cycles (0 VRAM), осмотр **12 камер `360° + Макро`**, диагностические режимы Three.js `0.170.0` (`Flat Color`, `UV`, `AO`, `Normals`, A/B split), библиотека `ui/library.py` и HTTP API автоматизация. [PDF](04_visual_qa_12cam_and_studio_api/README_RU.pdf).
- **[`05_funes_project_memory`](05_funes_project_memory/SKILL.md)** (`active`, v1.0) — Автономная локальная память `Funes-Pro` (`work/funes/`, RU/EN, offline CPU, 0 VRAM, защита `⚠ СТАРШЕ AGENTS.md`, Antigravity + Codex + Claude Code). [PDF](05_funes_project_memory/README_RU.pdf).
- **[`06_trellis3_cumesh_and_presets`](06_trellis3_cumesh_and_presets/SKILL.md)** (`active`, v1.0) — Интеграция `TRELLIS.3 CuMesh` (Windows CUDA 12.8 без `nvdiffrast`), пресеты **`Original`** (максимум мелких деталей, дефолт) vs **`CuMesh`** (аккуратная сетка, `−64%` UV-швов, чуть сглаживает), `CFG Rescale`, `Unbake` и замеры на равных полигонах. [PDF](06_trellis3_cumesh_and_presets/README_RU.pdf).
