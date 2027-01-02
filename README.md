<div align="center">

# Kandinsky3D Studio — 4K PBR & High-Poly 3D Production Suite

**Локальная 3D AI-студия нового поколения поверх [`ai-forever/Kandinsky3D`](https://github.com/ai-forever/Kandinsky3D):  
от одной картинки до 1.5M-полигонального watertight-скульпта, 4K PBR-материалов и запечённых Normal Maps — прямо на вашей видеокарте.**

[![Base Engine](https://img.shields.io/badge/Engine-ai--forever%2FKandinsky3D-6366f1?style=for-the-badge)](https://github.com/ai-forever/Kandinsky3D)
[![GPU Target](https://img.shields.io/badge/GPU-RTX%204090%20(24%20GB%20VRAM)-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](#инженерная-стабилизация-windows--rtx-4090)
[![3D Viewport](https://img.shields.io/badge/Viewport-Three.js%200.170%20%2B%20GTAO%20%2B%20AgX-2dd4bf?style=for-the-badge)](#профессиональный-офлайн-3d-вьюер-threejs-01700)
[![High-Poly PBR](https://img.shields.io/badge/High--Poly%20PBR-4K%20Normal%20%2B%201.5M%20UV-f59e0b?style=for-the-badge)](#главная-инновация-high-poly-pbr-enhancement-engine)
[![Release](https://img.shields.io/badge/Release-v4.1%20CuMesh%20GPU-8b5cf6?style=for-the-badge)](docs/RELEASE_v4.1.md)
[![Tests](https://img.shields.io/badge/Tests-54%20tests-10b981?style=for-the-badge)](#проверка-и-автотесты)

<br/>

<img src="docs/images/studio_viewport_orc_4k_normal.png" alt="Kandinsky3D Studio — Space Orc Head 4K Normal Map в WebGL PBR-вьюере" width="840"/>

*Живой интерфейс **Kandinsky3D Studio**: активный слот `+4K Norm 125k ★` (`125 000 △`, `UV ✓`) с запечённым микрорельефом 1.5M скульпта и студийным GTAO/AgX-рендером прямо в браузере.*

</div>

---

## 🆕 Новое в v4.1 — Быстрая геометрия на GPU, «Резкость или Ровная сетка» & ИИ-пульт

<img src="docs/images/v4.1/v41_hero_eq125k_redwax.jpg" alt="Kandinsky3D Studio v4.1 — честное сравнение на 125 тысячах полигонов" width="100%"/>

- **Мгновенное облегчение и ремонт любой `.glb`-модели за `0.2 секунды`:** больше не нужны гигабайтные черновые файлы — уменьшайте полигонаж, зашивайте сквозные дыры (`0.17 с`) и убирайте висящий в воздухе мусор прямо на видеокарте.
- **Честный выбор без «замыливания»:** по умолчанию режим **«Original»** бережёт каждую мелкую царапину и острую грань (`в 2.6×` точнее на кромках), а новый режим **«CuMesh»** строит идеально ровную сетку без узких «щепок» (`в 13.5×` меньше) и сокращает швы на текстуре **на 64%**.
- **Умная раскройка текстуры и ускорение рельефа до `23 раз`:** новая GPU-развёртка уменьшает число швов на **30–42%** и плотнее упаковывает 4K/8K-лист без малейшей потери 3D-деталей, а поиск микрорельефа с 1.5M-скульпта ускорен с `7 с` до `0.3 с`.
- **Режим «Рентген» (`X-Ray`) и крупный осмотр со всех сторон:** просвечивайте модель насквозь одной кнопкой, чтобы проверить толщину стенок и внутренние детали, и снимайте крупные портреты `1024×1024` с 12 камер без расхода видеопамяти.
- **Прямое подключение ИИ-помощников (`MCP`) и База Знаний:** встроенный пульт на 11 команд для Antigravity, Claude и Codex + 6 иллюстрированных руководств с PDF-каталогом на русском языке (`54` автотеста).

➡ **Читать иллюстрированную брошюру v4.1 простым языком:** [docs/RELEASE_v4.1.md](docs/RELEASE_v4.1.md) · Предыдущий выпуск: [docs/RELEASE_v4.0.md](docs/RELEASE_v4.0.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## Новое в v4.0 — Dual-Engine 4K / 8K PBR

<img src="docs/images/v4/v4_zombie_evolution.jpg" alt="Kandinsky3D Studio v4.0 — сравнение v3.x, SuperTex 4K и UltraTex FLUX.2 8K" width="100%"/>

- **Два движка в одном окне:** `👑 SuperTex 4K` (улучшенный `Kandinsky3D-tex` v4.2) и автономный `⚡ UltraTex FLUX.2 9B FP8` (вкладка **3B**) — локально на чистом PyTorch, без ComfyUI и без WSL.
- **5 новых пресетов и честный 8K UV (`8192 × 8192`):** от быстрого `ultratex_fast_1k` (`~45–75 с`) до `ultratex_ultra_8k` (`24.0M` текселей на `1.46M △` Orange Zombie).
- **SuperTex 4K апгрейды:** `4x-UltraSharp` апскейл ракурсов, `SH9 De-lit` фотометрия, PBR-регуляризатор материалов, «Сторож низа» (CIE Lab) и «Цвет с исходника».
- **4K Ambient Occlusion & Cavity + glTF:** 26-лучевой купол Фибоначчи (`~0.12 с`), лапласиан-кривизна, упаковка `ORM` и запись `occlusionTexture` в `.glb`.
- **4-ракурсные референсы и осмотр 12 камер:** поддержка `Turnaround` (`side_image_paths`), лист `360° + Макро` в Blender CPU Cycles, лайтбокс с `200%` зумом и режим вьюера `Flat Color`.
- **Надёжность:** VRAM-мьютекс для 24 GB GPU, кросс-джоб UV-кэш по `sha256`, исправление приоритета фронтального референса (`index 3`) и **12 новых автотестов** (`40` всего).

➡ **Подробный буклет релиза с замерами, схемами и референсами:** [docs/RELEASE_v4.0.md](docs/RELEASE_v4.0.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## Зачем создана Kandinsky3D Studio?

Оригинальный репозиторий [`ai-forever/Kandinsky3D`](https://github.com/ai-forever/Kandinsky3D) — один из сильнейших открытых генераторов 3D-геометрии и PBR-текстур по одному изображению (8.77B параметров, Sparse Marching Cubes `2048³`, нулевое число non-manifold рёбер). Однако «из коробки» он поставляется как набор из двух минимальных CLI-скриптов (`generate.py` и `generate_texture.py`) с жёсткими ограничениями для реального продакшена:

1. **Потеря микродеталей при текстурировании.** Генератор геометрии умеет создавать скульпты с порами кожи, шрамами, заклёпками и складками на **1.0M–1.5M полигонов**, но пайплайн текстур предупреждает о медленной UV-развёртке `xatlas` при `>150k` граней. На практике приходилось сжимать модель до `100k–125k △`, безвозвратно стирая весь высокочастотный рельеф.
2. **42+ мощных параметров скрыты от пользователя.** В CLI-скриптах вынесено всего по 4–5 флагов (в `generate_texture.py` забыли даже `--seed`!), а настройки сэмплеров (`Heun`, `DPM++`, `UniPC`), `CFG interval`, изоуровни `fmc_iso`, CUDA-ремонт, веса 6 камер `DEF` и раздельные `Albedo CFG / Material CFG` спрятаны глубоко в коде.
3. **OOM на 24 GB видеокартах и зависания на Windows.** Официальный `tex_offload="model"` пытается уложить `25.24 GiB` модель текстур в 24 GB RTX 4090 и падает с `OutOfMemory`, а `torch.compile` (TorchInductor) зависает на Windows без принудительного отключения и проброса MSVC `vcvars64.bat`.
4. **Нет визуального контроля, итераций и сравнения.** Каждый тест сида, полигонажа или швов UV требовал повторного запуска полного пайплайна с нуля через консоль, без кэширования промежуточных латентов и Blender-проходов.

**Kandinsky3D Studio решает все эти задачи комплексно**, превращая чистый апстрим-движок (`Kandinsky3D/` остаётся нетронутым) в законченную **локальную 3D-студию уровня коммерческих платформ** — с сохранением 100% приватности и без облачных подписок.

---

## Сравнение: Оригинальный Kandinsky3D vs Kandinsky3D Studio

| Возможность | Оригинальный `ai-forever/Kandinsky3D` | **Kandinsky3D Studio (`Kandinsky-3D-PBR-Studio`)** |
|---|---|---|
| **Интерфейс** | Два CLI-скрипта (`generate.py`, `generate_texture.py`) + базовые ноды ComfyUI | **Tripo-style 3-зонный Web UI** (FastAPI + SSE) с режимами **Simple** и **Pro**, консолью GPU и готовым Python/CLI-экспортом |
| **3D-просмотрщик** | Отсутствует (нужно вручную открывать `.glb` во внешних программах) | **Офлайн Three.js `0.170.0` Студия**: `PBR`, `Clay` (4 материала), `MatCap` (5 шт.), `Wire`, `AO` (GTAO), `Normals`, `UV`, Micro-Cavity, 4 HDRI, циклорамы, `AgX`/`ACES`, **A/B Split-сравнение** |
| **High-Poly детали на PBR-моделях** | Потеряются при децимации до `100k–150k △` под `xatlas` | **Эксклюзивный движок `ui/highpoly_pbr.py`**: **Метод 1** (4K OpenGL Normal Map + Lengyel `TANGENT` на `125k` меш за `~17 с`) + **Метод 2** (бесшовный перенос 4K UV на полные `1.5M` граней за `~12 с`) |
| **Доступ к настройкам движка** | 5 флагов в `generate.py`, 4 флага в `generate_texture.py` (нет даже `--seed` для текстур) | **Все 42 параметра из аудита кода (`Pro`-режим)**: 5 солверов (`Euler`, `Heun`, `DPM++ Multi/Single`, `UniPC`), `CFG interval`, `fmc_iso`, `prune_thresholds`, `detail_sliding`, `fused_lattice_lookup`, веса 6 камер `DEF`, `tex_shift_terminal` |
| **Пресеты качества** | Отсутствуют | **22 откалиброванных пресета** (14 Geo + 8 Tex) с оценкой времени и пикового VRAM на RTX 4090 + **Batch Benchmark Matrix** |
| **Итеративность и кэширование** | Каждый запуск с нуля (~6–15 минут) | **Сохранение и переиспользование всего конвейера**: `coarse_only`, `detail_from_coarse_latents`, `redecode` (**8–18 с**), `rediffuse_tex` (кэш UV + Blender), `rebake_def` (**5–15 с**), **авто-цепочка 100k Retopo → PBR** |
| **Библиотека моделей** | Разрозненные файлы | **Единая база моделей (`ui/library.py`)**: автогруппировка версий (`Coarse › Detail › Ретопо › PBR › +4K Norm › PBR 1.5M`), рейтинг, теги, ZIP, и **0-VRAM Blender CPU 3D-превью** |
| **Стабильность на Windows / 24 GB VRAM** | Требует ручной настройки `cudaMallocAsync`, `tex_offload="model"` даёт OOM на RTX 4090, временные файлы пишутся на `C:` | `tex_offload="sequential"` (**~10.3 GB VRAM**), `TORCH_COMPILE_DISABLE=1`, авто-проброс `vcvars64.bat`, **0 байт на диск `C:`** (`.tmp/`), изолированный GPU-воркер с мгновенным сбросом VRAM (`stop_studio.bat`) |
| **Автоматизация и тесты** | Нет HTTP API; папка `tests/` упомянута в README, но отсутствует в репо | **Agent-ready HTTP API** (`/api/capabilities`, `/api/presets`, `/api/agents.md`, `/api/library/models`) + **28 автоматизированных тестов** (`tests/`) |

---

## Главная инновация: High-Poly PBR Enhancement Engine (`1.5M → 4K PBR`)

Это ключевое инженерное расширение студии ([`ui/highpoly_pbr.py`](ui/highpoly_pbr.py)), которое полностью устраняет главный компромисс нейросетевой 3D-генерации — выбор между **детальной геометрией** и **качественными PBR-текстурами**.

### Как это работает: 1-Click Smart Pipeline + Два метода восстановления рельефа

1. Вы генерируете ультра-детальный скульпт до **1,500,000 треугольников** (`ultra_print` / `hero_sculpt_face` / `hard_surface_armor`) с порами, шрамами, резьбой, заклёпками и острой механикой.
2. При запуске текстурирования студия **автоматически** (за ~8–18 с из кэша `detail_latents.pt`) создаёт оптимизированную **100k–125k ретопо-копию**, разворачивает чистый 4K UV-атлас в `xatlas` и генерирует PBR-карты (`Albedo`, `Roughness`, `Metallic`) через **CogView4 + Blender 6-View + DEF**.
3. Далее CUDA-движок `ui/highpoly_pbr.py` возвращает весь микрорельеф с 1.5M-скульпта **двумя способами на выбор**:

- **Метод 1 — `4K OpenGL Normal Map + Lengyel Tangents` (`textured_normal_4k.glb` ★ Рекомендуется для игр, WebGL, Blender):**
  - Оставляет лёгкую сетку (`114k–125k △`), но запекает на неё **4096×4096 Tangent-Space Normal Map (`+Y` OpenGL)** с 1.5M скульпта за **16.6–17.5 с** (пик **2.7 GB VRAM**).
  - Использует **масштаб-инвариантную проекцию Эриксона** (`closest_point_on_triangles_torch` с нормализацией на длину ребра `L`, устраняющую `float32`-искажения `L⁴` на субмиллиметровых гранях 1.5M сетки), GPU-тайловую растеризацию UV (~10× быстрее цикла), **chart-safe Voronoi gutter dilation** (растяжка полей на `16 px` без затекания нормалей между островами), сглаженные welded-нормали и явный `VEC4 TANGENT` атрибут в бинарном glTF 2.0.
- **Метод 2 — `Seam-Safe 4K UV Transfer на честные 1.5M полигонов` (`highpoly_textured_4k.glb` 💎 Для кино, макро-рендеров и печати):**
  - Переносит 4K UV-координаты (`baked_albedo.png` + `baked_mr.png`) прямо на исходную **1.5M-полигональную геометрию** за **12.0–12.9 с** (пик **2.5 GB VRAM**).
  - Определяет UV-острова по рёберной связности (защита от ложного слияния через одну вершину), отлавливает треугольники на стыках швов и перепроецирует их на единый целевой UV-чарт `C*` с проверкой детерминанта Грама и карты принадлежности gutter-полей — обеспечивая **`0` растянутых UV-граней** на 1.5 миллионах треугольников.

---

## Галерея примеров и реальные замеры на RTX 4090

Все примеры ниже сгенерированы локально в **Kandinsky3D Studio** на **NVIDIA RTX 4090 (24 GB)** из одного входного изображения. Под каждым примером приведены реальные метрики из `metadata.json` проектов и сравнительные рендеры Blender Cycles (64 семпла).

### 1. Space Orc Head (`space_orc_head_ultra`) — Крупноплановая органика и кибер-металл

> **Задача:** сохранить мелкие поры кожи, зашитые шрамы, трещины на сломанном клыке, заклёпки и резьбу на бионическом монокле.

<img src="docs/images/showcase_orc_head_pipeline.jpg" alt="Space Orc Head — от концепта до 1.5M Clay и 4K PBR" width="100%"/>

#### Макро-сравнение (Blender Cycles): База 125k vs Метод 1 (4K Normal) vs Метод 2 (1.50M UV)

Обратите внимание на нижний ряд (**чистый рельеф без цветовой текстуры**): слева 125k база сглаживает поры, швы и фаски, тогда как **Метод 1** (центр) и **Метод 2** (справа) полностью восстанавливают скульптурную чёткость 1.5-миллионного оригинала.

<img src="docs/images/showcase_orc_head_macro.jpg" alt="Space Orc Head — 2x3 макро-сравнение PBR и чистого рельефа" width="100%"/>

| Стадия / Артефакт | Полигоны / Вершины | Время (RTX 4090) | Проверенные метрики качества |
|---|---:|---:|---|
| **Ultra Max Geometry** (`ultra_print`) | `1,500,000 △` / `749,970 V` | `534.3 s` | Watertight: **Да**, Boundary: `0`, Non-Manifold: `0`, Self-Intersections (CUDA BVH): **`0`** |
| **Fast Re-decode** (`redecode_for_tex_100k`) | `125,000 △` / `62,470 V` | **`17.9 s`** (`12.41 s` декод) | Watertight: **Да**, Non-Manifold: `0` (без пересчёта DiT!) |
| **4K PBR Base** (`tex_ultra_4k`) | `125,000 △` / `80,165 V` | `813.3 s` | UV Coverage: **`72.02%`**, Observed Texels: **`90.75%`**, F2 OpenCV Fallback: `0` |
| **Метод 1: 4K Normal Bake** (`textured_normal_4k.glb`) | `125,000 △` (`32.82 MB`) | **`17.46 s`** (`2.7 GB VRAM`) | `0` fallback-текселей, `0` retry, средняя ошибка проекции: **`0.000046`** (`p99 = 0.000243`) |
| **Метод 2: High-Poly 1.5M PBR** (`highpoly_textured_4k.glb`) | `1,500,000 △` (`64.67 MB`) | **`12.02 s`** (`2.5 GB VRAM`) | `1,685` UV-островов, **`0` stretched UV faces**, макс. длина ребра `0.00777` (`31.8 px`) |

---

### 2. Space Orc Armored (`space_orc_armored_ultra`) — Сложный персонаж в силовой броне

> **Задача:** передать жёсткие фаски наплечников с шипами, гофрированные шланги, манометр на груди, клыки на цепи, заклёпки и ранец с выхлопными трубами в полный рост.

<img src="docs/images/showcase_orc_armored_pipeline.jpg" alt="Space Orc Armored — от концепта до 1.5M Clay и 4K PBR" width="100%"/>

<img src="docs/images/showcase_orc_armored_macro.jpg" alt="Space Orc Armored — 2x3 макро-сравнение PBR и чистого рельефа" width="100%"/>

| Стадия / Артефакт | Полигоны / Вершины | Время (RTX 4090) | Проверенные метрики качества |
|---|---:|---:|---|
| **Ultra Max Geometry** (`ultra_print`) | `1,497,858 △` / `748,359 V` | `429.8 s` | Watertight: **Да**, Boundary: `0`, Non-Manifold: `0`, Self-Intersections: `19` |
| **Fast Re-decode** (`redecode_for_tex_100k`) | `123,172 △` / `61,016 V` | **`15.7 s`** (`11.37 s` декод) | Watertight: **Да**, Non-Manifold: `0` |
| **4K PBR Base** (`tex_ultra_4k`) | `123,172 △` / `117,308 V` | `634.8 s` | UV Coverage: **`61.00%`**, Observed Texels: **`61.37%`**, Surface Area Ratio: `1.0` |
| **Метод 1: 4K Normal Bake** (`textured_normal_4k.glb`) | `123,172 △` (`46.37 MB`) | **`16.64 s`** (`2.7 GB VRAM`) | `0` fallback-текселей, средняя ошибка проекции: **`0.000178`** (`p99 = 0.000795`) |
| **Метод 2: High-Poly 1.5M PBR** (`highpoly_textured_4k.glb`) | `1,497,858 △` (`79.80 MB`) | **`12.32 s`** (`2.5 GB VRAM`) | `8,233` UV-островов, **`0` stretched UV faces**, `343,949` швов перепроецировано чисто |

---

### 3. Big Ben Zombie Soldier (`big_ben_soldier`) — RGB-фото (RMBG-2.0), складки ткани и патронташи

> **Задача:** автоматическое отделение сложного тёмного фона (`RMBG-2.0`) с сохранением листвы на каске, перекрещенных пулемётных лент, карманов жилета и фактуры кожи.

<img src="docs/images/showcase_big_ben_pipeline.jpg" alt="Big Ben Zombie Soldier — от RGB-входа до 1.48M Clay и 4K PBR" width="100%"/>

<img src="docs/images/showcase_big_ben_macro.jpg" alt="Big Ben Zombie Soldier — 2x3 макро-сравнение пулемётных лент и ткани" width="100%"/>

| Стадия / Артефакт | Полигоны / Вершины | Время (RTX 4090) | Проверенные метрики качества |
|---|---:|---:|---|
| **Ultra Max Geometry** (`ultra_print`) | `1,480,486 △` / `738,733 V` | `440.6 s` | Watertight: **Да**, Boundary: `0`, Non-Manifold: `0` |
| **Fast Re-decode** (`redecode_for_tex_100k`) | `114,486 △` / `55,727 V` | **`12.3 s`** (`7.98 s` декод) | Watertight: **Да**, Non-Manifold: `0` |
| **4K PBR Base** (`tex_ultra_4k`) | `114,486 △` / `115,653 V` | `692.9 s` | UV Coverage: **`66.48%`**, Observed Texels: **`72.58%`**, F2 OpenCV Fallback: `0` |
| **Метод 1: 4K Normal Bake** (`textured_normal_4k.glb`) | `114,486 △` (`45.38 MB`) | **`16.91 s`** (`2.7 GB VRAM`) | `30` fallback-текселей из `10.75M` покрытых (`0.0003%`), средняя ошибка: **`0.000133`** |
| **Метод 2: High-Poly 1.48M PBR** (`highpoly_textured_4k.glb`) | `1,480,486 △` (`77.54 MB`) | **`12.87 s`** (`2.49 GB VRAM`) | `10,211` UV-островов, **`0` stretched UV faces**, макс. длина ребра `0.00987` |

---

### 4. Motoruota 1931 (`motoruota_1931`) — Экстремальный hard-surface стресс-тест полой топологии

> **Задача:** легендарный итальянский моноцикл 1931 года (Cislaghi / Goventosa) с полым двойным ободом, 7 роликами, открытым двигателем 350cc, пружинами седла и выхлопной трубой. Проверка сохранения сквозных просветов, тонких спиц руля и PBR-пресета `tex_metal_armor` (`Material CFG = 2.4`).

<img src="docs/images/showcase_motoruota_pipeline.jpg" alt="Motoruota 1931 — Hard-Surface геометрия 787k и 2K PBR Metal Armor" width="100%"/>

- **Hard-Surface Geometry (`hard_surface_armor`):** `787,366 △` / `390,367 V`, Watertight: **Да**, Non-Manifold: `0`, время `362.0 s` (при этом просвет между внешней шиной, рамой и мотором полностью чистый!).
- **Fast Re-decode (`for_texture_100k`):** `115,278 △` / `55,465 V` за **`10.7 s`** (`10.54 s` декод).
- **2K Metal Armor PBR (`tex_metal_armor`):** `115,278 △`, усиленный `Material CFG 2.4` + `Albedo CFG 2.8` + `conflict_threshold 0.18` для контраста хрома бензобака, кожи седла и протектора шины.

---

### Внутри PBR-конвейера: 6-ракурсная диффузия CogView4 + DEF + 4K Normal

В отличие от «чёрного ящика» в CLI, студия сохраняет и показывает в инспекторе все промежуточные проходы — от рендеров геометрии в Blender до финальных карт:

<img src="docs/images/showcase_pbr_internals.jpg" alt="Проходы PBR-пайплайна: Blender 6-view, Albedo, Material, 4K Normal Map" width="100%"/>

---

## Что именно мы включили и добавили (обзор архитектуры)

### 1. Профессиональный офлайн 3D-вьюер (`Three.js 0.170.0`)

Вендорные модули Three.js (`1.3 MB`) поставляются прямо внутри [`ui/static/vendor/`](ui/static/vendor/) — вьюер работает полностью без интернета и CDN:

- **7 режимов визуализации:** `PBR` (физический свет + `baked_normal` + `baked_mr`), `Clay` (скульптурная глина: `Серый скульпт`, `Тёплая Chavant`, `Музейный гипс`, `Тёмный графит`), `MatCap` (5 процедурных 512px карт: `Studio Grey`, `Terracotta`, `ZBrush Wax`, `KeyShot Steel`, `Pearl`), `Wire` (сетка поверх теневой глины), `AO` (`GTAOPass`), `Normals` и `UV` (шахматка с автопредупреждением об отсутствии UV).
- **Кинематографический пост-процессинг:** Ground-Truth Ambient Occlusion (`GTAOPass`), мягкие тени `2K`, тонмаппинг **AgX** (как в Blender 4+) / **ACES Filmic** / **Neutral**, процедурный **Micro-Cavity** шейдер для подчёркивания шрамов и царапин, 4 процедурных **PMREM Softbox HDRI** и фотографические циклорамы.
- **Один клик до эталона и A/B сравнение:** 4 готовых студийных образа (`🗿 Серый скульпт`, `🎨 Tripo PBR`, `🏺 Тёплая глина`, `🎬 Кино Rim`), **Split-Screen A/B сравнение** любых двух версий/методов с синхронизированной орбитальной камерой и сохранение 3D-снимка (`📷`) прямо на обложку карточки.

<div align="center">
<img src="docs/images/studio_workspace_rail.png" alt="3-зонное рабочее пространство Kandinsky3D Studio с правой панелью моделей" width="49%"/>
<img src="docs/images/studio_unified_gallery.png" alt="Единая галерея моделей Kandinsky3D Studio" width="49%"/>
</div>

### 2. Единая база моделей (`ui/library.py`) и CPU Cycles рендер превью (`ui/preview_renderer.py`)

- **Никакой каши из десятков папок:** связанные запуски (`Coarse`, `Detail`, `Re-decode`, `Textured`, `+4K Norm`, `PBR 1.5M`) автоматически объединяются алгоритмом Union-Find по `parent_job_id`, `asset_group_id` и SHA-256 входного изображения в **единую карточку модели** с историей версий, сравнением параметров (отличия от дефолтов подсвечены), тегами, рейтингом, избранным и выгрузкой в `.zip`.
- **0 VRAM на превью:** контакт-листы (`clay_sheet.png`, `pbr_sheet.png` на 4 ракурса) и миниатюры `384×384` рендерятся встроенным `Blender 4.1.1` в Cycles на **CPU**, чтобы никогда не конкурировать с GPU-воркером за видеопамять.

### 3. Все 42 скрытых параметра движка и 22 пресета (`ui/config.py`)

Проведён полный построчный аудит пакета `kandinsky3d==0.1.1` (подробности в [KANDINSKY3D_AUDIT.md](KANDINSKY3D_AUDIT.md)). В режиме **Pro** и через матрицу из **14 Geo + 8 Tex пресетов** доступны:

- **Скрытый препроцессинг DINOv3:** `coarse_luma` / `detail_luma` (геометрия переводит вход в grayscale до DINOv3!), `coarse_mask_image` / `detail_mask_image`, раздельные разрешения токенизации (`768` / `1024`), `obj_scale`, `recenter`.
- **5 Flow-Matching солверов:** кроме штатного `KandinskyFlowMatchEulerScheduler` подключены `FlowMatchHeun`, `DPMSolver++ Multistep`, `DPMSolver++ Singlestep` и `UniPC`, а также `stochastic_sampling`, `shift`, `CFG interval [start, end]` и три независимых RNG (`coarse_seed`, `detail_seed`, `anchor_voxel_seed`).
- **Глубокий контроль Sparse VAE & FMC `2048³`:** `coarse_fmc_iso`, `detail_fmc_iso` (`0.2`), `fmc_cell_repair`, `grid_res`, `occ_threshold`, `prune_thresholds [L0, L1, L2]`, `up_dilation`, `voxel_limits [1.2M, 4.8M, 19.2M]`, `field_attn_k`, `max_points`, `detail_fused_lattice_lookup` (переключение между быстрым `FusedLattice` CUDA-ядром и `CornerSupport`), `detail_sliding` (обновление `key_attn_sliding` и запечённых `sparse_blocks.window`).
- **CUDA BVH постобработка:** `return_orig_mesh`, `multiwave_qem`, `floater_bbox_ratio` / `min_face_ratio`, параметры трассировки нормалей (`n_rays`, `max_bounces`, `min_vote_margin`), опциональный **CUDA BVH аудит самопересечений** (`run_intersection_audit`) и точный обратный поворот **`apply_export_rotation=False`** (`R2^T` → `R1^T`).
- **Кэш PBR и тонкий DEF:** раздельные `Albedo CFG` (`2.5`) и `Material CFG` (`1.5`), `pbr_start`, `tex_shift_terminal` / `tex_time_shift_type`, кэширование `uv_prepared.glb` + `rendered_passes.npz` + `tex_latents.pt` для **`rediffuse_tex`** (новый seed/CFG без повтора xatlas и Blender) и **`rebake_def`** (5–15 с при ~1.5 GB VRAM), а также полная телеметрия UV/DEF (`tex_stats`: `uv_coverage_pct`, `observed_texels_pct`, `f2_*_texels`, `def_observed_mask.png`).

### 4. Инженерная стабилизация Windows + RTX 4090 и 7 исправлений апстрима

1. **Безопасный VRAM-профиль:** по умолчанию выставлен `tex_offload="sequential"` (~**10.3 GB** пикового VRAM вместо гарантированного OOM при `"model"` на 25.24 GiB `Kandinsky3D-tex`) и `geo_offload="staged"` (`pinned_cpu_offload=None`, `~15.6 GB`).
2. **Обход зависания `torch.compile` и компиляции на Windows:** `TORCH_COMPILE_DISABLE=1`, автоматический проброс переменных MSVC `vcvars64.bat` в изолированный подпроцесс GPU-воркера, принудительный `cudaMallocAsync`, сброс конфигов пайплайна (`geo_base_configs`, `tex_base_configs`) перед каждым запуском.
3. **Ноль записей на системный диск `C:`:** `TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR` и `TRITON_CACHE_DIR` программно привязаны к `.tmp/`, а веса и кэш Hugging Face — к `models/_hf_cache/`.
4. **Инструменты в UI:** переключение внимания (`kandi` / `sdpa` / `fa2` / `fa3` / `auto`) через `benchmark_attention.py --set` с сохранением в `.venv/kandinsky3d.json`, загрузка весов и `HF Token` из вкладки *«Система & Модели»*, и чистая остановка сервера, воркера и фоновых Blender-процессов через [`stop_studio.bat`](stop_studio.bat).

### 5. HTTP API для AI-агентов и автоматизации

Всю студию можно управлять программно через REST + SSE (подробнее в [README_AGENTS.md](README_AGENTS.md)):
- **Discovery:** `GET /api/capabilities` (`/api/agent-manifest`), `GET /api/presets`, `GET /api/agents.md`, `GET /api/status`
- **Generation:** `POST /api/geo/run`, `POST /api/geo/batch_presets`, `POST /api/tex/run`, `POST /api/tex/enhance_highpoly`
- **Library & VRAM:** `GET /api/library/models`, `GET /api/library/items/{job_id}`, `PATCH /api/library/models/{model_id}`, `POST /api/worker/unload`

```python
import requests

BASE = "http://127.0.0.1:7868"

# 1. Сгенерировать 1.5M Ultra-скульпт или готовую 100k сетку под PBR
geo = requests.post(f"{BASE}/api/geo/run", json={
    "project": "space_orc_head",
    "test_input_slug": "space_orc_head",
    "preset": "for_texture_100k",
    "params": {"seed": 42},
}).json()

# 2. Запустить 4K PBR-текстурирование с авто-запеканием Normal Map (Метод 1)
tex = requests.post(f"{BASE}/api/tex/run", json={
    "project": "space_orc_head",
    "source_job_id": geo["job_id"],
    "preset": "tex_ultra_4k",
    "params": {"bake_normal_from_highpoly": True, "export_highpoly_pbr": True},
}).json()
```

---

## Структура репозитория

```text
Kandinsky-3D-PBR-Studio/
├── Kandinsky3D/               # Немодифицированный апстрим-субмодуль (ai-forever/Kandinsky3D)
├── ui/
│   ├── server.py              # FastAPI backend, REST + SSE, Agent API, управление воркером
│   ├── worker.py              # Изолированный GPU-воркер (Geo + Tex + кэши + пошаговый прогресс)
│   ├── highpoly_pbr.py        # GPU 4K Normal Map Baker (Метод 1), 1.5M UV Transfer (Метод 2), 2x3 Cycles рендер
│   ├── library.py             # Единая библиотека моделей (Union-Find, слоты, метаданные, ZIP)
│   ├── preview_renderer.py    # Без-VRAM рендерер 4-view clay/pbr карточек и 12-камерного 360°+макро листа на Blender CPU Cycles
│   ├── config.py              # Каталог 22 пресетов, аудит 42 скрытых параметров, правила окружения
│   └── static/                # Офлайн-фронтенд (HTML/CSS/JS + Three.js 0.170.0 в vendor/)
├── tests/                     # 28 автоматизированных тестов (API, пресеты, математика Normal/UV, библиотека)
├── docs/images/               # Скриншоты студии и макро-сравнения примеров для документации
├── start_studio.bat           # Запуск студии с изоляцией временных файлов (поддерживает --no-browser, --detached)
├── stop_studio.bat            # Штатная остановка Uvicorn, GPU-воркера и освобождение 100% VRAM
├── start_ui.bat / start_ui.ps1
├── requirements-studio.txt    # Зависимости Studio поверх Kandinsky3D/requirements.txt
├── studio_settings.example.json
├── README_STUDIO.md           # Краткое операционное руководство
├── README_AGENTS.md           # Справочник HTTP API для AI-агентов и скриптов
├── AGENTS.md / CLAUDE.md      # Корневые правила проекта и роутер скиллов
├── knowledge_base/            # База знаний (INDEX.md, 00_Knowledge_Base_Guide_RU.pdf, 5 скиллов, _build_pdfs.mjs)
├── search_project_memory.bat  # Быстрый поиск по локальной памяти проекта (Funes-Pro, offline CPU)
└── KANDINSKY3D_AUDIT.md       # Отчёт полного R2-аудита пакета kandinsky3d==0.1.1
```

---

## Быстрый старт и установка (Windows x64 + CUDA 12.8)

### 1. Клонирование с апстрим-субмодулем

```powershell
git clone --recursive https://github.com/BenderBlender/Kandinsky-3D-PBR-Studio.git
cd Kandinsky-3D-PBR-Studio
```
*(Если репозиторий уже клонирован без `--recursive`: выполните `git submodule update --init --recursive`.)*

### 2. Виртуальное окружение, CUDA-ядра и Blender 4.1.1

Откройте **x64 Native Tools Command Prompt for VS 2022** (для сборки C++/CUDA-расширений `FlexGEMM` и `kandinsky3d-ops`) и выполните:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r Kandinsky3D\requirements.txt
python -m pip install -r requirements-studio.txt
cd Kandinsky3D
python build_extensions.py
python benchmark_attention.py --save
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\download_blender.ps1
cd ..
```

### 3. Веса моделей

Необходимы следующие веса (удобно скачиваются прямо из интерфейса во вкладке **«⚙ Система & Модели»** или через `hf auth login`):

1. **`ai-forever/Kandinsky3D-geo`** (`13.67 GiB`, открытый) — генерация Coarse + Detail геометрии.
2. **`ai-forever/Kandinsky3D-tex`** (`25.24 GiB`, открытый) — CogView4 PBR-текстурирование.
3. **`facebook/dinov3-vith16plus-pretrain-lvd1689m`** (`~3.2 GiB`, *gated: manual* — обязателен для геометрии).
4. **`briaai/RMBG-2.0`** (`~0.9 GiB`, *gated: auto* — опционально для удаления фона у RGB-картинок).

При желании скопируйте шаблон `studio_settings.example.json` в `studio_settings.json` и укажите локальные пути к весам и Blender.

### 4. Запуск и остановка

```bat
start_studio.bat
```
После старта автоматически откроется **`http://127.0.0.1:7868`**.  
Для штатного завершения и 100% очистки видеопамяти:
```bat
stop_studio.bat
```

---

## Проверка и автотесты

Все 54 тест-метода из [`tests/`](tests/) изолированы в `.tmp/` (часть тестов требует CUDA и локальных весов `~10.5 GB` для `UltraTex`):

- [`tests/test_cumesh_trellis3.py`](tests/test_cumesh_trellis3.py) — 10 тестов `TRELLIS.3 CuMesh` (BVH, сохранность вырожд. граней при UV, тонкие стенки, V-flip `Unbake GN/PCG`, ремонт дыр / `DC`, `CFG Rescale`, API `/api/mesh/postprocess` и `/api/tex/unbake_relief`, MCP `11` инструментов, пресеты `Original` vs `CuMesh`).
- [`tests/test_supertex_and_ultratex.py`](tests/test_supertex_and_ultratex.py) — 12 тестов для Dual-Engine v4.0 (`4x-UltraSharp`, SH9 de-lit, PBR-регуляризатор, TexVerse G-buffer, 4K AO/Cavity + `occlusionTexture`, VRAM-мьютекс, FP8/RoPE/SLA, `/api/ultratex/run`).
- [`tests/test_highpoly_pbr.py`](tests/test_highpoly_pbr.py) — тест субмиллиметровых барицентриков (`L = 0.0005`), адаптивного `cKDTree`-переноса UV на крупных треугольниках, проверки знака тангентов Lengyel (`+1`/`-1`) на зеркальных UV-островах и e2e прогон запекания Normal Map + переноса UV.
- [`tests/test_api_and_presets.py`](tests/test_api_and_presets.py) — e2e тесты FastAPI-эндпоинтов (`/api/bootstrap`, `/api/presets`, `/api/capabilities`, `/api/geo/run`, `/api/tex/run`, `rebake_def`, `rediffuse_tex`, загрузка 3D-превью).
- [`tests/test_library_unified.py`](tests/test_library_unified.py) — проверка Union-Find группировки моделей, слотов и безопасного удаления версий.
- [`tests/test_challenger_probes.py`](tests/test_challenger_probes.py) — математическая точность `_unrotate_mesh` (`< 1e-6`), конкурентные гонки записи `metadata.json`, path-traversal защита, фолбэк `Blender SmartUV`, 3D-лечение окклюдированных компонент, валидный Python в repro-сниппетах и edge-кейсы.

```powershell
$env:TEMP = "$PWD\.tmp"; $env:TMP = "$PWD\.tmp"; $env:TMPDIR = "$PWD\.tmp"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Благодарности и лицензия

- Оригинальный движок, веса и CUDA-расширения: **[ai-forever/Kandinsky3D](https://github.com/ai-forever/Kandinsky3D)** (Apache License 2.0, см. `Kandinsky3D/LICENSE` и `Kandinsky3D/THIRD_PARTY_NOTICES.md`).
- Надстройка **Kandinsky3D Studio** (`ui/`, `tests/`, скрипты, документация) распространяется на условиях совместимой лицензии Apache 2.0.
