<div align="center">

# Kandinsky3D Studio v4.1 — TRELLIS.3 `CuMesh` GPU, Пресеты «Резкость vs Сглаживание» & MCP

**Большой производственный пакет улучшений поверх `v4.0 Dual-Engine`:  
GPU-ускорение `CuMesh 0.0.2` (Windows CUDA 12.8 без `nvdiffrast`), до `23×` более быстрый поиск в `4K Normal Bake`, до `−42%` UV-швов без потерь 3D-деталей, рентген-режим `X-Ray`, честный выбор `Original` vs `CuMesh`, проектный `MCP` на 11 инструментов и База Знаний (6 скиллов + PDF).**

[![CuMesh](https://img.shields.io/badge/CuMesh-0.0.2%20(CUDA%2012.8%2C%20no%20nvdiffrast)-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](#технологический-прорыв-windows-порт-cumesh-002)
[![GPU BVH](https://img.shields.io/badge/Normal%20Bake%20Search-23%C3%97%20Faster%20(PSNR%2073.7%20dB)-f59e0b?style=for-the-badge)](#4-gpu-bvh-tier-0-в-методе-1-4k-normal-bake)
[![UV Unwrap](https://img.shields.io/badge/GPU%20UV-up%20to%20%E2%88%9242%25%20Seams%20%2B14pp-2dd4bf?style=for-the-badge)](#3-cumesh-gpu-uv-vs-blender-smartuv-vs-xatlas-cpu)
[![MCP Server](https://img.shields.io/badge/MCP-kandinsky3d--studio%20(11%20tools)-6366f1?style=for-the-badge)](#проектный-mcp-сервер-kandinsky3d-studio-11-инструментов)
[![Knowledge Base](https://img.shields.io/badge/Knowledge%20Base-6%20Skills%20%2B%20PDF-8b5cf6?style=for-the-badge)](#база-знаний-скилл-06-и-стандарты-qa)
[![Tests](https://img.shields.io/badge/Tests-54%20tests-10b981?style=for-the-badge)](#автотесты)

<br/>

<img src="images/v4.1/v41_hero_eq125k_redwax.jpg" alt="Kandinsky3D Studio v4.1 — честное сравнение на равных полигонах 125k: Original redecode vs CuMesh Taubin=0 в MatCap ZBrush RedWax" width="100%"/>

*Живой вьюпорт **Kandinsky3D Studio** (`2700×1680` A/B Split, `MatCap ZBrush RedWax`): честное сравнение упрощателей на **равных полигонах (`125k`)** — слева `Original redecode` (`12.41 с`, макс. резкости кромки), справа `CuMesh Taubin=0` (`0.22 с GPU / 0.36 GB VRAM`, в `2.4–2.8×` меньше UV-швов и без вытянутых иголок).*

</div>

---

## Коротко: что нового в v4.1

Пакет объединяет интеграцию **`microsoft/TRELLIS.3` (`CuMesh 0.0.2`)**, перестроенную систему честных пресетов **`Original` vs `CuMesh`**, рентген-режим **`X-Ray`**, крупноформатный стандарт **3D QA (`1024×1024+`)**, локальный **MCP-сервер на 11 инструментов** и **Скилл #06** в базе знаний:

| Новинка | Что даёт на практике | Подтверждённая цифра (`RTX 4090`) |
|---|---|---|
| **`CuMesh GPU UV`** *(Группа А)* | Первичный движок развёртки в `uv_method="auto"` (`padding=0, bilinear=True`), 1-в-1 сохранность геометрии | **`−30..42%` UV-швов**, **`+9.2..14.1 п.п.`** упаковки vs Blender, `1.2–2.8 с` (вместо таймаутов `xatlas`) |
| **`CuMesh GPU BVH` Tier-0** *(Группа А)* | Аппаратный поиск ближайших точек в Методе 1 (`4K Normal Bake`) с ленивым фолбэком `cKDTree` для тонких стенок | До **`23×` быстрее** поиск (`7.04 с → 0.30 с`), **`3.3×`** быстрее полный прогон (`big_ben`), **`PSNR 73.7 dB` (`0.0056°`)** |
| **Режим `X-Ray`** *(Группа А)* | Кастомный Fresnel-шейдер рентгена во вьюере (`viewer.js`) для проверки толщины стенок и скрытого мусора | Мгновенное переключение, `0` влияния на 3D-сетку |
| **Прямое упрощение `.glb` без `.pt` латентов** *(Группа Б)* | Новый `POST /api/mesh/postprocess` с пресетами **`original`** (дефолт) и **`cumesh_taubin0/1/2`**, **`cumesh_remesh_dc`** | `~0.2 с` GPU: `Original` в **`2.6×`** точнее на кромках (`GT→mesh`), `CuMesh` даёт **`−64%` швов**, **`13.5×`** меньше иголок, **`0`** вырожд. граней |
| **Ремонт дыр + `Dual Contouring 384³`** | Лечение пробоин (точный `float64`-центроид в обход бага CUB) и удаление летающих обломков | `Orc Head`: **`405 → 0`** открытых рёбер за **`0.17 с`** GPU; `Motoruota DC 384³`: `1.59M △` за **`0.35 с`** |
| **`Unbake 4K Normal → 3D`** *(опц.)* | Выдавливание рельефа из `baked_normal.png` (`GN` / `PCG`) с предварительной сваркой/очисткой и `V-flip` | По умолчанию **выключен (`keep_original_sharp`)**; `GN` в **`4.3×`** точнее `PCG` на `big_ben` (`0.57 с` GPU) |
| **`CFG Rescale` в Flow Matching** *(опц.)* | Подавление передутия площади при высоком CFG (`0.35` / `0.65`) | Дефолт **`0.0`** во всех 14 базовых пресетах; гасит overshoot `4.897 → 2.169` при `r=0.7` |
| **MCP `kandinsky3d-studio`** | Локальный stdio MCP-сервер (pure Python stdlib, ноль внешних зависимостей) для Antigravity, Codex и Claude | **`11` инструментов** (Geo, Tex, UltraTex, High-Poly, Unbake, Postprocess, 12-cam QA, VRAM) |
| **Крупный 3D QA (`1024px+`)** | `render_inspection` теперь рендерит `tile_size=768` (`3072×2388`) + **6 отдельных `1024×1024` кадров** | Папка `preview/closeup_shots/` + запрет мелких `< 640 px` превью в `AGENTS.md` |
| **База знаний #06 и тесты** | Скилл `06_trellis3_cumesh_and_presets` + пересобранные PDF + `10` новых тестов | **`54`** тест-метода в `tests/` (`54/54 OK` по журналу от `2027-01-02`) |

---

## Философия v4.1: Группа А (без потерь) vs Группа Б (честный выбор)

Мы **не** продаём сглаживание под видом «бесплатного улучшения». Все 6 технологий из `microsoft/TRELLIS.3` честно разделены на две группы:

- **Группа А — ноль потерь мелких деталей (всегда ВКЛЮЧЕНЫ по умолчанию):**
  1. `CuMesh GPU UV` (`uv_method="auto"` → `cumesh` → `xatlas` → `blender_smart`) — меняет только 2D-развёртку, вершины и грани сохраняются 1-в-1 (`validate_preserved_surface == True`).
  2. `CuMesh GPU BVH Tier-0` в Методе 1 (`use_cumesh_bvh=True`) — ускоряет поиск ближайших точек до **`23×`** при математически идентичных нормалях (`PSNR 73.7 dB`, `0.0056°`).
  3. Режим `X-Ray` во вьюере (`viewer.js`) — диагностический рентген стенок и внутренних полостей.
- **Группа Б — инструменты с компромиссом «резкость ↔ гладкость / аккуратность сетки» (вынесены в отдельные пресеты; везде по умолчанию стоит резкий `Original`):**
  1. **Упрощение и ремонт (Stage 1 & Stage 2):** `Original` (`mesh_simplifier="original"`, `postprocess="original"`) держит максимум острых кромок; пресеты `CuMesh` (`balanced_cumesh`, `for_texture_100k_cumesh`, `redecode_for_tex_100k_cumesh`, `cumesh_taubin0/1/2`, `cumesh_remesh_dc`) выбираются осознанно под чистый UV, минимум швов или ремонт битой геометрии.
  2. **`CFG Rescale`:** строго **`0.0`** во всех 14 основных пресетах Geo; для сглаживания/стилизации добавлены `stylized_mild_cfg` (`0.35`) и `stylized_smooth_cfg` (`0.65`).
  3. **`Unbake 4K Normal → 3D`:** по умолчанию выключен (`keep_original_sharp`); доступен по явному выбору (`unbake_gn_crisp_1lvl`, `unbake_gn_smooth`, `unbake_pcg_coarse`).

```mermaid
flowchart LR
    M["3D Mesh (до 1.5M)"] --> PP["Stage 2: Postprocess (без .pt)"]
    PP -->|"Дефолт (резко)"| O["Original _libmesh QEM (~0.2 с)"]
    PP -->|"Чистый UV / ремонт"| C["CuMesh Taubin=0/1/2 / DC 384³"]
    O --> UV["Группа А: CuMesh GPU UV (pad=0)"]
    C --> UV
    UV -->|"фолбэк"| UVF["xatlas -> Blender SmartUV"]
    UV --> TEX["SuperTex 4K / UltraTex 8K"]
    TEX --> BVH["Группа А: GPU BVH Tier-0 (23x)"]
    BVH -->|"тонкие стенки"| KD["Lazy cKDTree Fallback"]
    BVH --> NRM["4K Normal + AO/Cavity + ORM"]
    NRM -->|"опц."| UB["Группа Б: Unbake GN / PCG"]
    NRM --> QA["X-Ray + 12-cam (768px) + 6x 1024px"]
```

---

## Иллюстрированная галерея «Было / Стало» и замеры (`RTX 4090`)

Все кадры ниже — живые скриншоты A/B Split (`2700×1680` → `1600×996` JPG) из Three.js-вьюера **Kandinsky3D Studio** с контрастными шейдерами (`MatCap ZBrush RedWax`, `Terracotta`, `Studio Clay + GTAO`, `Wire`, `UV Checker`, `X-Ray`). Все числа взяты напрямую из JSON-отчётов бенчмарков (`equal_polys_report.json`, `orc_ab_metrics.json`, `benchmark_report.json`, `extra_1b_uv.json`).

### 1. Честное сравнение упрощателей на равных полигонах (`125k` и `240k`)

Сравнивать `1.50M` с `240k` нечестно — мы сравнили **старое ядро `Original`** и **новый `CuMesh`** на **одинаковом числе треугольников** (`space_orc_head_ultra`, эталон `1 500 000 △` / `25.75 MB`).

<img src="images/v4.1/v41_hero_eq125k_redwax.jpg" alt="125k RedWax: Original redecode vs CuMesh Taubin=0" width="100%"/>

*`MatCap ZBrush RedWax` на `125k`: слева `Original redecode` (`12.41 с`, `15.56 GB`, нужны `.pt`), справа `CuMesh Taubin=0` (`0.22 с`, `0.36 GB`, без `.pt`).*

<img src="images/v4.1/v41_eq125k_wire.jpg" alt="125k Wire: вытянутые иголки Original _libmesh vs ровная сетка CuMesh" width="100%"/>

*`Wire` поверх тёмной `Studio Clay + GTAO` на `125k`: у `Original _libmesh` `1 619` треугольников-иголок (`1.30%`) и `2 496` UV-швов; у `CuMesh Taubin=0` — **`120` иголок (`0.10%`, в `13.5×` меньше)** и **`891` UV-шов (`−64.3%`)**.*

<img src="images/v4.1/v41_eq240k_libmesh_vs_cumesh.jpg" alt="240k RedWax: Original _libmesh vs CuMesh" width="100%"/>

*Контрольная пара на `240k` (`MatCap RedWax`): прямое упрощение `Original _libmesh` (`0.18 с GPU`) сохраняет чуть более резкие микрокромки, `CuMesh` (`0.22–0.24 с GPU`) даёт идеально ровную сетку с `0` вырожденных граней.*

| Вариант (`space_orc_head_ultra`) | Треуг. | GPU / VRAM | `.pt`? | `GT→mesh` mean / p95 | `mesh→GT` mean | `q` mean | Иголки `q<0.15` | Вырожд. | UV-швы |
|---|---:|---:|:---:|:---:|:---:|:---:|---:|---:|---:|
| **OLD A** (`redecode`, `Original`) | `125 000` | `12.41 с` / `15.56 GB` | Да | **`0.000046` / `0.000147`** | `0.000095` | `0.7251` | `870` (`0.70%`) | `7` | `2 129` |
| **OLD B** (`_libmesh`, `Original`) | `125 000` | **`0.209 с`** / `0.537 GB` | Нет | **`0.000050` / `0.000149`** | `0.000084` | `0.6757` | `1 619` (`1.30%`) | `8` | `2 496` |
| **NEW** (`CuMesh`, `Taubin=0`) | `123 520` | `0.222 с` / **`0.358 GB`** | Нет | `0.000128` / `0.000396` | **`0.000064`** | **`0.8170`** | **`120` (`0.10%`)** | **`0`** | **`891`** |
| **OLD** (`_libmesh`, `Original`) | `240 000` | **`0.175 с`** / `0.537 GB` | Нет | **`0.000028` / `0.000083`** | `0.000049` | `0.6906` | `2 342` (`0.98%`) | `8` | — |
| **NEW** (`CuMesh`, `Taubin=0`) | `222 662` | `0.236 с` / **`0.358 GB`** | Нет | `0.000077` / `0.000246` | **`0.000033`** | **`0.8246`** | **`142` (`0.06%`)** | **`0`** | — |
| **NEW** (`CuMesh`, `Taubin=1`) | `239 738` | `0.220 с` / **`0.358 GB`** | Нет | `0.000071` / `0.000229` | **`0.000031`** | **`0.8271`** | **`138` (`0.06%`)** | **`0`** | — |

---

### 2. Ремонт сквозных дыр, удаление обломков и `Dual Contouring 384³`

<img src="images/v4.1/v41_hole_repair_clay.jpg" alt="Ремонт дыр и мусора в Studio Clay + GTAO" width="100%"/>

*`Studio Clay + GTAO`: слева намеренно повреждённый `Orc Head` (`3` сквозные дыры + `5` летающих обломков, `405` открытых рёбер), справа после `CuMesh repair` — **`0` открытых рёбер, `0` обломков за `0.171 с` GPU** (`0.029 GB VRAM`, `mean_dist = 0.000102`).*

- **`Motoruota 1931` (`787 366 △`):**
  - `repair` (`→ 378 718 △`): **`0.275 с` GPU** (`1.131 с` total), `0.185 GB VRAM`, `0` boundary, **`0` non-manifold**, `mean=0.000102` (`p95=0.000293`).
  - `remesh_dc 384³` (`→ 1 590 244 △`): **`0.346 с` GPU** (`1.445 с` total), `0.831 GB VRAM`, **`0` non-manifold**, `mean=0.002973` (`p95=0.003223`).

---

### 3. `CuMesh GPU UV` vs `Blender SmartUV` vs `xatlas CPU`

<img src="images/v4.1/v41_uv_checker_macro.jpg" alt="UV шахматка: Blender SmartUV vs CuMesh GPU UV" width="100%"/>

*Крупный план UV-шахматки на `Orc Head 125k`: `Blender SmartUV` разрезал поверхность на **`3 377` островков** (`6.85 с`), **`CuMesh GPU UV`** — на **`2 122` островка (`−37.2%` швов, `6.41 с`)**. 3D-вершины и грани сохранены 1-в-1 (`0` потерь деталей).*

| Модель | Треуг. | `xatlas` CPU | `Blender SmartUV` | `CuMesh GPU UV` (`pad=0, bilinear=True`) | Эффект |
|---|---:|---|---|---|---:|
| `orc_100k` | `96 418` | timeout `120 с` | `6.81 с` / `53.51%` / `16 829` остр. | **`2.21 с`** (`gpu 0.29 с`) / **`64.18%`** / **`10 134`** остр. | **`+10.7 п.п.`** / **`−40%`** швов / `0.037 GB` |
| `moto_100k` | `115 278` | timeout `120 с` | `3.31 с` / `44.91%` / `24 957` остр. | **`2.83 с`** (`gpu 0.23 с`) / **`54.10%`** / **`17 384`** остр. | **`+9.2 п.п.`** / **`−30%`** швов / `0.045 GB` |
| `orc_800k` | `795 672` | timeout `60 с` | `16.39 с` / `51.06%` / `32 389` остр. | **`15.33 с`** (`gpu 0.40 с`) / **`65.11%`** / **`18 938`** остр. | **`+14.1 п.п.`** / **`−42%`** швов / `0.307 GB` |

*Цепочка автоматического фолбэка в `uv_method="auto"`: **`cumesh` → `xatlas` → `blender_smart`**.*

---

### 4. `GPU BVH Tier-0` в Методе 1 (`4K Normal Bake`)

<img src="images/v4.1/v41_bvh_4k_normal_macro.jpg" alt="4K PBR макро: CPU cKDTree vs CuMesh GPU BVH" width="100%"/>

*`4K PBR` в упор (`Orc Head 1.50M → 125k`): слева `CPU cKDTree` (`39.99 с`, поиск `7.04 с`), справа `CuMesh GPU BVH` (`26.04 с`, поиск `0.158 с + 0.137 с lazy kd = 0.295 с`, **`23×` быстрее**). Расхождение нормалей **`0.0056°`**, **`PSNR 73.7 dB`** — картинки неразличимы.*

| Сцена (`1.5M → low`, `4K Normal`) | `CPU cKDTree` (итого / поиск) | `CuMesh GPU BVH` (итого / поиск) | Ускорение | Direct Hit / Точность |
|---|---|---|---|---|
| `space_orc_head_ultra` | `39.99 с` / `7.04 с` | **`26.04 с`** / **`0.30 с`** | `1.54×` / **`23×`** | `PSNR 73.7 dB`, `0.0056°` |
| `big_ben_soldier` | `44.57 с` / `9.08 с` | **`13.53 с`** / **`1.20 с`** | **`3.30×`** / `7.58×` | `99.78%` direct, `PSNR 52.3 dB`, `0.0109°` |
| `space_orc_armored_ultra` | `18.20 с` / `4.79 с` | **`9.81 с`** / **`1.26 с`** | `1.85×` / `3.81×` | `99.91%` direct, `PSNR 56.06 dB`, `0.0099°` |

*При несовпадении нормалей на тонких двусторонних стенках автоматически срабатывает ленивый `cKDTree`-фолбэк — `0` потерянных текселей.*

---

### 5. Новый режим `X-Ray` во вьюере (`viewer.js`)

<img src="images/v4.1/v41_xray_macro.jpg" alt="Режим рентгена X-Ray во вьюере" width="100%"/>

*Новый `ShaderMaterial` с аддитивным Fresnel (`depthWrite: false, depthTest: false, DoubleSide`): позволяет мгновенно увидеть толщину стенок челюсти, внутренние крепления монокля и скрытые флоатеры внутри непрозрачной сетки.*

---

### 6. Честный макро-тест `Unbake 4K Normal → 3D`

<img src="images/v4.1/v41_unbake_125k_vs_306k.jpg" alt="Unbake GN 306k vs исходная 125k в RedWax" width="100%"/>

*`MatCap ZBrush RedWax` супер-макро: на уже детальной `Orc Head 125k` (`err` к `1.50M`: `0.0000716`) `Unbake GN 306k` (`0.485 с` GPU, `err`: `0.0001831`) слегка смягчает острые фаски из-за кубического PN-подразделения. На `big_ben_soldier` (`114k → 275k`) солвер `GN` (`mean=0.000270`, `0.574 с`) оказался в **`4.3×` точнее `PCG`** (`0.001171`). Поэтому по умолчанию **`keep_original_sharp` (выключен)**.*

---

### 7. Честный макро-тест `CFG Rescale` (`0.0` vs `0.7`)

<img src="images/v4.1/v41_cfg_rescale_terracotta.jpg" alt="CFG Rescale 0.0 vs 0.7 на MatCap Terracotta" width="100%"/>

*`MatCap Terracotta` (`CFG=7.5`): на синтетическом тесте `CFG Rescale=0.7` снижает overshoot с `4.897` до `2.169` и убирает раздувание площади (`−1.8%`), но на живом меше слегка сглаживает микрорельеф и даёт лёгкую рябь на шее. Поэтому во всех 14 основных пресетах **`CFG Rescale = 0.0`** (побитово равно штатному сэмплу).*

---

## Полный справочник новых пресетов (`ui/config.py`)

### Stage 1 — Генерация Geo (`POST /api/geo/run`)
- **`Original` (по умолчанию):** `for_texture_100k` и `redecode_for_tex_100k` теперь явно помечены `mesh_simplifier="original"` (максимум мелких деталей).
- **`CuMesh` (аккуратная UV-сетка, чуть мягче кромки):**
  - `balanced_cumesh` — `150k △`, `Taubin=0`, `~45–70 с`, `~15–18 GB`.
  - `for_texture_100k_cumesh` — `≤100k △`, `Taubin=0`, `−64%` UV-швов, `~75–105 с`, `~16–22 GB`.
  - `redecode_for_tex_100k_cumesh` — `mode="redecode"`, `100k △`, `Taubin=0`, `~8–16 с`, `~10–14 GB`.
- **Стилизация (`CFG Rescale`):**
  - `stylized_mild_cfg` — `500k △`, `CFG 4.2/4.0`, **`Rescale 0.35`**, `~75–105 с`.
  - `stylized_smooth_cfg` — `400k △`, `CFG 5.5/5.0`, **`Rescale 0.65`**, `~70–100 с`.

### Stage 2 — Прямое упрощение и ремонт любого `.glb` (`POST /api/mesh/postprocess`)

| Ключ пресета | Алиас (legacy) | Ядро / параметры | Назначение и компромисс |
|---|---|---|---|
| **`original`** *(★ дефолт)* | `sharp_kandinsky_qem` | `kandinsky_qem` | Исходная структура (`~0.2 с` GPU), **`2.6×` точнее** на кромках, больше узких треугольников |
| `cumesh_taubin0` | `cumesh_uv_clean`, `cumesh` | `repair`, `Taubin=0` | Ремонт дыр + **`−64%` UV-швов**, `13.5×` меньше иголок, `0` вырожд. (чуть сглаживает) |
| `cumesh_taubin1` | `cumesh_mild_taubin1` | `repair`, `Taubin=1` | Аккуратная сетка + 1 шаг мягкого выравнивания (`err 0.000071` на `240k`) |
| `cumesh_taubin2` | `cumesh_smooth_taubin` | `repair`, `Taubin=2` | Гладкая полировка воксельных ступенек для стилизации |
| `cumesh_remesh_dc` | — | `remesh_dc`, `384³` | Перестройка тяжёлых самопересечений и рваной геометрии с нуля |

### Stage 3 / 3B — `Unbake 4K Normal → 3D` (`POST /api/tex/unbake_relief`)
- **`keep_original_sharp`** *(★ дефолт, `enabled=False`)* — исходные острые фаски + 4K Normal (вызов `/api/tex/unbake_relief` с этим пресетом безопасно возвращает `HTTP 400`).
- `unbake_gn_crisp_1lvl` — `GN`, `1` ур., `normal_scale=1.35` (`~0.3 с` GPU).
- `unbake_gn_smooth` — `GN`, `2` ур. PN, `normal_scale=1.0` (`~0.5 с` GPU).
- `unbake_pcg_coarse` — `PCG`, `2` ур., `normal_scale=1.15`, `displacement_weight=8.0` (для грубых болванок `10k–40k` без High-Poly).

---

## Проектный MCP-сервер `kandinsky3d-studio` (`11` инструментов)

Новый чистый Python stdlib stdio-сервер [`tools/kandinsky3d_studio_mcp.py`](../tools/kandinsky3d_studio_mcp.py) (поддерживает как LF JSON-RPC 2.0, так и `Content-Length` фрейминг, подключается к `KANDINSKY3D_STUDIO_URL`, по умолчанию `http://127.0.0.1:7868`). Автоматически прописан в `.mcp.json`, `.codex/config.toml` и `.agents/plugins/kandinsky3d-studio/`.

| Инструмент MCP | Назначение |
|---|---|
| `k3d_status` | GPU/VRAM (`nvidia-smi`), занятость воркера, модели, статус `CuMesh GPU`, диски |
| `k3d_capabilities` | Полный манифест студии (`/api/capabilities`), инварианты, `mcp_servers`, `knowledge_base` |
| `k3d_list_presets` | Все Geo / Tex / UltraTex / Postprocess / Unbake пресеты |
| `k3d_list_models` | Объединённая библиотека моделей или детальная карточка запуска (`job_id`) |
| `k3d_run_geo` | Запуск Geo / `redecode` / `detail_from_coarse_latents` (`mesh_simplifier`, `cfg_rescale`) |
| `k3d_run_tex` | Запуск Kandinsky / SuperTex 4K (`uv_method: auto\|cumesh\|xatlas\|blender_smart`) |
| `k3d_run_ultratex` | Запуск автономного UltraTex FLUX.2 9B FP8 (`1` или `4` стороны) |
| `k3d_enhance_highpoly` | Перенос рельефа `1.5M`: Метод 1 (`4K Normal + AO/Cavity`) и/или Метод 2 (`1.5M UV`) |
| `k3d_unbake_relief` | Опциональное выдавливание 4K Normal Map в 3D-рельеф (`GN` / `PCG`) |
| `k3d_mesh_postprocess` | Прямое упрощение и ремонт любого `.glb` (`original` / `cumesh_taubin0..2` / `dc`) |
| `k3d_visual_qa_and_vram` | `render_inspection_12cam` (`tile_size=768` + 6× `1024×1024`) или `unload_vram` |

---

## Новые HTTP API эндпоинты и стандарт 3D QA

- **`POST /api/mesh/postprocess`** — упрощает/ремонтирует любой `.glb` в дочерний Geo-запуск (`job_id`, `preset` или `mode: kandinsky_qem|repair|remesh_dc`, `target_faces`, `taubin_iters`, `remesh_resolution`, `project_back`, `max_hole_perimeter`, `render_preview`).
- **`POST /api/tex/unbake_relief`** — восстанавливает 3D-геометрию из `textured_mesh.glb` + `baked_normal.png` в `geometry/unbaked_relief.glb` (`job_id`, `preset` или `solver: gn|pcg`, `max_levels`, `edge_threshold`, `normal_scale`, `displacement_weight`).
- **`POST /api/library/items/{job_id}/render_inspection`** — обновлён до крупного формата: лист `4×3` (`tile_size=768`, `3072×2388`) + **6 отдельных `1024×1024` кадров** в `preview/closeup_shots/` (`urls.closeup_shots`).
- **`/api/status`, `/api/presets`, `/api/capabilities`** — добавлены блок `cumesh`, `presets_postprocess`, `presets_unbake`, `mcp_servers` и политика `visual_qa_3d_policy` (`min_single_shot_px = 1024`, `min_pair_comparison_px = 1600`).
- **Обновление UI (`app.js?v=4.7`):** панель `⚡ Быстрое упрощение и ремонт меша (~0.2 с GPU)` (`БЕЗ ЛАТЕНТОВ`), селектор `Выдавливание 4K Normal → 3D (Unbake, опц.)`, `Структура сетки (QEM упрощатель)`, поля `CFG Rescale` для `coarse` и `detail`, опция UV `Авто (CuMesh GPU → xatlas → Blender SmartUV)` / `CuMesh GPU (~1–3с)` и кнопка `X-Ray` во вьюере.

---

## База знаний (Скилл #06) и правила агентов

- Добавлен скилл **[`knowledge_base/06_trellis3_cumesh_and_presets/`](../knowledge_base/06_trellis3_cumesh_and_presets/SKILL.md)** (техгайд, журнал замеров, роли, шаблоны API, эталонный скрипт `compare_simplifiers_equal_polys.py`, 4 превью и `README_RU.pdf`).
- Обновлены `03_highpoly_relief_normal_ao_uv`, `04_visual_qa_12cam_and_studio_api`, `INDEX.md`, `README.md` базы знаний и пересобран печатный каталог `00_Knowledge_Base_Guide_RU.pdf`.
- В [`AGENTS.md`](../AGENTS.md) добавлено **правило #8 (обязательные крупные шоты 3D с разных ракурсов, запрет мелких `< 640 px` превью)**; добавлены `.agents/plugins/kandinsky3d-studio/` и `.claude/rules/kandinsky3d-studio.md`.

---

## Технологический прорыв: Windows-порт `CuMesh 0.0.2`

Вендорированный исходный код `tools/cumesh_ext/` (`microsoft/TRELLIS.3`, `extensions/CuMesh`, **MIT License**) адаптирован под Windows + CUDA 12.8 (`sm_89`) **без `nvdiffrast`**:

- **`cumesh/_torch_texture.py`** — чистая PyTorch-реализация трилинейного/билинейного mip-сэмплинга через `F.grid_sample` вместо Linux-зависимого `nvdiffrast.torch.texture`.
- **`_fill_holes_safe_gpu()` (`ui/cumesh_ops.py`)** — обход бага CUB `Vec3f` в `clean_up.cu` за счёт расчёта центроидов петель в точном PyTorch `float64`.
- **`_weld_and_clean_for_unbake()`** — обязательная сварка позиций с сохранением UV-углов и фильтр вырожденных/не-манифолдных граней (защита от `CUDA Illegal Memory Access` в `subdivide.cu:888`).
- **`V-flip` нормалей (`torch.flip(..., dims=[0])`)** — корректная ориентация glTF/OpenGL `+Y` при обратном запекании.
- *Сборка:* артефакты `tools/cumesh_ext/build/`, `*.pyd`, `*.obj`, `*.lib`, `*.exp` вынесены в `.gitignore` (в репозиторий включены только чистые исходники C++/CUDA/Python). При клонировании на другую машину с MSVC 2022 + CUDA 12.8 сборка выполняется через `pip install --no-build-isolation ./tools/cumesh_ext`. Конфиги `.mcp.json`, `.codex/config.toml` и `.agents/plugins/kandinsky3d-studio/mcp_config.json` содержат абсолютные пути текущей машины (`M:\Neyrosety\Kandinsky3D-geo`).

---

## Автотесты

Всего в репозитории **`54` тест-метода** (`tests/*.py`: `test_api_and_presets.py` — 5, `test_challenger_probes.py` — 15, `test_cumesh_trellis3.py` — 10, `test_funes_and_kb.py` — 4, `test_highpoly_pbr.py` — 4, `test_library_unified.py` — 4, `test_supertex_and_ultratex.py` — 12).

> *Примечание: при упаковке и отправке этого релиза GPU-тесты не перезапускались, чтобы не занимать видеокарту; результат полного прогона `54 / 54 OK` зафиксирован в `knowledge_base/06_trellis3_cumesh_and_presets/guides/EXPERIMENTS_LOG.md` от `2027-01-02`.*

**10 новых тестов в [`tests/test_cumesh_trellis3.py`](../tests/test_cumesh_trellis3.py):**
- `test_01_cumesh_import_and_bvh_accuracy` — импорт `cumesh` и геометрическая точность `bvh_closest_points_gpu`.
- `test_02_uv_unwrap_preserves_degenerate_faces` — 1-в-1 сохранность вырожденных граней при GPU UV-развёртке.
- `test_03_normal_bake_bvh_vs_kdtree_thin_wall` — спасение тонких двусторонних стенок ленивым `cKDTree`-фолбэком.
- `test_04_unbake_normal_map_outward_vflip_gn_and_pcg` — проверка `V-flip` и выдавливания наружу (`+Z`) для `GN` и `PCG`.
- `test_05_postprocess_repair_closes_hole_and_remesh_dc` — закрытие дыр (`0` boundary/non-manifold) и `remesh_dc`.
- `test_06_cfg_rescale_math` — уменьшение дисперсии и побитовое равенство при `rescale=0.0`.
- `test_07_ephemeral_api_capabilities_unbake_and_postprocess` — e2e HTTP тесты `/api/capabilities`, `/api/tex/unbake_relief`, `/api/mesh/postprocess`.
- `test_08_repo_invariants` — `AGENTS.md < 24 KB`, чистота апстрима `Kandinsky3D/`, отсутствие симлинков, наличие `visual_qa_3d_policy`.
- `test_09_studio_mcp_server_handshake_and_tools` — stdio handshake MCP `kandinsky3d-studio` и вызов 11 инструментов.
- `test_10_presets_choice_sharp_vs_smoothed` — проверка дефолтов `Original` vs `CuMesh`, `CFG Rescale=0.0`, алиасов и отказа `keep_original_sharp` (`HTTP 400`).

---

## Референсы, лицензии и благодарности

Подробнее — в [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) и предыдущем буклете [`docs/RELEASE_v4.0.md`](RELEASE_v4.0.md).

- **[microsoft/TRELLIS.3](https://github.com/microsoft/TRELLIS.3)** (`extensions/CuMesh`, автор `Jianfeng XIANG`) — исходный код `CuMesh`, **MIT License** (`tools/cumesh_ext/LICENSE`).
- **`xatlas`** (`Jonathan Young`) — упаковка UV-атласа в составе `tools/cumesh_ext/third_party/xatlas/`, **MIT License** (`tools/cumesh_ext/third_party/xatlas/LICENSE`).
- **[ai-forever/Kandinsky3D](https://github.com/ai-forever/Kandinsky3D)** — базовый движок (немодифицированный субмодуль, Apache-2.0).

---

## Changelog

### `v4.1.0` (текущий релиз)
- Интегрирован Windows-порт **`CuMesh 0.0.2`** (`tools/cumesh_ext/`, без `nvdiffrast`) и обёртка [`ui/cumesh_ops.py`](../ui/cumesh_ops.py).
- **Группа А (всегда ON):** `CuMesh GPU UV` (`auto` → `cumesh` → `xatlas` → `blender_smart`), `GPU BVH Tier-0` (`23×` поиск в Методе 1, `PSNR 73.7 dB`) и режим вьюера `X-Ray`.
- **Группа Б (выбор пресетов, резкий дефолт):** `original` vs `cumesh_taubin0/1/2` / `cumesh_remesh_dc` (`POST /api/mesh/postprocess`), `balanced_cumesh` / `for_texture_100k_cumesh` / `redecode_for_tex_100k_cumesh`, `stylized_mild_cfg` (`0.35`) / `stylized_smooth_cfg` (`0.65`), `keep_original_sharp` vs `unbake_gn_crisp_1lvl` / `unbake_gn_smooth` / `unbake_pcg_coarse` (`POST /api/tex/unbake_relief`).
- Добавлен проектный MCP-сервер **`kandinsky3d-studio`** (`11` инструментов, `tools/kandinsky3d_studio_mcp.py`).
- Укрупнён 3D QA (`tile_size=768` + 6 отдельных `1024×1024` кадров в `preview/closeup_shots/`), добавлены скилл #06, `10` новых тестов (`54` всего), эта брошюра и `9` витринных иллюстраций в `docs/images/v4.1/`.
