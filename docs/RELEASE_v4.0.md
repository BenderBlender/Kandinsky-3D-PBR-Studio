<div align="center">

# Kandinsky3D Studio v4.0 — Dual-Engine 4K / 8K PBR

**Два независимых нейросетевых движка текстурирования в одной локальной студии:  
`SuperTex 4K` поверх Kandinsky3D-tex и автономный `UltraTex FLUX.2 9B FP8` — без ComfyUI, без WSL и без облачных подписок.**

[![Engines](https://img.shields.io/badge/Engines-SuperTex%204K%20%2B%20UltraTex%20FLUX.2%209B%20FP8-6366f1?style=for-the-badge)](#два-движка--один-клик)
[![UV Atlas](https://img.shields.io/badge/UV%20Atlas-Up%20to%208192%C2%B2%20(8K%20Ultra)-f59e0b?style=for-the-badge)](#внутри-ultratex-flux2)
[![Maps](https://img.shields.io/badge/Maps-4K%20Normal%20%2B%20AO%20%2B%20Cavity%20%2B%20ORM-2dd4bf?style=for-the-badge)](#4k-ambient-occlusion--cavity)
[![GPU Target](https://img.shields.io/badge/GPU-RTX%204090%20(24%20GB%20VRAM)-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](#надёжность-и-инженерия)
[![Tests](https://img.shields.io/badge/Tests-40%20tests-10b981?style=for-the-badge)](#автотесты)

<br/>

<img src="images/v4/v4_zombie_evolution.jpg" alt="Kandinsky3D Studio v4.0 — эволюция Orange Zombie от одного референса до UltraTex FLUX.2 8K" width="100%"/>

*Одна картинка → 1.46M треугольников → 8K PBR: сравнение исходного референса, базы `v3.x`, `v4 · SuperTex 4K` и `v4 · UltraTex FLUX.2 8K` (реальные превью из `metadata.json` проектов студии).*

</div>

---

## Коротко: что нового в v4.0

Релиз объединяет инженерные исправления коммита [`137a976`](https://github.com/BenderBlender/Kandinsky-3D-PBR-Studio/commit/137a9763a3bde091ac87b67c54fb7d67a11437b6) и крупное обновление **Dual-Engine v4.0**:

| Направление | Что добавлено в v4.0 | Ключевая цифра / эффект |
|---|---|---|
| **Два движка PBR** | Выбор между `👑 SuperTex 4K` (`Kandinsky3D-tex` v4.2) и `⚡ UltraTex FLUX.2` (вкладка **3B**) прямо в одном UI и через API | 5 новых пресетов качества + A/B сравнение `tex_engines` |
| **Автономный FLUX.2 9B FP8** | Локальный `ui/ultratex_standalone/` на чистом PyTorch + `float8_e4m3fn` + динамические PEFT LoRA, **без ComfyUI и без WSL** | Веса DiT `~9.12 GB` VRAM, переключение Albedo/MR LoRA `< 5 мс` |
| **SuperTex 4K** | `4x-UltraSharp` RRDBNet (23 блока) + `SH9 De-lit` фотометрия + PBR-регуляризатор + «Сторож низа» (CIE Lab) + «Цвет с исходника» | Апскейл ракурсов `512→2048px`, `metallic>50%` на Orange Zombie: `66.47% → 23.67%` |
| **CUDA 4K Hybrid запекатель** | Двухчастотная проекция на GPU с проверкой силуэта перед сшиванием | Жёсткий порог `IoU ≥ 0.97` (на замерах Orange Zombie: `0.9979–1.0`) |
| **Честный 8K UV** | Новый пресет `ultratex_ultra_8k` и режим `8192 × 8192` с тайловой Voronoi-заливкой полей | `24,018,909` покрытых текселей на 1.46M сетке |
| **4K AO & Cavity + glTF** | 26-лучевой купол Фибоначчи + многомасштабный лапласиан, упаковка `ORM` и запись `occlusionTexture` в `.glb` | Купол глубины `~0.12 с`, режим `self-HighPoly` для мешей `≥ 250k △` |
| **4-ракурсный вход** | Режим `4 стороны (Turnaround)`: `Front` + `Right 90°`, `Back 180°`, `Left 270°` (`side_image_paths`) | Вес фронтального владения `front_own = 0.22` |
| **Осмотр 12 камер 360° + Макро** | Рендер 4×3 листа в Blender CPU Cycles (`16 spp`), лайтбокс с 200% зумом и 8 новых пресетов камеры во вьюере | `8` азимутов + верх `+75°` + низ `-30°` + `2` макро-плана |
| **VRAM-арбитр и стабильность** | Мьютекс `unload_all_except` / `ensure_ultratex`, `KANDINSKY3D_VRAM_FRACTION=0.80`, кросс-джоб кэш UV по `sha256` | Исключает двойную резидентность тяжёлых DiT на 24 GB GPU |

---

## Два движка — один клик

| Параметр | `👑 SuperTex 4K` (Kandinsky3D-tex v4.2) | `⚡ UltraTex FLUX.2` (Standalone 9B FP8) |
|---|---|---|
| **Базовая модель** | `Kandinsky3D-tex` (CogView4) + `4x-UltraSharp` | `FLUX.2-Klein-Base-9B` (`float8_e4m3fn`) + Albedo / MR LoRA |
| **Рантайм** | Diffusers sequential offload | Чистый PyTorch (`ui/ultratex_standalone/`), **0 WSL / 0 ComfyUI** |
| **Разрешение ракурса** | `768 px` → `4× AI` (`1536–2048 px`) | `1024 / 1536 / 2048 px` (опц. `2× SR` до `4096 px`) |
| **UV-атлас** | До `4096 × 4096` (и `8192` вручную) | `2048 / 4096 / 8192 × 8192` |
| **Второй проход камер** | 6 орто-видов + DEF | 6 базовых + **4 ракурса `+45° / +15°`** (`10` видов) |
| **Оценка времени (из пресетов)** | `~170–250 c` | `~45–75 c` (Fast) · `~110–175 c` (Hero) · `~190–290 c` (Max) · `~320–480 c` (8K) |
| **Пик VRAM (из пресетов)** | `~11–14 GB` seq (`12.8 GB`) | `~13–21 GB` (`14.5–20.6 GB`) |
| **Референсы** | 1 фронтальная картинка | **1 вид** или **4 стороны (`Turnaround`)** |
| **Лучший сценарий** | Быстрый апгрейд существующих проектов (`rebake_def`), органика с SH9-выравниванием, экономия VRAM | Максимальная детализация и точность к референсу (кожа, металл, волосы, орнамент), 4-ракурсный turnaround, 8K UV |

### Новые пресеты (`ui/config.py`)

| Ключ пресета | Название в интерфейсе | Оценка времени | Пик VRAM | UV | Ракурс | Шаги (Albedo / MR) |
|---|---|---:|---:|---:|---:|---:|
| `tex_supertex_4k` | `SuperTex 4K (4× UltraSharp + Цвет с исходника + 4K Normal/AO)` | `~170–250 c` | `~11–14 GB` (`12.8`) | `4096` | `768 px` | `35` (`gs 2.5`, `mat_gs 1.4`) |
| `ultratex_fast_1k` | `UltraTex FLUX.2 · Fast 1024 (1 проход, 4K UV)` | `~45–75 c` | `~13–15 GB` (`14.5`) | `4096` | `1024 px` | `18 / 12` |
| `ultratex_hero_4k` | `UltraTex FLUX.2 · Hero 1536 (+45° 2-pass + 4K Hybrid + Normal/AO)` | `~110–175 c` | `~15–18 GB` (`17.2`) | `4096` | `1536 px` | `22 / 16` |
| `ultratex_max_2k` | `UltraTex FLUX.2 · Max 2048 (+45° 2-pass + 4K Hybrid + Normal/AO)` | `~190–290 c` | `~18–21 GB` (`20.4`) | `4096` | `2048 px` | `25 / 16` |
| `ultratex_ultra_8k` | `UltraTex FLUX.2 · Ultra 8K (2048→4096px + 8K UV + AO/Cavity)` | `~320–480 c` | `~18–21 GB` (`20.6`) | `8192` | `2048 px` | `25 / 16` |

*В таблице приведены паспортные оценки из `ui/config.py`; реальные замеры на полных `1.46M` сетках без авто-ретопо приведены ниже — они могут быть выше оценок для `100k–125k` мешей.*

---

## Архитектура конвейера v4.0

```mermaid
flowchart LR
    M["3D Mesh (до 1.5M)"] --> UV["UV Unwrap (xatlas / Blender SmartUV)"]
    UV --> GB["6-View G-Buffer (TexVerse / Blender)"]
    GB --> K1["SuperTex 4K: Kandinsky CogView4"]
    K1 --> K2["4x-UltraSharp RRDBNet"]
    K2 --> K3["SH9 De-lit + PBR Regularizer"]
    GB --> U1["UltraTex: FLUX.2 9B FP8 + Albedo/MR LoRA"]
    U1 --> U2["Pass 2 (+45° / +15°) + опц. 2x SR"]
    K3 --> HB["CUDA 4K Hybrid Bake (IoU >= 0.97)"]
    U2 --> HB
    HB --> B["4K Normal + AO/Cavity (Fibonacci 26)"]
    B --> GLB["GLB (Normal + Occlusion + ORM)"]
```

---

## Галерея и реальные замеры (RTX 4090)

Все цифры ниже взяты напрямую из `metadata.json` выполненных задач в локальной библиотеке студии на **NVIDIA GeForce RTX 4090 (24 GB)**.

### Кейс 1: Orange Zombie (`default`) — от `v3.x` к `UltraTex FLUX.2 8K`

<img src="images/v4/v4_zombie_evolution.jpg" alt="Эволюция текстурирования Orange Zombie" width="100%"/>

*Слева направо: входной референс → база `v3.x` (`tex_rebake_def`) → `v4 · SuperTex 4K v4.2` → `v4 · UltraTex FLUX.2 Ultra 8K`.*

<div align="center">
<img src="images/v4/v4_ultratex8k_zombie_pbr_sheet.jpg" alt="Orange Zombie — UltraTex FLUX.2 8K 4-ракурсный лист" width="760"/>

*4-ракурсный PBR-лист `UltraTex FLUX.2 Ultra 8K` на полной сетке `1,463,552 △` с `8192 × 8192` UV (`tex_20270101_201850_51c8b7`).*
</div>

| Запуск (`job_id`) | Пресет / режим | Сетка (`△`) | UV / ракурс | Общее время | Пик VRAM (`alloc / res`) | Диск | Ключевые телеметрии из `metadata.json` |
|---|---|---:|---:|---:|---:|---:|---|
| `v3.x` базовый (`105630_bfee81`) | `tex_rebake_def` (`rebake_def`) | `1,463,552` | `4096` / — | `365.98 c` | `7.48 / 8.16 GB` | `308.3 MB` | `uv_coverage 41.94%`, `6,004,368` текселей |
| **SuperTex 4K v4.2** (`193740_47feae`) | `tex_supertex_4k` (`full`) | `1,463,552` | `4096` / `768` | `864.43 c` | `6.90 / 7.12 GB` | `340.58 MB` | `tex_dit 485.95 c`, `hybrid_bake 22.58 c`, `metallic>50%: 66.47% → 23.67%`, `bottom_cure 6/14`, SH9 `contrast 1.098` |
| **UltraTex Hero 1536** (`174054_8f22bb`) | `ultratex_hero_4k` (`full`) | `239,298` (ретопо) | `4096` / `1536` | `483.18 c` | `12.42 / 12.78 GB` | `105.26 MB` | `diffusion+bake 395.53 c`, `IoU = 1.0`, Method 1 Normal/AO `28.70 c` (`2.73 GB`, `mean_ao 0.8422`, GLB `62.75 MB`) |
| **UltraTex Max 2048** (`184953_335e8d`) | `ultratex_max_2k` (`full`) | `1,463,552` | `4096` / `2048` | `826.09 c` | `14.17 / 15.59 GB` | `193.52 MB` | `diffusion+bake 740.89 c`, `IoU = 1.0`, `uv_coverage 35.79%`, `6,004,356` текселей |
| **UltraTex Ultra 8K** (`201850_51c8b7`) | `ultratex_ultra_8k` (`full`) | `1,463,552` | `8192` / `2048` | `1476.57 c` | `15.34 / 16.78 GB` | `318.19 MB` | `diffusion 775.43 c`, `sr_2x 158.40 c`, `bake 432.23 c`, `IoU = 0.9979`, **`24,018,909` текселей** |

---

### Кейс 2: Space Orc Head (`space_orc_head_ultra`) — `SuperTex 4K v4.2` + `4K Normal/AO/Cavity`

<div align="center">
<img src="images/v4/v4_supertex_orc_pbr_sheet.jpg" alt="Space Orc Head — SuperTex 4K v4.2 PBR лист" width="760"/>

*Результат пересчёта `SuperTex 4K v4.2` (`rebake_def`, `tex_20270101_204435_923526`): `125,000 △` с запечённым микрорельефом `1,500,000 △` скульпта.*
</div>

<img src="images/v4/v4_orc_pbr_maps.jpg" alt="Space Orc Head — полный набор 4K PBR карт включая AO, Cavity и ORM" width="100%"/>

*Полный комплект 4K-карт проекта `tex_20270101_204435_923526`: `Albedo`, `Roughness`, `Metallic`, `Normal 4K (OpenGL +Y)`, `AO 4K`, `Cavity 4K`, `ORM (glTF)` и `Albedo × Cavity`.*

- **Время полного пересчёта:** `132.72 c` (`rebake_def 119.06 c`, `preview_render 6.68 c`), пик GPU на стадии `rebake_def`: `1.30 / 1.56 GB`.
- **UV и Hybrid Bake:** `uv_coverage 72.02%` (`11,915,460` покрытых текселей, `10,674,407` наблюдённых — `89.58%`), `20.653 c`.
- **SH9 De-lit (измерено на 6 ракурсах):** `shading_contrast_ratio = 1.648`, медиана яркости `p50: 82.2 → 94.48`, света `p90: 148.12 → 167.24` (`bottom_cure: 4/33` сегментов).
- **PBR-регуляризатор:** `metallic>50%: 11.92% → 10.17%`, приподнята шероховатость ткани на `19,884 px`, защищено металла `1,326,584 px`.
- **Method 1 (`4K Normal + AO/Cavity`):** `24.657 c`, пик `2.73 GB`, `low 125,000 △` ← `high 1,500,000 △`, `mean_projection_dist = 4.6e-05`, `mean_ao = 0.9234`, размер `textured_normal_4k.glb` — `40.97 MB` (папка задачи `246.14 MB`).

---

## Внутри UltraTex FLUX.2

Автономный пакет [`ui/ultratex_standalone/`](../ui/ultratex_standalone/) реализует FLUX.2-Klein-Base-9B и TexVerse G-buffer рендеринг **на чистом PyTorch/CUDA** — без OpenGL/WGL/EGL, ComfyUI и WSL:

- **Scaled FP8 + Dynamic PEFT LoRA** ([`flux2_backbone.py`](../ui/ultratex_standalone/flux2_backbone.py)): линейные веса `9B DiT` (`8` double + `24` single блоков) хранятся нативно в `torch.float8_e4m3fn` с per-tensor `weight_scale` (**`~9.12 GB` VRAM**, пик весов `~9.6 GB`). LoRA `ultratex_flux2.safetensors` (Albedo) и `ultratex_flux2_mr.safetensors` (Roughness/Metallic) подключаются и снимаются **менее чем за `5 мс`** без перезагрузки бэкбона.
- **Chunked MLP и стриминг в CPU:** крупные `SingleStream` / `DoubleStream` MLP режутся чанками `token_chunk = 4096`; на время работы VAE `single_blocks` (`~6.2 GB`) выгружаются в CPU. На входе воркер требует `≥ 13.0 GB` свободной VRAM (`MIN_FREE_VRAM_GB = 12.2` в `pipeline.py`).
- **Sparse-Linear Attention (SLA):** опциональное Triton-ядро (`topk = 0.20`, [`sparse_attention/`](../ui/ultratex_standalone/sparse_attention/)) с автоматическим фолбэком на `F.scaled_dot_product_attention` (SDPA), если Triton недоступен.
- **TexVerse G-Buffer на PyTorch CUDA** ([`texverse_gbuffer.py`](../ui/ultratex_standalone/texverse_gbuffer.py)): 6 перспективных камер (`CAM_DIST = 1.67`, `FOCAL_OVER_SIZE = 6400/4096`, `~35.5°` FoV), сетка `2 × 3`, бинарная альфа без AA и нормали в конвенции Blender Z-up.
- **2-проходный пайплайн (`+45° / +15°`) и защита силуэта:** проход `Pass 2` (`denoise = 0.60`, `Δcos = 0.18`, `feather = 0.10`, `seed + 777`) добирает косые ракурсы, `MR`-проход работает на `≤ 1024 px`, а `silhouette gate` останавливает запекание при `min IoU < 0.97`. При `UV ≥ 6144` движок полностью выгружается перед финальным 8K-запеканием (до `~14 GB` освобождается перед bake).
- **4-ракурсный вход:** при передаче 3 дополнительных видов (`Right 90°`, `Back 180°`, `Left 270°`) стороны сводятся с `front_own = 0.22` и сидами `seed + 100·side`.

| Кондиционирование: TexVerse G-Buffer (`2 × 3`) | 2-й проход: `albedo_sheet_pass2.png` (`+45° / +15°`) |
| :---: | :---: |
| <img src="images/v4/v4_ultratex_gbuffer_zombie.jpg" alt="TexVerse 6-view G-Buffer normal sheet" width="440"/> | <img src="images/v4/v4_ultratex_albedo_pass2_zombie.jpg" alt="UltraTex FLUX.2 albedo sheet pass 2" width="440"/> |

---

## Внутри SuperTex 4K

Модули [`ui/supertex_enhancer.py`](../ui/supertex_enhancer.py) и [`ui/texture_photometry.py`](../ui/texture_photometry.py) прокачивают классический `Kandinsky3D-tex` без потери скорости на `rebake_def`:

- **4x-UltraSharp RRDBNet (23 блока):** тайловый апскейл на GPU (`tile = 384`, `overlap = 32`, накладные расходы `< 0.7 GB` VRAM, вес сети `~64 MB`). Ракурсы поднимаются до `min(2048, max(1536, 4×))`; на `rebake_def` апскейл пропускается, если кэш уже `≥ 1536 px`.
- **Чистка белой каймы (White-Rim):** эрозия/перекраска светлого ореола (`12 px` @ 1024) + Voronoi-дилятация переднего плана.
- **«Сторож низа» (CIE Lab):** сегментная коррекция тёмного провала на нижнем ракурсе с арбитражем по боковым видам (на Orange Zombie: `6/14` сегментов; на Orc Head: `4/33`).
- **SH9 De-lit фотометрия:** оценка 9-коэффициентного сферического освещения с фронтального ракурса `front_view_idx = 3` и делитинг силой `0.25` (на Orc Head выровняло контраст освещения `1.648`, `p50: 82.2 → 94.48`).
- **PBR-регуляризатор материалов:** подавляет ложный металлический блеск на ткани/коже и сохраняет реальный металл (на Orange Zombie: `metallic>50%` снижен с `66.47%` до `23.67%`, поднята шероховатость на `3,756,076 px`, защищено `1,686,524 px` металла).
- **CUDA 4K Hybrid Bake:** двухчастотное смешивание с `group_sharpness = 6.5` (в UI по умолчанию `7.0`), `first_wins = 2.0`, чанки `524,288` текселей и канонический порядок слоёв `[3, 0, 2, 1, 4, 5]`. Опциональный **«Цвет с исходника»** (`source_color_match`, сила `0.90`).

<div align="center">
<img src="images/v4/v4_supertex_albedo_4x_orc.jpg" alt="SuperTex 4K — лист 4x-UltraSharp ракурсов Space Orc Head" width="520"/>

*Фрагмент/лист `albedo_sheet_supertex.png` (Space Orc Head после `4x-UltraSharp` до двухчастотного 4K-сшивания).*
</div>

---

## 4K Ambient Occlusion & Cavity

Обновлённый [`ui/highpoly_pbr.py`](../ui/highpoly_pbr.py) автоматически запекает физическую окклюзию и микро-кривизну:

- **26-лучевой орто-купол Фибоначчи:** расчёт глубинного купола с `dome_res = 384` (для `high → low`) и `512` (для `self-HighPoly`), `ao_radius = 0.22`, `bias = 0.0045`, формула `AO = clamp(1 − 0.92·occ, 0.06, 1)`, время расчёта **`~0.12 с`**.
- **Многомасштабный Cavity:** umbrella-Laplacian кривизна `tanh(0.65·micro + 0.50·meso)` с аккуратной подмешкой шероховатости (`0.03`).
- **glTF-совместимый экспорт:** сохраняются `baked_ao.png`, `baked_cavity.png`, упакованный `baked_orm.png` (`R=AO`, `G=Roughness`, `B=Metallic`), `baked_albedo_cavity.png`, а в бинарный `.glb` напрямую пишется `occlusionTexture` (`occlusion_strength = 0.78` bake / `0.92` export).
- **Self-HighPoly AO:** если отдельного high-poly исходника нет, но текущая сетка содержит `≥ 250k △`, AO/Cavity запекается с неё самой (gutter `16 px`, чанки `262,144`).
- **Поддержка 8K UV:** при `UV ≥ 6144` включаются тайловая Voronoi-заливка `1024²` и чанковая растеризация (`chunk = 4,096`).

---

## Студия: интерфейс

- **Новая вкладка левого рельса `⚡ UltraTex`** (`3B. Автономный UltraTex FLUX.2 + CUDA 4K Hybrid`, бейдж `9B FP8 · LOCAL`):
  - Выбор референса: `1 вид (Front)` или `4 стороны (Turnaround)` со слотами `Right 90°`, `Back 180°`, `Left 270°`.
  - Плитки пресетов: `⚡ Fast 1024`, `👑 Hero 1536`, `🔥 Max 2048`, `🌌 Ultra 8K`, авто-ретопо до `100k` для мешей `> 180k △`, выбор разрешения (`1024 / 1536 / 2048`) и UV-атласа (`2048 / 4096 / 8192`).
  - Блок `Двухпроходный 4K Hybrid & Палитра` (`IoU ≥ 0.97`): `2× AI Detail Boost ракурсов`, `2-й проход камер +45°/+15°`, `CUDA GPU 4K Hybrid запекатель`, `«Сторож низа» (CIE Lab)`, `«Цвет с исходника»`, `PBR Roughness / Metallic LoRA`.
  - PRO-секция `Тонкая настройка FLUX.2 & 4K Hybrid` (`Шаги MR`, `LoRA сила`, `Image CFG`, `Pass2 denoise`, `Pass2 угол`, `Белая кайма`, `first_wins`, `sharpness`, `front_own`, `Метод UV`).
- **Обновлённая вкладка `ШАГ 3 · KANDINSKY SUPERTEX 4K`:** блок `👑 SuperTex 4K Улучшения` (`4× AI UltraSharp`, `CUDA 4K Частотное сшивание`, `«Сторож низа»`, `SH9 De-lit фотометрия`, `PBR-регуляризатор материалов`, `«Цвет с исходника»`), чекбокс `+ 4K Ambient Occlusion & Cavity`, опция UV `8192 × 8192 (8K Ultra)`, `VAE Tiling (Hi-Res)` и `Clamp Shift >1536`.
- **Авто-цикл `3D → PBR`:** в выборе `Движок и качество PBR (при авто-цикле)` по умолчанию выбран `👑 SuperTex 4K`, доступны также `UltraTex FLUX.2 1536` и `UltraTex FLUX.2 Max 2048` (роутятся на `/api/ultratex/run`).
- **3D-вьюер и галерея:** новый режим `Flat Color` (unlit `MeshBasicMaterial`, `NoToneMapping`), убран избыточный позитивный буст cavity на PBR-ребрах (`maxPositiveBoost = 0.0`), 8 новых ракурсов в селекте `🔍 Макро / 360°`, кнопки `Left` / `Right` / `Низ`, лайтбокс `#imgLightboxModal` с `200%` зумом и клавишами `Esc`/`←`/`→`, бейджи движков `⚡ ULTRATEX` / `👑 SUPERTEX` / `PBR`, новые плитки `4K Cavity (Кривизна)` и `SuperTex 4× Albedo`, живой счётчик секунд в прогресс-баре и статус `UltraTex warm`.
- **Осмотр 12 камер (`360° + Макро`):** кнопка `🔍 Снять 12 камер (360° + Макро)` рендерит в Blender CPU Cycles (`16 spp`, 4 area-лампы) лист `4 × 3` — 8 азимутов, верх `+75°`, низ `-30°` и 2 макро-вида.

<div align="center">
<img src="images/v4/v4_inspection_12cam_zombie.jpg" alt="Инспекционный лист 12 камер (360° + Макро) — рендер на базовой текстуре v3" width="100%"/>

*Пример листа `inspection_sheet.png` (функция из коммита `137a976`, отрендерено на базовой текстуре `v3.x` `tex_20270101_105630_bfee81`, Blender CPU Cycles `16 spp`).*
</div>

---

## Надёжность и инженерия

- **VRAM Mutex Arbiter (`worker.py`):** `unload_all_except` / `ensure_ultratex` гарантируют, что в 24 GB памяти не остаются одновременно два тяжёлых DiT; хуки `accelerate` снимаются при выгрузке, при смене движка воркер перезапускается (`worker_restart`).
- **Защита системы на Windows:** лимит `torch.cuda.set_per_process_memory_fraction` через переменную `KANDINSKY3D_VRAM_FRACTION` (по умолчанию `0.80`), приоритет процесса `BELOW_NORMAL`.
- **Кросс-джоб кэш UV:** переиспользование UV-развёртки между задачами по `sha256` меша и `uv_res` (поиск по соседним `tex_*`).
- **Стабильность CogView4 на Hi-Res:** предупреждение для нестандартного canvas ≠ `1536 × 1024`, `Clamp Shift` для `>1536 × 1024` (`ref seq = 6144`), FFT-перевыравнивание силуэта (`IoU ≥ bbox + 0.015` и `≥ 0.70`).
- **Исправление приоритета фронтального референса:** в коммите `137a976` усиление `1.35 / 1.45` попадало на индекс `0` (вид `Left`); в `v4.0` оно перенесено на индекс `3` — реальный вид **`Front`** в орто-порядке Kandinsky (`0=Left, 1=Back, 2=Right, 3=Front`).
- **Инженерные правки из `137a976` (перенос UV на 1.5M без ремеша):** адаптивный `cKDTree` (до `900,000` барицентрических точек), tier-2 ретрай вершин (`k = 96`), `chart-safe Voronoi gutter` (`6 px`), 3D-лечение окклюдированных мелких компонент (`_heal_occluded_components_3d`), экспорт `textured_mesh.glb` со сглаженными welded-нормалями, фолбэк на встроенный Blender и компилируемые Windows `r""` repro-сниппеты.

---

## API для агентов

Новые и расширенные эндпоинты (`http://127.0.0.1:7868`):

- **`POST /api/ultratex/run`** — принимает то же тело, что `/api/tex/run`, принудительно выставляет `params.tex_engine = "ultratex"` и пресет по умолчанию `ultratex_hero_4k`.
- **`side_image_paths` в `/api/tex/run` и `/api/ultratex/run`** — ровно `0` или `3` пути (`[Right, Back, Left]`), иначе `400`.
- **`POST /api/library/items/{job_id}/render_inspection`** — рендер 12-камерного листа (`360° + Макро`), возвращает `{ok, item, elapsed_s, cameras, model}`.
- **`GET /api/status` & `GET /api/capabilities`** — статусы `models.ultratex`, `models.upscale`, `models_loaded.ultratex`, `local_only`-защита (`/api/hf/download` возвращает `400` для локальных моделей).

```powershell
# Пример запуска UltraTex FLUX.2 Hero 1536 (1 или 4 стороны) через REST API
$body = @{
  project = "default"
  source_job_id = "geo_20270101_001218_dbf682"
  preset = "ultratex_hero_4k"
  image_path = "M:\path\to\front.png"
  side_image_paths = @(
    "M:\path\to\right.png",
    "M:\path\to\back.png",
    "M:\path\to\left.png"
  )
  params = @{
    bake_normal_from_highpoly = $true
    bake_ao_cavity = $true
  }
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:7868/api/ultratex/run" -ContentType "application/json" -Body $body
```

---

## Установка v4.0

Веса **не входят** в Git-репозиторий (`models/` в `.gitignore`) и помечены как `local_only` (не скачиваются через `/api/hf/download`).

1. **`models/UltraTex-FLUX2/`** (6 файлов, `~10.48 GB`):
   - `flux-2-klein-base-9b-fp8.safetensors`
   - `flux2-vae.safetensors`
   - `ultratex_flux2.safetensors` (Albedo LoRA)
   - `ultratex_flux2_mr.safetensors` (Roughness / Metallic LoRA)
   - `ultratex_flux2_decoder.pt`
   - `ultratex-empty-flux2.pt`
2. **`models/upscale/4x-UltraSharp.pth`** (`~0.06 GB`, фолбэк: `models/upscale_models/`).
3. **Python-зависимости:** дополнительно к `requirements-studio.txt` новому коду требуются `einops`, `safetensors`, а для ускорения SLA — опциональный `triton-windows` (без него автоматически используется SDPA). Сами строки в `requirements-studio.txt` в этом релизе не обновлялись.
4. **Рекомендации по VRAM:** `SuperTex 4K` — `~11–14 GB` (`seq`), `UltraTex Fast 1024` — `~13–15 GB`, `Hero 1536` — `~15–18 GB`, `Max 2048` / `Ultra 8K` — `~18–21 GB`.

---

## Автотесты

Всего в репозитории **40 тест-методов** (`tests/*.py`: `test_api_and_presets.py` — 5, `test_challenger_probes.py` — 15, `test_highpoly_pbr.py` — 4, `test_library_unified.py` — 4, `test_supertex_and_ultratex.py` — 12).

> *Примечание: в рамках подготовки релиза GPU-тесты не запускались, чтобы не занимать видеокарту. Часть тестов в `tests/test_supertex_and_ultratex.py` требует CUDA и локальных весов `~10.5 GB` (`test_local_weights_present`, `test_ultratex_endpoint_and_dual_engine_library_grouping`).*

**12 новых тестов в [`tests/test_supertex_and_ultratex.py`](../tests/test_supertex_and_ultratex.py):**
- `test_local_weights_present` — наличие всех локальных файлов весов `UltraTex` и `4x-UltraSharp`.
- `test_ultrasharp_4x_and_guided_material_upscale` — тайловый апскейл `4x-UltraSharp` и normal-guided апскейл материалов.
- `test_white_rim_cleanup_and_bottom_lab_cure` — чистка белой каймы и подъём яркости низа (`> 15 L*`).
- `test_texverse_gbuffer_hybrid_bake_and_source_color` — TexVerse G-buffer, гибридное запекание и перенос цвета исходника.
- `test_astra_zbuffer_depths_beyond_2_0_and_rotated_cube_ao` — точность z-buffer за `z > 2.0` и AO на повёрнутом кубе.
- `test_4k_normal_ao_cavity_glb_occlusion_texture` — наличие `normalTexture` и `occlusionTexture` в экспортируемом GLB.
- `test_worker_mutex_vram_arbiter` — взаимное исключение резидентных моделей в воркере.
- `test_flux2_rope_inplace_memory_sla_linearity_and_chunked_fp8` — RoPE inplace (пик `< 350 MB` при `L=32768`), линейность SLA и chunked FP8.
- `test_sh9_delit_photometry_and_pbr_regularizer` — SH9 делитинг (`> 18 luma` срез пересвета, разница L/R `< 3`) и защита стали (`metallic > 0.84`).
- `test_chunked_hybrid_bake_and_deterministic_raster` — совпадение чанкового и полного bake (до `≤ 1` уровня).
- `test_self_highpoly_ao_cavity` — запекание AO/Cavity в режиме `self-HighPoly`.
- `test_ultratex_endpoint_and_dual_engine_library_grouping` — HTTP e2e тест `/api/ultratex/run` с 4 сторонами и группировкой в библиотеке.

**4 теста из коммита `137a976`:** регрессии в `TestQARegressions` (`heal_occluded_components`, компилируемость `repro`, выбор primary GLB / `detail` по максимуму граней) и `test_adaptive_surface_kdtree_eliminates_large_triangle_centroid_misses` (`tests/test_highpoly_pbr.py`).

---

## Благодарности, референсы и лицензии

Подробнее о сторонних компонентах — в [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

- **[ai-forever/Kandinsky3D](https://github.com/ai-forever/Kandinsky3D)** — базовый движок геометрии и текстурирования (субмодуль, Apache-2.0).
- **[Black Forest Labs — FLUX.2](https://github.com/black-forest-labs/flux2)** / **[FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)** — архитектура и базовые веса, **веса не распространяются в репозитории** и подчиняются **FLUX Non-Commercial License Agreement** (требуется принятие условий правообладателя).
- **[thu-ml/SLA (Sparse-Linear Attention)](https://github.com/thu-ml/SLA)** — Triton-ядро, вендорировано в `ui/ultratex_standalone/sparse_attention/` (Apache-2.0).
- **[Kim2091/UltraSharp](https://huggingface.co/Kim2091/UltraSharp)** (`4x-UltraSharp`, **CC BY-NC-SA 4.0** — некоммерческая лицензия; веса не входят в репозиторий) и архитектура **RRDBNet / [ESRGAN](https://github.com/xinntao/ESRGAN)**.
- **UltraTex LoRA** (`ultratex_flux2.safetensors`, `ultratex_flux2_mr.safetensors`, декодер и empty-эмбеддинг) — загружаются локально из `models/UltraTex-FLUX2/` и не распространяются вместе с репозиторием.
- **[briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0)** — удаление фона у RGB-референсов (см. лицензию правообладателя).
- **TexVerse** (конвенции G-buffer и 6 орбитальных камер), **Blender 4.1+**, **Three.js 0.170.0**, **xatlas**, **trimesh**.

---

## Changelog

### `v4.0.0` (текущий релиз)
- Добавлены движки `👑 SuperTex 4K` (`ui/supertex_enhancer.py`, `ui/texture_photometry.py`) и автономный `⚡ UltraTex FLUX.2 9B FP8` (`ui/ultratex_standalone/`).
- Добавлены 5 новых пресетов (`tex_supertex_4k`, `ultratex_fast_1k`, `ultratex_hero_4k`, `ultratex_max_2k`, `ultratex_ultra_8k`), поддержка `8K UV` и 4-ракурсных референсов (`side_image_paths`).
- Реализованы 4K AO/Cavity (26-лучевой купол Фибоначчи + лапласиан), экспорт `ORM` и glTF `occlusionTexture`, `self-HighPoly AO`.
- Добавлены `POST /api/ultratex/run`, VRAM-мьютекс, кросс-джоб UV-кэш, новая вкладка UI **3B**, режим вьюера `Flat Color`, A/B бейджи `tex_engines`, 12 новых тестов (`40` всего).
- Исправлен индекс усиления фронтального референса (`0=Left` → `3=Front`).
- Добавлены этот буклет релиза и [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

### [`137a976`](https://github.com/BenderBlender/Kandinsky-3D-PBR-Studio/commit/137a9763a3bde091ac87b67c54fb7d67a11437b6) (включено в серию v4.0)
- Исправлен перенос UV на `1.5M` без ремеша: адаптивный `cKDTree` (до `900k` точек), tier-2 ретрай `k=96`, `chart-safe Voronoi gutter 6 px`, `_heal_occluded_components_3d`.
- Добавлен рендер осмотра **12 камер (`360° + Макро`)** (`POST /api/library/items/{job_id}/render_inspection`), лайтбокс `200%`, 8 пресетов камеры и живой таймер прогресс-бара.
- Добавлены экспорт `textured_mesh.glb` с welded-нормалями, фолбэк на встроенный Blender и 4 регрессионных теста (`TestQARegressions` + `cKDTree`).
