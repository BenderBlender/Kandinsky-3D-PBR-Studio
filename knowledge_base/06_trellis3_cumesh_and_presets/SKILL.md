---
name: trellis3-cumesh-and-presets
description: Интеграция TRELLIS.3 CuMesh GPU (Windows CUDA 12.8 без nvdiffrast), разделение пресетов Original (макс. мелких деталей, по умолчанию) vs CuMesh (аккуратный меш, −64% UV-швов, чуть сглаживает), CFG Rescale / Unbake и правила честного A/B сравнения на равных полигонах.
version: "1.0"
updated: "2027-01-02"
agents: [neon, astra, studio]
status: active
---

# Скилл #06: TRELLIS.3 `CuMesh` GPU и пресеты «Резкость vs Сглаживание»

Используйте этот скилл при работе с `CuMesh` (`cumesh-0.0.2`), прямом упрощении `.glb` без `.pt` латентов (`/api/mesh/postprocess`), `CFG Rescale`, `Unbake 4K Normal → 3D-рельеф` (`/api/tex/unbake_relief`) и при любом A/B-сравнении 3D-геометрии или текстур.

---

## 1. Главное правило: Группа А vs Группа Б

Все 6 улучшений из `microsoft/TRELLIS.3` строго разделены на **две группы**:

### Группа А — Чистое ускорение и качество БЕЗ малейшего сглаживания 3D-деталей *(всегда включены по умолчанию)*
1. **`CuMesh GPU UV` (`uv_method="auto"` / `"cumesh"`, `padding=0, bilinear=True`)**: меняет только 2D UV-координаты, вершины и грани сохраняются 1-в-1 (`validate_preserved_surface == True`). Результат: `−37..42%` UV-швов и `+10.7 п.п.` плотности упаковки атласа.
2. **`CuMesh GPU BVH` (Tier-0 в Методе 1, `use_cumesh_bvh=True`)**: ускоряет поиск ближайших точек по `1.50M △` в **`23×`** (`7.04 с → 0.30 с`; полный прогон `40.0 с → 26.0 с`). Карта нормалей математически идентична (`PSNR 73.7 dB`, расхождение угла `0.0056°`). Ленивый фолбэк `cKDTree` страхует тонкие двусторонние стенки (`0` потерянных текселей).
3. **Режим `X-Ray` во вьюере (`viewer.js`)**: рентген-осмотр внутренней полости, толщины стенок и скрытого мусора.

### Группа Б — Инструменты, которые слегка или заметно сглаживают мелкие детали *(вынесены в отдельные пресеты; по умолчанию везде исходная резкость)*
1. **Быстрое упрощение и ремонт любого `.glb` без `.pt` латентов (`POST /api/mesh/postprocess`, `Stage 2`):**
   - **`original` *(★ ПО УМОЛЧАНИЮ, алиас `sharp_kandinsky_qem`)*** — оригинальный CUDA QEM `Kandinsky _libmesh.simplify` (`~0.2 с` GPU). **Сохраняет больше мелких деталей** (`GT→mesh mean=0.000046–0.000050` на `125k`, в `2.6×` точнее на острых кромках), но оставляет больше вытянутых треугольников-иголок (`1.30%` при `q<0.15`).
   - **`cumesh_taubin0` (`mode="repair", Taubin=0`, алиас `cumesh_uv_clean`)** — ремонт дыр + удаление обломков + ровная сетка под UV (`0` вырожденных граней, `13.5×` меньше иголок, **`−64%` UV-швов**: `891` против `2 496`). Из-за `lambda_skinny=5e-3` **всё равно чуть сглаживает самые мелкие детали** (`GT→mesh mean=0.000128` на `125k`).
   - **`cumesh_taubin1` (`mode="repair", Taubin=1`, алиас `cumesh_mild_taubin1`)** — аккуратная сетка `CuMesh` + 1 шаг мягкого выравнивания микрошума (`GT→mesh mean=0.000071` на `240k`).
   - **`cumesh_taubin2` (`mode="repair", Taubin=2`, алиас `cumesh_smooth_taubin`)** — гладкий меш: полировка воксельных ступенек и зернистости для стилизации.
   - **`cumesh_remesh_dc` (`mode="remesh_dc", 384³`)** — полный объёмный ремеш `Dual Contouring` для тяжёлых самопересечений и рваной геометрии.
   - В **`Stage 1` (генерация Geo)** также есть раздельные пресеты **`Original`** (`for_texture_100k`, `redecode_for_tex_100k`, `mesh_simplifier="original"`) и **`CuMesh`** (`balanced_cumesh`, `for_texture_100k_cumesh`, `redecode_for_tex_100k_cumesh`, `mesh_simplifier="cumesh"` | `"cumesh_taubin1"`).
2. **`CFG Rescale` в генерации Geo (`Stage 1`, `POST /api/geo/run`):**
   - По умолчанию **`0.0`** во всех 14 основных пресетах (максимум мелких деталей).
   - Для сглаживания/стилизации: `stylized_mild_cfg` (`0.35`) и `stylized_smooth_cfg` (`0.65`).
3. **`Unbake 4K Normal → 3D-рельеф` (`Stage 3/3B`, `POST /api/tex/unbake_relief`):**
   - По умолчанию **ВЫКЛЮЧЕН (`keep_original_sharp`)** — оставляем оригинальные фаски + Метод 1 (`4K Normal`) или Метод 2 (`1.5M UV`).
   - `unbake_gn_crisp_1lvl` (1 уровень, `1.35×`), `unbake_gn_smooth` (2 уровня PN, смягчает фаски на `125k`), `unbake_pcg_coarse` (только для грубых внешних болванок `10k–40k` без High-Poly).

---

## 2. Пошаговый алгоритм выбора пресета

1. Перед любым GPU-вызовом проверьте `nvidia-smi` и `GET http://127.0.0.1:7868/api/status`.
2. **Нужна максимальная острота и все мелкие детали скульпта/брони?**
   - Geo: `CFG Rescale = 0.0`, `mesh_simplifier="original"` (пресеты `for_texture_100k`, `hard_surface_armor`, `hero_sculpt_face`, `ultra_print`).
   - Упрощение готового `.glb`: `preset="original"`.
   - PBR-рельеф: Метод 1 (`4K Normal + AO/Cavity` с `GPU BVH`) или Метод 2 (`1.5M UV`), `Unbake = keep_original_sharp`.
3. **Нужна максимально аккуратная UV-сетка, ремонт дыр и минимум швов для игр/запекания?**
   - Geo: `balanced_cumesh`, `for_texture_100k_cumesh`, `redecode_for_tex_100k_cumesh`.
   - Упрощение/ремонт: `preset="cumesh_taubin0"` (`Taubin=0`) или `preset="cumesh_taubin1"` (`Taubin=1`).
   - UV-развёртка: `uv_method="auto"` (первым сработает `CuMesh GPU UV`).
4. **Нужна гладкая стилизация, полировка или восстановление болванки `10k–40k`?**
   - Geo: `stylized_mild_cfg` (`0.35`) или `stylized_smooth_cfg` (`0.65`).
   - Постобработка: `cumesh_taubin2` (`Taubin=2`) или `cumesh_remesh_dc` (`384³`).
   - Рельеф на грубой внешней сетке без High-Poly: `unbake_pcg_coarse`.

---

## 3. Обязательное правило честного A/B сравнения 3D

- **Упрощатели всегда сравнивайте на ОДИНАКОВОМ числе треугольников** (`125k vs 125k`, `240k vs 240k`), а не исходник `1.50M` против `240k`.
- **Показывайте 3D крупно (`≥ 1024–1500 px` на ракурс, `2700×1680` A/B split) в живом вьюпорте Студии с контрастными шейдерами** (`MatCap ZBrush RedWax` / `Terracotta`, тёмная `Studio Clay + GTAO`, `Wire`, `PBR`, `UV`, `X-Ray`), а для владельца готовьте `.glb`/`.blend` модели.
- **Никогда не выдавайте сглаживающие инструменты за бесплатное улучшение:** всегда называйте точный компромисс (`GT→mesh`, `mesh→GT`, `q<0.15`, число UV-швов, вырожденные грани).
