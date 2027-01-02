# Технический гайд — `TRELLIS.3` / `CuMesh 0.0.2` в Kandinsky3D Studio

## 1. Сборка под Windows + CUDA 12.8 (`sm_89`) без `nvdiffrast`
- В апстриме `microsoft/TRELLIS.3` текстурный ресемплинг `CuMesh` зависит от Linux-тяжёлого `nvdiffrast`.
- В `Kandinsky3D-geo` написана автономная замена `_torch_texture.py` поверх нативного `torch.nn.functional.grid_sample`, модуль скомпилирован через MSVC 2022 + CUDA 12.8 (`RTX 4090`, `sm_89`) как `cumesh-0.0.2` прямо в `.venv`.
- Вся прикладная логика изолирована в `M:\Neyrosety\Kandinsky3D-geo\ui\cumesh_ops.py` — апстрим `Kandinsky3D/` не изменялся.

## 2. Обход двух критических багов апстрима
1. **CUB `Vec3f` crash в `clean_up.cu` при заполнении дыр:**
   - Вместо сломанного `cm.fill_holes` используется **`_fill_holes_safe_gpu()`** (`ui/cumesh_ops.py`): граничные петли читаются с GPU, но центроиды считаются в точном **PyTorch `float64`** (`index_add_`), после чего треугольные веера добавляются обратно в `CuMesh`.
2. **CUDA Illegal Memory Access (`subdivide.cu:888`) при `adaptive_subdivide` в `Unbake`:**
   - Вырожденные, дублированные или не-манифолдные (`>2` смежных грани) треугольники роняют ядро.
   - Перед вызовом `unbake` обязательно выполняется **`_weld_and_clean_for_unbake()`** (сварка позиций с сохранением UV-углов, фильтр `area2 > 1e-11`, дедупликация и итеративное удаление не-манифолдных рёбер).
3. **V-flip для OpenGL `+Y` карт нормалей при `Unbake`:**
   - PNG строка `0` соответствует `v=1` в glTF/OpenGL, поэтому перед передачей в `unbake_normals_*` выполняется `torch.flip(..., dims=[0])`.

## 3. Почему `CuMesh` чуть сглаживает мелкие детали по сравнению с `Original`
- **`Original` (`kandinsky3d.ops.mesh.simplify`, `_libmesh.simplify`, `multiwave_qem=True`)** минимизирует только квадратичную ошибку плоскостей (QEM). Это даёт максимальную близость к острым кромкам `1.50M` (`GT→mesh mean=0.000046–0.000050` на `125k`), но позволяет создавать очень вытянутые треугольники-«иголки» (`1.30%` при `q<0.15`, `8` вырожденных граней).
- **`CuMesh` (`options={"lambda_skinny": 5e-3}`)** добавляет штраф за форму треугольника. Это уменьшает число иголок в **`13.5–16.5×`**, сводит вырожденные грани к **`0`** и сокращает число UV-островков в **`2.4–2.8×`** (`891` против `2 129 / 2 496`), но часть бюджета полигонов уходит на регулярность сетки, поэтому на самых мелких острых гранях `GT→mesh` выше (`0.000128` на `125k`).
- Отсюда правило Студии: **`Original`** по умолчанию для максимума мелких деталей; **`CuMesh`** — в отдельных пресетах (`balanced_cumesh`, `for_texture_100k_cumesh`, `redecode_for_tex_100k_cumesh`, `cumesh_taubin0`, `cumesh_taubin1`, `cumesh_taubin2`, `cumesh_remesh_dc`).

## 4. `CuMesh GPU UV` (`padding=0, bilinear=True`)
- Использует GPU-кластеризацию `compute_charts(cone_half_angle_deg=88.0)` + упаковку `Atlas.pack_charts(padding=0, bilinear=True)`.
- Вырожденные грани исходника временно отделяются и затем пришиваются обратно 1-в-1 с безопасным `(0, 0)` UV — поэтому строгий инвариант `validate_preserved_surface` всегда `True`.
- Порядок в `uv_method="auto"`: **`cumesh` → `xatlas` → `blender_smart`**.

## 5. `Tier-0 GPU BVH` в Методе 1 (`ui/highpoly_pbr.py`)
- Первичный поиск ближайших точек по `1.50M △` выполняется через `bvh_closest_points_gpu()` (`0.30 с` вместо `7.04 с` у CPU `cKDTree`).
- Если нормаль ближайшего треугольника смотрит в противоположную сторону (тонкая двусторонняя стенка), запускается ленивый фолбэк `cKDTree` только по конфликтным текселям — `0` потерянных текселей!

## 6. Формула `CFG Rescale` в Flow Matching (`ui/worker.py`)
- На каждом шаге DiT при `cfg_rescale > 0.0`:
  - `x0_pos = xt - t * v_pos`, `x0_cfg = xt - t * v_cfg`
  - `x0_rescaled = r * (x0_cfg * (std(x0_pos) / max(std(x0_cfg), 1e-8))) + (1 - r) * x0_cfg`
- При `r = 0.0` (дефолт) вызывается штатный путь без изменений. При `r = 0.35–0.70` гасится передутие площади, но сглаживаются мелкие поры и шрамы — поэтому вынесено в пресеты `stylized_mild_cfg` и `stylized_smooth_cfg`.
