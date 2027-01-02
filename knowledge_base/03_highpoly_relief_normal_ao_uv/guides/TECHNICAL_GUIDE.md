# Техническое руководство (`03_highpoly_relief_normal_ao_uv`)

## 1. Метод 1 — `4K OpenGL Normal Map + Lengyel Tangents`
- **Проекция Эриксона (`closest_point_on_triangles_torch`):** нормализует координаты на длину ребра `L`, устраняя потерю точности `float32` (`L⁴`) на субмиллиметровых треугольниках `1.5M` сетки.
- **GPU-тайловая растеризация UV:** `~10×` быстрее наивного цикла, сглаженные welded-нормали.
- **Chart-safe Voronoi gutter dilation (`16 px`):** исключает затекание нормалей через зазоры между UV-островами.
- **Явный `VEC4 TANGENT` (Lengyel):** записывается в бинарный `.glb` с точным знаком `±1` для зеркальных UV.

## 2. Метод 2 — `Seam-Safe 4K/8K UV Transfer` (`1.5M △`)
- **Адаптивный `cKDTree`:** до `900,000` барицентрических точек + tier-2 ретрай `k=96`, исключающий пропуски на крупных треугольниках.
- **Рёберная связность UV-островов:** предотвращает ложное слияние чартов через одну вершину.
- **Перепроецирование шовных граней:** треугольники на стыках островов проецируются на единый чарт `C*` с проверкой детерминанта Грама → **`0 stretched UV faces`**.
- **Постобработка:** `_heal_occluded_components_3d` и `chart-safe Voronoi gutter` (`6 px`).

## 3. 4K Ambient Occlusion, Cavity и упаковка `ORM`
- **26-лучевой орто-купол Фибоначчи:** `dome_res=384` (`high→low`) или `512` (`self-HighPoly`), `ao_radius=0.22`, `bias=0.0045`, `AO = clamp(1 - 0.92·occ, 0.06, 1)`, расчёт `~0.12 с`.
- **Cavity:** многомасштабная umbrella-Laplacian кривизна `tanh(0.65·micro + 0.50·meso)` с подмешкой шероховатости (`0.03`).
- **Файлы и glTF:** `baked_ao.png`, `baked_cavity.png`, `baked_orm.png` (`R=AO, G=Roughness, B=Metallic`), `baked_albedo_cavity.png` + `occlusionTexture` в `.glb` (`0.78` bake / `0.92` export).
- **`self-HighPoly AO`:** если отдельного high-poly нет, но сетка `≥ 250k △`, AO/Cavity запекается с неё самой (gutter `16 px`, чанки `262,144`).

## 4. Ускорение и расширение через TRELLIS.3 `CuMesh` (`ui/cumesh_ops.py`)
- **GPU BVH Tier-0 в Методе 1 (`use_cumesh_bvh=True`):** глобально ближайшая точка на `CuMesh` BVH принимается напрямую при `cos_align >= min_normal_cos` и `dist <= max_proj_dist_cap` (`99.78–99.91%` текселей); ленивый `cKDTree(k=48)` запускается только для оставшихся `~0.1–0.2%` тонких двусторонних стенок (`1.85×–3.3×` быстрее, `PSNR 52–56 dB`, разница `0.01°`). Метод 2 намеренно оставлен на адаптивном `cKDTree`.
- **GPU UV-развёртка (`uv_method="auto" | "cumesh"`):** кластеризация чартов на GPU (`cone=88°`) + упаковка `Atlas(padding=0, bilinear=True)` с 1-в-1 сохранением вырожденных граней (`validate_preserved_surface == True`).
- **Обратное запекание (`POST /api/tex/unbake_relief`):** переводит OpenGL `+Y` `baked_normal.png` обратно в геометрию через чистый PyTorch-CUDA трилинейный мип-фолбэк `_torch_texture.py` (без `nvdiffrast`), с обязательной пред-очисткой non-manifold/вырожденных граней после `position-weld` и вертикальным флипом PNG (`row=0` → `v=1`). По умолчанию `solver="gn"`.
- **GPU ремонт и DC-ремеш (`POST /api/mesh/postprocess`):** использует безопасное заполнение дыр `_fill_holes_safe_gpu` (`torch.float64` центроиды вместо бага `CUB DeviceSegmentedReduce::Sum(Vec3f)` в `clean_up.cu`) и финальный manifold-проход после `simplify`/`remesh_narrow_band_dc`.
