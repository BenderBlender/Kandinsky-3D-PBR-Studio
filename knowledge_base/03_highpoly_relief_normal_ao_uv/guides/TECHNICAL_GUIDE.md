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
