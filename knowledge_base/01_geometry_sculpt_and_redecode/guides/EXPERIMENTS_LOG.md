# Журнал проверенных экспериментов (`01_geometry_sculpt_and_redecode`)

Все значения взяты напрямую из `metadata.json` реальных прогонов студии на **NVIDIA RTX 4090 (24 GB)** (зафиксированы в `README.md` и `KANDINSKY3D_AUDIT.md`).

| Проект | Стадия / Пресет | Полигоны / Вершины | Время (4090) | Проверенные метрики |
|---|---|---:|---:|---|
| `space_orc_head_ultra` | `ultra_print` | `1,500,000 △` / `749,970 V` | `534.3 s` | Watertight: **Да**, Boundary: `0`, Non-Manifold: `0`, Self-Intersections (BVH): **`0`** |
| `space_orc_head_ultra` | `redecode_for_tex_100k` | `125,000 △` / `62,470 V` | **`17.9 s`** (`12.41 s` декод) | Watertight: **Да**, Non-Manifold: `0` (без пересчёта DiT) |
| `space_orc_armored_ultra` | `ultra_print` | `1,497,858 △` / `748,359 V` | `429.8 s` | Watertight: **Да**, Boundary: `0`, Non-Manifold: `0`, Self-Intersections: `19` |
| `space_orc_armored_ultra` | `redecode_for_tex_100k` | `123,172 △` / `61,016 V` | **`15.7 s`** (`11.37 s` декод) | Watertight: **Да**, Non-Manifold: `0` |
| `big_ben_soldier` | `ultra_print` (RGB + `RMBG-2.0`) | `1,480,486 △` / `738,733 V` | `440.6 s` | Watertight: **Да**, Boundary: `0`, Non-Manifold: `0` |
| `big_ben_soldier` | `redecode_for_tex_100k` | `114,486 △` / `55,727 V` | **`12.3 s`** (`7.98 s` декод) | Watertight: **Да**, Non-Manifold: `0` |
| `motoruota_1931` | `hard_surface_armor` | `787,366 △` / `390,367 V` | `362.0 s` | Watertight: **Да**, Non-Manifold: `0`, сквозной просвет обода/рамы/мотора сохранён |
| `motoruota_1931` | `redecode` (`for_texture_100k`) | `115,278 △` / `55,465 V` | **`10.7 s`** (`10.54 s` декод) | Чистые тонкие спицы руля и контуры мотора |

### Ключевые выводы
1. Все 4 эталонных объекта дали **watertight = Да, non-manifold = 0**.
2. Быстрый `redecode` экономит **~7–9 минут** на каждой смене полигонажа (`10.7–17.9 с` вместо `362–534 с`).
3. Для полых механизмов (`Motoruota 1931`) `hard_surface_armor` с пониженным `fmc_iso=0.15` чисто сохраняет сквозные зазоры.
