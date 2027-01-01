---
name: highpoly-relief-normal-ao-uv
description: Восстановление микрорельефа 1.5M треугольников в PBR-пайплайне (ui/highpoly_pbr.py): Метод 1 (4K OpenGL +Y Normal Map + Lengyel VEC4 TANGENT на 100k–125k меше), Метод 2 (seam-safe перенос 4K/8K UV на полные 1.5M △, 0 растянутых граней), 26-лучевой 4K AO/Cavity, ORM и glTF occlusionTexture. Активируйте при запекании нормалей, переносе UV или диагностике швов и тангентов.
version: "1.0"
updated: "2027-01-01"
agents: [neon, astra, studio]
status: active
---

# `03_highpoly_relief_normal_ao_uv` — Рельеф `1.5M → 4K/8K PBR`, Normal, AO и Cavity

Движок [`ui/highpoly_pbr.py`](../../ui/highpoly_pbr.py) устраняет главный компромисс AI 3D-генерации — потерю пор, шрамов, резьбы и фасок при децимации сетки до `100k–125k △` под `xatlas`.

---

## Выбор метода

| Задача | Метод | Выходной файл | Время / VRAM (4090) |
|---|---|---|---|
| **Игры, WebGL, Blender, реальное время** | **Метод 1:** `4K OpenGL Normal (+Y)` + Lengyel `TANGENT` + `AO/Cavity/ORM` | `textured_normal_4k.glb` (`114k–125k △`, `32–46 MB`) | **`16.6–24.7 с`** / `2.7 GB` |
| **Кино, макро-рендеры, 3D-печать** | **Метод 2:** `Seam-Safe 4K/8K UV Transfer` на полные `1.5M △` | `highpoly_textured_4k.glb` (`1.48M–1.50M △`, `64–80 MB`) | **`12.0–12.9 с`** / `2.5 GB` |

### Порядок запуска через API
- Включается автоматически при передаче `bake_normal_from_highpoly=True`, `export_highpoly_pbr=True`, `bake_ao_cavity=True` в `/api/tex/run` или `/api/ultratex/run`.
- Либо отдельно поверх существующего результата через **`POST /api/tex/enhance_highpoly`**.

---

## Навигация

- **[`AGENTS.md`](AGENTS.md)** — критичные математические и CUDA-инварианты (`L`-нормализация, знак `TANGENT`, тайловый `8K`).
- **[`README.md`](README.md)** — простое объяснение двух методов.
- **[`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md)** — проекция Эриксона, `cKDTree` + перепроецирование швов, 26-лучевой купол Фибоначчи AO и `self-HighPoly`.
- **[`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md)** — реальные замеры (`Space Orc Head`, `Space Orc Armored`, `Big Ben Soldier`).
- **[`templates/enhance_highpoly.json`](templates/enhance_highpoly.json)** · **[`reference_code/verify_glb_maps.py`](reference_code/verify_glb_maps.py)** · **[`examples/README.md`](examples/README.md)** · **[`README_RU.pdf`](README_RU.pdf)**.
