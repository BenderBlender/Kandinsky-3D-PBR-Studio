---
name: geometry-sculpt-and-redecode
description: Генерация 3D-геометрии Kandinsky3D-geo (8.77B, 2048³ Sparse Marching Cubes), матрица 14 Geo-пресетов, поэтапные режимы (coarse_only -> detail_from_coarse_latents -> redecode за 8–18 с), полая hard-surface топология, правила DINOv3 grayscale/RMBG-2.0 и R2-контроли. Активируйте при создании новых мешей, подборе плотности сетки или пересборке детализации из сохранённых латентов.
version: "1.0"
updated: "2027-01-01"
agents: [neon, astra, studio]
status: active
---

# `01_geometry_sculpt_and_redecode` — Геометрия `2048³`, пресеты и быстрый `redecode`

Скилл описывает рабочий конвейер генерации геометрии **`ai-forever/Kandinsky3D-geo`** (`13.67 GiB`, Coarse DiT + Detail DiT + Coarse/Detail VAE) на **Windows + RTX 4090 (24 GB VRAM)** через Kandinsky3D Studio (`http://127.0.0.1:7868`).

---

## Быстрый порядок работы

1. **Проверка среды и GPU:** убедитесь, что `nvidia-smi` свободен (нет активной задачи владельца), а сервер отвечает на `GET /api/status` (`models.geo.downloaded=true`, `models.dino.downloaded=true`).
2. **Подготовка входа:**
   - PNG с прозрачностью (`*_rgba.png`): оставляйте `remove_background=false`.
   - RGB-изображение без альфы: ставьте `remove_background=true` (задействует `RMBG-2.0`).
   - Помните: **DINOv3 переводит вход в grayscale** (`coarse_luma=True`, `detail_luma=True`) — контраст силуэта и читаемость форм важнее цветового шума.
3. **Разведка силуэта:** начните с `coarse_preview` (`10–20 с`, `~12.5 GB`) или `draft_fast` (`20–35 с`, `50k △`, `~14.5 GB`).
4. **Финальный скульпт (один проход DiT):** выберите `hard_surface_armor` (`800k △`, `fmc_iso=0.15`), `hero_sculpt_face` (`1.0M △`) или `ultra_print` (`1.5M △` + `run_intersection_audit=True`).
5. **Итерации БЕЗ повторного расчёта DiT:**
   - Другие опорные воксели / `coarse_fmc_iso` → `mode="detail_from_coarse_latents"` (`reanchor_from_latents`, `35–55 с`).
   - Лёгкая копия `100k–125k △` под `xatlas` UV → `mode="redecode"` (`redecode_for_tex_100k`, **`8–18 с`**).
6. **Контроль и журнал:** проверьте `clay_sheet.png` (0-VRAM Blender CPU Cycles), число `boundary`/`non_manifold`/`self_intersections` и допишите замеры в [`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md).

---

## Навигация

- **[`AGENTS.md`](AGENTS.md)** — ограничения среды и обязательные инварианты RTX 4090.
- **[`README.md`](README.md)** — краткий обзор и быстрый промпт для человека.
- **[`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md)** — полная таблица 14 Geo-пресетов, скрытых параметров DINOv3/VAE/FMC/CUDA-ремонта и R2-контролей.
- **[`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md)** — реальные замеры (`Space Orc Head`, `Space Orc Armored`, `Big Ben Soldier`, `Motoruota 1931`).
- **[`templates/geo_workflows.json`](templates/geo_workflows.json)** — готовые JSON-тела для `POST /api/geo/run`.
- **[`reference_code/geo_redecode_recipe.py`](reference_code/geo_redecode_recipe.py)** — чистый Python-скрипт запуска `draft → ultra → redecode`.
- **[`examples/README.md`](examples/README.md)** · **[`README_RU.pdf`](README_RU.pdf)**.
