# `02_dual_engine_pbr_texturing` — Обзор для человека

> Визуальная версия для печати: [`README_RU.pdf`](README_RU.pdf)

Два движка PBR-текстурирования в одной студии: **экономичный `SuperTex 4K`** и **ультра-детальный `UltraTex FLUX.2 9B FP8`** (включая честный `8K UV` и 4-сторонний `Turnaround`).

## Что внутри
- `SKILL.md` — быстрое дерево выбора между `SuperTex 4K` и `UltraTex FLUX.2`.
- `guides/TECHNICAL_GUIDE.md` — полная матрица пресетов и внутреннее устройство обоих движков.
- `guides/EXPERIMENTS_LOG.md` — измеренная эволюция `Orange Zombie` от `v3.x` до `UltraTex 8K` (`24.0M` текселей) и `Space Orc Head` (`SuperTex 4K v4.2`).
- `templates/pbr_requests.json` и `reference_code/dual_engine_compare.py` — готовые API-запросы.
- `examples/` — превью эволюции, `TexVerse G-Buffer` и 4-ракурсный лист `8K PBR`.

## Быстрая команда запуска
> «Работай по скиллу [`02_dual_engine_pbr_texturing/SKILL.md`](SKILL.md). Сравни варианты под **[объект]** (`SuperTex 4K` vs `UltraTex Hero 1536 / Ultra 8K`), проверь `nvidia-smi` и `/api/status`, затем запусти выбранный движок с `bake_normal_from_highpoly=true` и `bake_ao_cavity=true`.»
