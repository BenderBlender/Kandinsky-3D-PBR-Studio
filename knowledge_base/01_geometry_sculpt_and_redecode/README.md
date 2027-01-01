# `01_geometry_sculpt_and_redecode` — Обзор для человека

> Визуальная версия для печати: [`README_RU.pdf`](README_RU.pdf)

Этот скилл описывает, как получать **watertight 3D-скульпты до 1.5M треугольников** и быстро перегонять их в лёгкие `100k–125k` копии под текстурирование без повторного расчёта нейросети.

## Что внутри
- `SKILL.md` — пошаговый пайплайн от концепта до `1.5M` и `redecode`.
- `guides/TECHNICAL_GUIDE.md` — матрица всех 14 Geo-пресетов и тонкие параметры `FMC 2048³` / R2.
- `guides/EXPERIMENTS_LOG.md` — проверенные цифры по `Space Orc Head`, `Space Orc Armored`, `Big Ben Soldier` и полому моноциклу `Motoruota 1931`.
- `templates/geo_workflows.json` и `reference_code/geo_redecode_recipe.py` — готовые запросы к Studio API.
- `examples/` — лёгкие превью пайплайна (`Space Orc Head`, `Motoruota 1931`).

## Быстрая команда запуска
> «Работай по скиллу [`01_geometry_sculpt_and_redecode/SKILL.md`](SKILL.md). Подбери пресет под **[тип объекта: органика / броня / полый механизм]**, сначала проверь `nvidia-smi` и `/api/status`, затем сделай `ultra` + быстрый `redecode` до `100k–125k`.»
