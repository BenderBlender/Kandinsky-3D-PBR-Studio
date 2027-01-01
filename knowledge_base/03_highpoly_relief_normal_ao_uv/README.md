# `03_highpoly_relief_normal_ao_uv` — Обзор для человека

> Визуальная версия для печати: [`README_RU.pdf`](README_RU.pdf)

Этот скилл возвращает весь микрорельеф с тяжёлого `1.5M`-скульпта на готовые PBR-модели: либо через **4K карту нормалей + AO/Cavity** на лёгкой `100k–125k` сетке (Метод 1), либо переносом **4K/8K UV прямо на честные 1.5M треугольников** без растяжений на швах (Метод 2).

## Что внутри
- `SKILL.md` — сравнение Метода 1 и Метода 2 и точки вызова.
- `guides/TECHNICAL_GUIDE.md` — алгоритмы (`Ericson`, `cKDTree`, `Fibonacci 26 AO`, `ORM`).
- `guides/EXPERIMENTS_LOG.md` — точные ошибки проекции (`0.000046`), число UV-островов и `0 stretched UV faces`.
- `reference_code/verify_glb_maps.py` — быстрая CPU-проверка `normalTexture`, `occlusionTexture` и `TANGENT` внутри `.glb`.
- `examples/` — макро-сравнения `2×3` (`Space Orc Head`, `Space Orc Armored`) и полный комплект 4K PBR-карт.
