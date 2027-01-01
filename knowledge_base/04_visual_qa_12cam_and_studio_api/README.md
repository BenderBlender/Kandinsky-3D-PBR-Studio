# `04_visual_qa_12cam_and_studio_api` — Обзор для человека

> Визуальная версия для печати: [`README_RU.pdf`](README_RU.pdf)

Как быстро осматривать каждую 3D-модель со всех 360°, находить дефекты снизу/на швах без расхода видеопамяти и управлять студией скриптами.

## Что внутри
- `SKILL.md` — обязательный цикл осмотра (`4-view` + `12 камер 360° + Макро` + Three.js режимы).
- `guides/TECHNICAL_GUIDE.md` — карта эндпоинтов HTTP API и режимов вьюера.
- `guides/EXPERIMENTS_LOG.md` — проверенные регрессии QA и сводка автотестов.
- `reference_code/studio_qa_client.py` — лёгкий Python-клиент (`status`, `capabilities`, `knowledge-base`, `render_inspection`).
- `examples/` — пример листа `12 камер` (`Orange Zombie`) и вид Three.js вьюера (`Space Orc Head 4K Normal`).
