---
name: visual-qa-12cam-and-studio-api
description: Неслепой визуальный контроль 3D-моделей (0-VRAM Blender 4.1.1 CPU Cycles 4-view листы и 12-камерный осмотр 360° + Макро), диагностические режимы офлайн Three.js 0.170.0 (Flat Color, PBR, Clay, MatCap, Normals, AO, UV, A/B split), единая библиотека Union-Find и REST-автоматизация Kandinsky3D Studio (http://127.0.0.1:7868). Активируйте при проверке качества моделей или скриптовой оркестрации Studio.
version: "1.0"
updated: "2027-01-01"
agents: [neon, astra, studio]
status: active
---

# `04_visual_qa_12cam_and_studio_api` — Визуальная QA (`12 камер`), Three.js и REST API

Никогда не принимайте модель по одному фронтальному превью. Этот скилл задаёт **обязательный 0-VRAM цикл осмотра** и безопасный REST-контракт работы с **Kandinsky3D Studio (`http://127.0.0.1:7868`)**.

---

## Обязательный цикл визуальной приёмки

1. **4-view CPU Cycles лист (`preview/clay_sheet.png`, `preview/pbr_sheet.png`):** рендерится встроенным `Blender 4.1.1` на **CPU (`0` VRAM)** — безопасен даже во время GPU-рендера.
2. **Осмотр 12 камер (`360° + Макро`):** вызовите `POST /api/library/items/{job_id}/render_inspection` — `Blender CPU Cycles` (`16 spp`, 4 area-лампы) строит сетку `4 × 3`: **8 азимутов + верх `+75°` + низ `-30°` + 2 макро-вида**.
3. **Проверка в офлайн Three.js `0.170.0` вьюере:**
   - `Flat Color` (unlit) — чистая оценка альбедо без бликов и света;
   - `Normals` / `Clay` / `MatCap` — чистота геометрии и карты нормалей;
   - `AO` (`GTAOPass`) и `UV` (шахматка) — поиск растяжек и швов;
   - **A/B Split-Screen** — сравнение `SuperTex` vs `UltraTex` или `125k` vs `4K Normal` vs `1.5M UV`.
4. **Освобождение GPU:** по завершении серии генераций вызовите `POST /api/worker/unload`.
5. **Единая библиотека (`ui/library.py`):** все версии (`Coarse › Detail › Ретопо › PBR › +4K Norm › PBR 1.5M`) группируются алгоритмом Union-Find в одну карточку модели.

---

## Навигация

- **[`AGENTS.md`](AGENTS.md)** — безопасность порта `7868`, `0-VRAM` превью и изоляция тестов `KANDINSKY3D_LIBRARY_DIR`.
- **[`README.md`](README.md)** — человеческий обзор осмотра и вьюера.
- **[`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md)** — карта discovery/generation/library/tools API и режимы вьюера.
- **[`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md)** — проверенные контракты и регрессии QA (`137a976`, `v4.0`, `40` тестов).
- **[`templates/qa_checklist.json`](templates/qa_checklist.json)** · **[`reference_code/studio_qa_client.py`](reference_code/studio_qa_client.py)** · **[`examples/README.md`](examples/README.md)** · **[`README_RU.pdf`](README_RU.pdf)**.
