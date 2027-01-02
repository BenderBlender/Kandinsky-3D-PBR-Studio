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

1. **Обязательные крупные шоты с разных ракурсов (запрет мелких превью `< 640 px`):** всегда осматривайте и показывайте 3D-модели **крупно (`≥ 1024–1500 px` на ракурс или 2-up макро-пары `≥ 1600–1800 px`) со всех сторон** (`Фронт 0°`, `3/4 +45°`, `Справа 90°`, `Сзади 180°`, `Слева 270°` + `Макро` деталей). На мелких плитках теряется микрорельеф и пропускаются дефекты швов, спины, дыр и нормалей.
2. **Осмотр 12 камер (`360° + Макро`) + 6 отдельных `1024×1024` кадров:** вызовите `POST /api/library/items/{job_id}/render_inspection` — `Blender CPU Cycles` (`0` VRAM, `16 spp`, плотное кадрирование) строит крупный лист `4 × 3` (`tile_size=768`, `3072×2388`) **и сохраняет 6 отдельных `1024×1024` шотов в `preview/closeup_shots/`** (`urls.closeup_shots`).
3. **4-view CPU Cycles лист (`preview/clay_sheet.png`, `preview/pbr_sheet.png`):** быстрый вспомогательный превью-лист (**не** заменяет крупные ракурсы!).
4. **Проверка в офлайн Three.js `0.170.0` вьюере:**
   - `Flat Color` (unlit) — чистая оценка альбедо без бликов и света;
   - `X-Ray` — рентген внутренних полостей и флоатеров;
   - `Normals` / `Clay` / `MatCap` — чистота геометрии и карты нормалей;
   - `AO` (`GTAOPass`) и `UV` (шахматка) — поиск растяжек и швов;
   - **A/B Split-Screen** — сравнение `SuperTex` vs `UltraTex` или `125k` vs `4K Normal` vs `1.5M UV`.
5. **Освобождение GPU:** по завершении серии генераций вызовите `POST /api/worker/unload`.
6. **Единая библиотека (`ui/library.py`):** все версии (`Coarse › Detail › Ретопо › PBR › +4K Norm › PBR 1.5M`) группируются алгоритмом Union-Find в одну карточку модели.

---

## Навигация

- **[`AGENTS.md`](AGENTS.md)** — безопасность порта `7868`, `0-VRAM` превью и изоляция тестов `KANDINSKY3D_LIBRARY_DIR`.
- **[`README.md`](README.md)** — человеческий обзор осмотра и вьюера.
- **[`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md)** — карта discovery/generation/library/tools API и режимы вьюера.
- **[`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md)** — проверенные контракты и регрессии QA (`137a976`, `v4.0`, `40` тестов).
- **[`templates/qa_checklist.json`](templates/qa_checklist.json)** · **[`reference_code/studio_qa_client.py`](reference_code/studio_qa_client.py)** · **[`examples/README.md`](examples/README.md)** · **[`README_RU.pdf`](README_RU.pdf)**.
