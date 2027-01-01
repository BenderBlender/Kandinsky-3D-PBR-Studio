# Техническое руководство (`04_visual_qa_12cam_and_studio_api`)

## 1. Эндпоинты Studio (`http://127.0.0.1:7868`)

| Категория | Метод и путь | Назначение |
|---|---|---|
| Discovery | `GET /api/capabilities` (`/api/agent-manifest`) | Манифест студии, инварианты, пресеты, `knowledge_base`, `project_memory` |
| Discovery | `GET /api/knowledge-base` | Реестр скиллов `knowledge_base/` и конфиг `Funes-Pro` |
| Discovery | `GET /api/presets` | `GEO_PRESETS`, `TEX_PRESETS`, `PRESET_SELECTION_GUIDE` |
| Discovery | `GET /api/root-agents.md` | Корневой `AGENTS.md` |
| Discovery | `GET /api/agents.md` | Справочник API `README_AGENTS.md` |
| Discovery | `GET /api/status` | `nvidia-smi`, состояние воркера, модели, диски |
| Generation | `POST /api/geo/run` / `/api/tex/run` / `/api/ultratex/run` | Запуск геометрии, `SuperTex 4K` или `UltraTex FLUX.2` |
| Generation | `POST /api/tex/enhance_highpoly` | Метод 1 (`4K Normal/AO`) и Метод 2 (`1.5M UV`) |
| VRAM | `POST /api/worker/unload` / `/api/worker/stop` | Выгрузка моделей или остановка GPU-воркера |
| Library & QA | `GET /api/library/models` · `GET /api/library/items/{job_id}` | Единые карточки Union-Find и детали задачи |
| Library & QA | `POST /api/library/items/{job_id}/render_preview` | 4-view `clay_sheet.png` / `pbr_sheet.png` (CPU Cycles, 0 VRAM) |
| Library & QA | `POST /api/library/items/{job_id}/render_inspection` | **12 камер `360° + Макро`** (`4 × 3`, CPU Cycles `16 spp`, 0 VRAM) |
| Library & QA | `POST /api/library/items/{job_id}/thumbnail` | Сохранение снимка из Three.js в обложку карточки |

## 2. Режимы офлайн Three.js `0.170.0` вьюера
- Вендорные файлы лежат локально в `ui/static/vendor/` (`0` CDN/интернета).
- **7 режимов + Flat Color:** `PBR`, `Flat Color` (unlit `MeshBasicMaterial`, `NoToneMapping`), `Clay` (4 материала), `MatCap` (5 карт), `Wire`, `AO` (`GTAOPass`), `Normals`, `UV` (шахматка).
- **Лайтбокс `#imgLightboxModal`:** зум `200%`, навигация `Esc` / `←` / `→` для детального разбора 12-камерных листов и 4K-карт.
- **Камера:** 8 пресетов макро/`360°`, кнопки `Left` / `Right` / `Низ`, синхронизированное **A/B Split-Screen** сравнение версий.

## 3. Автотесты студии (`tests/`)
- **CPU-безопасные (можно запускать даже при занятом GPU):** `tests/test_funes_and_kb.py`, `tests/test_api_and_presets.py`, `tests/test_library_unified.py`.
- **Требуют CUDA / весов `~10.5 GB` (не запускать при занятом RTX 4090):** `tests/test_supertex_and_ultratex.py`, `tests/test_highpoly_pbr.py`.
