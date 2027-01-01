# Журнал проверенных экспериментов (`04_visual_qa_12cam_and_studio_api`)

- **12-камерный CPU-осмотр (`render_inspection`):** внедрён в коммите `137a976` (`Blender 4.1.1 CPU Cycles`, `16 spp`, 4 area-лампы, сетка `4 × 3` — 8 азимутов + `+75°` + `-30°` + 2 макро, `0` VRAM). Эталонный пример — `examples/v4_inspection_12cam_zombie.jpg` (`Orange Zombie`, база `v3.x`, `tex_20270101_105630_bfee81`).
- **Регрессии QA (`v4.0`):** исправлен индекс усиления фронтального референса (`0=Left` → `3=Front`), добавлен `Flat Color`, убран позитивный boost cavity на PBR-рёбрах (`maxPositiveBoost=0.0`), внедрён VRAM-мьютекс и кросс-джоб UV-кэш по `sha256`.
- **Охват автотестов репозитория:** `40` базовых тестов (`test_api_and_presets`: `5`, `test_challenger_probes`: `15`, `test_highpoly_pbr`: `4`, `test_library_unified`: `4`, `test_supertex_and_ultratex`: `12`) + новый CPU-набор `test_funes_and_kb.py`.
