# `02_dual_engine_pbr_texturing` — Инструкция для агента

Перед запуском текстурирования прочитайте [`SKILL.md`](SKILL.md) и [`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md).

## Жёсткие инварианты VRAM и качества
- **`Kandinsky3D-tex` (`25.24 GiB`):** строго `tex_offload="sequential"` (`~10.3–14 GB` VRAM) и `tex_dtype="bfloat16"`. **`tex_offload="model"` даёт OOM на 24 GB RTX 4090, `float16` не поддерживается CogView4.**
- **Канонический индекс фронта в Kandinsky орто-порядке:** `0=Left, 1=Back, 2=Right, 3=Front`. Усиление фронтального референса и `SH9 De-lit` обязаны идти на **`front_view_idx = 3`** (баг индекса `0` исправлен в v4.0).
- **4-ракурсный `Turnaround`:** `side_image_paths` должен содержать ровно `0` или `3` пути (`[Right, Back, Left]`), иначе API вернёт `400`.
- **Порог силуэта:** `UltraTex` останавливает запекание при `min IoU < 0.97` — не отключайте эту проверку без явной причины.
- **Лицензии весов (помнить при коммерции):** `FLUX.2-klein-base-9B` — **FLUX Non-Commercial License**; `4x-UltraSharp` — **CC BY-NC-SA 4.0**. Веса не входят в git и помечены `local_only`.
- Все временные файлы — строго в `.tmp/`, без правок апстрима `Kandinsky3D/`.
