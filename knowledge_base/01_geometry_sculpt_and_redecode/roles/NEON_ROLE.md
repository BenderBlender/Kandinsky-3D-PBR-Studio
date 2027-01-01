# Роль Неона / директора конвейера (`01_geometry_sculpt_and_redecode`)

1. Проверьте `nvidia-smi` и `GET /api/status` (доступность `geo`, `dino`, и при RGB-входе — `rmbg`).
2. Определите тип входа (RGBA с альфой vs RGB) и подберите пресет по матрице в [`../guides/TECHNICAL_GUIDE.md`](../guides/TECHNICAL_GUIDE.md).
3. Для дорогих запусков (`ultra_print` на 7–9 минут) сначала проверьте силуэт на `draft_fast` или `coarse_preview`, затем запускайте полный проход без тихих понижений шагов.
4. Обязательно сохраняйте промежуточные латенты (`save_latents=True`), чтобы мгновенно получать `100k–125k` меш через `redecode`.
5. После проверки `clay_sheet.png` передайте `source_job_id` в скилл `02_dual_engine_pbr_texturing` и запишите фактические метрики в [`../guides/EXPERIMENTS_LOG.md`](../guides/EXPERIMENTS_LOG.md).
