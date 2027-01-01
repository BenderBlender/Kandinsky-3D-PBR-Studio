# Роль Неона / директора конвейера (`02_dual_engine_pbr_texturing`)

1. Проверьте `nvidia-smi`, `GET /api/status` и наличие локальных весов нужного движка (`tex` + `upscale` для SuperTex, `ultratex` для UltraTex).
2. Выберите движок по задаче (быстрый `rebake_def` / органика SH9 → `SuperTex 4K`; максимум точности / 4 стороны / 8K → `UltraTex FLUX.2`).
3. Для `UltraTex` убедитесь, что `source_job_id` указывает на геометрию (`redecode` `100k–125k` для скорости или полную сетку, если нужно без ретопо), а `side_image_paths` имеет ровно 0 или 3 элемента.
4. Предупредите владельца про некоммерческий статус весов `FLUX.2` / `4x-UltraSharp`, если задача коммерческая.
5. Проверьте телеметрию `tex_stats` и передайте результат на 12-камерный осмотр (`04_visual_qa_12cam_and_studio_api`), записав цифры в [`../guides/EXPERIMENTS_LOG.md`](../guides/EXPERIMENTS_LOG.md).
