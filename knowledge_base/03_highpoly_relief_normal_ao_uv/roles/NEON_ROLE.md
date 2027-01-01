# Роль Неона / директора конвейера (`03_highpoly_relief_normal_ao_uv`)

1. Убедитесь, что для пары `low`/`high` есть оба артефакта: `redecode` `100k–125k` и исходный `ultra` `1.5M` (или включите `self-HighPoly AO`, если сетка `≥ 250k △`).
2. Выберите Метод 1 (игры/веб/Blender) или Метод 2 (кино/макро/печать), либо оба сразу.
3. Проверьте `nvidia-smi` перед GPU-запеканием (`~2.5–2.7 GB` VRAM на `12–25 с`).
4. Проверьте метрики `fallback_texels`, `mean_projection_dist`, `stretched_uv_faces`, `mean_ao` и визуально сравните чистый рельеф на `2×3` макро-рендере.
5. Внесите цифры в [`../guides/EXPERIMENTS_LOG.md`](../guides/EXPERIMENTS_LOG.md).
