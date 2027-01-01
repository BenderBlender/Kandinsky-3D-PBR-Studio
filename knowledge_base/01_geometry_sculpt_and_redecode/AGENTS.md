# `01_geometry_sculpt_and_redecode` — Инструкция для агента

Перед запуском геометрии прочитайте [`SKILL.md`](SKILL.md), [`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md) и [`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md).

## Жёсткие правила среды
- `geo_offload="staged"` (`pinned_cpu_offload=None`, пик `~15.6–22.5 GB`), `geo_dtype="float16"`.
- `TORCH_COMPILE_DISABLE=1`; `TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` строго в `M:\Neyrosety\Kandinsky3D-geo\.tmp`.
- Не редактируйте апстрим `Kandinsky3D/`. Все `.glb` и `.pt` хранятся в `library/projects/<project>/<job_id>/`.
- Не запускайте GPU-задачу, если `nvidia-smi` показывает активную нагрузку владельца, и не останавливайте работающий сервер `7868`.
- **Никогда** не пересчитывайте Coarse/Detail DiT заново только ради смены `n_faces` или `fmc_iso`: используйте `redecode` на сохранённом `detail_latents.pt`.
