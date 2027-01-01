# `<NN_skill_slug>` — Инструкция для агента

Вы работаете в проекте `M:\Neyrosety\Kandinsky3D-geo`. Перед выполнением задачи прочитайте:
1. [`SKILL.md`](SKILL.md) — общий конвейер этого скилла.
2. Свой файл роли в `roles/` (`NEON_ROLE.md` или `ASTRA_ROLE.md`).
3. [`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md) и [`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md).

## Обязательные правила среды
- `TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` всегда на `M:\Neyrosety\Kandinsky3D-geo\.tmp` (ноль записей на `C:`).
- `TORCH_COMPILE_DISABLE=1`; `geo_offload="staged"` (`float16`), `tex_offload="sequential"` (`bfloat16`).
- Не редактируйте апстрим `Kandinsky3D/`. Запрещены hardlinks/symlinks — только байтовое копирование.
- Перед GPU-работой проверьте `nvidia-smi` и `GET http://127.0.0.1:7868/api/status`. Не останавливайте сервер `7868` при активных задачах.
- Все результаты и метрики фиксируйте только по реальным `metadata.json`, тестам и визуальному осмотру.
