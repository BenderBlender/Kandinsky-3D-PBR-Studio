---
name: replace-with-kebab-case-slug
description: <1–3 предложения: какие задачи решает скилл, какие входы/выходы использует и когда его активировать.>
version: "1.0"
updated: "YYYY-MM-DD"
agents: [neon, astra, studio]
status: draft
---

# `<NN_skill_slug>` — Краткое название скилла

Кратко опишите цель конвейера, входы, целевой движок (**Kandinsky3D Studio v4.0**) и ожидаемый результат.

---

## Быстрый порядок работы

1. **Этап 1 — Проверка среды:** убедитесь, что `TEMP`/`TMP`/`TMPDIR` указывают на `.tmp/`, проверьте `nvidia-smi` и `GET http://127.0.0.1:7868/api/status`.
2. **Этап 2 — Подготовка входов и выбор пресета:** опишите входы, роли (`roles/NEON_ROLE.md`, `roles/ASTRA_ROLE.md`) и шаблоны (`templates/`).
3. **Этап 3 — Запуск и контроль:** зафиксируйте проверенные параметры и ограничения `24 GB VRAM`.
4. **Этап 4 — Визуальная QA и журнал:** проверьте листы Blender CPU Cycles / 12 камер `360° + Макро`, запишите измеренные факты и `job_id` в [`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md).
