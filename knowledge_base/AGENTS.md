# `knowledge_base/` — Инструкция по умолчанию для всех агентов

Вы открыли **Базу знаний скиллов-проектов** репозитория `M:\Neyrosety\Kandinsky3D-geo` (**Kandinsky3D Studio v4.0**).

## Куда идти сразу

1. **Применить готовый конвейер (геометрия, PBR, запекание рельефа, визуальная проверка, память):**
   - Откройте **[`INDEX.md`](INDEX.md)** и выберите нужную папку `NN_<slug>/`.
   - Прочитайте её `AGENTS.md`, `SKILL.md` и профильную роль из `roles/` (`NEON_ROLE.md` или `ASTRA_ROLE.md`).
2. **Создать НОВЫЙ скилл-проект:**
   - Прочитайте **[`HOW_TO_ADD_SKILL.md`](HOW_TO_ADD_SKILL.md)** и скопируйте шаблон из **[`_template_project_skill/`](_template_project_skill/)** (байтовым копированием, без жёстких/символических ссылок).
3. **Вспомнить прошлые отладки, причины решений и тупики:**
   - Используйте скилл **[`05_funes_project_memory/SKILL.md`](05_funes_project_memory/SKILL.md)** или `tools/funes_pro.py recall`. Помните: актуальные правила живут только в корневом `AGENTS.md`, `knowledge_base/INDEX.md` и `README_AGENTS.md`.

## Обязательные правила среды (`Kandinsky3D-geo`)

- **В `knowledge_base/`:** храните только лёгкие текстовые документы (`.md`, `.json`, `.txt`, `.html`), эталонные скрипты без библиотек (`.py`, `.mjs`), A4 PDF-гайды и компактные превью `.jpg`/`.png` (`< 2 МБ` на файл).
- **В `library/` и `models/`:** все тяжёлые `.glb`, `.obj`, `.pt`, `.safetensors`, `.pth`, 4K/8K карты и кэши Hugging Face (`models/_hf_cache/`). Никогда не дублируйте тяжёлые бинарники внутрь `knowledge_base/`.
- **В `.tmp/`:** всегда удерживайте `TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` и профили headless Chrome (`M:\Neyrosety\Kandinsky3D-geo\.tmp\...`). Ноль записей на `C:`!
- **Защита апстрима и ссылок:** никогда не редактируйте `Kandinsky3D/`. Запрещены жёсткие и символические ссылки — только байтовое копирование (`shutil.copy2` / `Copy-Item`).
- **Перед любым GPU-запуском:** проверьте `nvidia-smi` и `GET http://127.0.0.1:7868/api/status`. Если GPU занята задачей владельца, не запускайте параллельную генерацию и не останавливайте сервер `7868` без прямого согласия владельца.
