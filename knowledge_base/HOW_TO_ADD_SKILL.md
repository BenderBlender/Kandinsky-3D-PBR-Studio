# Стандарт создания нового скилла-проекта (`HOW_TO_ADD_SKILL.md`)

Этот документ задаёт **строгий единый контракт** для добавления новых скиллов в `M:\Neyrosety\Kandinsky3D-geo\knowledge_base\`: любой агент должен действовать ровно по этому стандарту.

---

## 1. Именование папки

- Используйте формат **`NN_<english_snake_case_slug>`** — только латиница, цифры и подчёркивание (без кириллицы и пробелов).
- Проверьте последний номер в [`INDEX.md`](INDEX.md) и возьмите следующий (`06`, `07`, `08`...).
- Примеры хороших имён:
  - `06_turnaround_multiview_pipeline` — 4-ракурсные входы и согласованность ракурсов
  - `07_game_ready_lod_export` — оптимизация, LOD и экспорт в Unreal/Unity/Blender

---

## 2. Обязательная структура папки

Скопируйте скелет из [`_template_project_skill/`](_template_project_skill/) в `knowledge_base/NN_<slug>/` (байтовым копированием, **без hardlinks/symlinks**) и заполните каждый файл:

```text
NN_<slug>/
├── SKILL.md                  # Главный документ с YAML frontmatter и пошаговым пайплайном
├── AGENTS.md                 # Быстрый роутер + жёсткие ограничения среды (.tmp, 24 GB VRAM, апстрим)
├── README.md                 # Человеческое описание: когда брать, что внутри, примеры команд
├── README_RU.pdf             # Визуальный A4 PDF с примерами (генерируется _build_pdfs.mjs)
├── roles/
│   ├── NEON_ROLE.md          # Что делает главный агент-оркестратор
│   └── ASTRA_ROLE.md         # Что делает исполнитель / субагент проверки
├── guides/
│   ├── TECHNICAL_GUIDE.md    # Настройки, формулы, пресеты, ограничения VRAM и движка
│   └── EXPERIMENTS_LOG.md    # Журнал проверенных прогонов (job_id, параметры, метрики, вывод)
├── templates/                # Готовые JSON/REST запросы и шаблоны конфигов
├── reference_code/           # Чистые воспроизводимые скрипты (без весов и .venv)
└── examples/                 # Лёгкие превью JPG/PNG (< 2 МБ) + README.md со ссылками на library/
```

### Обязательный YAML frontmatter для `SKILL.md`

```yaml
---
name: <kebab-case-skill-name>
description: <Краткое описание (1–3 предложения): какие задачи решает скилл и когда его активировать.>
version: "1.0"
updated: "YYYY-MM-DD"
agents: [neon, astra, studio]
status: draft   # draft | active | deprecated
---
```

---

## 3. Куда что сохранять (`knowledge_base/` vs `library/` vs `.tmp/`)

| Что | Куда сохранять | Ограничения |
|---|---|---|
| Текст, гайды, логи, шаблоны `.md`/`.txt`/`.json` | `M:\Neyrosety\Kandinsky3D-geo\knowledge_base\NN_<slug>\` | UTF-8 без BOM |
| Лёгкие превью `.jpg`/`.png` для HTML и PDF | `...\knowledge_base\NN_<slug>\examples\` | До 2 МБ на файл, обязателен `examples\README.md` |
| Эталонные скрипты без весов и зависимостей | `...\knowledge_base\NN_<slug>\reference_code\` | Чистый Python / JS / PS |
| **Сгенерированные `.glb`, `.obj`, `.pt`, 4K/8K карты, `metadata.json`** | **`M:\Neyrosety\Kandinsky3D-geo\library\projects\<project>\<job_id>\`** | Никаких `.glb`/`.pt`/весов в `knowledge_base\`! |
| **Веса моделей и кэш Hugging Face** | **`M:\Neyrosety\Kandinsky3D-geo\models\`** (`_hf_cache\`) | Запрещено писать на `C:` |
| **Временные файлы, `TEMP`/`TMP`, профили Chrome, кэш Triton** | **`M:\Neyrosety\Kandinsky3D-geo\.tmp\`** | Ничего не писать на `C:` |
| **Копирование любых файлов** | Только байтовое копирование (`shutil.copy2` / `Copy-Item`) | **Запрещены жёсткие и символические ссылки!** |

---

## 4. Сборка `README_RU.pdf` и `00_Knowledge_Base_Guide_RU.pdf`

Сборщик [`_build_pdfs.mjs`](_build_pdfs.mjs) работает автономно на **Node 24** + локальном **Chrome** (или Edge) по CDP — без `node_modules` и без нагрузки на GPU:

1. Создайте HTML-исходник `knowledge_base\_pdf_src\NN_<slug>.html` по образцу существующих файлов (светлая типографика `'Segoe UI', Arial, sans-serif`, картинки по относительному пути `../NN_<slug>/examples/...`).
2. Добавьте строку нового скилла в таблицу `knowledge_base\_pdf_src\catalog.html`.
3. Запустите генерацию из корня проекта:
   ```powershell
   $env:TEMP = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
   $env:TMP = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
   $env:TMPDIR = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
   node M:\Neyrosety\Kandinsky3D-geo\knowledge_base\_build_pdfs.mjs
   ```
   (Либо выборочно: `node knowledge_base/_build_pdfs.mjs catalog NN_<slug>`.)
4. Обязательно визуально проверьте сгенерированные страницы PDF (читаемость кириллицы, отсутствие обрезанных таблиц и сломанных картинок).

---

## 5. Регистрация в проекте

1. Обновите [`knowledge_base/INDEX.md`](INDEX.md) — новая строка в таблице скиллов.
2. Обновите [`knowledge_base/README.md`](README.md) — запись в дереве и списке.
3. Пересоберите `knowledge_base/00_Knowledge_Base_Guide_RU.pdf` командой выше.
4. Добавьте 1 строку-указатель в корневой [`AGENTS.md`](../AGENTS.md) (удерживая общий размер файла `< 24 KB`).
5. Запустите CPU-проверку: `.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_funes_and_kb -v`.

---

## 6. Готовые промпты для владельца

### Вариант А — Создать новый скилл
> «Изучи `M:\Neyrosety\Kandinsky3D-geo\knowledge_base\HOW_TO_ADD_SKILL.md` и `INDEX.md`. Создай следующий по номеру скилл-проект для: **[тема]**. Возьми структуру из `_template_project_skill`, заполни `SKILL.md`, `AGENTS.md`, `README.md`, роли, тех. гайд, шаблоны и журнал реальных замеров. Тяжёлые файлы держи в `library/`, превью (< 2 МБ) — в `examples/`, пересобери `README_RU.pdf` и `00_Knowledge_Base_Guide_RU.pdf`.»

### Вариант Б — Пополнить существующий скилл новыми замерами
> «Открой `knowledge_base/02_dual_engine_pbr_texturing/`, запиши проверенные результаты `job_id` из `library/projects/.../metadata.json` в `guides/EXPERIMENTS_LOG.md`, обнови рекомендации и пересобери `README_RU.pdf`.»
