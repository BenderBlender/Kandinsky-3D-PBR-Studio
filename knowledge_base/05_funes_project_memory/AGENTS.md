# `05_funes_project_memory` — Инструкция для агента

Перед использованием или обслуживанием локальной памяти прочитайте [`SKILL.md`](SKILL.md) и [`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md).

## Жёсткие правила изоляции
- **Автономный режим (`shared_engine=false`):** бинарник `bin\funes.exe`, модели `models\hub\` и база `home\` лежат строго внутри `M:\Neyrosety\Kandinsky3D-geo\work\funes\`. Не привязывайте этот проект к `work\funes\` других проектов.
- **Никогда не запускайте `funes.exe` напрямую вне `tools\funes_pro.py`** (иначе создаётся `C:\Users\Djonny_Work\.funes\install-id`).
- Не трогайте глобальные конфиги (`~/.gemini/config/`, `~/.codex/`, `~/.funes`).
- В `Stop`-хуках и фоновых запусках **не передавайте `--yes` (`--full`)** — бюджетный проход по 60 с сразу пишет все строки и BM25, а тяжёлый хвост `Tier::ToolResult` доэмбеддивается порциями.
- Всегда проверяйте плашку `[⚠ PROJECT ARCHIVE GUARD ...]` и метки `⚠ СТАРШЕ AGENTS.md` — архивные чаты никогда не переопределяют `AGENTS.md`.
- Сырые чаты в `work\funes\` и `.claude\settings.local.json` должны оставаться в `.gitignore`.
