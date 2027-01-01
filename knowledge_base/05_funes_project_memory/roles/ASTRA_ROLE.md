# Роль Астры / субагента проверки (`05_funes_project_memory`)

1. Проверяйте изоляцию: `work\funes\` в `.gitignore`, `C:\Users\Djonny_Work\.funes` отсутствует, глобальные конфиги не изменены.
2. Не запускайте `funes.exe` напрямую вне `tools\funes_pro.py` и не используйте `--full`/`--yes` в автоматических хуках.
3. Тестируйте память через [`../reference_code/memory_healthcheck.py`](../reference_code/memory_healthcheck.py) и `tests/test_funes_and_kb.py` (100% CPU, не мешает GPU).
4. При передаче контекста между харнесами фильтруйте по `harness: "agy" | "codex" | "claude"`.
