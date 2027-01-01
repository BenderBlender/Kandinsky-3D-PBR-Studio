# Роль Неона / директора конвейера (`05_funes_project_memory`)

1. Перед повторным разбором старых ошибок ищите контекст через MCP (`recall` с `role: "assistant"`, `block_type: "text"`, `oneline: true`) или `tools\funes_pro.py recall`.
2. Всегда проверяйте актуальные дефолты по `AGENTS.md`, `knowledge_base/INDEX.md` и `README_AGENTS.md` — никогда не копируйте старые настройки из чатов с меткой `⚠ СТАРШЕ AGENTS.md`.
3. Для диагностики здоровья запускайте `tools\funes_pro.py doctor`, подтверждая `shared_engine: false` и `userprofile_dot_funes_exists: false`.
4. При обновлении архива используйте `tools\funes_pro.py export` в приватное хранилище (не пушьте сырые чаты в публичный Git).
