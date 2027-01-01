# `05_funes_project_memory` — Обзор для человека

> Визуальная версия для печати: [`README_RU.pdf`](README_RU.pdf)

Локальный офлайн-поиск по прошлым чатам **только проекта `Kandinsky3D-geo`**. Работает на русском и английском (`intfloat/multilingual-e5-small`), не тратит видеопамять (чистый CPU), не пишет на диск `C:` и не зависит от других проектов.

## Как пользоваться вручную
1. Запустите двойным кликом **[`search_project_memory.bat`](../../search_project_memory.bat)** в корне проекта и введите вопрос (например: `UltraTex 8K`, `почему sequential offload`, `ошибка швов UV`).
2. Или из консоли: `search_project_memory.bat "ваш запрос"`.

## Активация в агентах
- **Antigravity:** переоткройте папку `M:\Neyrosety\Kandinsky3D-geo` и проверьте MCP-сервер `kandinsky3d-geo-funes_funes`.
- **Codex CLI:** один раз выполните `/hooks` внутри папки проекта (MCP `kandinsky3d_geo_funes`).
- **Claude Code:** подтвердите проектный MCP-сервер `kandinsky3d-geo-funes` из `.mcp.json`.

## Что при переустановке IDE или Windows на `C:`
Вся база, бинарник `funes.exe` (`1.16.0`), модели (`~2.03 GB`) и проектные конфиги (`.agents\`, `.codex\`, `.mcp.json`) лежат внутри `M:\Neyrosety\Kandinsky3D-geo\` — ничего восстанавливать вручную не нужно.
