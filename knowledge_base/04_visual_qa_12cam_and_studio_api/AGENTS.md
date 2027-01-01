# `04_visual_qa_12cam_and_studio_api` — Инструкция для агента

Перед любым API-запросом проверьте `GET http://127.0.0.1:7868/api/status` и `nvidia-smi`.

## Правила безопасности
- **Не запускайте `stop_studio.bat` и не убивайте Uvicorn на порту `7868`**, если владелец не попросил об этом явно.
- Для автоматизированных тестов используйте `KANDINSKY3D_LIBRARY_DIR`, указывающий внутрь `M:\Neyrosety\Kandinsky3D-geo\.tmp\`, чтобы не засорять `library/`.
- `render_preview` и `render_inspection` работают на **CPU Blender 4.1.1 (`0` VRAM)** — используйте их для осмотра вместо GPU-рендера.
- Перед загрузкой новых моделей проверяйте `models_loaded` в `/api/status` и выгружайте ненужный воркер только когда `worker.busy == false`.
- Не путайте `/api/root-agents.md` (корневой `AGENTS.md`) и `/api/agents.md` (`README_AGENTS.md` HTTP API).
