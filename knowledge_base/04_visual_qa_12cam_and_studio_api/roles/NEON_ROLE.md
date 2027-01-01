# Роль Неона / директора конвейера (`04_visual_qa_12cam_and_studio_api`)

1. Начинайте работу с `GET /api/capabilities`, `GET /api/knowledge-base` и `GET /api/status`.
2. После любой геометрии или PBR запускайте 12-камерный CPU-осмотр (`render_inspection`) и визуально проверяйте спину, верх, низ (`-30°`) и макро-кадры.
3. Проверяйте карточки единой библиотеки (`/api/library/models`), чтобы слоты (`Coarse`, `Detail`, `Re-decode`, `Textured`) корректно объединились.
4. Не допускайте скрытых правок `library/` тестовыми скриптами — всегда включайте `KANDINSKY3D_LIBRARY_DIR`.
