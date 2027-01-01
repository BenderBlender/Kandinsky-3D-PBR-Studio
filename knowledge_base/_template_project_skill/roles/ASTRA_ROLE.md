# Роль Астры / субагента исполнения и проверки

1. Работайте строго в заданной области файлов; не редактируйте апстрим `Kandinsky3D/`.
2. Удерживайте `TEMP`, `TMP`, `TMPDIR` в `M:\Neyrosety\Kandinsky3D-geo\.tmp`; для тестов задавайте `KANDINSKY3D_LIBRARY_DIR`.
3. Не используйте жёсткие или символические ссылки; не складывайте `.glb`/`.pt`/веса в `knowledge_base/`.
4. Фиксируйте в отчёте только измеренные факты: `job_id`, `faces`, `vertices`, `uv_coverage_pct`, время, пик VRAM и визуальные находки по `clay_sheet.png` / `pbr_sheet.png` / `inspection_sheet.png`.
