# Роль Астры / субагента проверки (`01_geometry_sculpt_and_redecode`)

1. Не модифицируйте `Kandinsky3D/`. Проверяйте, что `TEMP`/`TMP`/`TMPDIR` указывают на `.tmp/`.
2. Сверяйте `mesh_stats.detail` из `metadata.json`: `faces`, `vertices`, `watertight`, `boundary_edges`, `non_manifold_edges`, `self_intersections` (при `run_intersection_audit=True`).
3. Визуально осматривайте `preview/clay_sheet.png` на предмет сквозных просветов (особенно в механизмах типа `Motoruota 1931`), потерянных тонких деталей и артефактов удаления фона.
4. В отчёте указывайте только измеренные значения (`job_id`, время, пик VRAM, топология) и путь к исходному `detail.glb` в `library/`.
