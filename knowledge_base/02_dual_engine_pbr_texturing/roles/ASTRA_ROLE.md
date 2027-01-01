# Роль Астры / субагента проверки (`02_dual_engine_pbr_texturing`)

1. Убедитесь, что `tex_offload="sequential"` и `tex_dtype="bfloat16"` не переопределены на OOM-значения.
2. Проверьте, что при `rebake_def`/`rediffuse_tex` из предыдущего `tex_*` задания `mesh_path` ссылается на исходный гео-меш, а не на `textured_mesh.glb`.
3. Сверьте метрики из `metadata.json`: `uv_coverage_pct`, `observed_texels_pct`, `IoU`, `metallic>50%`, `bottom_cure`, `f2_opencv_texels`, пик VRAM и общее время.
4. Просмотрите `albedo_sheet*.png`, `pbr_sheet.png` и проверьте швы, яркость низа и отсутствие «пластмассового» металлического блеска на коже/ткани.
