# Компактные превью для PDF и обзора (`< 500 KB` каждое)

Тяжёлые `.glb` пары и сцена `OPEN_IN_BLENDER_ALL_PAIRS.blend` хранятся в `M:\Neyrosety\Kandinsky3D-geo\outputs\ab_compare_for_blender\`, а полные `2700×1680` PNG — в `.tmp\trellis3_bench\orc_full_ab\viewport_shots\`.

- `eq_125k_redwax_old_vs_cumesh.jpg` — `MatCap ZBrush RedWax`: `Original` (`redecode 125k`) vs `CuMesh (Taubin=0, 123.5k)`.
- `eq_125k_wire_old_vs_cumesh.jpg` — `Wire` + тёмная `Studio Clay + GTAO`: сравнение вытянутых иголок `Original _libmesh` (`1 619` иголок, `2 496` UV-швов) vs `CuMesh` (`120` иголок, `891` UV-шов).
- `uv_checker_blender_vs_cumesh.jpg` — UV-шахматка во вьюпорте: `Blender SmartUV` (`3 377` швов) vs `CuMesh GPU UV` (`2 122` шва, `−37%`).
- `cfg_rescale_00_vs_07_terracotta.jpg` — `MatCap Terracotta`: `CFG Rescale 0.0` (дефолт, макс. резкости) vs `0.7` (сглаживание мелких деталей).
