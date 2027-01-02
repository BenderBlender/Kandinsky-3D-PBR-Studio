# Роль Астры (исполнитель / QA) — `06_trellis3_cumesh_and_presets`

1. Удерживает все temp/cache переменные (`TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`) строго в `M:\Neyrosety\Kandinsky3D-geo\.tmp` и `TORCH_COMPILE_DISABLE=1`.
2. При бенчмарках упрощения (`reference_code/compare_simplifiers_equal_polys.py`) обязательно замеряет:
   - точное число вершин и треугольников (честное равенство полигонов);
   - GPU-время (после прогрева CUDA) и `peak_vram_gb`;
   - **двустороннюю ошибку** к эталону `1.50M`: `GT → mesh` (потери мелких деталей!) и `mesh → GT` (сдвиг вершин);
   - качество формы треугольников (`q = 4√3·A / Σe²`, количество и `%` узких иголок `q < 0.15` и вырожденных граней `area < 1e-11`);
   - топологию (`boundary_edges`, `non_manifold_edges`) и число UV-островков (`edge_connected_charts`).
3. Снимает крупные `A/B Split-Screen` скриншоты (`2700×1680`) в живом Three.js вьюпорте Студии с контрастными шейдерами (`MatCap RedWax`, `Terracotta`, тёмная `Studio Clay + GTAO`, `Wire`, `PBR`, `UV`, `X-Ray`), лично проверяя каждый файл через `read_file`.
4. Честно сообщает о любых случаях, где новый алгоритм сглаживает микрорельеф сильнее старого, и обновляет автотесты (`tests/test_cumesh_trellis3.py`, `tests/test_funes_and_kb.py`).
