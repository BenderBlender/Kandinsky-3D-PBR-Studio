# Эталонные скрипты

- [`compare_simplifiers_equal_polys.py`](compare_simplifiers_equal_polys.py) — воспроизводимый бенчмарк честного сравнения `Original` (`redecode` + `_libmesh.simplify`) и `CuMesh` (`Taubin=0`, `Taubin=1`) при одинаковом числе треугольников: GPU-время, VRAM, двусторонняя ошибка (`GT→mesh` и `mesh→GT`), качество треугольников (`q < 0.15`, вырожденные грани), топология и UV-швы.
