# Роль Астры / субагента проверки (`03_highpoly_relief_normal_ao_uv`)

1. Запустите CPU-проверку `.glb` через [`../reference_code/verify_glb_maps.py`](../reference_code/verify_glb_maps.py) (подтверждает `glTF`, `TANGENT`, `normalTexture`, `occlusionTexture`).
2. Проконтролируйте, что `stretched_uv_faces == 0`, а `fallback_texels` близки к `0` (`≤ 0.01%`).
3. Визуально проверьте швы, зеркальные участки, уши/складки и контакты в режиме `Normals` и `Clay`/`Flat` во вьюере.
4. Не запускайте GPU-тесты `tests/test_highpoly_pbr.py`, если на RTX 4090 работает активная задача владельца.
