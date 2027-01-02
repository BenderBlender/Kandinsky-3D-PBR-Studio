# Скилл #06: TRELLIS.3 `CuMesh` GPU и пресеты «Резкость vs Сглаживание»

Этот скилл фиксирует полный опыт внедрения, отладки и честного тестирования технологий из `microsoft/TRELLIS.3` в **Kandinsky3D Studio (`M:\Neyrosety\Kandinsky3D-geo`)** на Windows + RTX 4090 (24 GB).

- Для печати и быстрого просмотра откройте **[`README_RU.pdf`](README_RU.pdf)**.
- Главный документ для агентов: **[`SKILL.md`](SKILL.md)** и **[`AGENTS.md`](AGENTS.md)**.
- Инженерные детали и обходы багов апстрима: **[`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md)**.
- Все реальные замеры (равные полигоны `125k` / `240k`, UV, BVH, ремонт дыр, Unbake, CFG Rescale): **[`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md)**.
- Эталонный скрипт сравнения упрощателей: **[`reference_code/compare_simplifiers_equal_polys.py`](reference_code/compare_simplifiers_equal_polys.py)**.
- Готовые REST/MCP примеры: **[`templates/trellis3_presets_api.json`](templates/trellis3_presets_api.json)**.

## Ключевая таблица выбора

| Задача | Рекомендуемый пресет | Влияние на мелкие детали |
|---|---|---|
| UV-развёртка (всегда) | `uv_method="auto"` (`CuMesh GPU`) | **0% потерь** (1-в-1 грани), `−37..42%` швов |
| Запекание `4K Normal` (всегда) | Метод 1 (`use_cumesh_bvh=True`) | **0% потерь** (`PSNR 73.7 dB`), поиск в `23×` быстрее |
| Упрощение `.glb` (максимум деталей) | **`original`** *(дефолт)* | **Максимум резкости** (`err=0.000050` на `125k`) |
| Упрощение `.glb` + ремонт дыр + чистый UV | `cumesh_taubin0` (`Taubin=0`) | Чуть мягче микрокромки, **`13.5×` меньше иголок, `−64%` UV-швов** |
| То же + мягкая зачистка микрошума | `cumesh_taubin1` (`Taubin=1`) | Мягкое выравнивание (`err=0.000071` на `240k`) |
| Генерация / `redecode` 100k–150k | `for_texture_100k` (`Original`) / `for_texture_100k_cumesh` (`CuMesh`) | Явный выбор `Original` vs `CuMesh` на этапе Geo |
| Полировка / стилизация геометрии | `cumesh_taubin2` / `stylized_smooth_cfg` | Намеренно сглаживает мелкие детали |
| Лечение битых сеток | `cumesh_remesh_dc` (`384³`) | Полная перестройка объёма |
| `Unbake 4K Normal → 3D` | **`keep_original_sharp`** *(Original, дефолт)* | Выкл. — без смягчения фасок |
| Внешняя болванка `10k–40k` без High-Poly | `unbake_pcg_coarse` | Восстанавливает рельеф из `4K Normal` |
