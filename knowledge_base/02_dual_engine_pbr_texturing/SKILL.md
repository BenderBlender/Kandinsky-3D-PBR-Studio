---
name: dual-engine-pbr-texturing
description: Выбор и настройка двух PBR-движков Kandinsky3D Studio v4.0: SuperTex 4K (CogView4 sequential/bfloat16 + 4x-UltraSharp + SH9 De-lit Front=3 + Lab Bottom Cure + PBR regularizer + быстрый rebake_def) и автономный UltraTex FLUX.2 9B FP8 (до 8192² UV, 2-проход +45°/+15°, 1 вид или 4 стороны Turnaround). Активируйте при текстурировании 3D-моделей или подборе настроек Albedo/Roughness/Metallic.
version: "1.0"
updated: "2027-01-01"
agents: [neon, astra, studio]
status: active
---

# `02_dual_engine_pbr_texturing` — Dual-Engine v4.0 (`SuperTex 4K` + `UltraTex FLUX.2 9B FP8`)

В **Kandinsky3D Studio v4.0** доступны два полностью локальных движка текстурирования (без ComfyUI, без WSL и без облака):

- **`SuperTex 4K` (`POST /api/tex/run`, `tex_supertex_4k`)** — улучшенный `Kandinsky3D-tex` (CogView4) + `4x-UltraSharp` + `SH9 De-lit` + регуляризатор PBR + быстрый кэшированный `rebake_def` (`5–15 с` на лёгкой сетке).
- **`UltraTex FLUX.2 9B FP8` (`POST /api/ultratex/run`)** — автономный `ui/ultratex_standalone/` на чистом PyTorch (`float8_e4m3fn`, динамические Albedo/MR LoRA `< 5 мс`, 2-й проход `+45°/+15°`, `8K UV 8192²` и поддержка **4-ракурсного `Turnaround`**).

---

## Быстрый порядок выбора

1. **Если нужен минимальный VRAM (`~11–14 GB`), быстрые пересчёты `rebake_def` или делитинг теней органики** → берите **`SuperTex 4K`** (`tex_supertex_4k`).
2. **Если нужен максимум микродетализации, точность к концепту, 4-ракурсный `Turnaround` или `8K UV`** → берите **`UltraTex FLUX.2`**:
   - быстрый тест силуэта и UV: `ultratex_fast_1k` (`1024`, 1 проход, `4K UV`);
   - рабочий эталон: `ultratex_hero_4k` (`1536`, `+45°/+15°`, `4K Hybrid`);
   - максимум `4K`: `ultratex_max_2k` (`2048`, `+45°/+15°`, `4K Hybrid`);
   - ультра-деталь `8K`: `ultratex_ultra_8k` (`2048→4096 px`, `8192² UV`, `~15.3–16.8 GB` VRAM).
3. **Перед запуском** проверьте `nvidia-smi` и `GET /api/status` (`models.tex`/`models.upscale` или `models.ultratex`).
4. **Не держите оба тяжёлых DiT в VRAM одновременно:** `WorkerManager` включает мьютекс `unload_all_except` / `ensure_ultratex` (`KANDINSKY3D_VRAM_FRACTION=0.80`).
5. **После генерации** проверьте `tex_stats` (`uv_coverage_pct`, `IoU ≥ 0.97`, `metallic>50%`, `bottom_cure`) и передайте задачу в `04_visual_qa_12cam_and_studio_api` для осмотра 12 камер.

---

## Навигация

- **[`AGENTS.md`](AGENTS.md)** — критичные инварианты 24 GB VRAM (`sequential`, `bfloat16`, `front_view_idx=3`).
- **[`README.md`](README.md)** — обзор для человека и готовый промпт.
- **[`guides/TECHNICAL_GUIDE.md`](guides/TECHNICAL_GUIDE.md)** — сравнение движков, все 13 пресетов (8 Tex + 5 v4.0), параметры `SuperTex` и `UltraTex`.
- **[`guides/EXPERIMENTS_LOG.md`](guides/EXPERIMENTS_LOG.md)** — реальные замеры на `Orange Zombie` (`v3.x → SuperTex 4K → UltraTex 8K`) и `Space Orc Head`.
- **[`templates/pbr_requests.json`](templates/pbr_requests.json)** — JSON-запросы для `SuperTex 4K`, `UltraTex 4-view Turnaround`, `rediffuse_tex` и `rebake_def`.
- **[`reference_code/dual_engine_compare.py`](reference_code/dual_engine_compare.py)** — чистый REST-рецепт A/B-сравнения обоих движков на одном `source_job_id`.
- **[`examples/README.md`](examples/README.md)** · **[`README_RU.pdf`](README_RU.pdf)**.
