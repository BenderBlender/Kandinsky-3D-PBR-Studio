# Техническое руководство (`01_geometry_sculpt_and_redecode`)

## 1. Матрица 14 Geo-пресетов (`ui/config.py`)

| Пресет | Класс | Целевые `△` | Оценка (4090) | Пик VRAM | Когда применять |
|---|---|---:|---:|---:|---|
| `draft_fast` | Draft | `50k` | `20–35 с` | `~14.5 GB` | Быстрая проверка силуэта (`15/10` шагов, `grid_res=1024`) |
| `coarse_preview` | Draft | `~100k` | `10–20 с` | `~12.5 GB` | `coarse_only` (`512³`); затем `detail_from_coarse` / `reanchor_from_latents` |
| `balanced` | Balanced | `150k` | `45–70 с` | `~16.5 GB` | Повседневное превью (`28/20`, `2048³` FMC + `cell_repair`) |
| `for_texture_100k` | Balanced | `100k` | `75–105 с` | `~18.0 GB` | Полные `50/30` шагов с децимацией до `100k` под быстрый `xatlas` UV |
| `official_standard` | Standard | `600k` | `75–110 с` | `~18.5 GB` | Официальные дефолты чекпойнта (`50/30`, CFG `3.0`, `fmc_iso=0.2`) |
| `hard_surface_armor` | High | `800k` | `95–130 с` | `~20.5 GB` | Мехи, техника, броня, фаски (`55/40`, `fmc_iso=0.15`, `multiwave_qem`) |
| `hero_sculpt_face` | High | `1.0M` | `105–145 с` | `~21.5 GB` | Персонажи, лица, органика (`60/42`, `1.0M △`) |
| `ultra_print` | Ultra | `1.5M` | `130–190 с` | `~22.5 GB` | Макс. детализация + CUDA BVH аудит самопересечений (`run_intersection_audit=True`) |
| `ultra_raw_fmc` | Ultra | raw | `110–150 с` | `~21.5 GB` | Неупрощённый сырой `2048³` FMC меш (`return_orig_mesh=True`) |
| `low_vram_16gb` | Utility | `300k` | `90–130 с` | `~15.5 GB` | Тяжёлые сцены с меньшими чанками SDF (`detail_max_points=1M`, `up_chunks=12`) |
| `redecode_for_tex_100k` | Workflow | `100k` | **`8–15 с`** | `~12.0 GB` | `mode="redecode"` на `detail_latents.pt` → `100k–125k` под PBR |
| `reanchor_from_latents` | Workflow | `600k` | `35–55 с` | `~16.5 GB` | `mode="detail_from_coarse_latents"` на `coarse_latents.pt` (подбор `coarse_fmc_iso`) |
| `dpmpp_fast` | Lab | `400k` | `35–55 с` | `~16.5 GB` | Альтернативный солвер `DPMSolver++ Multistep` |
| `color_experiment` | Lab | `600k` | `75–110 с` | `~18.5 GB` | Отключает `coarse_luma`/`detail_luma` (только для A/B-экспериментов) |

*Оценки времени — паспортные из `ui/config.py`; на полных `1.5M` скульптах в реальности занимают `~360–534 с` (см. `EXPERIMENTS_LOG.md`).*

## 2. Поэтапные режимы без повторного прогона DiT

- **`detail_from_coarse_latents` (R2):** передекодирует `coarse_latents.pt` и заново семплирует опорные точки — позволяет менять `coarse_fmc_iso`, `coarse_occ_threshold` и `anchor_voxel_seed` без пересчёта Coarse DiT.
- **`redecode`:** мгновенно (`8–18 с`) извлекает новую плотность (`n_faces`), меняет `detail_fmc_iso`, `prune_t0/t1/t2` и параметры CUDA-ремонта из `detail_latents.pt`.

## 3. Скрытые детали и R2-контроли (`KANDINSKY3D_AUDIT.md`)

- **DINOv3 grayscale:** геометрия по умолчанию переводит вход в градации серого (`coarse_luma=True`, `detail_luma=True`). Для RGB-входа без альфы обязательно включайте `remove_background=True` (`RMBG-2.0`).
- **`detail_fused_lattice_lookup`:** патчится в `pipe.vae._decode_backend.rep_config["fused_lattice_lookup"]` после `_ensure_decode_backend()` (`True` = быстрый CUDA `FusedLattice`, `False` = `CornerSupport`).
- **`detail_sliding`:** обновляет `decoder.key_attn_sliding` и запечённый `block.window` во всех `upsampler.sparse_blocks`.
- **`apply_export_rotation`:** `True` сохраняет канонический поворот Kandinsky3D; `False` точно отменяет его через обратные ортогональные транспозиции `R2^T` → `R1^T` (`err < 1e-6`, проверено в `tests/test_challenger_probes.py`).
- **`run_intersection_audit`:** запускает CUDA BVH проверку `repair_ops.audit_intersections` и пишет `self_intersections` в `mesh_stats["detail"]`.
- **VRAM / Runtime:** `geo_offload="staged"`, `geo_dtype="float16"`, `TORCH_COMPILE_DISABLE=1`, `KANDINSKY3D_DIT_FLASH_BACKEND=kandi`, `KANDINSKY3D_VAE_FLASH_BACKEND=kandi`, `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`.
