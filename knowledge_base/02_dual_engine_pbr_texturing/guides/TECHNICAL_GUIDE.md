# Техническое руководство (`02_dual_engine_pbr_texturing`)

## 1. Сравнение движков v4.0

| Параметр | `SuperTex 4K` (`Kandinsky3D-tex v4.2`) | `UltraTex FLUX.2` (`ui/ultratex_standalone/`) |
|---|---|---|
| Модель | CogView4 (`25.24 GiB`, seq offload) + `4x-UltraSharp` | `FLUX.2-Klein-Base-9B` (`float8_e4m3fn`, `~9.12 GB` DiT) + Albedo/MR LoRA |
| Рантайм | Diffusers sequential (`bfloat16`) | Чистый PyTorch/CUDA, **0 ComfyUI / 0 WSL** |
| Разрешение ракурса | `768 px → 4× AI (1536–2048 px)` | `1024 / 1536 / 2048 px` (+ опц. `2× SR` до `4096 px`) |
| UV-атлас | `2048 / 4096` (опц. `8192`) | `2048 / 4096 / 8192 × 8192` |
| Второй проход камер | 6 орто-видов + DEF | 6 базовых + **4 ракурса `+45°/+15°`** (`10` видов) |
| Референсы | 1 вид (`Front`, канонический индекс `3`) | **1 вид** или **4 стороны** (`[Right, Back, Left]`, `front_own=0.22`) |
| Сценарий | `rebake_def` (`5–15 с`), SH9 делитинг, минимум VRAM | Максимум детализации, 4-сторонний turnaround, 8K UV |

## 2. Пресеты текстурирования (`ui/config.py`)

| Ключ | Движок | UV / Ракурс | Оценка (4090) | Пик VRAM | Шаги |
|---|---|---:|---:|---:|---:|
| `tex_draft_1k` | Kandinsky | `1024 / 512` | `35–55 с` | `~10.3 GB` | `10` |
| `tex_balanced_2k` | Kandinsky | `2048 / 512` | `70–110 с` | `~10.5 GB` | `20` |
| `tex_hero_2k` | Kandinsky | `2048 / 512` | `105–150 с` | `~10.8 GB` | `35` |
| `tex_ultra_4k` | Kandinsky | `4096 / 768` | `160–240 с` | `~12.5 GB` | — |
| `tex_metal_armor` | Kandinsky | `2048 / 512` | `95–135 с` | `~10.6 GB` | `mat_gs=2.4` |
| `tex_organic_face` | Kandinsky | `2048 / 512` | `95–135 с` | `~10.6 GB` | `front_w=1.4` |
| `tex_rediffuse` | Workflow | `2048 / 512` | `45–80 с` | `~10.3 GB` | кэш UV + Blender |
| `tex_rebake_def` | Workflow | `2048 / 512` | `5–15 с` | `~1.5 GB` | кэш `rendered_passes.npz` |
| `tex_supertex_4k` | **SuperTex 4K** | `4096 / 768` | `170–250 с` | `~11–14 GB` | `35` (`gs 2.5`, `mat_gs 1.4`) |
| `ultratex_fast_1k` | **UltraTex** | `4096 / 1024` | `45–75 с` | `~13–15 GB` | `18 / 12` |
| `ultratex_hero_4k` | **UltraTex** | `4096 / 1536` | `110–175 с` | `~15–18 GB` | `22 / 16` |
| `ultratex_max_2k` | **UltraTex** | `4096 / 2048` | `190–290 с` | `~18–21 GB` | `25 / 16` |
| `ultratex_ultra_8k` | **UltraTex 8K** | `8192 / 2048` | `320–480 с` | `~18–21 GB` | `25 / 16` |

## 3. Ключевые инженерные механизмы

### SuperTex 4K (`ui/supertex_enhancer.py`, `ui/texture_photometry.py`)
- **`4x-UltraSharp` RRDBNet (23 блока):** тайловый апскейл (`tile=384, overlap=32`, `< 0.7 GB` VRAM); на `rebake_def` пропускается, если кэш уже `≥ 1536 px`.
- **Чистка белой каймы + «Сторож низа» (CIE Lab):** снимает ореол `12 px @ 1024` и выравнивает тёмный провал низа по боковым ракурсам.
- **`SH9 De-lit` (сила `0.25`):** 9 сферических коэффициентов с канонического вида **`front_view_idx = 3`**.
- **PBR-регуляризатор:** гасит ложный `metallic` на ткани/коже, сохраняя реальный металл.
- **CUDA 4K Hybrid Bake:** двухчастотное смешивание (`group_sharpness=6.5`, UI дефолт `7.0`, `first_wins=2.0`, порядок `[3, 0, 2, 1, 4, 5]`).

### UltraTex FLUX.2 (`ui/ultratex_standalone/`)
- **Динамические PEFT LoRA:** `ultratex_flux2.safetensors` (Albedo) и `ultratex_flux2_mr.safetensors` (MR) переключаются `< 5 мс` поверх FP8 бэкбона.
- **Chunked MLP & CPU-стриминг:** `token_chunk=4096`; при работе VAE `single_blocks` (`~6.2 GB`) выгружаются в CPU; при `UV ≥ 6144` движок полностью выгружается перед 8K-запеканием.
- **SLA + SDPA fallback:** Triton-ядро (`topk=0.20`) или автоматический откат на `F.scaled_dot_product_attention`.
- **TexVerse G-Buffer:** 6 перспективных камер (`CAM_DIST=1.67`, `~35.5°` FoV, бинарная альфа), `Pass 2` (`denoise=0.60`, `Δcos=0.18`, `feather=0.10`, `seed+777`), жёсткий порог `IoU ≥ 0.97`.
