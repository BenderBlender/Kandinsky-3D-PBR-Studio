"""Configuration catalog, quality presets matrix, R2 audit catalog, and runtime/library paths."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
ROOT_DIR = WORKSPACE_ROOT  # Alias expected by agents/tests
REPO_ROOT = WORKSPACE_ROOT / "Kandinsky3D"
LEGACY_OUTPUTS_DIR = WORKSPACE_ROOT / "outputs"
LEGACY_UPLOADS_DIR = WORKSPACE_ROOT / "uploads"

# Modern structured Generation Library root (supports test/agent isolation via KANDINSKY3D_LIBRARY_DIR)
_ENV_LIB_DIR = os.environ.get("KANDINSKY3D_LIBRARY_DIR", "").strip()
LIBRARY_DIR = Path(_ENV_LIB_DIR).resolve() if _ENV_LIB_DIR else (WORKSPACE_ROOT / "library")
LIBRARY_PROJECTS_DIR = LIBRARY_DIR / "projects"
LIBRARY_TEST_INPUTS_DIR = LIBRARY_DIR / "test_inputs"
LIBRARY_UPLOADS_DIR = LIBRARY_DIR / "uploads"
LIBRARY_INDEX_FILE = LIBRARY_DIR / "index.json"

# Back-compat aliases
OUTPUTS_DIR = LIBRARY_PROJECTS_DIR
UPLOADS_DIR = LIBRARY_UPLOADS_DIR

TMP_DIR = WORKSPACE_ROOT / ".tmp"
TORCHINDUCTOR_CACHE_DIR = TMP_DIR / "torchinductor"
TRITON_CACHE_DIR = TMP_DIR / "triton"
DEFAULT_MODELS_DIR = WORKSPACE_ROOT / "models"
MODELS_DIR = DEFAULT_MODELS_DIR  # Alias
SETTINGS_FILE = WORKSPACE_ROOT / "studio_settings.json"
SETTINGS_PATH = SETTINGS_FILE  # Alias


def pin_runtime_env() -> dict[str, str]:
    """Pin all temp/compiler caches off C: and disable TorchInductor compilation."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    TORCHINDUCTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pinned = {
        "TEMP": str(TMP_DIR),
        "TMP": str(TMP_DIR),
        "TMPDIR": str(TMP_DIR),
        "TORCHINDUCTOR_CACHE_DIR": str(TORCHINDUCTOR_CACHE_DIR),
        "TRITON_CACHE_DIR": str(TRITON_CACHE_DIR),
        "TORCH_COMPILE_DISABLE": "1",
    }
    for k, v in pinned.items():
        os.environ[k] = v
    tempfile.tempdir = str(TMP_DIR)
    return pinned


def ensure_runtime_dirs() -> None:
    """Create workspace runtime/cache directories and pin temp env vars off C:."""
    pin_runtime_env()
    DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_MODELS_DIR / "_hf_cache").mkdir(parents=True, exist_ok=True)
    (DEFAULT_MODELS_DIR / "_hf_cache" / "torch").mkdir(parents=True, exist_ok=True)


# Ensure temp/compile invariants are active as soon as ui.config is imported.
pin_runtime_env()

HF_REPOS = {
    "geo": {
        "id": "ai-forever/Kandinsky3D-geo",
        "label": "Геометрия (Kandinsky3D-geo)",
        "size_gb": 13.67,
        "gated": False,
        "description": "Coarse DiT (3.7 GiB) + Detail DiT (8.1 GiB) + Coarse VAE (0.9 GiB) + Detail VAE (0.9 GiB).",
        "url": "https://huggingface.co/ai-forever/Kandinsky3D-geo",
    },
    "tex": {
        "id": "ai-forever/Kandinsky3D-tex",
        "label": "Текстуры (Kandinsky3D-tex)",
        "size_gb": 25.24,
        "gated": False,
        "description": "CogView4 Texture DiT (3 shards, 23.7 GiB) + AutoencoderKL (1.5 GiB). Требует Blender и большой объем диска.",
        "url": "https://huggingface.co/ai-forever/Kandinsky3D-tex",
    },
    "dino": {
        "id": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        "revision": "c807c9eeea853df70aec4069e6f56b28ddc82acc",
        "label": "Энкодер DINOv3 ViT-H+",
        "size_gb": 3.2,
        "gated": True,
        "gated_type": "manual",
        "description": "ОБЯЗАТЕЛЕН для геометрии! Закрытый репозиторий с ручным подтверждением доступа (нужен запрос на HF + HF Token).",
        "url": "https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m",
    },
    "rmbg": {
        "id": "briaai/RMBG-2.0",
        "revision": "21d558afe7050ed1d07bf7302ed77e1f440c81ab",
        "label": "Удаление фона (BRIA RMBG-2.0)",
        "size_gb": 0.9,
        "gated": True,
        "gated_type": "auto",
        "description": "Опционален (только для RGB-картинок без альфа-канала). Авто-подтверждение на HF после принятия условий.",
        "url": "https://huggingface.co/briaai/RMBG-2.0",
    },
    "ultratex": {
        "id": "local/UltraTex-FLUX2",
        "label": "UltraTex FLUX.2 (9B FP8 + Albedo/MR LoRA)",
        "size_gb": 10.48,
        "gated": False,
        "local_only": True,
        "description": "Автономный движок текстурирования: FLUX.2-Klein-Base-9B FP8 (9.12 GB) + Foreground VAE + Albedo/MR LoRA.",
        "url": "local://models/UltraTex-FLUX2",
    },
    "upscale": {
        "id": "local/upscale",
        "label": "SuperTex Апскейлер (4x-UltraSharp RRDBNet)",
        "size_gb": 0.06,
        "gated": False,
        "local_only": True,
        "description": "Нейросетевой 4× апскейлер ракурсов Albedo перед 4K UV-запеканием (models/upscale/4x-UltraSharp.pth).",
        "url": "local://models/upscale",
    },
}

DEFAULT_STUDIO_SETTINGS: dict[str, Any] = {
    "models_dir": str(DEFAULT_MODELS_DIR),
    "geo_model": "ai-forever/Kandinsky3D-geo",
    "tex_model": "ai-forever/Kandinsky3D-tex",
    "dino_model": "",
    "dino_revision": "",
    "rmbg_model": "",  # Optional local path override; resolves <models_dir>/RMBG-2.0 -> rmbg_model -> fallback -> Hub
    "blender_path": "",
    "geo_offload": "staged",
    "tex_offload": "sequential",  # Safe default for 24 GB RTX 4090 (~10.3 GB peak vs 25.24 GiB full model)
    "dit_backend": "default",
    "vae_backend": "default",
    "allocator": "backend:cudaMallocAsync",
    "fast_fmc_decode": True,
    "geo_dtype": "float16",
    "tex_dtype": "bfloat16",
    "librepair_disable_prebuilt": False,
    "libmesh_ptxas_verbose": False,
    "flex_gemm_autotune_cache": "",
    "save_intermediates": True,
    "keep_model_warm": True,
    "local_files_only": False,
    "default_project": "default",
}

DEFAULT_GEO_PARAMS: dict[str, Any] = {
    "mode": "full",  # full | coarse_only | detail_from_coarse | detail_from_coarse_latents | redecode
    "source_job_id": "",
    "remove_background": False,
    "seed": 42,
    "use_independent_seeds": False,
    "coarse_seed": 42,
    "detail_seed": 42,
    "anchor_voxel_seed": 42,
    # Preprocessing (hidden in upstream generate.py)
    "canvas_resolution": 1024,
    "obj_scale": 0.975,
    "recenter": True,
    "coarse_img_res": 768,
    "detail_img_res": 1024,
    "coarse_luma": True,
    "detail_luma": True,
    "coarse_mask_image": False,
    "detail_mask_image": True,
    # Coarse DiT (hidden in generate.py)
    "coarse_steps": 50,
    "coarse_cfg": 3.0,
    "coarse_cfg_start": 0.5,
    "coarse_cfg_end": 1.0,
    "coarse_shift": 3.0,
    "coarse_scheduler": "euler",
    "coarse_stochastic": False,
    # Detail DiT (hidden in generate.py)
    "detail_steps": 30,
    "detail_cfg": 3.0,
    "detail_cfg_start": 0.5,
    "detail_cfg_end": 1.0,
    "detail_shift": 3.0,
    "detail_scheduler": "euler",
    "detail_stochastic": False,
    # VAE & Sparse Marching Cubes (deeply hidden)
    "coarse_fmc_iso": 0.0,
    "coarse_occ_threshold": 0.0,
    "coarse_up_chunks": 4,
    "detail_fmc_iso": 0.2,
    "detail_fmc_cell_repair": True,
    "detail_grid_res": 2048,
    "detail_occ_threshold": 0.0,
    "detail_prune_t0": 0.0,
    "detail_prune_t1": 0.0,
    "detail_prune_t2": 0.0,
    "detail_up_dilation": 1,
    "detail_field_attn_k": 32,
    "detail_max_points": 4194304,
    "detail_up_chunks": 8,
    "detail_voxel_limit_0": 1200000,
    "detail_voxel_limit_1": 4800000,
    "detail_voxel_limit_2": 19200000,
    "detail_fused_lattice_lookup": True,  # R2: vae._decode_backend.rep_config["fused_lattice_lookup"]
    "detail_sliding": True,  # R2: decoder.key_attn_sliding & upsampler.sparse_blocks window
    "decode_budget_seconds": 0,
    # Postprocess & repair (almost all hidden)
    "n_faces": 600000,
    "return_orig_mesh": False,
    "fix": True,
    "multiwave_qem": True,
    "remove_separated_components": True,
    "floater_bbox_ratio": 0.25,
    "min_face_ratio": 0.005,
    "n_rays": 4194304,
    "min_patch_rays": 256,
    "max_bounces": 1,
    "min_vote_margin": 32,
    "ray_seed": 42,
    "run_intersection_audit": False,  # R2: CUDA repair_ops.audit_intersections self-intersection audit
    # Runtime / export
    "export_formats": ["glb"],
    # True keeps Kandinsky3D's canonical upright+front export rotation (kandinsky3d.mesh_processor.rotate_vertices);
    # False undoes it via exact orthogonal transpose inverses (R2^T then R1^T) on exported coarse/detail meshes.
    "apply_export_rotation": True,
    "save_intermediates": True,
    "save_latents": True,
}

DEFAULT_TEX_PARAMS: dict[str, Any] = {
    "mode": "full",  # full | rediffuse_tex | rebake_def
    "source_job_id": "",
    "remove_background": False,
    "seed": 42,
    "num_inference_steps": 20,
    "guidance_scale": 2.5,
    "material_guidance_scale": 1.5,
    "canvas_height": 1536,
    "canvas_width": 1024,
    "uv_resolution": 2048,
    "render_resolution": 512,
    "align_image_to_mesh": True,
    "pbr_start": True,
    "use_dynamic_shifting": True,
    "base_shift": 0.25,
    "max_shift": 0.75,
    "tex_shift_terminal": 0.0,  # R2: 0.0 = disabled (mapped to None in FlowMatchEulerDiscreteScheduler)
    "tex_time_shift_type": "linear",  # R2: linear | exponential
    "stochastic_sampling": False,
    "render_timeout_seconds": 600,
    "xatlas_timeout_seconds": 300,
    "uv_method": "auto",  # auto | xatlas | blender_smart
    # DEF projection (100% hidden)
    "view_weights": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "conflict_threshold": 0.25,
    "owner_factors": [1.0, 1.0, 1.0, 1.0, 0.5, 0.5],
    "cosine_thresholds": [55.0, 55.0, 55.0, 55.0, 95.0, 95.0],
    "save_sheets": True,
    "save_tex_latents": True,  # R2: persist tex_latents.pt + uv_prepared.glb + rendered_passes.npz cache
    "bake_normal_from_highpoly": True,  # Method 1: auto-bake 4K OpenGL +Y Tangent Normal Map when high-poly detail.glb exists
    "bake_ao_cavity": True,  # Method 1+: bake 26-dir CUDA 4K Ambient Occlusion + 1.5M Curvature Cavity into ORM
    "export_highpoly_pbr": False,  # Method 2: seam-safe 4K UV transfer directly onto 1.5M high-poly detail.glb
    # Dual-engine & SuperTex 4K upgrades (v4.0)
    "tex_engine": "kandinsky",  # kandinsky | ultratex
    "supertex_upscale_4x": False,  # 4x-UltraSharp RRDBNet AI super-resolution on 6 views before 4K UV bake
    "supertex_hybrid_bake": False,  # Two-band frequency-separated CUDA 4K UV projection
    "white_rim_px": 0.0,  # Strip near-white inner silhouette halo (12.0 px @ 1024 in SuperTex/UltraTex)
    "bottom_cure": False,  # Segmented CIE Lab bottom-view dark-drop cure ("Сторож низа")
    "photometric_calibration": True,  # Non-projective SH9 de-lit global 1D luma LUT across views (0% doubling)
    "photometric_strength": 0.88,
    "material_regularization": True,  # Dielectric/conductor PBR sanity filter (protects neutral iron & compact brass)
    "material_reg_strength": 1.0,
    "source_color_match": False,  # "Цвет с исходника": FFT IoU + prefilter + contour_check + Laplacian harmony
    "source_color_strength": 0.90,
    "source_color_flow": 0.005,
    "vae_tiling": True,  # Enable Diffusers AutoencoderKL tiling & slicing for high-res canvases
    "clamp_dynamic_shift": True,  # Prevent CogView4 flow-shift mu extrapolation past 1536x1024
    # Standalone UltraTex FLUX.2 + GPU 4K Hybrid parameters
    "ultratex_resolution": 1536,  # 1024 | 1536 | 2048 per view
    "ultratex_upscale_2x": False,  # Optional 2x AI Detail Boost (2048 -> 4096 views before 8K UV bake)
    "mr_inference_steps": 16,
    "ultratex_pbr_mr": True,
    "ultratex_second_pass_45": True,  # +45 deg / +15 deg 2nd pass with Δcos 'пурпур' RePaint mask
    "ultratex_second_pass_elevation": 15.0,
    "ultratex_second_pass_denoise": 0.60,
    "ultratex_hybrid_4k": True,
    "hybrid_first_wins": 2.0,
    "hybrid_group_sharpness": 7.0,
    "ultratex_lora_strength": 1.0,
    "ultratex_image_cfg": 1.0,
    "ultratex_sparse_topk": 0.20,
    "ultratex_token_chunk": 4096,
    "ultratex_front_own": 0.22,
    "side_image_paths": [],  # Optional [right, back, left] paths for 4-side Turnaround mode
}

# Comprehensive quality preset matrix for Geo
GEO_PRESETS: dict[str, dict[str, Any]] = {
    "official_standard": {
        "label": "Standard / Официальный (600k)",
        "tier": "Standard",
        "est_time": "~75–110 c",
        "estimated_time_rtx4090": "75-110s",
        "est_vram": "~16–22 GB",
        "peak_vram_gb": 18.5,
        "target_faces": "600k",
        "recommended_for": ["general", "default", "high_detail_reference"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Эталонные значения из официального чекпоинта: 50/30 шагов, CFG 3.0 [0.5–1.0], fmc_iso=0.2, 4M лучей.",
        "params": {},
    },
    "draft_fast": {
        "label": "Draft / Сверхбыстрый (50k)",
        "tier": "Draft",
        "est_time": "~20–35 c",
        "estimated_time_rtx4090": "20-35s",
        "est_vram": "~12–15 GB",
        "peak_vram_gb": 14.5,
        "target_faces": "50k",
        "recommended_for": ["smoke_test", "silhouette_check", "rapid_iteration"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Минимальное время для проверки позы/силуэта: 15/10 шагов, grid_res=1024 (без cell_repair), 50k△, 262k лучей.",
        "params": {
            "coarse_steps": 15,
            "detail_steps": 10,
            "coarse_cfg": 2.5,
            "detail_cfg": 2.5,
            "detail_fmc_cell_repair": False,
            "detail_grid_res": 1024,
            "n_faces": 50000,
            "n_rays": 262144,
            "min_patch_rays": 32,
        },
    },
    "coarse_preview": {
        "label": "Preview / Только Coarse (512³)",
        "tier": "Draft",
        "est_time": "~10–20 c",
        "estimated_time_rtx4090": "10-20s",
        "est_vram": "~10–13 GB",
        "peak_vram_gb": 12.5,
        "target_faces": "~100k",
        "recommended_for": ["coarse_blocking", "proportion_check", "seed_search"],
        "workflow_modes": ["coarse_only"],
        "description": "Останавливается после 1-го этапа (512³), чтобы мгновенно оценить форму. Затем можно достроить Detail из кэша.",
        "params": {
            "mode": "coarse_only",
            "coarse_steps": 35,
        },
    },
    "balanced": {
        "label": "Balanced / Баланс (150k)",
        "tier": "Balanced",
        "est_time": "~45–70 c",
        "estimated_time_rtx4090": "45-70s",
        "est_vram": "~15–18 GB",
        "peak_vram_gb": 16.5,
        "target_faces": "150k",
        "recommended_for": ["everyday_generation", "fast_preview_with_detail"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Оптимальный баланс скорости и детализации: 28/20 шагов, полный 2048³ FMC с cell_repair, 150k△, 1M лучей.",
        "params": {
            "coarse_steps": 28,
            "detail_steps": 20,
            "n_faces": 150000,
            "n_rays": 1048576,
            "min_patch_rays": 128,
        },
    },
    "for_texture_100k": {
        "label": "Game / Под текстуры (≤100k)",
        "tier": "Balanced",
        "est_time": "~75–105 c",
        "estimated_time_rtx4090": "75-105s",
        "est_vram": "~16–22 GB",
        "peak_vram_gb": 18.0,
        "target_faces": "100k",
        "recommended_for": ["pbr_texturing_prep", "xatlas_uv", "game_assets"],
        "workflow_modes": ["full", "redecode", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Полное качество генерации (50/30 шагов) + децимация до 100k△ для быстрой xatlas UV-развертки (без предупреждения >150k).",
        "params": {
            "coarse_steps": 50,
            "detail_steps": 30,
            "n_faces": 100000,
        },
    },
    "redecode_for_tex_100k": {
        "label": "Workflow / Re-decode под текстуры (100k)",
        "tier": "Workflow",
        "est_time": "~8–15 c",
        "estimated_time_rtx4090": "8-15s",
        "est_vram": "~10–14 GB",
        "peak_vram_gb": 12.0,
        "target_faces": "100k",
        "recommended_for": ["redecode_from_detail_latents", "fast_tex_mesh_prep"],
        "workflow_modes": ["redecode"],
        "description": "Передекодирует сохранённый detail_latents.pt без пересчёта DiT и упрощает меш до 100k△ под xatlas и PBR-текстурирование.",
        "params": {
            "mode": "redecode",
            "n_faces": 100000,
        },
    },
    "reanchor_from_latents": {
        "label": "Workflow / Re-anchor из Coarse Latents",
        "tier": "Workflow",
        "est_time": "~35–55 c",
        "estimated_time_rtx4090": "35-55s",
        "est_vram": "~15–19 GB",
        "peak_vram_gb": 16.5,
        "target_faces": "600k",
        "recommended_for": ["reanchor_coarse_latents", "new_detail_seed", "coarse_iso_tuning"],
        "workflow_modes": ["detail_from_coarse_latents"],
        "description": "Использует сохранённый coarse_latents.pt: заново декодирует Coarse SDF и опорные точки (anchor_voxel_seed), затем строит Detail без пересчёта Coarse DiT.",
        "params": {
            "mode": "detail_from_coarse_latents",
            "detail_steps": 30,
            "n_faces": 600000,
        },
    },
    "hard_surface_armor": {
        "label": "Hard-Surface / Доспехи и мехи (800k)",
        "tier": "High",
        "est_time": "~95–130 c",
        "estimated_time_rtx4090": "95-130s",
        "est_vram": "~18–23 GB",
        "peak_vram_gb": 20.5,
        "target_faces": "800k",
        "recommended_for": ["mechs", "vehicles", "armor", "sharp_chamfers"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Для сложных доспехов, заклёпок и острых фасок: 55/40 шагов, CFG 3.5 [0.4–1.0], fmc_iso=0.15, multiwave_qem, 800k△.",
        "params": {
            "coarse_steps": 55,
            "detail_steps": 40,
            "coarse_cfg": 3.5,
            "detail_cfg": 3.5,
            "detail_cfg_start": 0.4,
            "detail_fmc_iso": 0.15,
            "n_faces": 800000,
            "multiwave_qem": True,
            "floater_bbox_ratio": 0.2,
        },
    },
    "hero_sculpt_face": {
        "label": "Sculpt / Крупный план и лица (1.0M)",
        "tier": "High",
        "est_time": "~105–145 c",
        "estimated_time_rtx4090": "105-145s",
        "est_vram": "~19–24 GB",
        "peak_vram_gb": 21.5,
        "target_faces": "1.0M",
        "recommended_for": ["characters", "faces", "organic_sculpt", "hero_assets"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Высокая детализация шрамов, пор, трещин и клыков: 60/42 шага, CFG 3.2, field_attn_k=32, fmc_iso=0.2, 1M△.",
        "params": {
            "coarse_steps": 60,
            "detail_steps": 42,
            "coarse_cfg": 3.2,
            "detail_cfg": 3.2,
            "detail_fmc_iso": 0.2,
            "detail_field_attn_k": 32,
            "n_faces": 1000000,
            "n_rays": 4194304,
            "multiwave_qem": True,
        },
    },
    "ultra_print": {
        "label": "Ultra / 3D-печать (1.5M)",
        "tier": "Ultra",
        "est_time": "~130–190 c",
        "estimated_time_rtx4090": "130-190s",
        "est_vram": "~20–24 GB",
        "peak_vram_gb": 22.5,
        "target_faces": "1.5M",
        "recommended_for": ["3d_printing", "watertight_max_detail", "intersection_audit"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Максимум качества для печати: 70/50 шагов, CFG 3.5, расширенные voxel_limits, полный ремонт дыр, max_bounces=2, 4M лучей, аудит самопересечений.",
        "params": {
            "coarse_steps": 70,
            "detail_steps": 50,
            "coarse_cfg": 3.5,
            "detail_cfg": 3.5,
            "detail_voxel_limit_0": 1800000,
            "detail_voxel_limit_1": 6400000,
            "detail_voxel_limit_2": 24000000,
            "n_faces": 1500000,
            "fix": True,
            "remove_separated_components": True,
            "n_rays": 4194304,
            "max_bounces": 2,
            "multiwave_qem": True,
            "run_intersection_audit": True,
        },
    },
    "ultra_raw_fmc": {
        "label": "Ultra Raw / Сырой FMC (без ремонта)",
        "tier": "Ultra",
        "est_time": "~110–150 c",
        "estimated_time_rtx4090": "110-150s",
        "est_vram": "~20–24 GB",
        "peak_vram_gb": 21.5,
        "target_faces": "raw",
        "recommended_for": ["zbrush_retopo", "raw_fmc_inspection"],
        "workflow_modes": ["full", "redecode"],
        "description": "return_orig_mesh=True: отдаёт нетронутый меш 2048³ без децимации и дырозакрытия (для сравнения и ретопо в ZBrush).",
        "params": {
            "coarse_steps": 60,
            "detail_steps": 45,
            "return_orig_mesh": True,
            "fix": False,
        },
    },
    "low_vram_16gb": {
        "label": "Low VRAM / Безопасный (~16 GB)",
        "tier": "Utility",
        "est_time": "~90–130 c",
        "estimated_time_rtx4090": "90-130s",
        "est_vram": "~13–16 GB",
        "peak_vram_gb": 15.5,
        "target_faces": "300k",
        "recommended_for": ["complex_dense_meshes", "vram_constrained_runs"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents", "redecode"],
        "description": "Уменьшенные чанки SDF (1M), up_chunks=12, 300k△, 1M лучей — для сверхсложных сцен без риска OOM.",
        "params": {
            "detail_max_points": 1048576,
            "detail_up_chunks": 12,
            "n_faces": 300000,
            "n_rays": 1048576,
        },
    },
    "dpmpp_fast": {
        "label": "Lab / DPM++ Fast (20/15)",
        "tier": "Lab",
        "est_time": "~35–55 c",
        "estimated_time_rtx4090": "35-55s",
        "est_vram": "~15–19 GB",
        "peak_vram_gb": 16.5,
        "target_faces": "400k",
        "recommended_for": ["solver_ab_test", "fast_high_detail"],
        "workflow_modes": ["full", "detail_from_coarse", "detail_from_coarse_latents"],
        "description": "Тест скрытого альтернативного солвера DPMSolver++ Multistep вместо штатного Euler.",
        "params": {
            "coarse_scheduler": "dpmpp_multi",
            "detail_scheduler": "dpmpp_multi",
            "coarse_steps": 20,
            "detail_steps": 15,
            "n_faces": 400000,
        },
    },
    "color_experiment": {
        "label": "Lab / Цветной вход (luma=False)",
        "tier": "Lab",
        "est_time": "~75–110 c",
        "estimated_time_rtx4090": "75-110s",
        "est_vram": "~16–22 GB",
        "peak_vram_gb": 18.5,
        "target_faces": "600k",
        "recommended_for": ["ab_experiment_rgb_dino"],
        "workflow_modes": ["full"],
        "description": "Отключает скрытое Ч/Б преобразование перед DINOv3! Веса обучены на luma=True — только для A/B-экспериментов.",
        "params": {
            "coarse_luma": False,
            "detail_luma": False,
        },
    },
}

TEX_PRESETS: dict[str, dict[str, Any]] = {
    "tex_balanced_2k": {
        "label": "Standard / Официальный 2K PBR",
        "tier": "Standard",
        "est_time": "~70–110 c",
        "estimated_time_rtx4090": "70-110s",
        "est_vram": "~10–12 GB (seq)",
        "peak_vram_gb": 10.5,
        "uv_res": 2048,
        "render_res": 512,
        "recommended_for": ["general_pbr", "standard_2k_export"],
        "workflow_modes": ["full", "rediffuse_tex"],
        "description": "Эталон Kandinsky3D-tex: 20 шагов, Albedo CFG 2.5, Material CFG 1.5, 2048 UV, 512 render.",
        "params": {},
    },
    "tex_draft_1k": {
        "label": "Draft / Быстрый 1K PBR (10 шагов)",
        "tier": "Draft",
        "est_time": "~35–55 c",
        "estimated_time_rtx4090": "35-55s",
        "est_vram": "~10–11 GB (seq)",
        "peak_vram_gb": 10.3,
        "uv_res": 1024,
        "render_res": 512,
        "recommended_for": ["smoke_test", "alignment_check", "fast_pbr_preview"],
        "workflow_modes": ["full", "rediffuse_tex"],
        "description": "Быстрая проверка выравнивания по глубине и DEF-проекции на 1024 UV.",
        "params": {
            "num_inference_steps": 10,
            "uv_resolution": 1024,
            "render_resolution": 512,
        },
    },
    "tex_hero_2k": {
        "label": "High / Hero 2K (35 шагов, строгий DEF)",
        "tier": "High",
        "est_time": "~105–150 c",
        "estimated_time_rtx4090": "105-150s",
        "est_vram": "~10–12 GB (seq)",
        "peak_vram_gb": 10.8,
        "uv_res": 2048,
        "render_res": 512,
        "recommended_for": ["hero_assets", "clean_seams", "sharp_pbr"],
        "workflow_modes": ["full", "rediffuse_tex"],
        "description": "Повышенное качество генерации, приоритет фронтального референса для декалей/звёзд и более жёсткое разрешение RGB-конфликтов (0.18).",
        "params": {
            "num_inference_steps": 35,
            "guidance_scale": 2.8,
            "material_guidance_scale": 1.8,
            "uv_resolution": 2048,
            "conflict_threshold": 0.18,
            "view_weights": [1.35, 1.0, 1.0, 1.0, 0.85, 0.85],
            "owner_factors": [1.45, 1.0, 1.0, 1.0, 0.5, 0.5],
            "cosine_thresholds": [62.0, 53.0, 55.0, 53.0, 90.0, 90.0],
        },
    },
    "tex_ultra_4k": {
        "label": "Ultra / 4K PBR (35 шагов, 768 render)",
        "tier": "Ultra",
        "est_time": "~160–240 c",
        "estimated_time_rtx4090": "160-240s",
        "est_vram": "~11–14 GB (seq)",
        "peak_vram_gb": 12.5,
        "uv_res": 4096,
        "render_res": 768,
        "recommended_for": ["showcase_4k", "close_up_render"],
        "workflow_modes": ["full", "rediffuse_tex"],
        "description": "Максимальное разрешение UV-атласа (4096×4096), кондиционирования Blender (768×768) и приоритет фронтального референса (звёзды, лицо, эмблемы).",
        "params": {
            "num_inference_steps": 35,
            "uv_resolution": 4096,
            "render_resolution": 768,
            "conflict_threshold": 0.18,
            "view_weights": [1.0, 1.0, 1.0, 1.35, 0.85, 0.85],
            "owner_factors": [1.0, 1.0, 1.0, 1.45, 0.5, 0.5],
            "cosine_thresholds": [53.0, 55.0, 53.0, 62.0, 90.0, 90.0],
        },
    },
    "tex_supertex_4k": {
        "label": "SuperTex 4K (4× UltraSharp + Цвет с исходника + 4K Normal/AO)",
        "tier": "SuperTex",
        "est_time": "~170–250 c",
        "estimated_time_rtx4090": "170-250s",
        "est_vram": "~11–14 GB (seq)",
        "peak_vram_gb": 12.8,
        "uv_res": 4096,
        "render_res": 768,
        "recommended_for": ["flagship_kandinsky_4k", "hero_characters", "crisp_pores_and_decals"],
        "workflow_modes": ["full", "rediffuse_tex", "rebake_def"],
        "description": "Прокачанный Kandinsky3D-tex v4.2: SH9 de-lit фотометрия (без пересвета), PBR-регуляризатор, 4× AI-апскейл ракурсов до 2048px, снятие белой каймы 12px, «Сторож низа» Lab, частотное CUDA 4K сшивание с kNN и 4K Normal + AO/Cavity.",
        "params": {
            "tex_engine": "kandinsky",
            "num_inference_steps": 35,
            "guidance_scale": 2.5,
            "material_guidance_scale": 1.4,
            "uv_resolution": 4096,
            "render_resolution": 768,
            "supertex_upscale_4x": True,
            "supertex_hybrid_bake": True,
            "white_rim_px": 12.0,
            "bottom_cure": True,
            "photometric_calibration": True,
            "photometric_strength": 0.88,
            "material_regularization": True,
            "material_reg_strength": 1.0,
            "source_color_match": False,
            "source_color_strength": 0.90,
            "hybrid_first_wins": 2.0,
            "hybrid_group_sharpness": 6.5,
            "bake_normal_from_highpoly": True,
            "bake_ao_cavity": True,
            "conflict_threshold": 0.18,
            "view_weights": [1.0, 1.0, 1.0, 1.35, 0.85, 0.85],
            "owner_factors": [1.0, 1.0, 1.0, 1.45, 0.5, 0.5],
            "cosine_thresholds": [53.0, 55.0, 53.0, 62.0, 90.0, 90.0],
        },
    },
    "ultratex_fast_1k": {
        "label": "UltraTex FLUX.2 · Fast 1024 (1 проход, 4K UV)",
        "tier": "UltraTex",
        "est_time": "~45–75 c",
        "estimated_time_rtx4090": "45-75s",
        "est_vram": "~13–15 GB (FP8)",
        "peak_vram_gb": 14.5,
        "uv_res": 4096,
        "render_res": 1024,
        "recommended_for": ["fast_ultratex", "quick_4k_preview"],
        "workflow_modes": ["full"],
        "description": "Быстрый автономный UltraTex FLUX.2 (1024px на вид, 18 шагов, без 2-го прохода +45°) + CUDA 4K Hybrid запекание.",
        "params": {
            "tex_engine": "ultratex",
            "ultratex_resolution": 1024,
            "num_inference_steps": 18,
            "mr_inference_steps": 12,
            "ultratex_second_pass_45": False,
            "uv_resolution": 4096,
            "ultratex_hybrid_4k": True,
            "white_rim_px": 12.0,
            "bottom_cure": True,
            "source_color_match": False,
            "bake_normal_from_highpoly": True,
            "bake_ao_cavity": True,
        },
    },
    "ultratex_hero_4k": {
        "label": "UltraTex FLUX.2 · Hero 1536 (+45° 2-pass + 4K Hybrid + Normal/AO)",
        "tier": "UltraTex",
        "est_time": "~110–175 c",
        "estimated_time_rtx4090": "110-175s",
        "est_vram": "~15–18 GB (FP8)",
        "peak_vram_gb": 17.2,
        "uv_res": 4096,
        "render_res": 1536,
        "recommended_for": ["hero_ultratex_4k", "sharp_microdetail", "turnaround_4sides"],
        "workflow_modes": ["full"],
        "description": "Флагманский автономный UltraTex FLUX.2 (1536px на вид + 2-й проход камер +45° с защитой лица и маской Δcos «пурпур») + CUDA 4K Hybrid + 4K Normal/AO. («Цвет с исходника» — опционально, по умолчанию выкл.)",
        "params": {
            "tex_engine": "ultratex",
            "ultratex_resolution": 1536,
            "num_inference_steps": 22,
            "mr_inference_steps": 16,
            "ultratex_second_pass_45": True,
            "uv_resolution": 4096,
            "ultratex_hybrid_4k": True,
            "white_rim_px": 12.0,
            "bottom_cure": True,
            "source_color_match": False,
            "source_color_strength": 0.90,
            "bake_normal_from_highpoly": True,
            "bake_ao_cavity": True,
        },
    },
    "ultratex_max_2k": {
        "label": "UltraTex FLUX.2 · Max 2048 (+45° 2-pass + 4K Hybrid + Normal/AO)",
        "tier": "UltraTex",
        "est_time": "~190–290 c",
        "estimated_time_rtx4090": "190-290s",
        "est_vram": "~18–21 GB (FP8)",
        "peak_vram_gb": 20.4,
        "uv_res": 4096,
        "render_res": 2048,
        "recommended_for": ["extreme_closeup_4k", "cinema_hero_assets"],
        "workflow_modes": ["full"],
        "description": "Максимальная плотность деталей UltraTex FLUX.2: нативные 2048×2048 на каждый из 10 ракурсов (6 базовых + 4 под 45°) с чанкованием MLP и разреженным вниманием Triton SLA.",
        "params": {
            "tex_engine": "ultratex",
            "ultratex_resolution": 2048,
            "num_inference_steps": 25,
            "mr_inference_steps": 16,
            "ultratex_second_pass_45": True,
            "uv_resolution": 4096,
            "ultratex_hybrid_4k": True,
            "white_rim_px": 12.0,
            "bottom_cure": True,
            "source_color_match": False,
            "source_color_strength": 0.92,
            "bake_normal_from_highpoly": True,
            "bake_ao_cavity": True,
        },
    },
    "ultratex_ultra_8k": {
        "label": "UltraTex FLUX.2 · Ultra 8K (2048→4096px + 8K UV + AO/Cavity)",
        "tier": "UltraTex",
        "est_time": "~320–480 c",
        "estimated_time_rtx4090": "320-480s",
        "est_vram": "~18–21 GB (FP8)",
        "peak_vram_gb": 20.6,
        "uv_res": 8192,
        "render_res": 2048,
        "recommended_for": ["ultra_8k_atlas", "hero_full_sculpt_15m", "extreme_closeup_8k"],
        "workflow_modes": ["full"],
        "description": "Честный 8K UV-атлас (8192×8192): нативные 2048px ракурсы + 2× AI Detail Boost до 4096px после выгрузки DiT + почанковое CUDA 8K Hybrid запекание + 8K Self-AO/Cavity.",
        "params": {
            "tex_engine": "ultratex",
            "ultratex_resolution": 2048,
            "num_inference_steps": 25,
            "mr_inference_steps": 16,
            "ultratex_second_pass_45": True,
            "ultratex_upscale_2x": True,
            "uv_resolution": 8192,
            "ultratex_hybrid_4k": True,
            "white_rim_px": 12.0,
            "bottom_cure": True,
            "source_color_match": False,
            "source_color_strength": 0.92,
            "bake_normal_from_highpoly": True,
            "bake_ao_cavity": True,
        },
    },
    "tex_metal_armor": {
        "label": "Style / Металл и доспехи (усил. PBR)",
        "tier": "Style",
        "est_time": "~95–135 c",
        "estimated_time_rtx4090": "95-135s",
        "est_vram": "~10–12 GB (seq)",
        "peak_vram_gb": 10.6,
        "uv_res": 2048,
        "render_res": 512,
        "recommended_for": ["armor", "metal", "weapons", "mechs"],
        "workflow_modes": ["full", "rediffuse_tex"],
        "description": "Усиленный contrast Roughness/Metallic (CFG 2.8 / 2.4) для царапин, сколов краски, латуни и оружейной стали.",
        "params": {
            "num_inference_steps": 28,
            "guidance_scale": 2.8,
            "material_guidance_scale": 2.4,
            "uv_resolution": 2048,
            "conflict_threshold": 0.18,
            "owner_factors": [1.0, 1.0, 1.0, 1.2, 0.5, 0.5],
        },
    },
    "tex_organic_face": {
        "label": "Style / Лицо и органика (акцент Front)",
        "tier": "Style",
        "est_time": "~95–135 c",
        "estimated_time_rtx4090": "95-135s",
        "est_vram": "~10–12 GB (seq)",
        "peak_vram_gb": 10.6,
        "uv_res": 2048,
        "render_res": 512,
        "recommended_for": ["faces", "creatures", "organic_skin"],
        "workflow_modes": ["full", "rediffuse_tex"],
        "description": "Повышенный вес фронтального ракурса (1.4) и мягкий Material CFG (1.3), чтобы не пережаривать блеск кожи/шрамов.",
        "params": {
            "num_inference_steps": 28,
            "guidance_scale": 2.6,
            "material_guidance_scale": 1.3,
            "uv_resolution": 2048,
            "conflict_threshold": 0.22,
            "view_weights": [1.0, 0.9, 1.0, 1.4, 0.85, 0.7],
            "owner_factors": [1.0, 1.0, 1.0, 1.5, 0.5, 0.5],
        },
    },
    "tex_rediffuse": {
        "label": "Workflow / Re-diffuse (кэш UV + Blender)",
        "tier": "Workflow",
        "est_time": "~45–80 c",
        "estimated_time_rtx4090": "45-80s",
        "est_vram": "~10–11 GB (seq)",
        "peak_vram_gb": 10.3,
        "uv_res": 2048,
        "render_res": 512,
        "recommended_for": ["new_texture_seed", "cfg_tuning_without_blender"],
        "workflow_modes": ["rediffuse_tex"],
        "description": "Перезапускает CogView4 Texture DiT с новым seed/steps/CFG поверх закэшированных uv_prepared.glb и rendered_passes.npz (экономит xatlas + Blender).",
        "params": {
            "mode": "rediffuse_tex",
        },
    },
    "tex_rebake_def": {
        "label": "Workflow / Fast Re-bake DEF (без DiT и Blender)",
        "tier": "Workflow",
        "est_time": "~15–75 c",
        "estimated_time_rtx4090": "15-75s",
        "est_vram": "~1–2 GB",
        "peak_vram_gb": 1.5,
        "uv_res": 2048,
        "render_res": 512,
        "recommended_for": ["def_seam_tuning", "view_weights_tuning", "conflict_threshold_tuning"],
        "workflow_modes": ["rebake_def"],
        "description": "Мгновенно перепроецирует 6-view листы на UV с новыми весами/conflict_threshold/owner_factors, используя кэш uv_prepared.glb + rendered_passes.npz.",
        "params": {
            "mode": "rebake_def",
        },
    },
}

PRESET_SELECTION_GUIDE: dict[str, Any] = {
    "quick_choice": {
        "smoke_test_geo": "draft_fast",
        "quick_shape_only": "coarse_preview",
        "everyday_geo": "balanced",
        "geo_before_texturing": "for_texture_100k",
        "mechs_and_armor": "hard_surface_armor",
        "characters_and_faces": "hero_sculpt_face",
        "3d_printing": "ultra_print",
        "redecode_existing_detail": "redecode_for_tex_100k",
        "reanchor_existing_coarse": "reanchor_from_latents",
        "smoke_test_tex": "tex_draft_1k",
        "standard_tex": "tex_balanced_2k",
        "high_quality_tex": "tex_hero_2k",
        "flagship_supertex_4k": "tex_supertex_4k",
        "flagship_ultratex_4k": "ultratex_hero_4k",
        "max_ultratex_2k": "ultratex_max_2k",
        "ultra_8k_ultratex": "ultratex_ultra_8k",
        "metal_armor_tex": "tex_metal_armor",
        "organic_face_tex": "tex_organic_face",
        "reseed_tex_cached_uv": "tex_rediffuse",
        "tune_def_projection": "tex_rebake_def",
    },
    "workflows": {
        "geo_to_tex_recommended": [
            "1. Run POST /api/geo/run with preset='for_texture_100k' (or 'hard_surface_armor' -> then mode='redecode' with preset='redecode_for_tex_100k' for <=100k faces).",
            "2. Run POST /api/tex/run with source_job_id=<geo_job_id> and preset='tex_balanced_2k' (or 'tex_draft_1k' for fast preview).",
            "3. Optionally tune seams/projection via POST /api/tex/run with source_job_id=<tex_job_id> and preset='tex_rebake_def' (5-15s) or try a new texture seed with preset='tex_rediffuse'.",
        ],
        "coarse_to_detail_latents": [
            "1. Run POST /api/geo/run with preset='coarse_preview' (save_latents=True).",
            "2. Inspect coarse.glb; iterate detail or re-anchor via mode='detail_from_coarse_latents' (preset='reanchor_from_latents') with new anchor_voxel_seed or coarse_fmc_iso.",
        ],
    },
}

AGENT_RUNTIME_RULES: dict[str, Any] = {
    "target_url": "http://127.0.0.1:7868",
    "gpu_target": "NVIDIA RTX 4090 (24 GB VRAM, SM 8.9, Windows)",
    "temp_and_cache_policy": {
        "no_c_drive_writes": True,
        "TEMP": str(TMP_DIR),
        "TMP": str(TMP_DIR),
        "TMPDIR": str(TMP_DIR),
        "TORCHINDUCTOR_CACHE_DIR": str(TORCHINDUCTOR_CACHE_DIR),
        "TRITON_CACHE_DIR": str(TRITON_CACHE_DIR),
        "HF_HOME": str(DEFAULT_MODELS_DIR / "_hf_cache"),
        "TORCH_COMPILE_DISABLE": "1",
    },
    "vram_invariants": {
        "mutex_resident_pool": "Strictly 1 heavy model resident on GPU at a time (geo <-> tex <-> ultratex)",
        "geo_offload": "staged (pinned_cpu_offload=None, ~15.6 GB peak VRAM)",
        "geo_dtype": "float16",
        "tex_offload": "sequential (~10.3-12.8 GB peak VRAM; 'model' OOMs on 24 GB)",
        "tex_dtype": "bfloat16 or float32 only (CogView4 texture DiT forbids float16)",
        "ultratex_offload": "FP8 resident DiT (~9.12 GB) + CPU-staged VAE + token_chunk=4096 (~14.5-20.4 GB peak VRAM)",
    },
    "upstream_repo_policy": "Kandinsky3D/ is immutable upstream; all Studio extensions reside in ui/.",
}

HIDDEN_SETTINGS_AUDIT: list[dict[str, str]] = [
    {
        "category": "DINO / Препроцессинг",
        "name": "coarse.luma / detail.luma",
        "where": "HF config.json + image_processor.py:99",
        "default": "True / True",
        "status": "integrated",
        "impact": "Модель ГЕОМЕТРИИ переводит входную картинку в grayscale (0.299R+0.587G+0.114B) перед DINOv3! Авторы вообще не упоминают это в README. Можно отключить для экспериментов (хотя веса обучены на luma).",
    },
    {
        "category": "DINO / Препроцессинг",
        "name": "coarse.mask_image / detail.mask_image",
        "where": "HF config.json + image_processor.py:93",
        "default": "False / True",
        "status": "integrated",
        "impact": "Coarse этап передаёт все патчи (включая белый фон) в DINOv3, Detail отбрасывает пустые патчи альфы.",
    },
    {
        "category": "DINO / Препроцессинг",
        "name": "img_res (coarse/detail)",
        "where": "HF config.json + encode_dino_condition",
        "default": "768 / 1024",
        "status": "integrated",
        "impact": "Разное разрешение токенизации DINOv3 для двух стадий. Не вынесено ни в CLI, ни в ComfyUI.",
    },
    {
        "category": "DINO / Препроцессинг",
        "name": "obj_scale, recenter, resolution",
        "where": "image_processor/preprocessor_config.json",
        "default": "0.975, True, 1024",
        "status": "integrated",
        "impact": "Масштаб и автоцентрирование объекта по альфа-боксу на холсте. Не меняются через CLI.",
    },
    {
        "category": "Сэмплинг (DiT)",
        "name": "coarse_num_inference_steps / num_inference_steps",
        "where": "pipeline_kandinsky3d_geometry.py",
        "default": "50 / 30",
        "status": "integrated",
        "impact": "В generate.py не вынесены! (Есть только в ComfyUI ноде и Python API.)",
    },
    {
        "category": "Сэмплинг (DiT)",
        "name": "guidance_scale / coarse_guidance_scale",
        "where": "pipeline_kandinsky3d_geometry.py + config.json",
        "default": "3.0 / 3.0",
        "status": "integrated",
        "impact": "Сила CFG для обеих стадий — полностью скрыта и в CLI, и в ComfyUI!",
    },
    {
        "category": "Сэмплинг (DiT)",
        "name": "guidance_interval / coarse_guidance_interval",
        "where": "pipeline_kandinsky3d_geometry.py + config.json",
        "default": "[0.5, 1.0]",
        "status": "integrated",
        "impact": "CFG включается ТОЛЬКО на первой половине шагов (от t=1.0 до t=0.5), ускоряя генерацию и убирая пережарку деталей. Скрыто от пользователя.",
    },
    {
        "category": "Сэмплинг (DiT)",
        "name": "shift (rescale_t)",
        "where": "schedulers/__init__.py + config.json",
        "default": "3.0 / 3.0",
        "status": "integrated",
        "impact": "Варпинг расписания flow-matching времени: s*t/(1+(s-1)*t). Полностью скрыт.",
    },
    {
        "category": "Сэмплинг (DiT)",
        "name": "Альтернативные солверы",
        "where": "kandinsky3d/schedulers/__init__.py:57",
        "default": "KandinskyFlowMatchEuler",
        "status": "integrated",
        "impact": "В copy_flow_scheduler явно реализованы: FlowMatchHeunDiscrete, DPMSolverMultistep (DPM++), DPMSolverSinglestep, UniPC (flow_prediction, predict_x0=True) и stochastic_sampling для Euler!",
    },
    {
        "category": "Сиды / Воспроизводимость",
        "name": "coarse_generator, generator, anchor_voxel_seed",
        "where": "pipeline_kandinsky3d_geometry.py:456",
        "default": "42 / 42 / 42",
        "status": "integrated",
        "impact": "Три независимых RNG! Можно менять только Detail или только сэмплинг 32,768 опорных точек, не пересчитывая Coarse.",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "fmc_iso",
        "where": "vae/config.json + mesh_extract.py",
        "default": "0.2 (detail), 0.0 (coarse)",
        "status": "integrated",
        "impact": "Изоуровень Signed Distance Field! Для Detail он равен 0.2 (НЕ 0.0) — влияет на толщину/объем тонких элементов и остроту граней.",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "fmc_cell_repair & grid_res",
        "where": "vae/config.json + mesh_extract.py:61",
        "default": "True, 2048",
        "status": "integrated",
        "impact": "Скрытая CUDA-починка ячеек до Sparse Marching Cubes. При fmc_cell_repair=False можно понизить grid_res (например до 1024) ради экономии VRAM и скорости.",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "occ_threshold",
        "where": "autoencoder_hybrid.py + decode.py:30",
        "default": "0.0",
        "status": "integrated",
        "impact": "Порог активации вокселей occupancy-декодера (64³ coarse / 128³ detail). Меньше = шире активная область.",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "prune_thresholds [l0, l1, l2]",
        "where": "nn/vae/inference_stack.py:586, 913",
        "default": "[0.0, 0.0, 0.0]",
        "status": "integrated",
        "impact": "Пороги отсечения октодерева на 3 уровнях апсемплинга (128→256→512→1024). Не показаны даже в HF config.json!",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "up_dilation, up_chunks, voxel_limits",
        "where": "vae/config.json + inference_stack.py",
        "default": "1, 8, [1.2M, 4.8M, 19.2M]",
        "status": "integrated",
        "impact": "up_dilation расширяет активные воксели (0 экономит VRAM); voxel_limits снимает лимит при GeometryDecodeError на сверхдетальных объектах; up_chunks режет апсемплер на тайлы.",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "field_attn_k & max_points",
        "where": "vae/config.json + HybridField",
        "default": "32, 4194304",
        "status": "integrated",
        "impact": "Число ближайших соседей в локальном SDF-аттеншне (1..32) и размер чанка точек для запроса SDF (влияет на пик VRAM).",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "detail_fused_lattice_lookup",
        "where": "ops/decode_ops.py:360 (vae._decode_backend.rep_config)",
        "default": "True",
        "status": "integrated",
        "impact": "R2: Включает быстрый CUDA-поиск FusedLattice для 1024-решётки при field_attn_k=32 и fp16; при False переключается на точный CornerSupport fallback (полезно для отладки/сравнения).",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "detail_sliding (key_attn_sliding + sparse_blocks.window)",
        "where": "nn/vae/inference_stack.py:479, 590, 640",
        "default": "True",
        "status": "integrated",
        "impact": "R2: Sliding-window для разреженного внимания в HybridTransformerDecoder (key_attn_sliding) и HybridUpsampler (patch_size//2 vs -1 в sparse_blocks). Отключение даёт не-скользящие окна блоков.",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "KANDINSKY3D_FAST_FMC_DECODE",
        "where": "nn/vae/decode.py:34",
        "default": "1 (True)",
        "status": "runtime_config",
        "impact": "Недокументированная env-переменная: включает/выключает быстрый путь run_tiles + field_support при декодировании.",
    },
    {
        "category": "VAE / Декод / FMC",
        "name": "AutoencoderHybrid.occ_decoder / .occupancy()",
        "where": "models/autoencoders/autoencoder_hybrid.py:131",
        "default": "128³ volume API",
        "status": "upstream_artifact",
        "impact": "R2: Публичный метод AutoencoderHybrid.occupancy(latents, resolution, occ_threshold) для расчёта 3D-поля вероятности заполненности без извлечения меша (в основном decode не вызывается напрямую).",
    },
    {
        "category": "Постобработка / Ремонт",
        "name": "return_orig_mesh",
        "where": "pipeline + repair_ops.py:730",
        "default": "False",
        "status": "integrated",
        "impact": "Пропускает fill_holes, simplify и ray-orientation — отдаёт сырой FMC меш (до нескольких миллионов треугольников).",
    },
    {
        "category": "Постобработка / Ремонт",
        "name": "fix, multiwave_qem",
        "where": "postprocessing_config.json + repair_ops.py",
        "default": "True, True",
        "status": "integrated",
        "impact": "fix управляет закрытием дыр (earcut/balanced/fan) и ориентацией нормалей лучами; multiwave_qem — скрытый флаг алгоритма QEM децимации (отсутствует даже в postprocessing_config.json).",
    },
    {
        "category": "Постобработка / Ремонт",
        "name": "remove_separated_components, floater_bbox_ratio, min_face_ratio",
        "where": "postprocessing_config.json + repair_ops.py:678",
        "default": "True, 0.25, 0.005",
        "status": "integrated",
        "impact": "Два режима удаления обломков: пространственный по пересечению AABB с основным мешем (remove_separated=True) или по доле треугольников (False -> min_face_ratio).",
    },
    {
        "category": "Постобработка / Ремонт",
        "name": "n_rays, min_patch_rays, max_bounces, min_vote_margin, ray_seed",
        "where": "postprocessing_config.json vs repair_ops.py",
        "default": "4M/256/1/32/42 (в коде: 262k/32/3/4/42)",
        "status": "integrated",
        "impact": "Параметры CUDA BVH рейтрейсера для правильной ориентации нормалей! В чекпоинте задраны лучи в 16× (4M против 262k) и снижен max_bounces (1 против 3).",
    },
    {
        "category": "Постобработка / Ремонт",
        "name": "run_intersection_audit (repair_ops.audit_intersections)",
        "where": "ops/repair_ops.py:40",
        "default": "False",
        "status": "integrated",
        "impact": "R2: CUDA BVH-аудит самопересечений треугольников (audit_intersections). В UI опционален ради скорости и записывает self_intersections в mesh_stats['detail'].",
    },
    {
        "category": "Постобработка / Ремонт",
        "name": "apply_export_rotation",
        "where": "mesh_processor.py (rotate_vertices) + ui/worker.py",
        "default": "True",
        "status": "integrated",
        "impact": "R2: Доступен в params и metadata.json. При False снимает канонический доворот rotate_vertices через точный ортогональный обратный поворот R2^T затем R1^T для coarse и detail мешей.",
    },
    {
        "category": "Постобработка / Ремонт",
        "name": "decode_budget_seconds",
        "where": "pipeline_kandinsky3d_geometry.py:455",
        "default": "None",
        "status": "integrated",
        "impact": "Таймаут (wall-time) на декодирование и постобработку, чтобы зависшие сложные меши прерывались.",
    },
    {
        "category": "Память и Ядра",
        "name": "pinned_cpu_offload=True / stage / resident",
        "where": "pipeline_kandinsky3d_geometry.py:130, 193",
        "default": "staged (pageable)",
        "status": "runtime_config",
        "impact": "Скрытый параметр pinned_cpu_offload=True держит веса в pinned RAM для более быстрой пересылки CPU→GPU (требует больше RAM). Для 24 GB RTX 4090 по умолчанию staged (pinned_cpu_offload=None).",
    },
    {
        "category": "Память и Ядра",
        "name": "KANDINSKY3D_DIT_FLASH_BACKEND / VAE + benchmark_attention.py --set",
        "where": "runtime/flash_attn_backend.py:23 + benchmark_attention.py:107",
        "default": "auto / kandi",
        "status": "runtime_config",
        "impact": "Выбор ядра внимания: kandi (свое CUDA ядро авторов), sdpa, fa2, fa3. Флаг --set DIT VAE проверяет и сохраняет выбор в <venv>/kandinsky3d.json без полного бенчмарка.",
    },
    {
        "category": "Память и Ядра",
        "name": "LIBREPAIR_DISABLE_PREBUILT / LIBMESH_PTXAS_VERBOSE / LIBSPARSE_EXT_NAME",
        "where": "ops/repair_ops.py, ops/mesh.py, ops/sparse.py",
        "default": "0 / 0 / libsparse",
        "status": "runtime_config",
        "impact": "Отладочные env-флаги для перекомпиляции ядер и вывода статистики регистров ptxas.",
    },
    {
        "category": "Память и Ядра",
        "name": "build_extensions.py & configure_torch_arch_list",
        "where": "Kandinsky3D/build_extensions.py + kandinsky3d/build_config.py",
        "default": "SM80+ auto-detect",
        "status": "runtime_config",
        "impact": "R2: Скрипт пересборки FlexGEMM и CUDA-расширений kandinsky3d-ops с автоопределением compute capability GPU (SM 8.9 для RTX 4090).",
    },
    {
        "category": "Текстурирование",
        "name": "seed (отсутствует в CLI!)",
        "where": "generate_texture.py",
        "default": "random (global RNG)",
        "status": "integrated",
        "impact": "В generate_texture.py вообще забыли добавить --seed! В UI передаём явный Generator + manual_seed.",
    },
    {
        "category": "Текстурирование",
        "name": "num_inference_steps, guidance_scale, material_guidance_scale",
        "where": "Kandinsky3D-tex/model_index.json",
        "default": "20, 2.5, 1.5",
        "status": "integrated",
        "impact": "Два РАЗНЫХ CFG: отдельно для Albedo (2.5) и отдельно для Roughness/Metallic (1.5)! Полностью скрыто в generate_texture.py.",
    },
    {
        "category": "Текстурирование",
        "name": "uv_resolution, render_resolution, align_image_to_mesh, pbr_start",
        "where": "pipeline_kandinsky3d_texture.py:42",
        "default": "2048, 512, True, True",
        "status": "integrated",
        "impact": "uv_resolution даже не указан в model_index.json (хардкод 2048). align_image_to_mesh выравнивает референс по ближайшему depth-рендеру. pbr_start инициализирует материал-латент roughness=1/metallic=0 вместо шума.",
    },
    {
        "category": "Текстурирование",
        "name": "FlowMatchEulerDiscreteScheduler (shift_terminal, time_shift_type, invert_sigmas)",
        "where": "diffusers.FlowMatchEulerDiscreteScheduler + pipeline_kandinsky3d_texture.py",
        "default": "None / linear / False",
        "status": "integrated",
        "impact": "R2: tex_shift_terminal (0.0 -> None) и tex_time_shift_type ('linear' | 'exponential') интегрированы. invert_sigmas=True разворачивает сигмы (1 - sigmas) и ломает CogView4-денойзинг, поэтому намеренно исключён.",
    },
    {
        "category": "Текстурирование",
        "name": "uv_utils.validate_uv_atlas / validate_preserved_surface + run_def diagnostics",
        "where": "kandinsky3d/uv_utils.py + texture_projection.py:689",
        "default": "active",
        "status": "integrated",
        "impact": "R2: Ранее отбрасывавшиеся отчёты prepare_mesh_uv и run_def сохраняются в tex_stats (uv_coverage_pct, degenerate_uv_faces, observed_texels_pct, per_view_accepted, f2_*_texels) + опциональная def_observed_mask.png.",
    },
    {
        "category": "Текстурирование",
        "name": "tex_latents.pt + UV/Blender 6-view pass cache (rediffuse_tex & rebake_def)",
        "where": "pipeline_kandinsky3d_texture.py + ui/worker.py",
        "default": "True",
        "status": "integrated",
        "impact": "R2: Кэширование uv_prepared.glb, rendered_passes.npz и tex_latents.pt. Режим rediffuse_tex меняет seed/CFG без повтора xatlas+Blender; rebake_def при совпадении mesh_sha256/uv_resolution/render_resolution отрабатывает за 5–15с.",
    },
    {
        "category": "Текстурирование (DEF)",
        "name": "view_weights, conflict_threshold, owner_factors, THRESHOLDS",
        "where": "kandinsky3d/texture_projection.py:22, 687",
        "default": "[1]*6, 0.25, [1,1,1,1,0.5,0.5], [55,55,55,55,95,95]",
        "status": "integrated",
        "impact": "Веса 6 ракурсов, порог детекции RGB-конфликта между камерами, приоритет владельца (top/bottom = 0.5!) и углы отсечения косинуса нормалей — всё захардкожено и скрыто!",
    },
    {
        "category": "Текстурирование",
        "name": "Холостой _encode() для сохранения порядка RNG",
        "where": "pipeline_kandinsky3d_texture.py:331",
        "default": "active",
        "status": "upstream_artifact",
        "impact": "Забавная находка: пайплайн кодирует 6-кратную копию картинки через VAE и ВЫБРАСЫВАЕТ результат, чтобы совпал global torch RNG с тренировочным скриптом!",
    },
    {
        "category": "Любопытные артефакты",
        "name": "Пропущенные файлы и заглушки",
        "where": "README / mesh_postprocessor.py / image_processor.py",
        "default": "—",
        "status": "upstream_artifact",
        "impact": "В README указана команда tests/, но самой папки tests/ в репо нет. В mesh_postprocessor.py лежит неиспользуемый simplify на pyfqmr (нет в requirements). В image_processor.py есть no-op флаг augmented. В pipeline_io.py ссылка на несуществующий migrate_kandinsky3d_hub_v2.py. В mesh_processor.py оставлен комментарий: «доворот для правильного элайнмента с гифкой и картинкой».",
    },
    {
        "category": "Любопытные артефакты",
        "name": "TODO в DiT",
        "where": "nn/dit/inference_stack.py:139, 148",
        "default": "—",
        "status": "upstream_artifact",
        "impact": "Два TODO авторов: «# TODO may be layer_norm» и «# TODO make delta norm conditional» в _cond_mod_layout / _cond_residual_layout.",
    },
    {
        "category": "Промежуточные данные",
        "name": "return_intermediates + раздельные этапы (включая detail_from_coarse_latents)",
        "where": "pipeline_kandinsky3d_geometry.py:318-455",
        "default": "False",
        "status": "integrated",
        "impact": "Пайплайн отдаёт coarse_mesh, latents, coarse_latents, key_pcd, source_shift/scale/margin, canvas — в UI это используется для coarse_only, detail_from_coarse, detail_from_coarse_latents и redecode без перегенерации DiT!",
    },
]


def load_studio_settings() -> dict[str, Any]:
    data = dict(DEFAULT_STUDIO_SETTINGS)
    if SETTINGS_FILE.is_file():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                data.update(saved)
        except Exception:
            pass
    return data


def save_studio_settings(updates: dict[str, Any]) -> dict[str, Any]:
    data = load_studio_settings()
    for key, value in updates.items():
        if key in DEFAULT_STUDIO_SETTINGS:
            data[key] = value
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


# Backward-compatible function aliases
load_settings = load_studio_settings
save_settings = save_studio_settings
