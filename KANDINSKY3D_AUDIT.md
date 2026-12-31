# Kandinsky3D R2 Package & Repository Audit (`kandinsky3d==0.1.1`)

**Audit Date:** 2026-12-31
**Target Workspace:** `M:\Neyrosety\Kandinsky3D-geo`
**Audited Sources:** `M:\Neyrosety\Kandinsky3D-geo\Kandinsky3D\` and `.venv\Lib\site-packages\kandinsky3d\` (byte-identical `.py` modules)
**Runtime Target:** Windows + NVIDIA RTX 4090 (24 GB VRAM, SM 8.9), Python 3.12, PyTorch `2.7.1+cu128`, Diffusers `0.35.1`, `kandinsky3d==0.1.1`, `kandinsky3d-ops==0.1.5+torch271.cu128.abi0.sm89`, `flex_gemm==1.0.0`, `trimesh==4.6.2`, `xatlas==0.0.9`.

---

## Executive Summary

The R2 audit examined every module of `kandinsky3d==0.1.1` (`pipelines/`, `models/`, `nn/dit/`, `nn/vae/`, `ops/`, `runtime/`, `rendering/`, `schedulers/`, `uv_utils.py`, `texture_projection.py`, `mesh_processor.py`, `mesh_postprocessor.py`, `image_processor.py`, and CLI tools `generate.py`, `generate_texture.py`, `benchmark_attention.py`, `build_extensions.py`, `check_environment.py`).

Findings fall into four categories:
1. **Already Used (Pre-R2 Baseline):** 33+ hidden DiT/VAE/FMC/repair/DEF settings already exposed in `ui/`.
2. **Fixed Bugs, Dead Keys & Wiring Gaps:** 7 concrete defects between `ui/config.py`, `ui/worker.py`, and `ui/static/` (including `apply_export_rotation`, `tex_offload` 24 GB OOM default, silent texture progress, and hardcoded `X:\` RMBG path).
3. **Newly Discovered & Integrated R2 Capabilities:** 9 high-value upstream capabilities wired into `ui/config.py`, `ui/worker.py`, `ui/preview_renderer.py`, `ui/server.py`, and the UI.
4. **Upstream-Only / Intentionally Excluded Artifacts:** Features inspected and deliberately documented as non-integrated or excluded (e.g., `invert_sigmas=True`, `AutoencoderHybrid.occupancy()`).

---

## 1. Already-Used Capabilities (Preserve)

| Area | Capabilities Exposed in Studio | Upstream Source |
|---|---|---|
| **Geometry Stage Control** | `full`, `coarse_only`, `detail_from_coarse`, `redecode` (`sample_coarse`, `decode_coarse`, `prepare_detail_points`, `sample_detail`, `decode_mesh`, `return_intermediates`) | `kandinsky3d/pipelines/kandinsky3d_geometry/pipeline_kandinsky3d_geometry.py` |
| **Image Preprocessing & DINOv3** | `canvas_resolution` (1024), `obj_scale` (0.975), `recenter`, `remove_background` (`RMBGBackgroundRemover`), `coarse_img_res` (768), `detail_img_res` (1024), `coarse_luma` / `detail_luma`, `coarse_mask_image` / `detail_mask_image` | `kandinsky3d/image_processor.py`, `dino_encoder.py`, `background_removal.py` |
| **DiT Sampling & Schedulers** | `coarse_steps` / `detail_steps`, `coarse_cfg` / `detail_cfg`, `coarse_cfg_start/end`, `detail_cfg_start/end`, `coarse_shift` / `detail_shift`, schedulers (`euler`, `heun`, `dpmpp_multi`, `dpmpp_single`, `unipc`), `stochastic_sampling`, independent `coarse_seed`, `detail_seed`, `anchor_voxel_seed` | `kandinsky3d/schedulers/__init__.py`, `pipelines/sampling.py` |
| **VAE & Sparse Marching Cubes (FMC)** | `coarse_fmc_iso` / `detail_fmc_iso` (0.2), `coarse_occ_threshold` / `detail_occ_threshold`, `coarse_up_chunks` / `detail_up_chunks`, `detail_fmc_cell_repair`, `detail_grid_res` (2048), `detail_prune_t0/t1/t2`, `detail_up_dilation`, `detail_field_attn_k`, `detail_max_points`, `detail_voxel_limit_0/1/2`, `decode_budget_seconds`, `KANDINSKY3D_FAST_FMC_DECODE` | `kandinsky3d/models/autoencoders/autoencoder_hybrid.py`, `nn/vae/decode.py`, `nn/vae/inference_stack.py`, `ops/decode_ops.py` |
| **CUDA Postprocess & Repair** | `n_faces`, `return_orig_mesh`, `fix`, `multiwave_qem`, `remove_separated_components`, `floater_bbox_ratio`, `min_face_ratio`, `n_rays`, `min_patch_rays`, `max_bounces`, `min_vote_margin`, `ray_seed` | `kandinsky3d/mesh_postprocessor.py`, `kandinsky3d/ops/repair_ops.py` |
| **Texture Pipeline & DEF Projection** | `num_inference_steps`, `guidance_scale`, `material_guidance_scale`, `canvas_height`, `canvas_width`, `uv_resolution`, `render_resolution`, `align_image_to_mesh`, `pbr_start`, `use_dynamic_shifting`, `base_shift`, `max_shift`, `stochastic_sampling`, `render_timeout_seconds`, `xatlas_timeout_seconds`, `view_weights`, `conflict_threshold`, `owner_factors`, `cosine_thresholds`, `rebake_def` | `kandinsky3d/pipelines/kandinsky3d_texture/pipeline_kandinsky3d_texture.py`, `texture_projection.py` |
| **Runtime & CUDA Backends** | `geo_offload` (`staged`/`pinned`/`model`/`none`), `tex_offload` (`model`/`sequential`/`none`), `dit_backend`/`vae_backend` (`kandi`/`sdpa`/`fa2`/`fa3`/`auto`), `allocator`, `geo_dtype`/`tex_dtype`, `LIBREPAIR_DISABLE_PREBUILT`, `LIBMESH_PTXAS_VERBOSE` | `kandinsky3d/runtime/flash_attn_backend.py`, `ops/repair_ops.py`, `.venv/kandinsky3d.json` |

---

## 2. Fixed Bugs, Dead Keys & Wiring Gaps

1. **`apply_export_rotation` dead key (`ui/config.py` -> `ui/worker.py`):**
   - *Finding:* Declared in `DEFAULT_GEO_PARAMS` and saved in `metadata.json`, but completely ignored during mesh export. `kandinsky3d.mesh_processor.rotate_vertices` unconditionally rotates exported vertices.
   - *Resolution:* Wired in `ui/worker.py`; when `apply_export_rotation=False`, applies the exact orthogonal transpose inverse (`R2^T` then `R1^T`) to exported `detail` and `coarse` meshes. Default remains `True`.
2. **`export_formats` non-GLB artifact bug (`ui/worker.py`):**
   - *Finding:* `artifacts["detail_glb"]` was populated even when `.glb` was omitted from `export_formats`.
   - *Resolution:* Populate `artifacts["primary_mesh"]` plus format-specific keys (`detail_glb`, `detail_obj`, `detail_ply`, `detail_stl`) only for formats actually exported.
3. **`save_sheets` ignored (`ui/config.py` -> `ui/worker.py`):**
   - *Finding:* `DEFAULT_TEX_PARAMS["save_sheets"]` had no effect in `ui/worker.py`.
   - *Resolution:* Honor `save_sheets` (`True` persists `albedo_sheet.png`, `material_sheet.png`, `blender_conditioning_sheet.png`; `False` skips sheet PNG writes and sets `has_sheets=False`).
4. **`DEFAULT_STUDIO_SETTINGS["tex_offload"]` 24 GB OOM default (`ui/config.py`):**
   - *Finding:* Defaulted to `"model"`, causing OOM on 24 GB RTX 4090 because `Kandinsky3D-tex` is `25.24 GiB`.
   - *Resolution:* Changed default in `ui/config.py` to `"sequential"` (~10.3 GB peak VRAM).
5. **Hardcoded `X:\_Models_3D\mira-scene-deps\RMBG-2.0` (`ui/worker.py`):**
   - *Finding:* Worker hardcoded an external drive path for RMBG-2.0.
   - *Resolution:* Added `"rmbg_model": ""` to `DEFAULT_STUDIO_SETTINGS` (`ui/config.py`) with resolution order: `<models_dir>/RMBG-2.0` -> `settings["rmbg_model"]` -> legacy fallback `X:\_Models_3D\mira-scene-deps\RMBG-2.0` -> Hub ID `briaai/RMBG-2.0`.
6. **Silent Texture DiT Progress & Missing `tex_base_configs` Reset (`ui/worker.py`):**
   - *Finding:* `pipe.set_progress_bar_config(disable=True)` stalled UI progress at 4% for ~270–376s, and warm `run_tex` runs accumulated mutated `pipe.config` / `scheduler.config`.
   - *Resolution:* Snapshot `tex_base_configs` in `ensure_tex`, restore before every run, and wrap `pipe.progress_bar` to emit per-step SSE progress events (`stage="tex"`).
7. **Missing `flex_gemm_autotune_cache` UI Control & `tex` Repro Snippet:**
   - *Resolution:* Exposed `flex_gemm_autotune_cache` in `Runtime & Models` UI and added `_make_repro_tex_snippet(...)` in `ui/worker.py`.

---

## 3. Newly Discovered & Integrated R2 Capabilities

| Capability | Upstream Location | Integration in Kandinsky3D Studio |
|---|---|---|
| **`detail_from_coarse_latents` mode** | `pipeline_kandinsky3d_geometry.py` (`decode_coarse` + `prepare_detail_points`) | Previously `detail_from_coarse` only read `key_pcd.pt`, ignoring saved `coarse_latents.pt`. New mode re-decodes `coarse_latents.pt` and re-samples anchor points so `coarse_fmc_iso`, `coarse_occ_threshold`, and `anchor_voxel_seed` can be tuned without re-running Coarse DiT. Exposed via `mode="detail_from_coarse_latents"` and preset `reanchor_from_latents`. |
| **`detail_fused_lattice_lookup`** | `kandinsky3d/ops/decode_ops.py:360` (`vae._decode_backend.rep_config.get("fused_lattice_lookup", True)`) | Note: `AutoencoderHybrid.__init__` restricts `decode_repr_config` to `{"fmc_iso", "fmc_cell_repair", "grid_res"}` via `validate_config`. Therefore `ui/worker.py` patches `pipe.vae._decode_backend.rep_config["fused_lattice_lookup"]` **after** `pipe.vae._ensure_decode_backend()`, toggling between fast CUDA `FusedLattice` and `CornerSupport` fallback. |
| **`detail_sliding`** | `kandinsky3d/nn/vae/inference_stack.py:479, 590, 640` (`HybridTransformerDecoder.key_attn_sliding`, `HybridUpsampler.sparse_blocks[i].window`) | `HybridUpsampler` bakes `window = patch_size // 2 if sliding else -1` into each `SparseTransformerBlock` at `__init__`. Integrated by patching `decoder.key_attn_sliding`, `upsampler.register_to_config(sliding=...)`, and updating `block.window` across `upsampler.sparse_blocks` (with snapshot/restore in `geo_base_configs`). |
| **`run_intersection_audit` (`audit_intersections`)** | `kandinsky3d/ops/repair_ops.py:40` | Optional CUDA BVH self-intersection audit on final mesh triangles (`DEFAULT_GEO_PARAMS["run_intersection_audit"] = False`; enabled in `ultra_print`). Records `self_intersections` count in `mesh_stats["detail"]` alongside watertight `volume` and `surface_area`. |
| **UV Atlas Validation & DEF Diagnostics** | `kandinsky3d/uv_utils.py:47, 108` (`validate_uv_atlas`, `validate_preserved_surface`) & `texture_projection.py:689` (`run_def`) | Previously discarded `prepare_mesh_uv` report and `run_def` `observed`/`diagnostics` are now persisted into `tex_stats` in `metadata.json` (`uv_coverage_pct`, `degenerate_uv_faces`, `observed_texels_pct`, `skipped_views`, `per_view_accepted`, `per_view_position_mismatch`, `f2_uv_local_texels`, `f2_dijkstra_texels`, `f2_opencv_texels`) plus `textures/def_observed_mask.png`. |
| **UV + Blender 6-View Cache, `tex_latents.pt`, `rediffuse_tex` & Fast `rebake_def`** | `pipeline_kandinsky3d_texture.py` (`Kandinsky3DTexturePipelineOutput.latents`, `prepare_mesh_uv`, `render_six_view`) | Persists `textures/uv_prepared.glb`, `latents/rendered_passes.npz` (with `mesh_sha256`, `uv_resolution`, `render_resolution`), and `latents/tex_latents.pt` (`save_tex_latents=True`). Enables `rediffuse_tex` (new seed/CFG without re-running xatlas+Blender) and accelerates matching `rebake_def` from ~100–280s to ~5–15s. |
| **Texture Scheduler Extended Controls** | `diffusers.FlowMatchEulerDiscreteScheduler` (`shift_terminal`, `time_shift_type`) | Exposed `tex_shift_terminal` (`0.0` -> `None`) and `tex_time_shift_type` (`"linear"` \| `"exponential"`) in `DEFAULT_TEX_PARAMS` and `worker.py`. |
| **`benchmark_attention.py --set`** | `Kandinsky3D/benchmark_attention.py:107` | Extended `POST /api/tools/benchmark` to support `set_backends: [dit, vae]` so `.venv\kandinsky3d.json` can be updated directly without running a full benchmark. |
| **CPU Cycles Blender 3D Previews** | `Kandinsky3D/.local/blender/blender-4.1.1-windows-x64/blender.exe` | New `ui/preview_renderer.py` renders `clay_sheet.png`, `pbr_sheet.png`, and 3/4 `thumb.png` using `scene.cycles.device = "CPU"` (0 VRAM, zero GPU contention) with temp pinned to `.tmp`. |

---

## 4. Upstream-Only Items, Intentional Exclusions & Repo Artifacts

| Item | Location | Status & Rationale |
|---|---|---|
| **`invert_sigmas=True` (`FlowMatchEulerDiscreteScheduler`)** | `diffusers.FlowMatchEulerDiscreteScheduler` | **Intentionally Excluded.** Reverses flow sigmas (`1 - sigmas`), which is incompatible with CogView4 texture DiT training/inference schedule and corrupts denoising. Documented in `HIDDEN_SETTINGS_AUDIT`. |
| **`AutoencoderHybrid.occ_decoder` / `.occupancy()`** | `kandinsky3d/models/autoencoders/autoencoder_hybrid.py:131` | **Upstream Artifact.** Public Python method computing a 3D occupancy probability volume (`128³`) without extracting a mesh. Not needed in normal mesh generation (which uses `decode()` -> `GeometryDecodeBackend`). |
| **`build_extensions.py` & `build_config.py`** | `Kandinsky3D/build_extensions.py`, `kandinsky3d/build_config.py` | **Runtime Tool.** Compiles `FlexGEMM` and `kandinsky3d-ops` with SM auto-detection (`SM 8.9` for RTX 4090). Pre-built wheels/extensions are already installed in `.venv`. |
| **Dummy `_encode()` RNG alignment** | `pipeline_kandinsky3d_texture.py:331` | **Upstream Artifact.** Encodes a 6× repeated source image through CogView4 VAE and discards the result solely to advance the global torch RNG identically to training scripts. Preserved untouched in upstream. |
| **`mesh_postprocessor.py` `pyfqmr` path** | `kandinsky3d/mesh_postprocessor.py` | **Upstream Dead Code.** References `pyfqmr`, which is absent from `requirements.txt` and unused in production QEM (`repair_ops.py`). |
| **`image_processor.py` `augmented` flag** | `kandinsky3d/image_processor.py` | **Upstream No-op.** Present in signature, performs no operation. |
| **`pipeline_io.py` `migrate_kandinsky3d_hub_v2.py` ref** | `kandinsky3d/loaders/pipeline_io.py` | **Upstream Missing Script.** Referenced in a comment/message; script does not exist in the repository. |
| **`README` `tests/` command** | `Kandinsky3D/README.md` | **Upstream Missing Folder.** Upstream README mentions running `tests/`, but no `tests/` directory ships in `Kandinsky3D/`. Studio's own test suite lives at `M:\Neyrosety\Kandinsky3D-geo\tests\`. |
| **`nn/dit/inference_stack.py` TODOs** | `kandinsky3d/nn/dit/inference_stack.py:139, 148` | **Upstream Author TODOs.** `# TODO may be layer_norm` and `# TODO make delta norm conditional` in `_cond_mod_layout` / `_cond_residual_layout`. |
