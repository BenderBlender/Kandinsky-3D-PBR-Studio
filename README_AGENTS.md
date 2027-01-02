# Kandinsky3D Studio — Agent & Automation Entrypoint (`README_AGENTS.md`)

Machine- and human-readable guide for operating **Kandinsky3D Studio** (`http://127.0.0.1:7868`) programmatically on Windows + NVIDIA RTX 4090 (24 GB VRAM).

---

## 1. Architecture & Discovery Endpoints

Kandinsky3D Studio runs a **FastAPI + Uvicorn** control server (`ui/server.py`) backed by a persistent, isolated **GPU worker subprocess** (`ui/worker.py`) and a structured **Unified Model Library** (`library/`).

Before scraping source files, query these live discovery endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/capabilities` (alias `/api/agent-manifest`) | `GET` | Full machine-readable studio manifest: runtime invariants, VRAM/disk rules, local model paths, endpoints schema, `knowledge_base`, `project_memory`, R2 audit summary. |
| `/api/knowledge-base` | `GET` | Project Knowledge Base registry (`knowledge_base/NN_*/SKILL.md`) and `Funes-Pro` local memory status. |
| `/api/presets` | `GET` | All named Geo & Tex presets (`GEO_PRESETS`, `TEX_PRESETS`), defaults (`DEFAULT_GEO_PARAMS`, `DEFAULT_TEX_PARAMS`), and `PRESET_SELECTION_GUIDE`. |
| `/api/root-agents.md` | `GET` | Serves root `AGENTS.md` (rules, KB router, local memory authority guard) as `text/markdown`. |
| `/api/agents.md` | `GET` | Serves this `README_AGENTS.md` as `text/markdown`. |
| `/api/status` | `GET` | Live GPU telemetry (`nvidia-smi`), worker state, loaded models (`geo`/`tex`), `cumesh` capability, queue status. |
| **MCP `kandinsky3d-studio`** | `stdio` | Project-local MCP server (`tools/kandinsky3d_studio_mcp.py`, registered in `.mcp.json`, `.agents/plugins/kandinsky3d-studio/`, `.codex/config.toml`) with 11 tools wrapping Studio HTTP API & `CuMesh` GPU (`k3d_status`, `k3d_capabilities`, `k3d_list_presets`, `k3d_list_models`, `k3d_run_geo`, `k3d_run_tex`, `k3d_run_ultratex`, `k3d_enhance_highpoly`, `k3d_unbake_relief`, `k3d_mesh_postprocess`, `k3d_visual_qa_and_vram`). |
| `/api/tex/unbake_relief` | `POST` | Optional (`keep_original_sharp` default = OFF): recover 3D relief from `textured_mesh.glb` + 4K `baked_normal.png` via `CuMesh` presets (`unbake_gn_crisp_1lvl`, `unbake_gn_smooth`, `unbake_pcg_coarse`). |
| `/api/mesh/postprocess` | `POST` | Direct `.glb` simplification/repair without `.pt` latents. Presets: **`original`** (default, Kandinsky `_libmesh`, max fine detail) vs **`CuMesh`** (`cumesh_taubin0`, `cumesh_taubin1`, `cumesh_taubin2`, `cumesh_remesh_dc` `384³`; legacy aliases supported). |
| `/api/bootstrap` | `GET` | Full UI bootstrap payload (settings, models status, Blenders, test inputs, presets, R2 audit list). |
| `/api/library/models` | `GET` | Unified model cards grouped across `Coarse`, `Detail`, `Re-decode`, `Textured` slots with full version history. |
| `/api/library/items/{job_id}` (alias `/api/jobs/{job_id}`) | `GET` | Poll single job status, `urls`, `artifacts`, `mesh_stats`, `tex_stats`, `timings`, and `repro`. |

---

## 2. Mandatory Runtime & Disk Invariants (Windows + RTX 4090)

1. **Zero `C:` Temp / Cache Writes:**
   All temporary files and compiler caches MUST stay under `M:\Neyrosety\Kandinsky3D-geo\.tmp` (and HuggingFace caches under `<models_dir>\_hf_cache`):
   ```powershell
   $env:TEMP = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
   $env:TMP = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
   $env:TMPDIR = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
   $env:TORCHINDUCTOR_CACHE_DIR = "M:\Neyrosety\Kandinsky3D-geo\.tmp\torchinductor"
   $env:TRITON_CACHE_DIR = "M:\Neyrosety\Kandinsky3D-geo\.tmp\triton"
   $env:TORCH_COMPILE_DISABLE = "1"
   ```
2. **`TORCH_COMPILE_DISABLE=1` & `vcvars64.bat`:**
   `TORCH_COMPILE_DISABLE=1` prevents TorchInductor from hanging on `get_time_encoding`. `WorkerManager._load_msvc_env()` automatically forwards MSVC `vcvars64.bat` variables to the GPU worker.
3. **24 GB VRAM Offload Rules (RTX 4090):**
   - **Geometry (`Kandinsky3D-geo`):** `geo_offload="staged"` (`pinned_cpu_offload=None`, ~15.6 GB peak VRAM) and `geo_dtype="float16"`.
   - **Texture (`Kandinsky3D-tex`, 25.24 GiB):** MUST use `tex_offload="sequential"` (~10.3 GB peak VRAM; `"model"` OOMs on 24 GB) and `tex_dtype="bfloat16"` (CogView4 texture DiT supports `bfloat16` or `float32` only — never `float16`).
4. **Local Weights & Pre-tuned Backends:**
   - Configured in `studio_settings.json` (`models_dir`, `dino_model`, `blender_path`, optional `rmbg_model`).
   - `.venv\kandinsky3d.json` sets `KANDINSKY3D_DIT_FLASH_BACKEND=kandi`, `KANDINSKY3D_VAE_FLASH_BACKEND=kandi`, `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`.
   - Blender 4.1.1 path: `M:\Neyrosety\Kandinsky3D-geo\Kandinsky3D\.local\blender\blender-4.1.1-windows-x64\blender.exe`.
5. **Upstream Immutability & Test Isolation:**
   - Never modify `Kandinsky3D/` upstream files.
   - For isolated test runs without mutating `M:\Neyrosety\Kandinsky3D-geo\library\`, set `KANDINSKY3D_LIBRARY_DIR` before starting the test process.
6. **Mandatory Large Multi-Angle 3D Shots (No Tiny Previews):**
   - Whenever inspecting, comparing, or presenting 3D assets, ALWAYS produce and show **large close-up renders (`≥ 1024–1500 px` per single view, or 2-up macro comparisons `≥ 1600–1800 px`) from multiple angles** (`Front 0°`, `3/4 +45°`, `Right 90°`, `Back 180°`, `Left 270°`, plus `Macro` detail close-ups).
   - `POST /api/library/items/{job_id}/render_inspection` now renders `tile_size=768` (`3072×2388` sheet) AND saves 6 native `1024×1024` individual views under `preview/closeup_shots/` (returned as `urls.closeup_shots`). Never accept or report 3D quality from small `< 640 px` thumbnails or single-angle views.

---

## 3. Starting, Stopping & Healthchecking the Server

```powershell
# Recommended interactive start (pins all env vars & opens browser once ready):
M:\Neyrosety\Kandinsky3D-geo\start_studio.bat
# (or headlessly without opening a browser: start_studio.bat --no-browser)
# (PowerShell alternative: M:\Neyrosety\Kandinsky3D-geo\start_ui.ps1)

# Clean stop (gracefully unloads GPU worker + stops Uvicorn on port 7868):
M:\Neyrosety\Kandinsky3D-geo\stop_studio.bat --no-wait

# Headless server start (PowerShell):
$env:TEMP = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
$env:TMP = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
$env:TMPDIR = "M:\Neyrosety\Kandinsky3D-geo\.tmp"
$env:TORCHINDUCTOR_CACHE_DIR = "M:\Neyrosety\Kandinsky3D-geo\.tmp\torchinductor"
$env:TRITON_CACHE_DIR = "M:\Neyrosety\Kandinsky3D-geo\.tmp\triton"
$env:TORCH_COMPILE_DISABLE = "1"
Set-Location M:\Neyrosety\Kandinsky3D-geo
M:\Neyrosety\Kandinsky3D-geo\.venv\Scripts\python.exe -m uvicorn ui.server:app --host 127.0.0.1 --port 7868
```

Verify health:
```powershell
Invoke-RestMethod http://127.0.0.1:7868/api/status
```

---

## 4. Preset Selection Guide

### Geometry Presets (`POST /api/geo/run` with `"preset": "<key>"`)

| Preset Key | Tier | Target Faces | Est. Time (4090) | Peak VRAM | When to Use |
|---|---|---|---|---|---|
| `draft_fast` | Draft | 50k | 20–35s | ~14.5 GB | Fast smoke test & silhouette validation (`15/10` steps, `grid_res=1024`) |
| `coarse_preview` | Draft | ~100k | 10–20s | ~12.5 GB | `coarse_only` blocking (`512^3`); follow with `detail_from_coarse` / `reanchor_from_latents` |
| `balanced` | Balanced | 150k | 45–70s | ~16.5 GB | Everyday high-detail preview (`28/20` steps, `2048^3` FMC + `cell_repair`) |
| `for_texture_100k` | Balanced | 100k | 75–105s | ~18.0 GB | **Best before PBR (Original)**: full `50/30` steps, `mesh_simplifier="original"` (max fine detail) |
| `balanced_cumesh` | Balanced | 150k | 45–70s | ~16.5 GB | **CuMesh** `150k` (`Taubin=0`): cleaner UV topology, slightly softer micro-edges than `Original` |
| `for_texture_100k_cumesh` | Balanced | 100k | 75–105s | ~18.0 GB | **CuMesh** `100k` (`Taubin=0`): `−64%` UV seams & `13.5×` fewer needle slivers (slightly softer) |
| `official_standard` | Standard | 600k | 75–110s | ~18.5 GB | Official checkpoint defaults (`50/30` steps, CFG `3.0`, `fmc_iso=0.2`) |
| `hard_surface_armor` | High | 800k | 95–130s | ~20.5 GB | Mechs, vehicles, armor, sharp chamfers (`55/40` steps, `fmc_iso=0.15`, `multiwave_qem`) |
| `hero_sculpt_face` | High | 1.0M | 105–145s | ~21.5 GB | Characters, faces, organic sculpts (`60/42` steps, `1.0M` faces) |
| `ultra_print` | Ultra | 1.5M | 130–190s | ~22.5 GB | 3D printing / max detail + CUDA self-intersection audit (`run_intersection_audit=True`) |
| `ultra_raw_fmc` | Ultra | raw | 110–150s | ~21.5 GB | Un-simplified raw `2048^3` FMC mesh (`return_orig_mesh=True`) |
| `low_vram_16gb` | Utility | 300k | 90–130s | ~15.5 GB | Complex scenes needing smaller SDF chunks (`detail_max_points=1M`, `up_chunks=12`) |
| `redecode_for_tex_100k` | Workflow | 100k | 8–15s | ~12.0 GB | `mode="redecode"` (`Original`): `detail_latents.pt` -> `100k` mesh (max fine detail) |
| `redecode_for_tex_100k_cumesh` | Workflow | 100k | 8–16s | ~12.0 GB | `mode="redecode"` (`CuMesh`, `Taubin=0`): `detail_latents.pt` -> cleaner `100k` UV mesh |
| `reanchor_from_latents` | Workflow | 600k | 35–55s | ~16.5 GB | `mode="detail_from_coarse_latents"` on `coarse_latents.pt` (re-samples anchor voxels / `coarse_fmc_iso`) |
| `dpmpp_fast` | Lab | 400k | 35–55s | ~16.5 GB | Alternative `DPMSolver++ Multistep` solver test |
| `color_experiment` | Lab | 600k | 75–110s | ~18.5 GB | Disables `coarse_luma`/`detail_luma` (A/B experiments only) |
| `stylized_mild_cfg` | Style | 500k | 75–105s | ~18.5 GB | Mild smoothing at high CFG (`4.2/4.0`, `cfg_rescale=0.35`) |
| `stylized_smooth_cfg` | Style | 400k | 70–100s | ~18.5 GB | Smooth stylization (`5.5/5.0`, `cfg_rescale=0.65`, reduces bloat & fine pores) |

### Mesh Postprocess & Unbake Presets (`Original` vs `CuMesh`)

| Endpoint | Preset Key | Behavior / Trade-off |
|---|---|---|
| `/api/mesh/postprocess` | **`original`** *(default)* | Kandinsky `_libmesh.simplify` (`~0.2 s` GPU): **max fine detail** (`2.6×` sharper `GT→mesh` edges), more skinny slivers |
| `/api/mesh/postprocess` | `cumesh_taubin0` | `CuMesh` repair + hole-fill + `Taubin=0`: **0 degen, `13.5×` fewer slivers, `−64%` UV seams** (slightly softens micro-edges) |
| `/api/mesh/postprocess` | `cumesh_taubin1` | `CuMesh` repair + `Taubin=1`: clean UV topology + 1 mild denoise step |
| `/api/mesh/postprocess` | `cumesh_taubin2` | `CuMesh` repair + `Taubin=2`: smooth stylized polish |
| `/api/mesh/postprocess` | `cumesh_remesh_dc` | Narrow-band Dual Contouring `384³` for broken/self-intersecting meshes |
| `/api/tex/unbake_relief` | **`keep_original_sharp`** *(default)* | Disabled (HTTP 400 if invoked): keep original sharp mesh + Method 1 `4K Normal` |
| `/api/tex/unbake_relief` | `unbake_gn_crisp_1lvl` / `unbake_gn_smooth` | `GN` 1-lvl (`1.35×`) or 2-lvl PN (softens chamfers on `125k` meshes) |
| `/api/tex/unbake_relief` | `unbake_pcg_coarse` | Deep `PCG` relief push — use only for coarse external `10k–40k` meshes without High-Poly |

> **Agent Memo (`Original` vs `CuMesh` & Honest A/B):** Group A (`CuMesh GPU UV`, `GPU BVH` in Method 1 `23×` faster / `PSNR 73.7 dB`, `X-Ray`) has ZERO 3D detail loss and stays ON. Group B (`CuMesh` simplification, `CFG Rescale`, `Unbake`) smooths fine detail to varying degrees — keep `Original` defaults unless clean UV topology / hole repair / stylization is requested. Always compare simplifiers at **equal polygon counts** using large high-contrast Studio viewport shaders (`MatCap RedWax` / `Terracotta`, dark `Clay + GTAO`, `Wire`, `PBR`, `UV`, `X-Ray`). See `knowledge_base/06_trellis3_cumesh_and_presets/SKILL.md`.

### Texture Presets (`POST /api/tex/run` with `"preset": "<key>"`)

| Preset Key | Tier | UV / Render | Est. Time (4090) | Peak VRAM | When to Use |
|---|---|---|---|---|---|
| `tex_draft_1k` | Draft | 1024 / 512 | 35–55s | ~10.3 GB | Fast depth alignment & DEF projection smoke check (`10` steps) |
| `tex_balanced_2k` | Standard | 2048 / 512 | 70–110s | ~10.5 GB | Standard official 2K PBR (`20` steps, Albedo CFG `2.5`, Mat CFG `1.5`) |
| `tex_hero_2k` | High | 2048 / 512 | 105–150s | ~10.8 GB | Clean seams & high quality (`35` steps, `conflict_threshold=0.18`) |
| `tex_ultra_4k` | Ultra | 4096 / 768 | 160–240s | ~12.5 GB | Showcase 4K UV atlas & 768 conditioning renders |
| `tex_metal_armor` | Style | 2048 / 512 | 95–135s | ~10.6 GB | Metallic armor, weapons, mechs (boosted `material_guidance_scale=2.4`) |
| `tex_organic_face` | Style | 2048 / 512 | 95–135s | ~10.6 GB | Faces, skin, organic creatures (boosted front view weight `1.4`) |
| `tex_rediffuse` | Workflow | 2048 / 512 | 45–80s | ~10.3 GB | `mode="rediffuse_tex"`: re-runs Texture DiT with new seed/CFG on cached `uv_prepared.glb` + `rendered_passes.npz` |
| `tex_rebake_def` | Workflow | 2048 / 512 | 5–15s | ~1.5 GB | `mode="rebake_def"`: fast DEF re-projection with new `view_weights`/`conflict_threshold` using cached passes |

---

## 5. End-to-End API Recipes

### Python (`requests`) Workflow: Geo -> Re-decode -> Tex -> Re-bake DEF -> Unload

```python
import time
import requests

BASE = "http://127.0.0.1:7868"

def wait_job(job_id: str, timeout: int = 600) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = requests.get(f"{BASE}/api/library/items/{job_id}", timeout=10).json()
        item = r.get("item", r)
        if item["status"] == "done":
            return item
        if item["status"] == "error":
            raise RuntimeError(item.get("error", "Job failed"))
        time.sleep(2.0)
    raise TimeoutError(job_id)

# 1. Inspect available presets and test inputs
presets = requests.get(f"{BASE}/api/presets", timeout=10).json()
caps = requests.get(f"{BASE}/api/capabilities", timeout=10).json()

# 2. Run Geo from a curated test input (auto-sets remove_background=False for *_rgba.png)
geo = requests.post(f"{BASE}/api/geo/run", json={
    "project": "smoke_orc",
    "title": "Space Orc Draft",
    "test_input_slug": "space_orc_head",
    "preset": "draft_fast",
    "params": {"seed": 42},
}, timeout=15).json()
geo_item = wait_job(geo["job_id"])
print("Geo GLB:", geo_item["urls"]["detail_glb"], geo_item["mesh_stats"])

# 3. Re-decode to 100k faces without re-running DiT (8-15s)
redec = requests.post(f"{BASE}/api/geo/run", json={
    "project": "smoke_orc",
    "title": "Space Orc 100k",
    "preset": "redecode_for_tex_100k",
    "params": {"mode": "redecode", "source_job_id": geo["job_id"]},
}, timeout=15).json()
redec_item = wait_job(redec["job_id"])

# 4. Run PBR Texturing directly from source_job_id (auto-resolves detail.glb & input image)
tex = requests.post(f"{BASE}/api/tex/run", json={
    "project": "smoke_orc",
    "title": "Space Orc PBR 1K",
    "source_job_id": redec["job_id"],
    "preset": "tex_draft_1k",
    "params": {"seed": 42},
}, timeout=15).json()
tex_item = wait_job(tex["job_id"])
print("Tex GLB:", tex_item["urls"]["textured_glb"], tex_item.get("tex_stats"))

# 5. Fast DEF Re-bake using cached uv_prepared.glb + rendered_passes.npz (5-15s)
rebake = requests.post(f"{BASE}/api/tex/run", json={
    "project": "smoke_orc",
    "title": "Space Orc Rebake Tight DEF",
    "source_job_id": tex["job_id"],
    "preset": "tex_rebake_def",
    "params": {"mode": "rebake_def", "source_job_id": tex["job_id"], "conflict_threshold": 0.18},
}, timeout=15).json()
rebake_item = wait_job(rebake["job_id"])

# 6. Fetch Unified Model card (groups Coarse, Detail, Re-decode, Textured together)
models = requests.get(f"{BASE}/api/library/models", params={"project": "smoke_orc"}, timeout=10).json()
print("Unified models:", len(models["models"]))

# 7. Free 100% VRAM when done
requests.post(f"{BASE}/api/worker/unload", timeout=10)
```

### Uploading a Custom Concept Image

```powershell
# Upload an image to library/uploads/ and use returned path in /api/geo/run:
$resp = curl.exe -s -F "file=@M:\path\to\concept.png" http://127.0.0.1:7868/api/upload
```

---

## 6. Knowledge Base & Project-Local Memory (`Funes-Pro`)

- **Root Rules:** [`AGENTS.md`](AGENTS.md) (`CLAUDE.md` imports `@AGENTS.md`).
- **Knowledge Base:** [`knowledge_base/INDEX.md`](knowledge_base/INDEX.md) (human A4 catalog: [`knowledge_base/00_Knowledge_Base_Guide_RU.pdf`](knowledge_base/00_Knowledge_Base_Guide_RU.pdf); skill standard: [`knowledge_base/HOW_TO_ADD_SKILL.md`](knowledge_base/HOW_TO_ADD_SKILL.md)).
- **Local Session Memory (standalone `work/funes/`, offline CPU):**
  - Skill doc: [`.agents/skills/kandinsky3d-geo-funes/SKILL.md`](.agents/skills/kandinsky3d-geo-funes/SKILL.md)
  - Quick human launcher: [`search_project_memory.bat`](search_project_memory.bat)
  - CLI: `C:\Python310\python.exe -B -X utf8 tools\funes_pro.py recall "<query>" --role assistant --type text` (`doctor`, `get`, `scan`, `sessions`, `export`).
  - **Authority rule:** active defaults always come from `AGENTS.md`, `knowledge_base/INDEX.md`, and `README_AGENTS.md` — never from older archived chat hits tagged `⚠ СТАРШЕ AGENTS.md`. Never invoke `funes.exe` directly outside `tools/funes_pro.py`.
