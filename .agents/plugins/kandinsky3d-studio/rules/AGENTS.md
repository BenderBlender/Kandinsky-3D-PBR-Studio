# Kandinsky3D Studio — Mandatory 3D Visual Inspection Rule

Whenever inspecting, comparing, QA-checking, or presenting **any 3D model** in `M:\Neyrosety\Kandinsky3D-geo`:

- **ALWAYS render and show LARGE close-up shots (`≥ 1024–1500 px` per single angle, or side-by-side 2-up macro comparisons `≥ 1600–1800 px`) from MULTIPLE angles:** `Front 0°`, `3/4 +45°`, `Right 90°`, `Back 180°`, `Left 270°`, plus tight `Macro` close-ups of fine geometry/textures/seams.
- **NEVER evaluate or present 3D models using only small thumbnails (`< 640 px`), thin strip collages, or a single front view** — small previews hide micro-relief, seam tears, holes, normal flips, and back-side defects.
- Use 0-VRAM `Blender 4.1.1 CPU Cycles` (`POST /api/library/items/{job_id}/render_inspection`, which saves `768 px` tiles + 6 native `1024×1024` shots in `preview/closeup_shots/`) AND live Studio viewport checks (`MatCap RedWax` / `Terracotta`, dark `Clay + GTAO`, `Wire`, `PBR`, `X-Ray`, `Normals`, `UV`).

## Presets Memo: `Original` vs `CuMesh` (TRELLIS.3)

- **Group A (ZERO 3D detail loss — always ON):** `CuMesh GPU UV` (`uv_method="auto"`), `GPU BVH` in Method 1 (`23×` faster search, `PSNR 73.7 dB`), and viewport `X-Ray`.
- **Group B (optional smoothing trade-offs — crisp `Original` defaults):**
  - Simplification/Geo: **`original`** / `mesh_simplifier="original"` preserves max fine detail (`2.6×` sharper `GT→mesh` edges). Use **`CuMesh`** presets (`for_texture_100k_cumesh`, `balanced_cumesh`, `redecode_for_tex_100k_cumesh`, `cumesh_taubin0`, `cumesh_taubin1`) when cleaner UV topology (`−64%` seams, `13.5×` fewer needle slivers) or hole repair matters, accepting slight micro-edge softening; `cumesh_taubin2` / `cumesh_remesh_dc` for polish or broken meshes.
  - `CFG Rescale`: **`0.0`** default; `stylized_mild_cfg` (`0.35`) / `stylized_smooth_cfg` (`0.65`) only for stylization/smoothing.
  - `Unbake 4K Normal → 3D`: **`keep_original_sharp`** (OFF) default; `unbake_*` only for soft edges or coarse `10k–40k` meshes without High-Poly.
- **Equal-poly A/B rule:** Always compare simplifiers at **equal triangle counts** (`125k vs 125k`, `240k vs 240k`), never `1.50M` vs `240k`. See `knowledge_base/06_trellis3_cumesh_and_presets/SKILL.md`.
