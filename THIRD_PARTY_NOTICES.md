# Third-Party Notices

Kandinsky3D Studio (`ui/`, `tests/`, docs, scripts) is distributed under the repository's Apache License 2.0. The following third-party components, architectures, and externally downloaded model weights carry their own terms:

## 1. Vendored Code
- **SLA (Sparse-Linear Attention) Triton kernel** — `ui/ultratex_standalone/sparse_attention/`
  - Upstream: https://github.com/thu-ml/SLA
  - License: Apache License 2.0 (SLA Team).
- **CuMesh (GPU mesh processing, BVH, chart-clustered UV, unbake, narrow-band Dual Contouring)** — `tools/cumesh_ext/`
  - Upstream: https://github.com/microsoft/TRELLIS.3 (`extensions/CuMesh`)
  - License: MIT License (`tools/cumesh_ext/LICENSE`). Includes `xatlas` (MIT License, Jonathan Young, `tools/cumesh_ext/third_party/xatlas/LICENSE`). Adapted locally with a pure PyTorch-CUDA trilinear mip sampling fallback (`cumesh/_torch_texture.py`) to run on Windows without `nvdiffrast`.

## 2. Reimplemented Architectures (No Weights Included)
- **FLUX.2 (`FLUX.2-klein-base-9B`) transformer & AutoEncoder reimplementation** — `ui/ultratex_standalone/flux2_backbone.py`
  - Upstream: https://github.com/black-forest-labs/flux2 and https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B
  - Note: Model weights are **not** included in this repository. Downloading and using FLUX.2-klein-base-9B weights requires complying with the **FLUX Non-Commercial License Agreement** (Black Forest Labs).
- **RRDBNet / ESRGAN architecture** — `ui/supertex_enhancer.py`
  - Upstream reference: https://github.com/xinntao/ESRGAN
  - Used at runtime to load `4x-UltraSharp.pth` weights supplied locally by the user.
- **TexVerse G-buffer camera conventions** — `ui/ultratex_standalone/texverse_gbuffer.py`
  - Pure PyTorch reimplementation matching canonical 6-view projection conventions; no weights bundled.

## 3. External Local Weights (Not Distributed With This Repository)
- **`4x-UltraSharp.pth`** (`models/upscale/4x-UltraSharp.pth`)
  - Source: https://huggingface.co/Kim2091/UltraSharp (Kim2091)
  - License: **CC BY-NC-SA 4.0** (non-commercial; ShareAlike). Verify commercial licensing directly with the rights holder before commercial use.
- **UltraTex FLUX.2 LoRA & auxiliary files** (`models/UltraTex-FLUX2/ultratex_flux2*.safetensors`, `ultratex_flux2_decoder.pt`, `ultratex-empty-flux2.pt`)
  - Loaded locally from `models/UltraTex-FLUX2/`; not distributed in this repository. Check the respective source license terms before redistribution or commercial use.
- **`briaai/RMBG-2.0`** — optional background removal weights; see the rights holder's license on Hugging Face.

## 4. Git Submodule
- **`Kandinsky3D/`** — https://github.com/ai-forever/Kandinsky3D
  - Governed by its own `Kandinsky3D/LICENSE` (Apache-2.0) and `Kandinsky3D/THIRD_PARTY_NOTICES.md`.
