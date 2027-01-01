"""Pure-CPU GLB JSON chunk inspector for TANGENT, normalTexture, and occlusionTexture."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path


def inspect_glb(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Not a valid GLB file: {glb_path}")
    json_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:  # JSON
        raise ValueError(f"Missing JSON chunk in GLB: {glb_path}")
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    prims = [p for m in doc.get("meshes", []) for p in m.get("primitives", [])]
    mats = doc.get("materials", [])
    return {
        "file": str(glb_path),
        "bytes": len(raw),
        "has_tangent": any("TANGENT" in (p.get("attributes") or {}) for p in prims),
        "has_texcoord_0": any("TEXCOORD_0" in (p.get("attributes") or {}) for p in prims),
        "has_normal_texture": any("normalTexture" in m for m in mats),
        "has_occlusion_texture": any("occlusionTexture" in m for m in mats),
        "material_count": len(mats),
        "image_count": len(doc.get("images", [])),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python verify_glb_maps.py <path/to/model.glb>")
    print(json.dumps(inspect_glb(Path(sys.argv[1])), ensure_ascii=False, indent=2))
