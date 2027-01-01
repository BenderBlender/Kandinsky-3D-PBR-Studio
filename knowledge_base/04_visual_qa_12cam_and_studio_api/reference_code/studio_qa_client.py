"""Zero-VRAM helper client for Kandinsky3D Studio discovery & 12-camera QA sheet."""

from __future__ import annotations

import json
import sys
import requests

BASE = "http://127.0.0.1:7868"


def check_status() -> dict:
    return requests.get(f"{BASE}/api/status", timeout=5).json()


def trigger_inspection_12cam(job_id: str) -> dict:
    resp = requests.post(f"{BASE}/api/library/items/{job_id}/render_inspection", timeout=300)
    resp.raise_for_status()
    return resp.json()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(json.dumps(check_status(), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(trigger_inspection_12cam(sys.argv[1]), ensure_ascii=False, indent=2))
