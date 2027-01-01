"""Minimal REST recipe: Ultra 1.5M geometry -> fast 100k redecode without re-running DiT."""

from __future__ import annotations

import time
import requests

BASE = "http://127.0.0.1:7868"


def wait_job(job_id: str, timeout: int = 900) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = requests.get(f"{BASE}/api/library/items/{job_id}", timeout=10).json()
        item = resp.get("item", resp)
        if item["status"] == "done":
            return item
        if item["status"] == "error":
            raise RuntimeError(item.get("error", f"Job failed: {job_id}"))
        time.sleep(2.0)
    raise TimeoutError(job_id)


def run_ultra_then_redecode(project: str, image_path: str, remove_bg: bool = False, seed: int = 42) -> tuple[dict, dict]:
    geo_req = requests.post(
        f"{BASE}/api/geo/run",
        json={
            "project": project,
            "title": f"{project} Ultra 1.5M",
            "image_path": image_path,
            "preset": "ultra_print",
            "params": {"seed": seed, "remove_background": remove_bg, "run_intersection_audit": True},
        },
        timeout=15,
    ).json()
    ultra_item = wait_job(geo_req["job_id"])

    redec_req = requests.post(
        f"{BASE}/api/geo/run",
        json={
            "project": project,
            "title": f"{project} 100k for PBR",
            "preset": "redecode_for_tex_100k",
            "params": {"mode": "redecode", "source_job_id": geo_req["job_id"]},
        },
        timeout=15,
    ).json()
    redec_item = wait_job(redec_req["job_id"])
    return ultra_item, redec_item
