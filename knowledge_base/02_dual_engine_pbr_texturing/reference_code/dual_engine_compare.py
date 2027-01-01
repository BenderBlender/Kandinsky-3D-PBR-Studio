"""REST recipe: run SuperTex 4K and UltraTex Hero 1536 sequentially on the same geometry."""

from __future__ import annotations

import time
import requests

BASE = "http://127.0.0.1:7868"


def wait_job(job_id: str, timeout: int = 1800) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = requests.get(f"{BASE}/api/library/items/{job_id}", timeout=10).json()
        item = resp.get("item", resp)
        if item["status"] == "done":
            return item
        if item["status"] == "error":
            raise RuntimeError(item.get("error", f"Job failed: {job_id}"))
        time.sleep(3.0)
    raise TimeoutError(job_id)


def compare_dual_engine(project: str, geo_job_id: str, seed: int = 42) -> tuple[dict, dict]:
    st_req = requests.post(
        f"{BASE}/api/tex/run",
        json={
            "project": project,
            "title": f"{project} SuperTex 4K",
            "source_job_id": geo_job_id,
            "preset": "tex_supertex_4k",
            "params": {"seed": seed, "bake_normal_from_highpoly": True, "bake_ao_cavity": True},
        },
        timeout=15,
    ).json()
    st_item = wait_job(st_req["job_id"])

    ut_req = requests.post(
        f"{BASE}/api/ultratex/run",
        json={
            "project": project,
            "title": f"{project} UltraTex Hero 1536",
            "source_job_id": geo_job_id,
            "preset": "ultratex_hero_4k",
            "params": {"seed": seed, "bake_normal_from_highpoly": True, "bake_ao_cavity": True},
        },
        timeout=15,
    ).json()
    ut_item = wait_job(ut_req["job_id"])
    return st_item, ut_item
