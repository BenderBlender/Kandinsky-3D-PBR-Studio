"""Pure-CPU healthcheck wrapper around tools/funes_pro.py doctor."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
CLI = WORKSPACE_ROOT / "tools" / "funes_pro.py"
TMP_DIR = WORKSPACE_ROOT / ".tmp"


def main() -> int:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"TEMP": str(TMP_DIR), "TMP": str(TMP_DIR), "TMPDIR": str(TMP_DIR), "PYTHONUTF8": "1"})
    py = Path(r"C:\Python310\python.exe")
    exe = str(py) if py.is_file() else sys.executable
    res = subprocess.run([exe, "-B", "-X", "utf8", str(CLI), "doctor"], env=env, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        return res.returncode
    data = json.loads(res.stdout)
    print(json.dumps({
        "ok": True,
        "funes_version": data.get("funes_version"),
        "shared_engine": data.get("shared_engine"),
        "locked_embedding_model": data.get("locked_embedding_model"),
        "chunks_lance_exists": data.get("chunks_lance_exists"),
        "userprofile_dot_funes_exists": data.get("userprofile_dot_funes_exists"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
