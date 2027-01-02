"""CPU-only verification suite for Funes-Pro project-local memory, knowledge_base/, PDFs, and Studio discovery API."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = WORKSPACE_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_k] = str(TMP_ROOT)
tempfile.tempdir = str(TMP_ROOT)

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

PY_SYS = Path(r"C:\Python310\python.exe")
if not PY_SYS.is_file():
    PY_SYS = Path(sys.executable)

EXPECTED_SKILLS = [
    "01_geometry_sculpt_and_redecode",
    "02_dual_engine_pbr_texturing",
    "03_highpoly_relief_normal_ao_uv",
    "04_visual_qa_12cam_and_studio_api",
    "05_funes_project_memory",
    "06_trellis3_cumesh_and_presets",
]


def _run_py(args: list[str], stdin_bytes: bytes | None = None, timeout: int = 60) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env.update({
        "TEMP": str(TMP_ROOT),
        "TMP": str(TMP_ROOT),
        "TMPDIR": str(TMP_ROOT),
        "PYTHONUTF8": "1",
    })
    return subprocess.run(
        [str(PY_SYS), "-B", "-X", "utf8", *args],
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(WORKSPACE_ROOT),
        timeout=timeout,
    )


def _list_funes_pids() -> set[int]:
    if os.name != "nt":
        return set()
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process -Name funes -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=10,
    )
    pids: set[int] = set()
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.add(int(line))
    return pids


class TestFunesAndKnowledgeBase(unittest.TestCase):
    def test_funes_pro_standalone_isolation_and_doctor(self) -> None:
        cli = WORKSPACE_ROOT / "tools" / "funes_pro.py"
        self.assertTrue(cli.is_file(), "tools/funes_pro.py missing")
        res = _run_py([str(cli), "doctor"], timeout=60)
        self.assertEqual(res.returncode, 0, msg=res.stdout.decode("utf-8", "replace") + res.stderr.decode("utf-8", "replace"))
        data = json.loads(res.stdout.decode("utf-8"))

        funes_root = (WORKSPACE_ROOT / "work" / "funes").resolve()
        self.assertFalse(data["shared_engine"])
        self.assertTrue(Path(data["engine_bin"]).resolve().is_relative_to(funes_root))
        self.assertTrue(Path(data["models_dir"]).resolve().is_relative_to(funes_root))
        self.assertTrue(data["models_ready_matches_config"])
        self.assertTrue(data["chunks_lance_exists"])
        self.assertEqual(data["locked_embedding_model"], "intfloat/multilingual-e5-small")
        self.assertFalse(data["userprofile_dot_funes_exists"])

        gi_lines = {line.strip() for line in (WORKSPACE_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
        self.assertTrue(any(m in gi_lines for m in ("work/funes/", "work/funes")))
        self.assertIn(".claude/settings.local.json", gi_lines)

        # Ensure single SKILL.md (never duplicated inside plugin dir)
        self.assertTrue((WORKSPACE_ROOT / ".agents" / "skills" / "kandinsky3d-geo-funes" / "SKILL.md").is_file())
        self.assertFalse((WORKSPACE_ROOT / ".agents" / "plugins" / "kandinsky3d-geo-funes" / "skills").exists())

    def test_funes_pro_hooks_and_mcp_proxy_guard(self) -> None:
        hook = WORKSPACE_ROOT / "tools" / "funes_pro_hook.py"
        payload = json.dumps({"cwd": r"Z:\outside_dummy_project_for_hook_test", "conversationId": "dummy"}).encode("utf-8")

        r_agy = _run_py([str(hook), "--harness", "agy"], stdin_bytes=payload, timeout=15)
        self.assertEqual(r_agy.returncode, 0)
        self.assertEqual(json.loads(r_agy.stdout.decode("utf-8")), {"decision": "stop"})

        r_codex = _run_py([str(hook), "--harness", "codex"], stdin_bytes=payload, timeout=15)
        self.assertEqual(r_codex.returncode, 0)
        self.assertEqual(json.loads(r_codex.stdout.decode("utf-8")), {})

        r_claude = _run_py([str(hook), "--harness", "claude"], stdin_bytes=payload, timeout=15)
        self.assertEqual(r_claude.returncode, 0)
        self.assertEqual(r_claude.stdout, b"")

        # Live stdio JSON-RPC check through guarded MCP proxy (interactive client: wait for each id before EOF)
        before_pids = _list_funes_pids()
        mcp_script = WORKSPACE_ROOT / "tools" / "funes_pro_mcp.py"
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "unit-test", "version": "1.0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "status", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "recall", "arguments": {"query": "UltraTex", "k": 2}}},
        ]
        env = os.environ.copy()
        env.update({"TEMP": str(TMP_ROOT), "TMP": str(TMP_ROOT), "TMPDIR": str(TMP_ROOT), "PYTHONUTF8": "1"})
        proc = subprocess.Popen(
            [str(PY_SYS), "-B", "-X", "utf8", str(mcp_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(WORKSPACE_ROOT),
        )
        responses = {}
        try:
            assert proc.stdin is not None and proc.stdout is not None
            for m in msgs:
                proc.stdin.write((json.dumps(m) + "\n").encode("utf-8"))
                proc.stdin.flush()
                if "id" in m:
                    target_id = m["id"]
                    while target_id not in responses:
                        raw_line = proc.stdout.readline()
                        self.assertTrue(raw_line, f"EOF from MCP proxy while waiting for response id={target_id}")
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if "id" in obj:
                            responses[obj["id"]] = obj
            proc.stdin.close()
            proc.wait(timeout=15)
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        self.assertEqual(proc.returncode, 0, msg=stderr_bytes.decode("utf-8", "replace"))

        self.assertIn("Kandinsky3D-geo", responses[1]["result"]["instructions"])
        self.assertIn("AGENTS.md", responses[1]["result"]["instructions"])

        tools_by_name = {t["name"]: t for t in responses[2]["result"]["tools"]}
        self.assertTrue(tools_by_name["recall"]["description"].startswith("[ARCHIVE ONLY — subordinate to AGENTS.md]"))

        self.assertFalse(responses[3]["result"].get("isError", False))
        recall_text = responses[4]["result"]["content"][0]["text"]
        self.assertIn("[⚠ PROJECT ARCHIVE GUARD", recall_text)
        self.assertIn("AGENTS.md", recall_text)

        after_pids = _list_funes_pids()
        self.assertEqual(after_pids - before_pids, set(), "Orphan funes.exe detected after closing MCP stdin")

    def test_knowledge_base_structure_and_pdfs(self) -> None:
        agents_md = WORKSPACE_ROOT / "AGENTS.md"
        self.assertTrue(agents_md.is_file())
        self.assertLess(agents_md.stat().st_size, 24000, "AGENTS.md must stay under Antigravity 24 KB limit")
        self.assertEqual((WORKSPACE_ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip(), "@AGENTS.md")

        kb = WORKSPACE_ROOT / "knowledge_base"
        for req in ("INDEX.md", "README.md", "AGENTS.md", "HOW_TO_ADD_SKILL.md", "_build_pdfs.mjs"):
            self.assertTrue((kb / req).is_file(), f"Missing {req}")
        self.assertTrue((kb / "_template_project_skill" / "SKILL.md").is_file())

        guide_pdf = kb / "00_Knowledge_Base_Guide_RU.pdf"
        self.assertTrue(guide_pdf.is_file())
        self.assertGreater(guide_pdf.stat().st_size, 15000)
        self.assertEqual(guide_pdf.read_bytes()[:5], b"%PDF-")

        for slug in EXPECTED_SKILLS:
            sdir = kb / slug
            self.assertTrue(sdir.is_dir(), f"Missing skill dir: {slug}")
            for req in ("SKILL.md", "AGENTS.md", "README.md", "README_RU.pdf", "roles/NEON_ROLE.md", "roles/ASTRA_ROLE.md", "guides/TECHNICAL_GUIDE.md", "guides/EXPERIMENTS_LOG.md"):
                self.assertTrue((sdir / req).is_file(), f"Missing {slug}/{req}")
            skill_txt = (sdir / "SKILL.md").read_text(encoding="utf-8")
            self.assertTrue(skill_txt.startswith("---\n"), f"{slug}/SKILL.md missing YAML frontmatter")
            for key in ("name:", "description:", "version:", "updated:", "agents:", "status:"):
                self.assertIn(key, skill_txt.split("---", 2)[1], f"{slug}/SKILL.md missing {key}")
            pdf_bytes = (sdir / "README_RU.pdf").read_bytes()
            self.assertEqual(pdf_bytes[:5], b"%PDF-", f"Invalid PDF header in {slug}/README_RU.pdf")
            self.assertGreater(len(pdf_bytes), 15000, f"Unexpectedly tiny PDF in {slug}")
            ex_dir = sdir / "examples"
            self.assertTrue(ex_dir.is_dir())
            for f in ex_dir.rglob("*"):
                self.assertFalse(f.is_symlink(), f"Symlink forbidden: {f}")
                if f.is_file():
                    self.assertLess(f.stat().st_size, 2 * 1024 * 1024, f"Example file >= 2 MB: {f}")

    def test_server_knowledge_base_and_capabilities_endpoints(self) -> None:
        import ui.server as srv

        kb_resp = srv.api_knowledge_base()
        self.assertTrue(kb_resp["ok"])
        self.assertEqual(kb_resp["skill_count"], len(EXPECTED_SKILLS))
        self.assertTrue(kb_resp["project_memory"]["installed"])
        self.assertFalse(kb_resp["project_memory"]["shared_engine"])
        self.assertTrue(kb_resp["project_memory"]["chunks_lance_exists"])

        root_agents_resp = srv.api_root_agents_md()
        self.assertEqual(root_agents_resp.status_code, 200)
        self.assertIn("Kandinsky3D-geo", root_agents_resp.body.decode("utf-8"))

        agents_resp = srv.api_agents_md()
        self.assertEqual(agents_resp.status_code, 200)
        self.assertIn("README_AGENTS.md", agents_resp.body.decode("utf-8"))

        caps = srv.api_capabilities()
        self.assertEqual(caps["knowledge_base"]["skill_count"], len(EXPECTED_SKILLS))
        self.assertTrue(caps["project_memory"]["installed"])
        disc_paths = {item["path"] for item in caps["endpoints"]["discovery"]}
        self.assertIn("/api/knowledge-base", disc_paths)
        self.assertIn("/api/root-agents.md", disc_paths)


if __name__ == "__main__":
    unittest.main()
