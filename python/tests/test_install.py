import json
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]


def test_project_install_offline(tmp_path):
    (tmp_path / ".mcp.json").write_text('{"mcpServers": {"other": {"command": "x"}}}')
    r = subprocess.run([sys.executable, str(KIT / "install.py"), str(tmp_path), "--no-cli", "--tools", "claude,agents,copilot"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for rel in [".claude/skills/prompt-optimizer/SKILL.md", ".agents/skills/prompt-optimizer/scripts/promptslim.py",
                ".github/skills/prompt-optimizer/SKILL.md", ".claude/agents/prompt-optimizer.md",
                ".github/agents/prompt-optimizer.agent.md"]:
        assert (tmp_path / rel).is_file(), rel
    # --no-cli leaves MCP configs alone
    assert json.loads((tmp_path / ".mcp.json").read_text()) == {"mcpServers": {"other": {"command": "x"}}}
    # the bundled script runs from the installed skill
    out = subprocess.run([sys.executable, str(tmp_path / ".agents/skills/prompt-optimizer/scripts/promptslim.py"), "count", str(KIT / "examples/classifier.txt")],
                         capture_output=True, text=True)
    assert out.stdout.strip().isdigit()


def test_agent_files_have_frontmatter():
    for name in ["prompt-optimizer.claude.md", "prompt-optimizer.agent.md"]:
        text = (KIT / "agents" / name).read_text()
        assert text.startswith("---\nname: prompt-optimizer\ndescription: ")
