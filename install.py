#!/usr/bin/env python3
"""Install the prompt-optimizer skill and agent into a project.

    python install.py [PROJECT_DIR]            # skill + agent + CLI + MCP config
    python install.py . --no-cli               # skill + agent only (no downloads)
    python install.py . --tools all            # skill for every supported tool
    python install.py . --js                   # also: npm install the JS package

What it writes inside PROJECT_DIR (default: current folder):
  .claude/skills/prompt-optimizer/  .agents/skills/prompt-optimizer/   the skill
  .claude/agents/prompt-optimizer.md                                  agent (Claude Code, VS Code)
  .github/agents/prompt-optimizer.agent.md                            agent (GitHub Copilot)
  .promptslim/venv/                    the promptslim CLI + MCP server (unless --no-cli)
  .mcp.json, .vscode/mcp.json          MCP server entry, merged into existing files (unless --no-mcp)
  .gitignore                           adds .promptslim/ (the local venv)
Existing files are updated in place; other entries in JSON configs are kept.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

KIT = Path(__file__).resolve().parent
SKILL = KIT / "skill" / "prompt-optimizer"
SKILL_DIRS = {
    "claude": ".claude/skills",    # Claude Code (also read by Copilot, OpenCode)
    "agents": ".agents/skills",    # shared standard: Codex, Cursor, Gemini CLI, Copilot, OpenCode
    "copilot": ".github/skills",
    "cursor": ".cursor/skills",
    "codex": ".codex/skills",
    "gemini": ".gemini/skills",
    "opencode": ".opencode/skills",
    "windsurf": ".windsurf/skills",
    "kiro": ".kiro/skills",
}
DEFAULT_TOOLS = ["claude", "agents"]


def say(msg: str) -> None:
    print(f"  {msg}")


def copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        if "__pycache__" in item.parts:
            continue
        target = dst / item.relative_to(src)
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def install_skill(project: Path, tools: list) -> None:
    for t in tools:
        dst = project / SKILL_DIRS[t] / "prompt-optimizer"
        copy_tree(SKILL, dst)
        say(f"skill  -> {dst.relative_to(project)}")


def install_agents(project: Path) -> None:
    for src, rel in ((KIT / "agents" / "prompt-optimizer.claude.md", ".claude/agents/prompt-optimizer.md"),
                     (KIT / "agents" / "prompt-optimizer.agent.md", ".github/agents/prompt-optimizer.agent.md")):
        dst = project / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        say(f"agent  -> {rel}")


def venv_bin(project: Path) -> Path:
    base = project / ".promptslim" / "venv"
    return base / ("Scripts" if os.name == "nt" else "bin")


def install_cli(project: Path, with_mcp: bool) -> bool:
    env_dir = project / ".promptslim" / "venv"
    if not env_dir.exists():
        say("creating .promptslim/venv ...")
        venv.EnvBuilder(with_pip=True).create(env_dir)
    py = venv_bin(project) / ("python.exe" if os.name == "nt" else "python")
    target = str(KIT / "python") + ("[mcp]" if with_mcp else "")
    say(f"pip install {'promptslim[mcp]' if with_mcp else 'promptslim'} into .promptslim/venv ...")
    r = subprocess.run([str(py), "-m", "pip", "install", "-q", "--upgrade", target], capture_output=True, text=True)
    if r.returncode != 0:
        say("pip install failed (the skill and agent still work without it):")
        print("    " + (r.stderr or r.stdout).strip().splitlines()[-1])
        return False
    exe = venv_bin(project) / ("promptslim.exe" if os.name == "nt" else "promptslim")
    say(f"cli    -> {exe.relative_to(project)}")
    return True


def merge_json(path: Path, key: str, name: str, entry: dict) -> None:
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            say(f"skipped {path.name}: it isn't plain JSON (comments?). Add the promptslim entry by hand.")
            return
    data.setdefault(key, {})[name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def install_mcp(project: Path) -> None:
    exe = venv_bin(project) / ("promptslim.exe" if os.name == "nt" else "promptslim")
    cmd = str(exe.relative_to(project)).replace("\\", "/")
    merge_json(project / ".mcp.json", "mcpServers", "promptslim", {"command": cmd, "args": ["mcp"]})
    say("mcp    -> .mcp.json (Claude Code and others)")
    merge_json(project / ".vscode" / "mcp.json", "servers", "promptslim",
               {"type": "stdio", "command": "${workspaceFolder}/" + cmd, "args": ["mcp"]})
    say("mcp    -> .vscode/mcp.json (VS Code / Copilot)")


def ignore_venv(project: Path) -> None:
    gi = project / ".gitignore"
    lines = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
    if ".promptslim/" not in lines:
        with gi.open("a", encoding="utf-8") as fh:
            if lines and lines[-1].strip():
                fh.write("\n")
            fh.write("# promptslim local tools\n.promptslim/\n")
        say(".gitignore += .promptslim/")


def install_js(project: Path) -> None:
    npm = shutil.which("npm")
    if not npm:
        say("npm not found: skipped the JS package")
        return
    r = subprocess.run([npm, "install", "--save-dev", str(KIT / "js")], cwd=project, capture_output=True, text=True)
    say("js     -> npm devDependency 'promptslim'" if r.returncode == 0 else "npm install failed: " + r.stderr.strip()[-200:])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Install the prompt-optimizer skill and agent into a project.")
    p.add_argument("project", nargs="?", default=".")
    p.add_argument("--tools", default=",".join(DEFAULT_TOOLS),
                   help="skill folders to write: " + ",".join(SKILL_DIRS) + " or all (default: claude,agents)")
    p.add_argument("--no-agent", action="store_true", help="don't add the agent definitions")
    p.add_argument("--no-cli", action="store_true", help="don't create .promptslim/venv (no downloads)")
    p.add_argument("--no-mcp", action="store_true", help="don't add the MCP server to project configs")
    p.add_argument("--js", action="store_true", help="also npm install the JS package as a devDependency")
    a = p.parse_args(argv)

    project = Path(a.project).resolve()
    if not project.is_dir():
        print(f"not a folder: {project}", file=sys.stderr)
        return 1
    tools = list(SKILL_DIRS) if a.tools == "all" else [t.strip() for t in a.tools.split(",") if t.strip()]
    bad = [t for t in tools if t not in SKILL_DIRS]
    if bad:
        print(f"unknown tool(s): {', '.join(bad)}; choose from {', '.join(SKILL_DIRS)}", file=sys.stderr)
        return 1

    print(f"Installing prompt-optimizer into {project}")
    install_skill(project, tools)
    if not a.no_agent:
        install_agents(project)
    cli_ok = False
    if not a.no_cli:
        cli_ok = install_cli(project, with_mcp=not a.no_mcp)
        ignore_venv(project)
    if cli_ok and not a.no_mcp:
        install_mcp(project)
    if a.js:
        install_js(project)
    print("Done. Start a new session in your AI tool, then ask: \"optimize the prompts in this project\".")
    return 0


if __name__ == "__main__":
    sys.exit(main())
