#!/usr/bin/env bash
# Sync shared files and build the two zips in dist/.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 tools/gen_js_rules.py
cp python/promptslim/core.py skill/prompt-optimizer/scripts/promptslim.py
find . -name __pycache__ -prune -exec rm -rf {} +; rm -rf python/.pytest_cache python/*.egg-info python/build
mkdir -p dist && rm -f dist/*
(cd skill && zip -qr ../dist/prompt-optimizer-skill.zip prompt-optimizer)
mkdir -p /tmp/kitbuild && rm -rf /tmp/kitbuild/promptslim-kit && mkdir /tmp/kitbuild/promptslim-kit
cp -R install.py install.sh install.ps1 LICENSE README.md SETUP.md RESULTS.md RESEARCH.md RESEARCH_TOOLS.md CREDITS.md ROADMAP.md skill agents python js examples tools bench /tmp/kitbuild/promptslim-kit/
rm -rf /tmp/kitbuild/promptslim-kit/js/node_modules
(cd /tmp/kitbuild && zip -qr - promptslim-kit) > dist/promptslim-project-kit.zip
ls -la dist
