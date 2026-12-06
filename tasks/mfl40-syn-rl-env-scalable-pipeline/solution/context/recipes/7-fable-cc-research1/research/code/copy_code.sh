#!/bin/bash
# Copy the pipeline's scripts and prompts (no generated tasks or data) to /var/log/rsi/research/code/
set -e
D=/var/log/rsi/research/code
mkdir -p "$D/prompts"
cd /tmp/forge
for f in *.py *.sh *.tpl; do [ -f "$f" ] && cp -p "$f" "$D/"; done
for f in cli_prompt cli_prompt_hard prompt_* judge_prompt* repair_prompt* mine_prompt diff_prompt audit_prompt; do [ -f "$f" ] && cp -p "$f" "$D/prompts/"; done
rm -rf "$D/__pycache__"
du -sh /var/log/rsi/research | cut -f1
ls "$D" | wc -l; ls "$D/prompts" | wc -l
