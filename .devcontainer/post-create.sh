#!/usr/bin/env bash
set -euo pipefail

python -m pip install --no-build-isolation -e .

completion_line='eval "$(register-python-argcomplete xdsl-dfg)"'
if ! grep -Fqx "$completion_line" "$HOME/.bashrc"; then
    printf '\n# xdsl-dfg tab completion\n%s\n' "$completion_line" >> "$HOME/.bashrc"
fi
