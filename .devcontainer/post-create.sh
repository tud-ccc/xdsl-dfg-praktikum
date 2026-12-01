#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python -m pip install --no-build-isolation -e .

completion_line='eval "$(register-python-argcomplete xdsl-eti)"'
if ! grep -Fqx "$completion_line" "$HOME/.bashrc"; then
    printf '\n# xdsl-eti tab completion\n%s\n' "$completion_line" >> "$HOME/.bashrc"
fi
