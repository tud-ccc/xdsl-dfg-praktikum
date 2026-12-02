# Sourced by pixi when the environment is activated (`pixi shell`, `pixi run`).
# Replaces the tab-completion part of .devcontainer/post-create.sh; the
# editable install of the package itself is handled by `pixi install`.
#
# `pixi shell` runs this script in a separate bash process and only keeps the
# exported environment variables, so we cannot register completion functions
# directly. Instead, generate completion files into the environment once and
# point zsh (FPATH) and bash-completion (XDG_DATA_DIRS) at them.

_xdsl_share="${CONDA_PREFIX}/share/xdsl-dfg-completion"

if [ ! -f "${_xdsl_share}/zsh/_xdsl-dfg" ] || [ ! -f "${_xdsl_share}/bash-completion/completions/xdsl-dfg" ]; then
    mkdir -p "${_xdsl_share}/zsh" "${_xdsl_share}/bash-completion/completions"
    register-python-argcomplete --shell zsh xdsl-dfg > "${_xdsl_share}/zsh/_xdsl-dfg" 2>/dev/null
    register-python-argcomplete --shell bash xdsl-dfg > "${_xdsl_share}/bash-completion/completions/xdsl-dfg" 2>/dev/null
fi

# zsh: completion functions are autoloaded from $fpath when compinit runs.
export FPATH="${_xdsl_share}/zsh${FPATH:+:${FPATH}}"
# bash: bash-completion lazily loads <dir>/bash-completion/completions/<command>.
export XDG_DATA_DIRS="${_xdsl_share}:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"

unset _xdsl_share
