# Sourced by pixi when the environment is activated (`pixi shell`, `pixi run`).
# Replaces the tab-completion part of .devcontainer/post-create.sh; the
# editable install of the package itself is handled by `pixi install`.
#
# `pixi shell` runs this script in a separate bash process and only keeps the
# exported environment variables, so we cannot register completion functions
# directly. Instead, generate completion files into the environment once and
# point bash-completion (XDG_DATA_DIRS) at them.

_xdsl_share="${CONDA_PREFIX}/share/xdsl-dfg-completion"

# Activation also happens during `pixi install`, possibly before argcomplete (a
# PyPI dependency) is installed: only write non-empty files, and retry later.
_xdsl_gen() {  # <shell> <target file>
    [ -s "$2" ] && return 0
    [ -x "${CONDA_PREFIX}/bin/register-python-argcomplete" ] || return 0
    mkdir -p "${2%/*}"
    "${CONDA_PREFIX}/bin/register-python-argcomplete" --shell "$1" xdsl-dfg > "$2.tmp" 2>/dev/null \
        && [ -s "$2.tmp" ] && mv -f "$2.tmp" "$2"
    rm -f "$2.tmp"
}
_xdsl_gen zsh "${_xdsl_share}/zsh/_xdsl-dfg"
_xdsl_gen bash "${_xdsl_share}/bash-completion/completions/xdsl-dfg"
unset -f _xdsl_gen

# bash: bash-completion lazily loads <dir>/bash-completion/completions/<command>
# on the first <TAB>, so this works even though `pixi shell` sets it late.
export XDG_DATA_DIRS="${_xdsl_share}:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"

# zsh: do NOT export FPATH here. zsh does not export it, so in the bash process
# used by `pixi shell` it is empty and exporting it would replace the user's
# whole fpath. `pixi shell` cannot enable zsh completion anyway (it injects the
# environment after ~/.zshrc ran compinit). With `eval "$(pixi shell-hook)"`,
# this script is sourced in the interactive zsh itself, so register it there.
if [ -n "${ZSH_VERSION:-}" ] && [[ -o interactive ]] && (( ${+functions[compdef]} )); then
    fpath=("${_xdsl_share}/zsh" $fpath)
    autoload -Uz _xdsl-dfg
    compdef _xdsl-dfg xdsl-dfg
fi

unset _xdsl_share
