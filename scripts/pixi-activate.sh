# Sourced by pixi when the environment is activated (`pixi shell`, `pixi run`).
# Replaces the tab-completion part of .devcontainer/post-create.sh; the
# editable install of the package itself is handled by `pixi install`.
#
# Provides bash tab completion for xdsl-dfg. `pixi shell` runs this script in a
# separate process and only keeps exported environment variables, so we cannot
# register a completion function directly. Instead, generate a completion file
# into the environment and point bash-completion at it via XDG_DATA_DIRS; it is
# loaded lazily on the first <TAB>.

_xdsl_dir="${CONDA_PREFIX}/share/xdsl-dfg-completion"
_xdsl_file="${_xdsl_dir}/bash-completion/completions/xdsl-dfg"

# Activation also happens during `pixi install`, possibly before argcomplete (a
# PyPI dependency) is installed: only write a non-empty file, and retry later.
if [ ! -s "${_xdsl_file}" ] && [ -x "${CONDA_PREFIX}/bin/register-python-argcomplete" ]; then
    mkdir -p "${_xdsl_file%/*}"
    "${CONDA_PREFIX}/bin/register-python-argcomplete" --shell bash xdsl-dfg > "${_xdsl_file}.tmp" 2>/dev/null \
        && [ -s "${_xdsl_file}.tmp" ] && mv -f "${_xdsl_file}.tmp" "${_xdsl_file}"
    rm -f "${_xdsl_file}.tmp"
fi

export XDG_DATA_DIRS="${_xdsl_dir}:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"

unset _xdsl_dir _xdsl_file
