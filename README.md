# xdsl-dfg

xDSL reimplementation of the `dfg` dialect for describing dataflow models of computation.

## Setup

The environment is managed with [pixi](https://pixi.sh). It provides Python,
clang, CMake, Boost, Graphviz and xDSL; nothing is installed system-wide.

1. Install pixi (once per machine, no root needed):

   ```bash
   curl -fsSL https://pixi.sh/install.sh | sh
   ```

   **Then restart your shell** (close and reopen the terminal) so that `pixi`
   is on your `PATH`.

2. In the repository, install the environment:

   ```bash
   pixi install
   ```

   This also builds the C++ runtime and installs `xdsl-dfg` in editable mode.

3. Enter the environment:

   ```bash
   pixi shell
   xdsl-dfg build examples/arithmetic/arith.mlir
   ```

   In bash, tab completion for `xdsl-dfg` is enabled automatically inside
   `pixi shell`. In zsh, `pixi shell` cannot enable it; activate the environment
   in your current shell instead (this also works for bash):

   ```bash
   eval "$(pixi shell-hook)"
   ```

   Alternatively, run single commands without entering the shell, e.g.
   `pixi run xdsl-dfg --help`.

### VS Code

Always start VS Code from inside the pixi environment:

```bash
pixi shell
code .
```

VS Code and its integrated terminals then inherit the environment. Then run
"Python: Select Interpreter" and choose `.pixi/envs/default/bin/python`.

Do not open VS Code from the desktop/start menu and only select the interpreter:
the environment would not be activated, and building may fail with errors such as
`undefined reference to dladdr@GLIBC_2.2.5`. If VS Code is already running, close
all its windows first, otherwise `code .` reuses the existing, non-activated instance.
