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

   Alternatively, run single commands without entering the shell, e.g.
   `pixi run xdsl-dfg --help`.

### VS Code

Run "Python: Select Interpreter" and choose `.pixi/envs/default/bin/python`.
Alternatively, start VS Code from inside `pixi shell` (`code .`) so that its
terminals inherit the environment.
