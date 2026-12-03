"""Part 1, Task 2 — Inspect the BF dialect.

    xdsl-eti build --dialect bf --emit ir examples/bf/helloworld.bf

Which operations appear in the IR? Find their definitions in
`xdsl_eti/dialects/bf/ops.py` and see how a loop body is represented.
Use `--emit ir -p canonicalize` in later tasks to inspect the rewritten IR.
"""

from xdsl.dialects.builtin import ModuleOp
from xdsl.ir import Block, Operation, Region

from xdsl_eti.dialects.bf import ops as bf


def parse_brainfuck(source: str) -> ModuleOp:
    """Parse Brainfuck source into a module containing bf operations."""
    bodies: list[list[Operation]] = [[]]
    openings: list[int] = []
    for index, char in enumerate(source):
        match char:
            case "[":
                openings.append(index)
                bodies.append([])
            case "]":
                if not openings:
                    raise SyntaxError(f"unmatched ']' at offset {index}")
                openings.pop()
                loop = bf.LoopOp(Region(Block(bodies.pop())))
                bodies[-1].append(loop)
            case "+" | "-":
                bodies[-1].append(bf.IncrOp(0, 1 if char == "+" else -1))
            case ">" | "<":
                bodies[-1].append(bf.ShiftOp(1 if char == ">" else -1))
            case ",":
                bodies[-1].append(bf.ReadOp(0))
            case ".":
                bodies[-1].append(bf.PrintOp(0))
    if openings:
        raise SyntaxError(f"unmatched '[' at offset {openings[-1]}")
    return ModuleOp(bodies[0])
