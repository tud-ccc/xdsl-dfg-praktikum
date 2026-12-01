r"""Part 1, Task 3 — Emit C for shift, read, and print.

Complete the marked cases in `emit_c`. Use `_cell` for reads and prints.
A read replaces the byte in the cell.

    xdsl-eti build --dialect bf --emit c examples/bf/helloworld.bf \
        -o hello-xdsl.c
    clang hello-xdsl.c -o hello-xdsl
    ./hello-xdsl

Compare the generated C and program output with the naive compiler. Use a
sample with `,` as well, or compile `,.` and feed one byte to the executable.
"""

from collections.abc import Iterable

from xdsl.dialects import arith
from xdsl.dialects.builtin import IntegerAttr, ModuleOp, i8
from xdsl.ir import Operation, SSAValue

from xdsl_eti.dialects.bf import ops as bf


def _cell(op: Operation) -> str:
    return f"ptr[{bf.cell_offset(op)}]"


def emit_c(module: ModuleOp) -> str:
    lines = [
        "#include <stdio.h>",
        "",
        "int main(void) {",
        "  unsigned char tape[4096] = {0};",
        "  unsigned char *ptr = tape;",
    ]
    values: dict[SSAValue, str] = {}
    operators = {arith.AddiOp: "+", arith.SubiOp: "-", arith.MuliOp: "*"}

    def define(result: SSAValue, expression: str) -> str:
        if result.type != i8:
            raise ValueError("Brainfuck C emission requires i8 arithmetic")
        name = f"v{len(values)}"
        values[result] = name
        return f"unsigned char {name} = {expression};"

    def statements(operations: Iterable[Operation], depth: int) -> None:
        indent = "  " * depth
        for op in operations:
            match op:
                case bf.ReadOp():
                    # TODO (Part 1, Task 3): Read a byte into this cell.
                    raise NotImplementedError("Part 1, Task 3: emit C for bf.read")
                case bf.PrintOp():
                    # TODO (Part 1, Task 3): Print the byte in this cell.
                    raise NotImplementedError("Part 1, Task 3: emit C for bf.print")
                case bf.GetCellOp():
                    statement = define(op.result, _cell(op))
                case bf.IncrOp() | bf.SetOp():
                    cell = _cell(op)
                    if op.value_const is not None:
                        value = str(op.value_const.value.data)
                    else:
                        assert op.value is not None
                        value = values[op.value]
                    if isinstance(op, bf.SetOp):
                        # TODO (Part 1, Task 6): Store the value in this cell.
                        raise NotImplementedError("Part 1, Task 6: emit C for bf.set")
                    elif op.value is not None:
                        statement = f"if ({value}) {cell} += {value};"
                    elif op.value_const is not None and op.value_const.value.data != 0:
                        statement = f"{cell} += {value};"
                    else:
                        continue
                case bf.ShiftOp():
                    # TODO (Part 1, Task 3): Move the tape pointer.
                    raise NotImplementedError("Part 1, Task 3: emit C for bf.shift")
                case bf.LoopOp():
                    lines.append(f"{indent}while (*ptr) {{")
                    statements(op.body.block.ops, depth + 1)
                    lines.append(f"{indent}}}")
                    continue
                case bf.YieldOp():
                    continue
                case arith.ConstantOp(value=IntegerAttr() as value):
                    if op.result.type != i8:
                        raise ValueError("Brainfuck C emission requires i8 arithmetic")
                    values[op.result] = str(value.value.data)
                    continue
                case arith.AddiOp() | arith.SubiOp() | arith.MuliOp():
                    lhs, rhs = (values[operand] for operand in op.operands)
                    statement = define(op.result, f"{lhs} {operators[type(op)]} {rhs}")
                case _:
                    raise NotImplementedError(
                        f"Brainfuck C emission does not support {op.name}"
                    )
            lines.append(indent + statement)

    statements(module.body.block.ops, 1)
    lines.extend(("  return 0;", "}"))
    return "\n".join(lines) + "\n"
