"""Brainfuck reference compiler with its own IR and peephole rules."""

from __future__ import annotations

from dataclasses import dataclass

from .source import matching_brackets

SKELETON_BEFORE = """

#include <stdio.h>

#define tapelen 4096

unsigned char tape[tapelen] = {0};

int main()
{
  unsigned char* ptr = tape;
  // BEGIN USER CODE
"""

SKELETON_AFTER = """
  // END USER CODE
}

"""

# ---------------------------------------------------------------------------
# Values


class Val:
    def __add__(self, other: Val) -> Val:
        match self, other:
            case Imm(a), Imm(b):
                return Imm(a + b)
            case Imm(0), b:
                return b
            case a, Imm(0):
                return a
            case _:
                return Add(self, other)

    def __mul__(self, other: Val) -> Val:
        match self, other:
            case Imm(a), Imm(b):
                return Imm(a * b)
            case Imm(1), b:
                return b
            case a, Imm(1):
                return a
            case _:
                return Mul(self, other)


class LVal(Val):
    pass


@dataclass(frozen=True)
class Imm(Val):
    """Immediate value."""

    value: int

    def __str__(self):
        return str(self.value)


@dataclass(frozen=True)
class Add(Val):
    lhs: Val
    rhs: Val

    def __str__(self):
        return f"({self.lhs} + {self.rhs})"


@dataclass(frozen=True)
class Mul(Val):
    lhs: Val
    rhs: Val

    def __str__(self):
        return f"({self.lhs} * {self.rhs})"


@dataclass(frozen=True)
class PtrVal(LVal):
    """The pointer value, not dereferenced."""

    def __str__(self):
        return "ptr"


@dataclass(frozen=True)
class Deref(LVal):
    """Dereference the pointer, and add the given offset."""

    offset: Val

    def __str__(self):
        return "*ptr" if self.offset == ZERO else f"*(ptr + {self.offset})"


ZERO = Imm(0)
PTR = PtrVal()
PTR_DEREF = Deref(ZERO)

# ---------------------------------------------------------------------------
# Instructions


class Node:
    pass


class Atomic(Node):
    pass


@dataclass(frozen=True)
class Set(Atomic):
    """Set the lval to the given value."""

    lhs: LVal
    value: Val


@dataclass(frozen=True)
class Incr(Atomic):
    """
    Increment the lval by the given amount.
    Move instructions (`><`) are represented as Incr(PTR, _),
    and increment instructions (`+-`) are represented as Incr(Deref(_), _).
    """

    lhs: LVal
    diff: Val


@dataclass(frozen=True)
class Print(Atomic):
    value: Val


@dataclass(frozen=True)
class Read(Atomic):
    into: LVal


@dataclass(frozen=True)
class Loop(Node):
    body: tuple[Node, ...]


@dataclass(frozen=True)
class Program(Node):
    body: tuple[Node, ...]


# ---------------------------------------------------------------------------
# Peephole optimizations


def rewrite_prefix(seq: tuple[Node, ...], i: int) -> tuple[list[Node], int] | None:
    """
    Try to rewrite the instructions starting at index i.
    Returns the replacement instructions and the number of instructions they
    replace, or None if no rule applies.
    """
    match seq[i : i + 3]:
        case (Incr(_, Imm(0)), *_):
            return [], 1

        case (Set(l1, a), Incr(l2, b), *_) if l1 == l2:
            return [Set(l1, a + b)], 2

        # collapse sequences of those, this also takes care of moves
        case (Incr(l1, d1), Incr(l2, d2), *_) if l1 == l2:
            return [Incr(l1, d1 + d2)], 2

        # going somewhere to do something and back
        case (
            Incr(PtrVal(), Imm(a) as off),
            Atomic() as action,
            Incr(PtrVal(), Imm(b)),
        ) if (
            a == -b
        ):
            match action:
                case Incr(Deref(poff), d):
                    return [Incr(Deref(off + poff), d)], 3
                case Set(Deref(poff), d):
                    return [Set(Deref(off + poff), d)], 3
                case Print(Deref(poff)):
                    return [Print(Deref(off + poff))], 3
                case Read(Deref(poff)):
                    return [Read(Deref(off + poff))], 3

        # loop until over-/underflow
        case (Loop((Incr(Deref(Imm(0)), Imm(a)),)), *_) if abs(a) == 1:
            return [Set(PTR_DEREF, ZERO)], 1

        # Replace a decrement loop with one increment per destination.
        case (Loop((Incr(Deref(Imm(0)), Imm(-1)), *rest)), *_) if all(
            isinstance(n, Incr)
            and isinstance(n.lhs, Deref)
            and n.lhs != PTR_DEREF
            and isinstance(n.diff, Imm)
            for n in rest
        ):
            unrolled = [Incr(n.lhs, n.diff * PTR_DEREF) for n in rest]
            return unrolled + [Set(PTR_DEREF, ZERO)], 1

        case (Loop() as loop, *_):
            return [step_optimized(loop)], 1  # recurse

    return None


def step_optimized(node: Loop | Program) -> Loop | Program:
    """Apply the rewrite rules once over the body of a loop or program."""
    result: list[Node] = []
    i = 0
    while i < len(node.body):
        rewritten = rewrite_prefix(node.body, i)
        if rewritten is None:
            result.append(node.body[i])
            i += 1
        else:
            replacement, consumed = rewritten
            result.extend(replacement)
            i += consumed
    return type(node)(tuple(result))


def optimized(prog: Program) -> Program:
    """Apply the rewrite rules until the program stops changing."""
    prev, step = prog, step_optimized(prog)
    while step != prev:
        prev, step = step, step_optimized(step)
    return step


# ---------------------------------------------------------------------------
# Parsing and code generation


def parse(source: str) -> Program:
    matching_brackets(source)
    stack: list[list[Node]] = [[]]
    for c in source:
        match c:
            case "+":
                stack[-1].append(Incr(PTR_DEREF, Imm(1)))
            case "-":
                stack[-1].append(Incr(PTR_DEREF, Imm(-1)))
            case ">":
                stack[-1].append(Incr(PTR, Imm(1)))
            case "<":
                stack[-1].append(Incr(PTR, Imm(-1)))
            case ".":
                stack[-1].append(Print(PTR_DEREF))
            case ",":
                stack[-1].append(Read(PTR_DEREF))
            case "[":
                stack.append([])
            case "]":
                body = stack.pop()
                stack[-1].append(Loop(tuple(body)))
            case _:
                pass  # comment
    return Program(tuple(stack[-1]))


def emit(node: Node, out: list[str], depth: int = 0) -> None:
    indent = "  " * (depth + 1)
    match node:
        case Incr(Deref() as lhs, diff) if not isinstance(diff, Imm):
            out.append(f"{indent}if ({diff}) {lhs} += {diff};\n")
        case Incr(lhs, diff):
            out.append(f"{indent}{lhs} += {diff};\n")
        case Set(lhs, value):
            out.append(f"{indent}{lhs} = {value};\n")
        case Print(value):
            out.append(f"{indent}putchar({value});\n")
        case Read(into):
            out.append(f"{indent}{into} = getchar();\n")
        case Loop(body):
            out.append(f"{indent}while(*ptr) {{\n")
            for n in body:
                emit(n, out, depth + 1)
            out.append(f"{indent}}}\n")
        case Program(body):
            out.append(f"{indent}{SKELETON_BEFORE}\n")
            for n in body:
                emit(n, out, depth)
            out.append(f"{SKELETON_AFTER}\n")


def compile_to_c(source: str) -> str:
    """Compile Brainfuck source to C."""
    out: list[str] = []
    emit(optimized(parse(source)), out)
    return "".join(out)
