r"""Part 1, Task 1 — Run the interpreter and naive compiler.

Run the Hello World and Mandelbrot samples with the Python interpreter.
Time each run. Stop the Mandelbrot interpreter after checking that it starts.

    time xdsl-eti run --dialect bf --engine interpreter examples/bf/helloworld.bf
    time xdsl-eti run --dialect bf --engine interpreter examples/bf/mandelbrot.bf

Emit C with the naive compiler, inspect it, and compile it with Clang. Use
the timings of the executables as a baseline for the later optimizations.

    xdsl-eti build --dialect bf --emit c --c-compiler naive \
        examples/bf/mandelbrot.bf -o mandelbrot.c
    clang -O0 mandelbrot.c -o mandelbrot
    time ./mandelbrot

Repeat with examples/bf/helloworld.bf and check that it prints Hello, World!
"""

import sys

from .source import matching_brackets


def interpret(source: str) -> None:
    brackets = matching_brackets(source)
    i = 0
    memory = bytearray(1024)
    ptr = 0
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer

    while i < len(source):
        char = source[i]
        if char == "[" and memory[ptr] == 0:
            i = brackets[i]
        elif char == "]" and memory[ptr] != 0:
            i = brackets[i]
        elif char == ",":
            stdout.flush()
            byte = stdin.read(1)
            memory[ptr] = byte[0] if byte else 255
        elif char == ".":
            stdout.write(bytes((memory[ptr],)))
        elif char == "+":
            memory[ptr] = (memory[ptr] + 1) % 256
        elif char == "-":
            memory[ptr] = (memory[ptr] - 1) % 256
        elif char == ">":
            ptr += 1
            if ptr >= len(memory):
                memory.append(0)
        elif char == "<":
            ptr -= 1
            if ptr < 0:
                raise IndexError(f"tape pointer before the first cell at offset {i}")
        i += 1
    stdout.flush()
