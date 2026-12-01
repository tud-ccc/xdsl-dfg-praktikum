from .source import matching_brackets


def compile_to_c(source: str) -> str:
    matching_brackets(source)
    indent = 1
    lines = ["#include <stdio.h>", "int main(void) {"]

    def emit(statement: str) -> None:
        lines.append("  " * indent + statement)

    emit("unsigned char arr[4096] = {0};")
    emit("unsigned char *ptr = arr;")

    for char in source:
        if char == "[":
            emit("while (*ptr) {")
            indent += 1
        elif char == "]":
            indent -= 1
            emit("}")
        elif char == ",":
            emit("*ptr = getchar();")
        elif char == ".":
            emit("putchar(*ptr);")
        elif char == "+":
            emit("++*ptr;")
        elif char == "-":
            emit("--*ptr;")
        elif char == ">":
            emit("++ptr;")
        elif char == "<":
            emit("--ptr;")
    lines.append("}")
    return "\n".join(lines) + "\n"
