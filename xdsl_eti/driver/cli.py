from __future__ import annotations

import argparse
import sys
import textwrap
import traceback
from collections.abc import Sequence
from pathlib import Path
from subprocess import CalledProcessError
from typing import Literal

import argcomplete
from xdsl.dialects.builtin import ModuleOp
from xdsl.utils.exceptions import ParseError, VerifyException

from xdsl_eti.bf import interpreter, naive_compiler, peephole_compiler
from xdsl_eti.bf.c_emitter import emit_c
from xdsl_eti.driver.build import (
    DEFAULT_PIPELINES,
    DFG_PASSES,
    PASSES,
    PIPELINES,
    UPSTREAM_PASSES,
    compile_llvm_ir,
    emit_llvm_ir,
    optimize,
    parse_text,
    render,
)
from xdsl_eti.runtime.kpn_runtime import library_path
from xdsl_eti.target.dfg_to_dot import translate_dfg_to_dot

__all__ = ["main"]

HELP_SPEC = "help"
REFERENCE_C_COMPILERS = {
    "naive": naive_compiler.compile_to_c,
    "peephole": peephole_compiler.compile_to_c,
}


def _complete_passes(prefix: str, **_: object) -> list[str]:
    previous, separator, current = prefix.rpartition(",")
    candidates = sorted(PASSES)
    if not separator:
        candidates.append(HELP_SPEC)
    base = previous + separator
    return [base + name for name in candidates if name.startswith(current)]


class _HelpFormatter(argparse.HelpFormatter):
    """Wrap help text while preserving explicit line breaks."""

    def _split_lines(self, text: str, width: int) -> list[str]:
        return [
            line for para in text.split("\n") for line in textwrap.wrap(para, width)
        ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xdsl-eti",
        description="Compile Brainfuck programs and dataflow graphs.",
        formatter_class=_HelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser(
        "build",
        help="compile a program or print its IR",
        formatter_class=_HelpFormatter,
    )
    run = sub.add_parser("run", help="run a program", formatter_class=_HelpFormatter)
    for command in (build, run):
        command.add_argument(
            "--dialect",
            choices=DEFAULT_PIPELINES,
            required=True,
            help="select the source language and default lowering pipeline",
        )
        command.add_argument(
            "source", type=Path, nargs="?", help="source file or - for standard input"
        )
        command.add_argument(
            "--input-format",
            choices=("bf", "mlir"),
            help="defaults to Brainfuck source for bf and MLIR for dfg",
        )
        passes = command.add_argument(
            "-p", "--passes", help="comma-separated pass names, or help to list them"
        )
        passes.completer = _complete_passes
    build.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output path (text defaults to stdout)",
    )
    build.add_argument(
        "--emit",
        choices=("ir", "dot", "c", "llvm", "exe"),
        default="exe",
        help="output format (defaults to exe)",
    )
    build.add_argument(
        "--generic", action="store_true", help="print generic MLIR with --emit ir"
    )
    build.add_argument(
        "--c-compiler",
        choices=("xdsl", *REFERENCE_C_COMPILERS),
        help="compiler for Brainfuck C output (defaults to xdsl)",
    )
    build.add_argument(
        "--target-triple",
        help="fallback target triple for LLVM IR (defaults to the host triple)",
    )
    build.add_argument(
        "--link",
        action="append",
        default=[],
        type=Path,
        metavar="FILE",
        help="extra source or object file to compile and link in (repeatable)",
    )
    build.add_argument(
        "-v", "--verbose", action="store_true", help="print the clang command"
    )
    run.add_argument(
        "--engine",
        choices=("jit", "interpreter"),
        default="jit",
        help="execution engine (the interpreter reads Brainfuck source)",
    )
    return parser


def _emit(text: str, output: Path | None) -> None:
    if output is None:
        sys.stdout.write(text)
    else:
        output.write_text(text)


def _print_pipelines() -> None:
    """List project passes and pipelines, plus the number of xDSL passes."""
    for title, registry in (("pipelines", PIPELINES), ("passes", DFG_PASSES)):
        print(f"{title}:")
        for name in sorted(registry):
            print(f"  {name}")
    print(f"upstream passes: {len(UPSTREAM_PASSES)}")


def _read_source(source: Path) -> str:
    return sys.stdin.read() if source == Path("-") else source.read_text()


def _load_module(
    args: argparse.Namespace, input_format: Literal["mlir", "bf"], default_pipeline: str
) -> ModuleOp:
    spec = default_pipeline if args.passes is None else args.passes
    pipeline = tuple(name for name in spec.split(",") if name)
    module = parse_text(
        _read_source(args.source), str(args.source), input_format=input_format
    )
    return optimize(module, pipeline)


def _run_build(args: argparse.Namespace, input_format: Literal["mlir", "bf"]) -> int:
    # Part 1, Task 10 — Run the MLIR optimizer.
    # Emit generic BF IR with --emit ir --generic -p canonicalize.
    # Compare mlir-opt --allow-unregistered-dialect output with and without
    # --canonicalize --cse. Pipe the optimized IR back into the C compiler:
    #     xdsl-eti build --dialect bf --input-format mlir --emit c - -o mandelbrot.c
    # Use examples/bf/mandelbrot.bf and check that the compiled output agrees.
    if args.emit == "c" and args.dialect != "bf":
        raise ValueError("C output requires --dialect bf")
    if args.emit == "dot" and args.dialect != "dfg":
        raise ValueError("DOT output requires --dialect dfg")
    if args.c_compiler is not None and args.emit != "c":
        raise ValueError("--c-compiler requires --emit c")

    reference_compiler = REFERENCE_C_COMPILERS.get(args.c_compiler)
    if reference_compiler is not None:
        if input_format != "bf" or args.passes:
            raise ValueError(
                "the selected C compiler takes Brainfuck source without passes"
            )
        _emit(reference_compiler(_read_source(args.source)), args.output)
        return 0

    if args.emit in ("ir", "dot"):
        default = ""
    elif args.emit == "c":
        default = "canonicalize"
    else:
        default = DEFAULT_PIPELINES[args.dialect]
    module = _load_module(args, input_format, default)

    if args.emit == "ir":
        _emit(render(module, print_generic_format=args.generic), args.output)
        return 0

    if args.emit == "dot":
        _emit(translate_dfg_to_dot(module), args.output)
        return 0

    if args.emit == "c":
        _emit(emit_c(module), args.output)
        return 0

    llvm_ir = emit_llvm_ir(module, args.target_triple)

    if args.emit == "llvm":
        _emit(llvm_ir, args.output)
        return 0

    output = args.output or _executable_path(args.source)
    llvm_file = output.with_suffix(".ll")
    llvm_file.write_text(llvm_ir)
    command = compile_llvm_ir(
        llvm_file, output, args.link, link_kpn_runtime=args.dialect == "dfg"
    )
    if args.verbose:
        print(" ".join(command), file=sys.stderr)
    return 0


def _executable_path(source: Path) -> Path:
    if source == Path("-"):
        return Path("a.out")
    if source.suffix:
        return source.with_suffix("")
    return source.with_suffix(".out")


def _run_program(args: argparse.Namespace, input_format: Literal["mlir", "bf"]) -> int:
    if args.engine == "interpreter":
        if input_format != "bf" or args.passes:
            raise ValueError("the interpreter takes Brainfuck source without passes")
        interpreter.interpret(_read_source(args.source))
        return 0

    from xdsl_eti.driver.jit import run_main

    module = _load_module(args, input_format, DEFAULT_PIPELINES[args.dialect])
    libraries = (library_path(),) if args.dialect == "dfg" else ()
    return run_main(module, libraries=libraries)


def _dispatch(args: argparse.Namespace) -> int:
    if args.passes == HELP_SPEC:
        _print_pipelines()
        return 0
    if args.source is None:
        raise ValueError("no input file")
    input_format = args.input_format or ("bf" if args.dialect == "bf" else "mlir")
    if input_format == "bf" and args.dialect != "bf":
        raise ValueError("Brainfuck source requires --dialect bf")
    if args.command == "build":
        return _run_build(args, input_format)
    return _run_program(args, input_format)


def _describe(err: BaseException) -> str:
    """Return the error message or fall back to the exception type and location."""
    if message := str(err):
        return message
    frame = traceback.extract_tb(err.__traceback__)[-1]
    return f"{type(err).__name__} raised at {frame.filename}:{frame.lineno}, in {frame.name}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    argcomplete.autocomplete(parser)
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except NotImplementedError as err:
        print(f"xdsl-eti: {_describe(err)}", file=sys.stderr)
        return 2
    except (
        OSError,
        ValueError,
        SyntaxError,
        IndexError,
        RuntimeError,
        CalledProcessError,
        ParseError,
        VerifyException,
    ) as err:
        print(f"xdsl-eti: {_describe(err)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
