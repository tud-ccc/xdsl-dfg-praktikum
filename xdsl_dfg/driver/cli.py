from __future__ import annotations

import argparse
import sys
import textwrap
import traceback
from collections.abc import Sequence
from pathlib import Path

import argcomplete

from xdsl_dfg.driver.build import (
    DEFAULT_PIPELINE,
    DFG_PASSES,
    PASSES,
    PIPELINES,
    UPSTREAM_PASSES,
    compile_llvm_ir,
    emit_llvm_ir,
    optimize,
    parse,
    render,
)
from xdsl_dfg.target.dfg_to_dot import translate_dfg_to_dot

__all__ = ["main"]

HELP_SPEC = "help"


def _complete_passes(prefix: str, **_: object) -> list[str]:
    previous, separator, current = prefix.rpartition(",")
    base = previous + separator
    candidates = sorted(PASSES)
    if not separator:
        candidates.append(HELP_SPEC)
    return [base + name for name in candidates if name.startswith(current)]


class _HelpFormatter(argparse.HelpFormatter):
    """Keeps explicit line breaks in help text, still wrapping each line"""

    def _split_lines(self, text: str, width: int) -> list[str]:
        return [
            line for para in text.split("\n") for line in textwrap.wrap(para, width)
        ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xdsl-dfg",
        description="Compile dfg dialect programs.",
        formatter_class=_HelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser(
        "build",
        help="compile a dfg module into an executable",
        formatter_class=_HelpFormatter,
    )
    build.add_argument(
        "source",
        type=Path,
        nargs="?",
        help="MLIR file holding the dfg module",
    )
    build.add_argument(
        "-o",
        "--output",
        type=Path,
        help="where to write the result (default: derived from the source name)",
    )
    passes = build.add_argument(
        "-p",
        "--passes",
        default=None,
        help="comma-separated passes or pipeline (default: inferred from --emit)",
    )
    passes.completer = _complete_passes
    build.add_argument(
        "--emit",
        choices=("ir", "dot", "llvm", "exe"),
        default="exe",
        help="stop after this stage; dot draws the graph for Graphviz (default: exe)",
    )
    build.add_argument(
        "--target-triple",
        help="target triple for the emitted LLVM IR (default: the host's)",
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
    return parser


def _emit(text: str, output: Path | None) -> None:
    if output is None:
        sys.stdout.write(text)
    else:
        output.write_text(text)


def _print_pipelines() -> None:
    """List what this project defines; xDSL's own passes are nameable too."""
    for title, registry in (("pipelines", PIPELINES), ("passes", DFG_PASSES)):
        print(f"{title}:")
        for name in sorted(registry):
            print(f"  {name}")
    print(f"upstream passes: {len(UPSTREAM_PASSES)}")


def _run_build(args: argparse.Namespace) -> int:
    if args.passes == HELP_SPEC:
        _print_pipelines()
        return 0
    if args.source is None:
        raise ValueError("no input file")

    # Left unsaid, the pipeline is whatever the requested output needs: nothing
    # to look at the ir or its graph, the whole lowering to get past it.
    spec = args.passes
    if spec is None:
        spec = "" if args.emit in ("ir", "dot") else DEFAULT_PIPELINE
    pipeline = tuple(name for name in spec.split(",") if name)
    module = optimize(parse(args.source), pipeline)

    if args.emit == "ir":
        _emit(render(module), args.output)
        return 0

    if args.emit == "dot":
        _emit(translate_dfg_to_dot(module), args.output)
        return 0

    llvm_ir = emit_llvm_ir(module, args.target_triple)

    if args.emit == "llvm":
        _emit(llvm_ir, args.output)
        return 0

    output = args.output or args.source.with_suffix("")
    llvm_file = output.with_suffix(".ll")
    llvm_file.write_text(llvm_ir)
    command = compile_llvm_ir(llvm_file, output, args.link)
    if args.verbose:
        print(" ".join(command), file=sys.stderr)
    return 0


def _describe(err: BaseException) -> str:
    """What to print for an error, for the case where it says nothing itself."""
    if message := str(err):
        return message
    frame = traceback.extract_tb(err.__traceback__)[-1]
    return f"{type(err).__name__} raised at {frame.filename}:{frame.lineno}, in {frame.name}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    argcomplete.autocomplete(parser)
    args = parser.parse_args(argv)
    try:
        return _run_build(args)
    except NotImplementedError as err:
        print(f"xdsl-dfg: {_describe(err)}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError) as err:
        print(f"xdsl-dfg: {_describe(err)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
