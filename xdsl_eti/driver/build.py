from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Sequence
from difflib import get_close_matches
from io import StringIO
from pathlib import Path
from typing import Literal

from xdsl.backend.llvm.convert import convert_module
from xdsl.context import Context
from xdsl.dialects import get_all_dialects
from xdsl.dialects.builtin import Builtin, ModuleOp
from xdsl.parser import Parser
from xdsl.passes import ModulePass
from xdsl.printer import Printer
from xdsl.transforms import get_all_passes

from xdsl_eti.bf.parser import parse_brainfuck
from xdsl_eti.dialects.bf import Brainfuck
from xdsl_eti.dialects.dfg import DFG
from xdsl_eti.dialects.dfg.transforms.bufferize import DFGBufferizePass
from xdsl_eti.dialects.linalg import install as install_linalg_indexing_maps
from xdsl_eti.dialects.llvm import AddFileHostPass
from xdsl_eti.transforms.convert_arith_to_llvm import ConvertArithToLLVMPass
from xdsl_eti.transforms.convert_cf_to_llvm import ConvertCfToLLVMPass
from xdsl_eti.transforms.convert_dfg_to_llvm import ConvertDFGToLLVMPass
from xdsl_eti.transforms.convert_memref_to_llvm import ConvertMemRefToLLVMPass
from xdsl_eti.transforms.lower_bf_to_llvm import LowerBFToLLVMPass
from xdsl_eti.transforms.lower_dfg_to_llvm import LowerDFGToLLVMPass
from xdsl_eti.runtime.kpn_runtime import compile_flags, link_flags

__all__ = [
    "DEFAULT_PIPELINE",
    "DEFAULT_PIPELINES",
    "DFG_PASSES",
    "PASSES",
    "PIPELINES",
    "UPSTREAM_PASSES",
    "context",
    "parse",
    "parse_text",
    "optimize",
    "render",
    "emit_llvm_ir",
    "compile_llvm_ir",
]

# Install the missing indexing maps and iterator types before running xDSL passes.
install_linalg_indexing_maps()

DFG_PASSES: dict[str, Callable[[], type[ModulePass]]] = {
    DFGBufferizePass.name: lambda: DFGBufferizePass,
    ConvertDFGToLLVMPass.name: lambda: ConvertDFGToLLVMPass,
    ConvertCfToLLVMPass.name: lambda: ConvertCfToLLVMPass,
    ConvertArithToLLVMPass.name: lambda: ConvertArithToLLVMPass,
    ConvertMemRefToLLVMPass.name: lambda: ConvertMemRefToLLVMPass,
    AddFileHostPass.name: lambda: AddFileHostPass,
}
PIPELINES: dict[str, Callable[[], type[ModulePass]]] = {
    LowerBFToLLVMPass.name: lambda: LowerBFToLLVMPass,
    LowerDFGToLLVMPass.name: lambda: LowerDFGToLLVMPass,
}
UPSTREAM_PASSES: dict[str, Callable[[], type[ModulePass]]] = get_all_passes()

DEFAULT_PIPELINE = LowerDFGToLLVMPass.name
"""Default lowering pipeline for DFG modules."""

DEFAULT_PIPELINES = {"bf": LowerBFToLLVMPass.name, "dfg": DEFAULT_PIPELINE}

PASSES: dict[str, Callable[[], type[ModulePass]]] = {
    **UPSTREAM_PASSES,
    **DFG_PASSES,
    **PIPELINES,
}


def context() -> Context:
    """Register xDSL dialects and load Builtin, DFG, and Brainfuck."""
    ctx = Context()
    for name, dialect in get_all_dialects().items():
        ctx.register_dialect(name, dialect)
    ctx.load_registered_dialect(Builtin.name)
    ctx.load_dialect(DFG)
    ctx.load_dialect(Brainfuck)
    return ctx


def parse(source: Path) -> ModuleOp:
    return parse_text(source.read_text(), str(source))


def parse_text(
    text: str, name: str, *, input_format: Literal["mlir", "bf"] = "mlir"
) -> ModuleOp:
    if input_format == "bf":
        module = parse_brainfuck(text)
    else:
        module = Parser(context(), text, name).parse_module()
    module.verify()
    return module


def optimize(module: ModuleOp, pipeline: Sequence[str] = ()) -> ModuleOp:
    ctx = context()
    for name in pipeline:
        if name not in PASSES:
            close = get_close_matches(name, PASSES, n=5)
            hint = f"; did you mean {', '.join(close)}?" if close else ""
            raise ValueError(f"unknown pass {name!r} ({len(PASSES)} known){hint}")
        PASSES[name]()().apply(ctx, module)
    module.verify()
    return module


def render(module: ModuleOp, *, print_generic_format: bool = False) -> str:
    out = StringIO()
    Printer(stream=out, print_generic_format=print_generic_format).print_op(module)
    return out.getvalue() + "\n"


def emit_llvm_ir(module: ModuleOp, target_triple: str | None = None) -> str:
    """Translate an LLVM dialect module into LLVM IR text.

    Report any remaining non-LLVM operations before calling the backend.
    """
    untranslatable = sorted(
        {
            op.name
            for op in module.walk()
            if op is not module and not op.name.startswith("llvm.")
        }
    )
    if untranslatable:
        raise NotImplementedError(
            "only llvm-dialect operations can be translated, but the module "
            f"still holds {', '.join(untranslatable)}. Run an LLVM lowering pipeline first."
        )

    return str(convert_module(module, fallback_target_triple=target_triple))


def compile_llvm_ir(
    source: Path,
    output: Path,
    extra_sources: Sequence[Path] = (),
    extra_flags: Sequence[str] = (),
    *,
    link_kpn_runtime: bool = True,
) -> list[str]:
    """Compile LLVM IR with Clang and link the KPN runtime when requested."""
    clang = shutil.which("clang")
    if clang is None:
        raise FileNotFoundError("clang was not found on PATH")

    runtime_flags = [*compile_flags(), *link_flags()] if link_kpn_runtime else []
    command = [
        clang,
        str(source),
        *(str(path) for path in extra_sources),
        *runtime_flags,
        "-Wno-unused-command-line-argument",
        *extra_flags,
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True)
    return command
