from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Sequence
from difflib import get_close_matches
from io import StringIO
from pathlib import Path

from xdsl.backend.llvm.convert import convert_module
from xdsl.context import Context
from xdsl.dialects import get_all_dialects
from xdsl.dialects.builtin import Builtin, ModuleOp
from xdsl.parser import Parser
from xdsl.passes import ModulePass
from xdsl.printer import Printer
from xdsl.transforms import get_all_passes

from xdsl_dfg.dialects.dfg import DFG
from xdsl_dfg.dialects.dfg.transforms.bufferize import DFGBufferizePass
from xdsl_dfg.dialects.linalg import install as install_linalg_indexing_maps
from xdsl_dfg.dialects.llvm import AddFileHostPass
from xdsl_dfg.transforms.convert_arith_to_llvm import ConvertArithToLLVMPass
from xdsl_dfg.transforms.convert_cf_to_llvm import ConvertCfToLLVMPass
from xdsl_dfg.transforms.convert_dfg_to_llvm import ConvertDFGToLLVMPass
from xdsl_dfg.transforms.convert_memref_to_llvm import ConvertMemRefToLLVMPass
from xdsl_dfg.transforms.lower_dfg_to_llvm import LowerDFGToLLVMPass
from xdsl_dfg.runtime.kpn_runtime import compile_flags, link_flags

__all__ = [
    "DEFAULT_PIPELINE",
    "DFG_PASSES",
    "PASSES",
    "PIPELINES",
    "UPSTREAM_PASSES",
    "context",
    "parse",
    "optimize",
    "render",
    "emit_llvm_ir",
    "compile_llvm_ir",
]

# xDSL's own linalg passes need methods its linalg ops do not implement; the
# bodies go on before any pass can reach them.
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
    LowerDFGToLLVMPass.name: lambda: LowerDFGToLLVMPass,
}
UPSTREAM_PASSES: dict[str, Callable[[], type[ModulePass]]] = get_all_passes()

DEFAULT_PIPELINE = LowerDFGToLLVMPass.name
"""What a build runs when the command line does not say: the whole lowering."""

PASSES: dict[str, Callable[[], type[ModulePass]]] = {
    **UPSTREAM_PASSES,
    **DFG_PASSES,
    **PIPELINES,
}


def context() -> Context:
    """A context holding the dfg dialect on top of everything xDSL ships."""
    ctx = Context()
    for name, dialect in get_all_dialects().items():
        ctx.register_dialect(name, dialect)
    ctx.load_registered_dialect(Builtin.name)
    ctx.load_dialect(DFG)
    return ctx


def parse(source: Path) -> ModuleOp:
    module = Parser(context(), source.read_text(), str(source)).parse_module()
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


def render(module: ModuleOp) -> str:
    out = StringIO()
    Printer(stream=out).print_op(module)
    return out.getvalue() + "\n"


def emit_llvm_ir(module: ModuleOp, target_triple: str | None = None) -> str:
    """Translate an llvm-dialect module into LLVM IR text.

    Only the llvm dialect can be translated, so anything the lowering pipeline
    has left behind is reported here rather than deep inside the backend.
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
            f"still holds {', '.join(untranslatable)}; run the "
            f"{LowerDFGToLLVMPass.name} pipeline over it first"
        )

    return str(convert_module(module, fallback_target_triple=target_triple))


def compile_llvm_ir(
    source: Path,
    output: Path,
    extra_sources: Sequence[Path] = (),
    extra_flags: Sequence[str] = (),
) -> list[str]:
    """Link LLVM IR against the runtime shipped with the package."""
    clang = shutil.which("clang")
    if clang is None:
        raise FileNotFoundError("clang was not found on PATH")

    command = [
        clang,
        str(source),
        *(str(path) for path in extra_sources),
        *compile_flags(),
        *link_flags(),
        "-Wno-unused-command-line-argument",
        *extra_flags,
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True)
    return command
