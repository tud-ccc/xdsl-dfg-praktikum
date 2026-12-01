from collections.abc import Sequence
from ctypes import CDLL, CFUNCTYPE, c_int, c_void_p, cast
from pathlib import Path

from llvmlite import binding as llvm
from xdsl.dialects.builtin import ModuleOp

from .build import emit_llvm_ir


def run_main(module: ModuleOp, *, libraries: Sequence[Path] = ()) -> int:
    """Run an LLVM dialect module with a C `int main(void)` entry point."""
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    triple = llvm.get_process_triple()
    machine = llvm.Target.from_triple(triple).create_target_machine()
    compiled = llvm.parse_assembly(emit_llvm_ir(module, triple))
    if compiled.triple != triple:
        raise ValueError(f"JIT target {compiled.triple} differs from host {triple}")
    compiled.data_layout = str(machine.target_data)
    compiled.verify()

    try:
        main = compiled.get_function("main")
    except NameError as error:
        raise ValueError("JIT module requires an int main(void) definition") from error
    if main.is_declaration or str(main.global_value_type) != "i32 ()":
        raise ValueError("JIT module requires an int main(void) definition")

    for path in libraries:
        llvm.load_library_permanently(str(path.resolve()))

    process = CDLL(None)
    for function in compiled.functions:
        if not function.is_declaration or function.name.startswith("llvm."):
            continue
        name = function.name
        address = llvm.address_of_symbol(name)
        if address is None:
            address = cast(getattr(process, name, None), c_void_p).value
        if address is None:
            raise ValueError(f"unresolved JIT function {name!r}")
        llvm.add_symbol(name, address)

    with llvm.create_mcjit_compiler(compiled, machine) as engine:
        engine.finalize_object()
        main_address = engine.get_function_address("main")
        result = CFUNCTYPE(c_int)(main_address)()
        process.fflush(None)
        return result
