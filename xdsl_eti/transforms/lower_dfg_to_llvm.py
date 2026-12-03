from typing import ClassVar

from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp
from xdsl.passes import ModulePass
from xdsl.transforms.canonicalize import CanonicalizePass
from xdsl.transforms.common_subexpression_elimination import (
    CommonSubexpressionElimination,
)
from xdsl.transforms.convert_linalg_to_loops import ConvertLinalgToLoopsPass
from xdsl.transforms.convert_scf_to_cf import ConvertScfToCf
from xdsl.transforms.lower_affine import LowerAffinePass

from xdsl_eti.dialects.dfg.transforms.bufferize import DFGBufferizePass
from xdsl_eti.dialects.llvm import AddFileHostPass
from xdsl_eti.transforms.convert_arith_to_llvm import ConvertArithToLLVMPass
from xdsl_eti.transforms.convert_cf_to_llvm import ConvertCfToLLVMPass
from xdsl_eti.transforms.convert_dfg_to_llvm import ConvertDFGToLLVMPass
from xdsl_eti.transforms.convert_memref_to_llvm import ConvertMemRefToLLVMPass


class LowerDFGToLLVMPass(ModulePass):
    name = "lower-dfg-to-llvm"

    STAGES: ClassVar[tuple[type[ModulePass], ...]] = (
        DFGBufferizePass,
        ConvertLinalgToLoopsPass,
        ConvertDFGToLLVMPass,
        LowerAffinePass,
        ConvertScfToCf,
        CanonicalizePass,
        CommonSubexpressionElimination,
        ConvertMemRefToLLVMPass,
        ConvertArithToLLVMPass,
        ConvertCfToLLVMPass,
        AddFileHostPass,
        CanonicalizePass,
        CommonSubexpressionElimination,
    )

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        for stage in self.STAGES:
            stage().apply(ctx, op)
