from collections.abc import Callable

from xdsl.context import Context
from xdsl.dialects import arith, llvm
from xdsl.dialects.builtin import (
    FloatAttr,
    IndexType,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    i64,
)
from xdsl.ir import Attribute, Operation, SSAValue
from xdsl.passes import ModulePass
from xdsl.rewriter import Rewriter
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)

INDEX_WIDTH = i64
"""Lower `index` to `i64`, the assumed pointer width for GEP indices."""


def _machine_type(attr: Attribute) -> Attribute:
    return INDEX_WIDTH if isinstance(attr, IndexType) else attr


class ConstantLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: arith.ConstantOp, rewriter: PatternRewriter
    ) -> None:
        value = op.value
        if isinstance(value, IntegerAttr):
            # An index constant carries its own type in the attribute, so both
            # it and the result have to be retyped together.
            target = _machine_type(op.result.type)
            assert isinstance(target, IntegerType)
            rewriter.replace_op(
                op, llvm.ConstantOp(IntegerAttr(value.value.data, target), target)
            )
        elif isinstance(value, FloatAttr):
            rewriter.replace_op(op, llvm.ConstantOp(value, op.result.type))


class BinaryLowering(RewritePattern):
    """Replace arithmetic ops with their LLVM equivalents after index conversion."""

    EQUIVALENT: dict[type[Operation], Callable[[SSAValue, SSAValue], Operation]] = {
        arith.AddiOp: llvm.AddOp,
        arith.SubiOp: llvm.SubOp,
        arith.MuliOp: llvm.MulOp,
        arith.AddfOp: llvm.FAddOp,
        arith.SubfOp: llvm.FSubOp,
        arith.MulfOp: llvm.FMulOp,
    }

    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter) -> None:
        equivalent = self.EQUIVALENT.get(type(op))
        if equivalent is None:
            return
        rewriter.replace_op(op, equivalent(op.operands[0], op.operands[1]))


class CmpiLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith.CmpiOp, rewriter: PatternRewriter) -> None:
        rewriter.replace_op(
            op,
            llvm.ICmpOp(op.lhs, op.rhs, IntegerAttr(op.predicate.value.data, i64)),
        )


class MaximumfLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: arith.MaximumfOp, rewriter: PatternRewriter
    ) -> None:
        rewriter.replace_op(op, llvm.VectorFMaxOp(op.lhs, op.rhs))


def _retype_index_values(module: ModuleOp) -> None:
    """Convert index-typed results and block arguments before lowering ops."""
    for op in module.walk():
        for result in tuple(op.results):
            if isinstance(result.type, IndexType):
                Rewriter.replace_value_with_new_type(result, INDEX_WIDTH)
        for region in op.regions:
            for block in region.blocks:
                for argument in tuple(block.args):
                    if isinstance(argument.type, IndexType):
                        Rewriter.replace_value_with_new_type(argument, INDEX_WIDTH)


class ConvertArithToLLVMPass(ModulePass):
    name = "convert-arith-to-llvm"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        _retype_index_values(op)
        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    ConstantLowering(),
                    BinaryLowering(),
                    CmpiLowering(),
                    MaximumfLowering(),
                ]
            )
        ).rewrite_module(op)
