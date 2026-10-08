from xdsl.context import Context
from xdsl.dialects import builtin, llvm, memref
from xdsl.dialects.builtin import (
    AnyFloat,
    MemRefType,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    i64,
)
from xdsl.ir import Attribute, Operation, SSAValue
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.transforms.reconcile_unrealized_casts import reconcile_unrealized_casts

PTR = llvm.LLVMPointerType()
MALLOC = "malloc"


def _element_bytes(element: Attribute) -> int:
    assert isinstance(element, IntegerType | AnyFloat), "an element must be numeric"
    return element.bitwidth // 8


def _nested_array(memref_type: MemRefType) -> Attribute:
    """The llvm array a memref's shape describes, for a GEP to index through."""
    shaped: Attribute = memref_type.get_element_type()
    for size in reversed(memref_type.get_shape()):
        shaped = llvm.LLVMArrayType(size, shaped)
    return shaped


def _as_pointer(
    value: SSAValue, rewriter: PatternRewriter, before: Operation
) -> SSAValue:
    """The pointer behind a memref, materialised rather than assumed."""
    if isinstance(value.type, llvm.LLVMPointerType):
        return value
    cast = builtin.UnrealizedConversionCastOp.get([value], [PTR])
    rewriter.insert_op(cast, InsertPoint.before(before))
    return cast.results[0]


def _address(
    op: memref.LoadOp | memref.StoreOp, rewriter: PatternRewriter
) -> tuple[llvm.GEPOp, Attribute]:
    memref_type = op.memref.type
    assert isinstance(memref_type, MemRefType)
    gep = llvm.GEPOp.from_mixed_indices(
        _as_pointer(op.memref, rewriter, op),
        [0, *op.indices],
        _nested_array(memref_type),
        result_type=PTR,
    )
    rewriter.insert_op(gep, InsertPoint.before(op))
    return gep, memref_type.get_element_type()


class LoadLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: memref.LoadOp, rewriter: PatternRewriter) -> None:
        gep, element = _address(op, rewriter)
        rewriter.replace_op(op, llvm.LoadOp(gep.result, element))


class StoreLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: memref.StoreOp, rewriter: PatternRewriter) -> None:
        gep, _ = _address(op, rewriter)
        rewriter.replace_op(op, llvm.StoreOp(op.value, gep.result))


class AllocLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: memref.AllocOp, rewriter: PatternRewriter) -> None:
        memref_type = op.memref.type
        assert isinstance(memref_type, MemRefType)
        if op.dynamic_sizes:
            raise NotImplementedError("allocating a dynamically shaped memref")
        size = memref_type.element_count() * _element_bytes(
            memref_type.get_element_type()
        )
        # malloc, not kpn_token_alloc
        bytes_ = llvm.ConstantOp(IntegerAttr(size, i64), i64)
        rewriter.replace_op(
            op,
            [bytes_, llvm.CallOp(MALLOC, bytes_.results[0], return_type=PTR)],
        )


class GetGlobalLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: memref.GetGlobalOp, rewriter: PatternRewriter
    ) -> None:
        rewriter.replace_op(op, llvm.AddressOfOp(op.name_, PTR))


class GlobalLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: memref.GlobalOp, rewriter: PatternRewriter) -> None:
        memref_type = op.type
        assert isinstance(memref_type, MemRefType)
        initial = op.initial_value
        if not isinstance(initial, builtin.DenseIntOrFPElementsAttr):
            raise NotImplementedError(f"a global initialised with {initial}")
        flat = llvm.LLVMArrayType(
            memref_type.element_count(), memref_type.get_element_type()
        )
        rewriter.replace_op(
            op,
            llvm.GlobalOp(
                flat,
                op.sym_name,
                llvm.LinkageAttr("internal"),
                constant=op.constant is not None,
                value=initial,
            ),
        )


def _declare_malloc(module: ModuleOp) -> None:
    if any(
        isinstance(op, llvm.FuncOp) and op.sym_name.data == MALLOC
        for op in module.body.block.ops
    ):
        return
    Rewriter.insert_op(
        llvm.FuncOp(
            MALLOC,
            llvm.LLVMFunctionType([i64], PTR),
            linkage=llvm.LinkageAttr("external"),
        ),
        InsertPoint.at_start(module.body.block),
    )


class ConvertMemRefToLLVMPass(ModulePass):
    name = "convert-memref-to-llvm"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        _declare_malloc(op)

        PatternRewriteWalker(
            GreedyRewritePatternApplier([LoadLowering(), StoreLowering()])
        ).rewrite_module(op)

        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [AllocLowering(), GetGlobalLowering(), GlobalLowering()]
            )
        ).rewrite_module(op)

        reconcile_unrealized_casts(op, warn_on_failure=False)
