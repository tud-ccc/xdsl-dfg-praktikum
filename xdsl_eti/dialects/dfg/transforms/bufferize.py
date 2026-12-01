"""
Bufferize a dfg module in xDSL. Convert tensor port and token types to memrefs
so channels carry buffers.
"""

from xdsl.context import Context
from xdsl.dialects import arith, memref, tensor
from xdsl.dialects.builtin import (
    DenseIntOrFPElementsAttr,
    MemRefType,
    ModuleOp,
    StringAttr,
    TensorType,
    UnitAttr,
    UnrankedMemRefType,
    UnrankedTensorType,
)
from xdsl.dialects.linalg.abstract_ops import LinalgStructuredOperation
from xdsl.ir import Attribute, Operation, SSAValue
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    TypeConversionPattern,
    attr_type_rewrite_pattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint, Rewriter

from xdsl_eti.dialects.dfg.ops import (
    ChannelOp,
    InstantiateOp,
    LoopOp,
    ProcessOp,
    PullOp,
    PushOp,
    RegionOp,
)

DFG_OPS: tuple[type[Operation], ...] = (
    ChannelOp,
    InstantiateOp,
    LoopOp,
    ProcessOp,
    PullOp,
    PushOp,
    RegionOp,
)


def _buffer_type(typ: Attribute) -> Attribute:
    """Convert tensor types to memrefs and pass through other types."""
    if isinstance(typ, TensorType):
        return MemRefType(typ.get_element_type(), typ.get_shape())
    if isinstance(typ, UnrankedTensorType):
        return UnrankedMemRefType.from_type(typ.element_type)
    return typ


def _overwritable(value: SSAValue, op: Operation) -> bool:
    """Whether `op` may write into `value` in place."""
    for use in value.uses:
        user = use.operation
        if user is op:
            continue
        if user.parent is not op.parent or op.is_before_in_block(user):
            return False
    return True


class PortTensorToMemRef(TypeConversionPattern):
    """Convert ranked tensor types on dfg operations to memrefs."""

    @attr_type_rewrite_pattern
    def convert_type(self, typ: TensorType) -> MemRefType:
        return MemRefType(typ.get_element_type(), typ.get_shape())


class UnrankedPortTensorToMemRef(TypeConversionPattern):
    @attr_type_rewrite_pattern
    def convert_type(self, typ: UnrankedTensorType) -> UnrankedMemRefType:
        return UnrankedMemRefType.from_type(typ.element_type)


class EmptyToAlloc(RewritePattern):
    """Lower a static `tensor.empty` to a buffer allocation."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: tensor.EmptyOp, rewriter: PatternRewriter) -> None:
        if op.dynamic_sizes:
            raise NotImplementedError(
                "bufferizing a tensor.empty with dynamic sizes is not supported"
            )
        rewriter.replace_op(op, memref.AllocOp([], [], _buffer_type(op.tensor.type)))


class LinalgToBuffers(RewritePattern):
    """Drop a structured linalg op's results in favour of its `outs` buffers."""

    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter) -> None:
        if not isinstance(op, LinalgStructuredOperation) or not op.res:
            return
        if len(op.res) != len(op.outputs):
            raise NotImplementedError(
                f"{op.name} has {len(op.res)} results for {len(op.outputs)} "
                "outputs, which is not destination-passing style"
            )

        buffers: list[SSAValue] = []
        for out in op.outputs:
            if not isinstance(out.type, MemRefType):
                return  # its producer has not been bufferized yet
            if _overwritable(out, op):
                buffers.append(out)
                continue
            # Keep the original buffer available to other users by writing
            # into a private copy.
            fresh = memref.AllocOp([], [], out.type)
            rewriter.insert_op(
                [fresh, memref.CopyOp(out, fresh)], InsertPoint.before(op)
            )
            buffers.append(fresh.memref)

        rewriter.replace_op(
            op,
            type(op).create(
                operands=[*op.inputs, *buffers],
                result_types=[],
                properties=dict(op.properties),
                attributes=dict(op.attributes),
                regions=[region.clone() for region in op.regions],
            ),
            new_results=buffers,
        )


def _hoist_constants(module: ModuleOp) -> None:
    """Move dense tensor constants out into module-level memref globals."""
    globals: list[Operation] = []
    for op in list(module.walk()):
        if not isinstance(op, arith.ConstantOp) or not _is_dense_tensor(op):
            continue
        buffer_type = _buffer_type(op.result.type)
        symbol = f"__constant_{len(globals)}"
        globals.append(
            memref.GlobalOp.get(
                StringAttr(symbol),
                buffer_type,
                op.value,
                StringAttr("private"),
                UnitAttr(),
            )
        )
        Rewriter.replace_op(op, memref.GetGlobalOp(symbol, buffer_type))

    # Insert the globals before their uses in the order they were collected.
    if globals:
        Rewriter.insert_op(globals, InsertPoint.at_start(module.body.block))


def _is_dense_tensor(op: Operation) -> bool:
    return (
        isinstance(op, arith.ConstantOp)
        and isinstance(op.value, DenseIntOrFPElementsAttr)
        and isinstance(op.result.type, TensorType)
    )


class DFGBufferizePass(ModulePass):
    name = "dfg-bufferize"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        # Allocate buffers before rewriting linalg ops, which require memrefs
        # for their `outs` operands.
        _hoist_constants(op)
        PatternRewriteWalker(EmptyToAlloc()).rewrite_module(op)
        PatternRewriteWalker(
            PortTensorToMemRef(recursive=True, ops=DFG_OPS)
        ).rewrite_module(op)
        PatternRewriteWalker(
            UnrankedPortTensorToMemRef(recursive=True, ops=DFG_OPS)
        ).rewrite_module(op)
        PatternRewriteWalker(LinalgToBuffers()).rewrite_module(op)
