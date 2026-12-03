"""Part 1 — BF rewrite exercises, Tasks 4–9.

Each pattern is attached to an operation through its canonicalization trait
in ops.py. Use `xdsl-eti build --dialect bf --emit ir -p canonicalize` to
inspect the result. The driver verifies the module after running the passes.
"""

from xdsl.dialects import arith
from xdsl.dialects.builtin import IntegerAttr, i8
from xdsl.ir import Operation, SSAValue
from xdsl.pattern_rewriter import (
    PatternRewriter,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint

from . import ops as bf


CELL_OPS = (bf.IncrOp, bf.SetOp, bf.GetCellOp)
ARITH_OPS = (arith.ConstantOp, arith.AddiOp, arith.SubiOp, arith.MuliOp)


def _constant(value: int) -> arith.ConstantOp:
    return arith.ConstantOp(IntegerAttr(value % 256, i8))


def _value(op: bf.IncrOp | bf.SetOp, operations: list[Operation]) -> SSAValue:
    """Use the SSA operand or append an i8 constant to materialize the value."""
    if op.value is not None:
        return op.value
    assert op.value_const is not None
    constant = _constant(op.value_const.value.data)
    operations.append(constant)
    return constant.result


class CollapseShifts(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.ShiftOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 4): Combine consecutive shifts into one shift.
        pass


class CollapseIncrements(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.IncrOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 4): Combine consecutive constant increments.
        # Check that `++` produces one bf.incr with a constant amount of 2.
        # TODO (Part 1, Task 5): Check that the increments address the same cell.
        # TODO (Part 1, Task 8): Use arith.addi when either amount is an SSA
        # operand. Use _value to materialize a constant as SSA if needed.
        pass


class BubbleDownShift(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.ShiftOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 5): Move the shift past bf.incr, bf.read, or
        # bf.print and add the shift amount to the successor's offset. Keep
        # the shift on its original side of bf.loop and bf.yield.
        # TODO (Part 1, Task 6): Include bf.set as a successor.
        pass


class ClearCell(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.LoopOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 6): Replace [-] with bf.set at offset zero.
        # In the IR the loop body is a decrement at offset zero and bf.yield.
        pass


class FoldIntoSet(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.IncrOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 6): Fold a constant increment into a preceding
        # set at the same offset.
        # TODO (Part 1, Task 8): Handle SSA operands for the set and increment.
        # Use examples/bf/task18.bf to check the fold with runtime values.
        pass


class UnwrapLoop(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.LoopOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 7): Match a loop of constant increments with a
        # unit decrement at offset zero and a fixed pointer across iterations.
        # Read the counter, use arith.muli to compute each destination's total
        # increment, and clear the counter. Check examples/bf/loop_unwrap.bf.
        pass


class SortCellOps(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: bf.IncrOp | bf.SetOp | bf.GetCellOp, rewriter: PatternRewriter
    ) -> None:
        successor = op.next_op
        if isinstance(successor, CELL_OPS):
            if successor.offset.value.data >= op.offset.value.data:
                return
        elif not isinstance(successor, ARITH_OPS):
            return
        if any(result in successor.operands for result in op.results):
            return
        op.detach()
        rewriter.insert_op(op, InsertPoint.after(successor))


class FoldSetAndGetCell(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.SetOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 9): Replace a following bf.get_cell at the same
        # offset with the value written by bf.set.
        pass


class BreakdownIncr(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: bf.IncrOp, rewriter: PatternRewriter) -> None:
        # TODO (Part 1, Task 9): Match a following bf.get_cell at the same
        # offset. Replace the increment with a read, an arith.addi, and a set.
        # Use the sum in place of the matched read's result.
        pass


class ConstifyWrite(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: bf.IncrOp | bf.SetOp, rewriter: PatternRewriter
    ) -> None:
        if isinstance(op.value_const, IntegerAttr):
            if isinstance(op, bf.IncrOp) and op.value_const.value.data == 0:
                rewriter.erase_op(op)
            return
        if (
            op.value is not None
            and isinstance(owner := op.value.owner, arith.ConstantOp)
            and isinstance(owner.value, IntegerAttr)
        ):
            rewriter.replace_op(
                op, type(op)(op.offset.value.data, owner.value.value.data)
            )
