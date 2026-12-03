from __future__ import annotations

from xdsl.dialects.builtin import IndexType, IntegerAttr, i8
from xdsl.ir import Block, Dialect, Operation, Region, SSAValue
from xdsl.irdl import (
    IRDLOperation,
    attr_def,
    irdl_op_definition,
    lazy_traits_def,
    opt_attr_def,
    opt_operand_def,
    region_def,
    traits_def,
)
from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.traits import (
    HasCanonicalizationPatternsTrait,
    HasParent,
    IsolatedFromAbove,
    IsTerminator,
    SingleBlockImplicitTerminator,
    ensure_terminator,
)
from xdsl.utils.exceptions import VerifyException


class _OffsetOp(IRDLOperation):
    offset = attr_def(IntegerAttr.constr(type=IndexType))

    def __init__(self, offset: int):
        super().__init__(attributes={"offset": IntegerAttr(offset, IndexType())})


class _WriteCellOp(_OffsetOp):
    value_const = opt_attr_def(IntegerAttr.constr(type=i8))
    value = opt_operand_def(i8)

    def __init__(self, offset: int, value: int | Operation | SSAValue):
        constant = isinstance(value, int)
        IRDLOperation.__init__(
            self,
            operands=[None if constant else value],
            attributes={
                "offset": IntegerAttr(offset, IndexType()),
                "value_const": IntegerAttr(value % 256, i8) if constant else None,
            },
        )

    def verify_(self) -> None:
        if (self.value is None) == (self.value_const is None):
            raise VerifyException(f"{self.name} requires one value or constant")


class _IncrPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls):
        from .canonicalizations import (
            BreakdownIncr,
            CollapseIncrements,
            ConstifyWrite,
            FoldIntoSet,
            SortCellOps,
        )

        return (
            ConstifyWrite(),
            CollapseIncrements(),
            FoldIntoSet(),
            SortCellOps(),
            BreakdownIncr(),
        )


class _ShiftPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls):
        from .canonicalizations import BubbleDownShift, CollapseShifts

        return CollapseShifts(), BubbleDownShift()


class _LoopPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls):
        from .canonicalizations import ClearCell, UnwrapLoop

        return ClearCell(), UnwrapLoop()


class _GetCellPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls):
        from .canonicalizations import SortCellOps

        return (SortCellOps(),)


class _SetPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls):
        from .canonicalizations import ConstifyWrite, FoldSetAndGetCell, SortCellOps

        return ConstifyWrite(), FoldSetAndGetCell(), SortCellOps()


@irdl_op_definition
class IncrOp(_WriteCellOp):
    name = "bf.incr"
    assembly_format = "attr-dict `[` $offset `]` `by` ($value^):(`const` $value_const)?"
    traits = traits_def(_IncrPatterns())


@irdl_op_definition
class ShiftOp(_OffsetOp):
    name = "bf.shift"
    assembly_format = "attr-dict `by` $offset"
    traits = traits_def(_ShiftPatterns())


@irdl_op_definition
class PrintOp(IRDLOperation):
    name = "bf.print"
    # TODO (Part 1, Task 5): Add an index offset attribute, set it in the
    # constructor, and update the assembly format to print e.g. bf.print[2].
    assembly_format = "attr-dict"

    def __init__(self, offset: int = 0):
        super().__init__()


@irdl_op_definition
class ReadOp(IRDLOperation):
    name = "bf.read"
    # TODO (Part 1, Task 5): Add an index offset attribute, set it in the
    # constructor, and update the assembly format to print e.g. bf.read[0].
    assembly_format = "attr-dict"

    def __init__(self, offset: int = 0):
        super().__init__()


@irdl_op_definition
class LoopOp(IRDLOperation):
    name = "bf.loop"
    body = region_def()
    traits = lazy_traits_def(
        lambda: (
            IsolatedFromAbove(),
            SingleBlockImplicitTerminator(YieldOp),
            _LoopPatterns(),
        )
    )

    def __init__(self, body: Region | None = None):
        super().__init__(regions=[body if body is not None else Region(Block())])
        ensure_terminator(self, SingleBlockImplicitTerminator(YieldOp))

    @classmethod
    def parse(cls, parser: Parser) -> LoopOp:
        return cls(parser.parse_region())

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_region(self.body, print_block_terminators=False)

    def verify_(self) -> None:
        if len(self.body.blocks) != 1 or self.body.block.args:
            raise VerifyException("bf.loop requires one block with no arguments")


@irdl_op_definition
class YieldOp(IRDLOperation):
    name = "bf.yield"
    traits = traits_def(HasParent(LoopOp), IsTerminator())
    assembly_format = "attr-dict"


@irdl_op_definition
class GetCellOp(IRDLOperation):
    name = "bf.get_cell"
    # TODO (Part 1, Task 7): Define the index offset and i8 result, and attach
    # _GetCellPatterns. The custom syntax is %value = bf.get_cell[0].


@irdl_op_definition
class SetOp(IRDLOperation):
    name = "bf.set"
    # TODO (Part 1, Task 6): Use IncrOp as the model and attach _SetPatterns.
    # The custom syntax is bf.set[0] to const 0 or bf.set[0] to %value.


Brainfuck = Dialect(
    "bf",
    [
        IncrOp,
        ShiftOp,
        PrintOp,
        ReadOp,
        LoopOp,
        YieldOp,
        # TODO (Part 1, Task 6): Register SetOp.
        # TODO (Part 1, Task 7): Register GetCellOp.
    ],
    [],
)


def cell_offset(op: Operation) -> int:
    """Use the current cell for read and print before their offsets are added."""
    offset = op.attributes.get("offset")
    return offset.value.data if isinstance(offset, IntegerAttr) else 0
