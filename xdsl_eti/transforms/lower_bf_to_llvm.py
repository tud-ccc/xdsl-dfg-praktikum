from collections.abc import Iterable

from xdsl.context import Context
from xdsl.dialects import arith, llvm
from xdsl.dialects.builtin import IntegerAttr, IntegerType, ModuleOp, i8, i32, i64
from xdsl.ir import Block, Operation, Region, SSAValue
from xdsl.passes import ModulePass
from xdsl.transforms.canonicalize import CanonicalizePass

from xdsl_eti.dialects.bf import ops as bf
from xdsl_eti.transforms.convert_arith_to_llvm import ConvertArithToLLVMPass

TAPE_TYPE = llvm.LLVMArrayType(4096, i8)
NE = IntegerAttr(llvm.ICmpPredicateFlag.NE.to_int(), i64)


def _constant(value: int, type_: IntegerType) -> llvm.ConstantOp:
    return llvm.ConstantOp(IntegerAttr(value, type_), type_)


class _Lowering:
    def __init__(self) -> None:
        self.entry = Block()
        self.body = Region(self.entry)
        self.values: dict[SSAValue, SSAValue] = {}
        self.externals: dict[str, llvm.FuncOp] = {}

        self.start = _constant(0, i64)
        self.zero = _constant(0, i8)
        one = _constant(1, i64)
        self.tape = llvm.AllocaOp(one, TAPE_TYPE)
        empty = llvm.ZeroOp.build(result_types=[TAPE_TYPE])
        self.entry.add_ops(
            [
                self.start,
                self.zero,
                one,
                self.tape,
                empty,
                llvm.StoreOp(empty.res, self.tape.res),
            ]
        )

    def address(self, block: Block, cursor: SSAValue, offset: int) -> SSAValue:
        if offset:
            delta = _constant(offset, i64)
            index = llvm.AddOp(cursor, delta.results[0])
            block.add_ops([delta, index])
            cursor = index.results[0]
        address = llvm.GEPOp.from_mixed_indices(self.tape, [cursor], i8)
        block.add_op(address)
        return address.results[0]

    def io_call(self, name: str, *arguments: SSAValue) -> llvm.CallOp:
        if name not in self.externals:
            signature = llvm.LLVMFunctionType([arg.type for arg in arguments], i32)
            self.externals[name] = llvm.FuncOp(
                name, signature, linkage=llvm.LinkageAttr("external")
            )
        return llvm.CallOp(name, *arguments, return_type=i32)

    def increment(self, op: bf.IncrOp, block: Block, cursor: SSAValue) -> Block:
        continuation = block
        if op.value is not None:
            value = self.values[op.value]
            # An unwrapped loop can have zero trips. Skip its destination access.
            write, continuation = Block(), Block()
            nonzero = llvm.ICmpOp(value, self.zero.results[0], NE)
            block.add_ops(
                [nonzero, llvm.CondBrOp(nonzero, write, [], continuation, [])]
            )
            self.body.add_block([write, continuation])
            block = write
        else:
            assert op.value_const is not None
            amount = op.value_const.value.data
            if amount == 0:
                return block
            constant = _constant(amount, i8)
            block.add_op(constant)
            value = constant.results[0]

        address = self.address(block, cursor, op.offset.value.data)
        old = llvm.LoadOp(address, i8)
        added = llvm.AddOp(old.results[0], value)
        block.add_ops([old, added, llvm.StoreOp(added.results[0], address)])
        if op.value is not None:
            block.add_op(llvm.BrOp(continuation))
        return continuation

    def lower_block(
        self, operations: Iterable[Operation], block: Block, cursor: SSAValue
    ) -> tuple[Block, SSAValue]:
        for op in operations:
            match op:
                case bf.IncrOp():
                    block = self.increment(op, block, cursor)
                case bf.SetOp():
                    address = self.address(block, cursor, op.offset.value.data)
                    if op.value_const is not None:
                        constant = _constant(op.value_const.value.data, i8)
                        block.add_op(constant)
                        value = constant.results[0]
                    else:
                        assert op.value is not None
                        value = self.values[op.value]
                    block.add_op(llvm.StoreOp(value, address))
                case bf.ShiftOp():
                    offset = _constant(op.offset.value.data, i64)
                    shifted = llvm.AddOp(cursor, offset.results[0])
                    block.add_ops([offset, shifted])
                    cursor = shifted.results[0]
                case bf.GetCellOp():
                    address = self.address(block, cursor, op.offset.value.data)
                    read = llvm.LoadOp(address, i8)
                    block.add_op(read)
                    self.values[op.result] = read.results[0]
                case bf.ReadOp():
                    address = self.address(block, cursor, bf.cell_offset(op))
                    call = self.io_call("getchar")
                    byte = llvm.TruncOp(call.results[0], i8)
                    block.add_ops([call, byte, llvm.StoreOp(byte.results[0], address)])
                case bf.PrintOp():
                    address = self.address(block, cursor, bf.cell_offset(op))
                    byte = llvm.LoadOp(address, i8)
                    extended = llvm.ZExtOp(byte.results[0], i32)
                    block.add_ops(
                        [byte, extended, self.io_call("putchar", extended.results[0])]
                    )
                case bf.LoopOp():
                    header, loop_body, exit_block = (
                        Block(arg_types=[i64]),
                        Block(),
                        Block(),
                    )
                    block.add_op(llvm.BrOp(header, cursor))
                    self.body.add_block([header, loop_body])

                    cursor = header.args[0]
                    address = self.address(header, cursor, 0)
                    cell = llvm.LoadOp(address, i8)
                    nonzero = llvm.ICmpOp(cell.results[0], self.zero.results[0], NE)
                    header.add_ops(
                        [
                            cell,
                            nonzero,
                            llvm.CondBrOp(nonzero, loop_body, [], exit_block, []),
                        ]
                    )

                    tail, next_cursor = self.lower_block(
                        op.body.block.ops, loop_body, cursor
                    )
                    tail.add_op(llvm.BrOp(header, next_cursor))
                    self.body.add_block(exit_block)
                    block = exit_block
                case bf.YieldOp():
                    continue
                case (
                    arith.ConstantOp()
                    | arith.AddiOp()
                    | arith.SubiOp()
                    | arith.MuliOp()
                ):
                    block.add_op(op.clone(value_mapper=self.values))
                case _:
                    raise NotImplementedError(
                        f"Brainfuck lowering does not support {op.name}"
                    )
        return block, cursor

    def lower(self, operations: Iterable[Operation]) -> list[Operation]:
        tail, _ = self.lower_block(operations, self.entry, self.start.results[0])
        status = _constant(0, i32)
        tail.add_ops([status, llvm.ReturnOp(status.results[0])])
        main = llvm.FuncOp(
            "main",
            llvm.LLVMFunctionType([], i32),
            linkage=llvm.LinkageAttr("external"),
            body=self.body,
        )
        return [*self.externals.values(), main]


class LowerBFToLLVMPass(ModulePass):
    name = "lower-bf-to-llvm"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        CanonicalizePass().apply(ctx, op)
        block = op.body.block
        operations = _Lowering().lower(block.ops)
        for original in reversed(tuple(block.ops)):
            block.erase_op(original)
        block.add_ops(operations)
        ConvertArithToLLVMPass().apply(ctx, op)
