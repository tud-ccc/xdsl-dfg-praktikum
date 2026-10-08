from xdsl.context import Context
from xdsl.dialects import llvm
from xdsl.dialects.builtin import (
    DenseArrayBase,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    StringAttr,
    i8,
    i32,
    i64,
)
from xdsl.ir import Attribute, Block, Region, SSAValue
from xdsl.passes import ModulePass
from xdsl.rewriter import InsertPoint, Rewriter

PTR = llvm.LLVMPointerType()
VOID = llvm.LLVMVoidType()

INPUT_BYTES = "dfg.input_token_bytes"
OUTPUT_BYTES = "dfg.output_token_bytes"

KPN_OK = 0

BOUNDARY_DEPTH = 4
# Picked, not derived: a channel inside the graph states its own depth, but
# these correspond to ports of the region and nothing in the IR gives one..

EXTERNAL: dict[str, tuple[tuple[Attribute, ...], Attribute]] = {
    "kpn_token_alloc": ((i64,), PTR),
    "fopen": ((PTR, PTR), PTR),
    "fread": ((PTR, i64, i64, PTR), i64),
    "fwrite": ((PTR, i64, i64, PTR), i64),
    "fclose": ((PTR,), i32),
}

Predicate = IntegerAttr[IntegerType]
EQ: Predicate = IntegerAttr(llvm.ICmpPredicateFlag.EQ.to_int(), i64)
NE: Predicate = IntegerAttr(llvm.ICmpPredicateFlag.NE.to_int(), i64)


def _const(value: int, type_: IntegerType) -> llvm.ConstantOp:
    return llvm.ConstantOp(IntegerAttr(value, type_), type_)


def _string(name: str, text: str) -> llvm.GlobalOp:
    terminated = text + "\0"
    return llvm.GlobalOp(
        llvm.LLVMArrayType(len(terminated), i8),
        name,
        llvm.LinkageAttr("internal"),
        constant=True,
        value=StringAttr(terminated),
    )


def _open(path: str, mode: str, into: Block) -> SSAValue:
    calls = [
        llvm.AddressOfOp(f"{path}_path", PTR),
        llvm.AddressOfOp(f"{mode}_mode", PTR),
    ]
    into.add_ops(calls)
    opened = llvm.CallOp(
        "fopen", calls[0].results[0], calls[1].results[0], return_type=PTR
    )
    into.add_op(opened)
    return opened.results[0]


def _is_null(file: SSAValue, into: Block, predicate: Predicate) -> SSAValue:
    address = llvm.PtrToIntOp(file, i64)
    zero = _const(0, i64)
    test = llvm.ICmpOp(address.results[0], zero.results[0], predicate)
    into.add_ops([address, zero, test])
    return test.results[0]


def _source(name: str, path: str, token_bytes: int) -> llvm.FuncOp:
    """A file into a channel, one token per whole read, closing at the end."""
    entry = Block(arg_types=[PTR])
    loop, push, eof, close = Block(), Block(), Block(), Block()
    channel = llvm.LoadOp(entry.args[0], PTR)
    entry.add_op(channel)
    file = _open(path, "read", entry)
    failed = _is_null(file, entry, EQ)
    one = _const(1, i64)
    size = _const(token_bytes, i64)
    entry.add_ops([one, size])
    # A file that will not open is an empty stream: close, and let the graph
    # wind down of its own accord.
    entry.add_op(llvm.CondBrOp(failed, close, [], loop, []))

    token = llvm.CallOp("kpn_token_alloc", size.results[0], return_type=PTR)
    read = llvm.CallOp(
        "fread",
        token.results[0],
        one.results[0],
        size.results[0],
        file,
        return_type=i64,
    )
    whole = llvm.ICmpOp(read.results[0], size.results[0], EQ)
    loop.add_ops(
        [token, read, whole, llvm.CondBrOp(whole.results[0], push, [], eof, [])]
    )

    push.add_ops(
        [llvm.CallOp("kpn_push", channel.results[0], token.results[0]), llvm.BrOp(loop)]
    )

    # The token of the read that came up short never reaches a channel.
    eof.add_ops(
        [
            llvm.CallOp("kpn_token_free", token.results[0]),
            llvm.CallOp("fclose", file, return_type=i32),
            llvm.BrOp(close),
        ]
    )

    close.add_ops([llvm.CallOp("kpn_close", channel.results[0]), llvm.ReturnOp()])
    return llvm.FuncOp(
        name,
        llvm.LLVMFunctionType([PTR], VOID),
        linkage=llvm.LinkageAttr("internal"),
        body=Region([entry, loop, push, eof, close]),
    )


def _sink(name: str, path: str, token_bytes: int) -> llvm.FuncOp:
    """A channel into a file, until the stream ends."""

    entry = Block(arg_types=[PTR])
    loop, take, emit, drop, done = Block(), Block(), Block(), Block(), Block()
    channel = llvm.LoadOp(entry.args[0], PTR)
    entry.add_op(channel)
    file = _open(path, "write", entry)
    writable = _is_null(file, entry, NE)
    one = _const(1, i64)
    size = _const(token_bytes, i64)
    ok = _const(KPN_OK, i32)
    slot = llvm.AllocaOp(one, PTR)
    entry.add_ops([one, size, ok, slot, llvm.BrOp(loop)])

    status = llvm.CallOp(
        "kpn_pull", channel.results[0], slot.results[0], return_type=i32
    )
    more = llvm.ICmpOp(status.results[0], ok.results[0], EQ)
    loop.add_ops([status, more, llvm.CondBrOp(more.results[0], take, [], done, [])])

    # An output file that would not open must not stop the pulling
    token = llvm.LoadOp(slot.results[0], PTR)
    take.add_ops([token, llvm.CondBrOp(writable, emit, [], drop, [])])

    emit.add_ops(
        [
            llvm.CallOp(
                "fwrite",
                token.results[0],
                one.results[0],
                size.results[0],
                file,
                return_type=i64,
            ),
            llvm.BrOp(drop),
        ]
    )

    # The sink is the last holder of every token it takes.
    drop.add_ops([llvm.CallOp("kpn_token_free", token.results[0]), llvm.BrOp(loop)])

    done.add_ops([llvm.CallOp("fclose", file, return_type=i32), llvm.ReturnOp()])
    return llvm.FuncOp(
        name,
        llvm.LLVMFunctionType([PTR], VOID),
        linkage=llvm.LinkageAttr("internal"),
        body=Region([entry, loop, take, emit, drop, done]),
    )


def _main(entry_point: str, hosts: list[str], depth: int) -> llvm.FuncOp:
    """Create the graph's own channels, spawn the hosts, and call in."""

    block = Block()
    size = _const(depth, i64)
    one = _const(1, i64)
    block.add_ops([size, one])

    channels: list[SSAValue] = []
    for host in hosts:
        created = llvm.CallOp("kpn_chan_create", size.results[0], return_type=PTR)
        # The context arrays live in this frame, which outlives the kpn_run
        # inside the entry point.
        context = llvm.AllocaOp(one, PTR)
        body = llvm.AddressOfOp(host, PTR)
        block.add_ops(
            [
                created,
                context,
                llvm.StoreOp(created.results[0], context.results[0]),
                body,
                llvm.CallOp("kpn_spawn", body.results[0], context.results[0]),
            ]
        )
        channels.append(created.results[0])

    status = _const(0, i32)
    block.add_ops(
        [
            llvm.CallOp(entry_point, *channels),
            status,
            llvm.ReturnOp(status.results[0]),
        ]
    )
    return llvm.FuncOp(
        "main",
        llvm.LLVMFunctionType([], i32),
        linkage=llvm.LinkageAttr("external"),
        body=Region([block]),
    )


def _declare(module: ModuleOp) -> None:
    declared = {
        op.sym_name.data for op in module.body.block.ops if isinstance(op, llvm.FuncOp)
    }
    missing = [
        llvm.FuncOp(
            name,
            llvm.LLVMFunctionType(list(inputs), output),
            linkage=llvm.LinkageAttr("external"),
        )
        for name, (inputs, output) in EXTERNAL.items()
        if name not in declared
    ]
    if missing:
        Rewriter.insert_op(missing, InsertPoint.at_start(module.body.block))


def _entry_point(module: ModuleOp) -> llvm.FuncOp | None:
    """The graph's entry point is whichever function carries the port record."""
    for op in module.body.block.ops:
        if isinstance(op, llvm.FuncOp) and INPUT_BYTES in op.attributes:
            return op
    return None


def _sizes(func: llvm.FuncOp, name: str) -> list[int]:
    recorded = func.attributes.get(name)
    if recorded is None:
        return []
    assert isinstance(recorded, DenseArrayBase)
    return [int(value) for value in recorded.get_values()]


def _file_name(stem: str, index: int, count: int) -> str:
    """A lone port gets the plain name; several are numbered."""
    return f"{stem}.bin" if count == 1 else f"{stem}{index}.bin"


class AddFileHostPass(ModulePass):
    name = "llvm-add-file-host"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        entry_point = _entry_point(op)
        if entry_point is None:
            raise NotImplementedError(
                f"no entry point carries {INPUT_BYTES}; run convert-dfg-to-llvm first"
            )

        inputs = _sizes(entry_point, INPUT_BYTES)
        outputs = _sizes(entry_point, OUTPUT_BYTES)
        _declare(op)

        strings: list[llvm.GlobalOp] = [
            _string("read_mode", "rb"),
            _string("write_mode", "wb"),
        ]
        hosts: list[llvm.FuncOp] = []
        names: list[str] = []

        for index, token_bytes in enumerate(inputs):
            path = _file_name("input", index, len(inputs))
            strings.append(_string(f"{path}_path".replace(".bin", ""), path))
            names.append(f"host_source_{index}")
            hosts.append(_source(names[-1], path.removesuffix(".bin"), token_bytes))
        for index, token_bytes in enumerate(outputs):
            path = _file_name("output", index, len(outputs))
            strings.append(_string(f"{path}_path".replace(".bin", ""), path))
            names.append(f"host_sink_{index}")
            hosts.append(_sink(names[-1], path.removesuffix(".bin"), token_bytes))

        Rewriter.insert_op(strings, InsertPoint.at_start(op.body.block))
        Rewriter.insert_op(
            [*hosts, _main(entry_point.sym_name.data, names, BOUNDARY_DEPTH)],
            InsertPoint.at_end(op.body.block),
        )

        # Read, and so no longer anything the backend should have to carry.
        del entry_point.attributes[INPUT_BYTES]
        del entry_point.attributes[OUTPUT_BYTES]
