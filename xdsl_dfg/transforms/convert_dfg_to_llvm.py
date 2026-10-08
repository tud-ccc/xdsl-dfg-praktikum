"""
Lower the dfg dialect to the llvm dialect, as calls into the KPN runtime.

TODO (Task 2): create the missing calls to the runtime. Each one is marked with
`TODO (Task 2.x)`, in front of a `raise` that it replaces. The other calls are
left in place as examples: `kpn_pull`, `kpn_token_alloc` and `kpn_token_free`
in `_lower_process`, and `kpn_chan_create` in `_lower_region`. What a runtime
function takes and returns is in the table below and in
`runtime/include/kpn_runtime.h`.
Check: `xdsl-dfg build examples/arithmetic/arith.mlir`, then run `./arith` in
`examples/arithmetic`; `output.bin` must stay as it is.

TODO (Task 3): make the attribute `dfg.observe` instrument the program. It may
sit on a `dfg.region`, a `dfg.process` or a `dfg.instantiate`, and every
instance it covers is recorded: registered under a name with `kpn_spawn_named`
instead of `kpn_spawn`, and each of its firings bracketed by `kpn_fire_begin`
and `kpn_fire_end`. The places are marked `TODO (Task 3.x)`, here and in
`runtime/src/kpn_runtime.cpp`; until Task 3.1 is done the attribute is ignored.
Check: `./arith` also prints one line per node, with how often it fired and
how long it was busy.
"""

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin, llvm
from xdsl.dialects.builtin import (
    AnyFloat,
    ContainerType,
    DenseArrayBase,
    FileLineColLoc,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    ShapedType,
    StringAttr,
    i8,
    i32,
    i64,
)
from xdsl.ir import Attribute, Block, BlockArgument, Operation, Region, SSAValue
from xdsl.passes import ModulePass
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.traits import SymbolTable

from xdsl_dfg.dialects.dfg.ops import (
    ChannelOp,
    InstantiateOp,
    LoopOp,
    ProcessOp,
    PullOp,
    PushOp,
    RegionOp,
)
from xdsl_dfg.dialects.dfg.types import InputType, OutputType

PTR = llvm.LLVMPointerType()
VOID = llvm.LLVMVoidType()
KPN_OK = 0
DEFAULT_CHANNEL_DEPTH = 4
RUNTIME: dict[str, tuple[tuple[Attribute, ...], Attribute]] = {
    "kpn_chan_create": ((i64,), PTR),
    "kpn_pull": ((PTR, PTR), i32),
    "kpn_push": ((PTR, PTR), VOID),
    "kpn_close": ((PTR,), VOID),
    "kpn_token_alloc": ((i64,), PTR),
    "kpn_token_free": ((PTR,), VOID),
    "kpn_spawn": ((PTR, PTR), VOID),
    "kpn_run": ((i32,), VOID),
}
OBSERVE = "dfg.observe"


def _body_name(process: ProcessOp) -> str:
    return f"{process.sym_name.data}_body"


def _entry_name(region: RegionOp) -> str:
    return f"{region.sym_name.data}_main"


def _const(value: int, type_: IntegerType) -> llvm.ConstantOp:
    return llvm.ConstantOp(IntegerAttr(value, type_), type_)


def _port_element(port: BlockArgument) -> Attribute:
    port_type = port.type
    assert isinstance(port_type, InputType | OutputType)
    return port_type.element_type


def _element_bytes(attr: Attribute) -> int:
    assert isinstance(attr, IntegerType | AnyFloat), "a token must be numeric"
    return attr.bitwidth // 8


def _token_bytes(port: BlockArgument) -> int:
    """How many bytes one token on this port occupies."""
    element = _port_element(port)
    if not isinstance(element, ShapedType):
        return _element_bytes(element)
    assert isinstance(element, ContainerType), "shaped data must say of what"
    return element.element_count() * _element_bytes(element.get_element_type())


def _slot_of(container: SSAValue, index: int, into: Block) -> SSAValue:
    """The address of `container[index]`, an array of pointers."""
    if index == 0:
        return container
    gep = llvm.GEPOp(container, [index], PTR)
    into.add_op(gep)
    return gep.result


def _string(name: str, text: str) -> llvm.GlobalOp:
    terminated = text + "\0"
    return llvm.GlobalOp(
        llvm.LLVMArrayType(len(terminated), i8),
        name,
        llvm.LinkageAttr("internal"),
        constant=True,
        value=StringAttr(terminated),
    )


def _recorded(instance: InstantiateOp) -> bool:
    """An instance is recorded if it, its process or its region asks."""
    # TODO (Task 3.1): return whether `OBSERVE` is among the attributes of the
    # instance, of the process it instantiates, or of the region it sits in.
    # `SymbolTable.lookup_symbol` finds the process, `parent_op` the region.
    return False


def _label(instance: InstantiateOp) -> str:
    callee = instance.callee.string_value()
    if not isinstance(instance.location, FileLineColLoc):
        return callee
    return f"{callee} at line {instance.location.line.data}"


def _declare_runtime(module: ModuleOp, observed: bool) -> None:
    """Declare whatever of the C ABI this module does not already declare."""
    declared = {
        op.sym_name.data for op in module.body.block.ops if isinstance(op, llvm.FuncOp)
    }
    wanted = dict(RUNTIME)
    if observed:
        # TODO (Task 3.2): also declare what observing calls: `kpn_spawn_named`,
        # `kpn_fire_begin` and `kpn_fire_end`. Write their signatures down the
        # way `RUNTIME` does, from `runtime/include/kpn_runtime.h`, and add
        # them to `wanted`.
        raise NotImplementedError("Task 3.2: the observing functions are not declared")
    missing = [
        llvm.FuncOp(
            name,
            llvm.LLVMFunctionType(list(inputs), output),
            linkage=llvm.LinkageAttr("external"),
        )
        for name, (inputs, output) in wanted.items()
        if name not in declared
    ]
    if missing:
        Rewriter.insert_op(missing, InsertPoint.at_start(module.body.block))


def _lower_process(process: ProcessOp, observed: bool) -> llvm.FuncOp:
    """A process becomes a function over its context pointer.
    The loop is converted three blocks: pull and test, work,
    and the close that end of stream falls through to.
    """
    loop = next(op for op in process.body.block.ops if isinstance(op, LoopOp))
    ports = process.body.block.args
    input_count = len(process.function_type.inputs)

    entry = Block(arg_types=[PTR])
    guard = Block()
    work = Block()
    done = Block()
    ctx = entry.args[0]

    # Unpack the context, one handle per port, inputs before outputs.
    handles: list[SSAValue] = []
    for index in range(len(ports)):
        load = llvm.LoadOp(_slot_of(ctx, index, entry), PTR)
        entry.add_op(load)
        handles.append(load.results[0])
    inputs, outputs = handles[:input_count], handles[input_count:]

    # One slot per input port, reused every iteration: kpn_pull writes the
    # token pointer through it.
    one = _const(1, i64)
    ok_code = _const(KPN_OK, i32)
    entry.add_ops([one, ok_code])
    slots: list[SSAValue] = []
    for _ in inputs:
        alloca = llvm.AllocaOp(one, PTR)
        entry.add_op(alloca)
        slots.append(alloca.results[0])
    entry.add_op(llvm.BrOp(guard))

    # The guard: every input must still be delivering for the body to run.
    equal = IntegerAttr(llvm.ICmpPredicateFlag.EQ.to_int(), i64)
    alive: SSAValue | None = None
    for channel, slot in zip(inputs, slots):
        pull = llvm.CallOp("kpn_pull", channel, slot, return_type=i32)
        test = llvm.ICmpOp(pull.results[0], ok_code.results[0], equal)
        guard.add_ops([pull, test])
        if alive is None:
            alive = test.results[0]
        else:
            both = llvm.AndOp(alive, test.results[0])
            guard.add_op(both)
            alive = both.results[0]
    assert alive is not None, "a process with no input port never terminates"
    guard.add_op(llvm.CondBrOp(alive, work, [], done, []))

    # The body, with its pulls and pushes replaced in place. What the token
    # pointer means depends on what the port carries: shaped data *is* the
    # buffer, so the body reads it through a cast, while a scalar sits behind
    # the pointer and has to be loaded out of it.
    if observed:
        # TODO (Task 3.3): open the firing with `kpn_fire_begin`. Add the call
        # to `work`.
        raise NotImplementedError("Task 3.3: 'kpn_fire_begin' is not called")

    raw_token: dict[SSAValue, SSAValue] = {}
    pulled_by_port: dict[SSAValue, SSAValue] = {}
    for port, slot in zip(ports[:input_count], slots):
        element = _port_element(port)
        token = llvm.LoadOp(slot, PTR)
        work.add_op(token)
        if isinstance(element, ShapedType):
            read = builtin.UnrealizedConversionCastOp.get([token.results[0]], [element])
        else:
            read = llvm.LoadOp(token.results[0], element)
        work.add_op(read)
        raw_token[port] = token.results[0]
        pulled_by_port[port] = read.results[0]

    port_index: dict[SSAValue, int] = {port: index for index, port in enumerate(ports)}
    pushed: set[SSAValue] = set()

    for op in tuple(loop.body.block.ops):
        op.detach()
        if isinstance(op, PullOp):
            op.token.replace_all_uses_with(pulled_by_port[op.read_port])
            op.erase()
        elif isinstance(op, PushOp):
            channel = handles[port_index[op.write_port]]
            if isinstance(op.token.type, ShapedType):
                # The buffer already holds the data and becomes the token.
                pushed.add(op.token)
                sent = builtin.UnrealizedConversionCastOp.get([op.token], [PTR])
                work.add_op(sent)
                token = sent.results[0]
            else:
                # A scalar has no buffer of its own, so each push makes one.
                size = _const(_element_bytes(op.token.type), i64)
                fresh = llvm.CallOp("kpn_token_alloc", size, return_type=PTR)
                work.add_ops([size, fresh, llvm.StoreOp(op.token, fresh.results[0])])
                token = fresh.results[0]
            # TODO (Task 2.1): push `token` into `channel` with `kpn_push`. Add
            # the call to `work`.
            raise NotImplementedError("Task 2.1: 'kpn_push' is not called")
            op.erase()
        else:
            work.add_op(op)

    # Whatever was pulled and not passed on ends its liveness here. A scalar
    # never is: what a push sent onward was a token of its own.
    for port, view in pulled_by_port.items():
        if view not in pushed:
            work.add_op(llvm.CallOp("kpn_token_free", raw_token[port]))
    if observed:
        # TODO (Task 3.3): close the firing with `kpn_fire_end`. Add the call
        # to `work`.
        raise NotImplementedError("Task 3.3: 'kpn_fire_end' is not called")
    work.add_op(llvm.BrOp(guard))

    # End of stream travels forward, and only forward.
    for channel in outputs:
        # TODO (Task 2.2): close `channel` with `kpn_close`. Add the call to
        # `done`.
        raise NotImplementedError("Task 2.2: 'kpn_close' is not called")
    done.add_op(llvm.ReturnOp())

    return llvm.FuncOp(
        _body_name(process),
        llvm.LLVMFunctionType([PTR], VOID),
        linkage=llvm.LinkageAttr("internal"),
        body=Region([entry, guard, work, done]),
    )


def _lower_region(region: RegionOp, names: list[llvm.GlobalOp]) -> llvm.FuncOp:
    """A region becomes the entry point that wires the graph up and runs it.
    Its own ports belong to the caller, so they arrive as arguments; only the
    channels between the processes are created here. A recorded instance is
    spawned under a name, whose string is appended to `names`.
    """
    ports = region.body.block.args
    entry = Block(arg_types=[PTR] * len(ports))
    handles: dict[SSAValue, SSAValue] = dict(zip(ports, entry.args))

    for op in tuple(region.body.block.ops):
        if isinstance(op, ChannelOp):
            depth = (
                DEFAULT_CHANNEL_DEPTH
                if op.buffer_size is None
                else op.buffer_size.value.data
            )
            size = _const(depth, i64)
            create = llvm.CallOp("kpn_chan_create", size, return_type=PTR)
            entry.add_ops([size, create])
            # Both ends of a channel are the one handle.
            handles[op.in_port] = create.results[0]
            handles[op.out_port] = create.results[0]
        elif isinstance(op, InstantiateOp):
            operands = [*op.inputs, *op.outputs]
            count = _const(len(operands), i64)
            context = llvm.AllocaOp(count, PTR)
            entry.add_ops([count, context])
            for index, operand in enumerate(operands):
                entry.add_op(
                    llvm.StoreOp(
                        handles[operand],
                        _slot_of(context.results[0], index, entry),
                    )
                )
            callee = op.callee.string_value()
            body = llvm.AddressOfOp(f"{callee}_body", PTR)
            entry.add_op(body)
            if not _recorded(op):
                # TODO (Task 2.3): register the process with `kpn_spawn`: its
                # function `body` and its `context`. Add the call to `entry`.
                raise NotImplementedError("Task 2.3: 'kpn_spawn' is not called")
            else:
                # TODO (Task 3.4): register a recorded instance under a name,
                # with `kpn_spawn_named`.
                #   - The name is a string constant: make one with `_string`,
                #     called `kpn_node_<n>` for the n-th one, holding
                #     `_label(op)`, and append it to `names`.
                #   - Take its address the way `body` above is taken.
                #   - `kpn_spawn_named` takes the name after the other two.
                raise NotImplementedError("Task 3.4: 'kpn_spawn_named' is not called")

    # Zero asks the runtime to choose, which is where both halves of the answer
    # are: it counts the spawned processes for itself, and only it knows how
    # many cores are underneath them.
    workers = _const(0, i32)
    # TODO (Task 2.4): run the graph with `kpn_run` on `workers` threads. Add
    # `workers` and the call to `entry`.
    raise NotImplementedError("Task 2.4: 'kpn_run' is not called")
    entry.add_op(llvm.ReturnOp())

    # The graph's own ports become indistinguishable pointers, so their shapes
    # are written down before they are lost. A later pass generating a host --
    # one that reads a file into the graph and writes the results out -- reads
    # its channel count, their direction and their token size from here.
    input_count = len(region.function_type.inputs)
    return llvm.FuncOp(
        _entry_name(region),
        llvm.LLVMFunctionType([PTR] * len(ports), VOID),
        linkage=llvm.LinkageAttr("external"),
        body=Region([entry]),
        extra_attrs={
            "dfg.input_token_bytes": DenseArrayBase.from_list(
                i64, [_token_bytes(port) for port in ports[:input_count]]
            ),
            "dfg.output_token_bytes": DenseArrayBase.from_list(
                i64, [_token_bytes(port) for port in ports[input_count:]]
            ),
        },
    )


@dataclass(frozen=True)
class ConvertDFGToLLVMPass(ModulePass):
    name = "convert-dfg-to-llvm"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        observed = {
            node.callee.string_value()
            for node in op.walk()
            if isinstance(node, InstantiateOp) and _recorded(node)
        }
        _declare_runtime(op, bool(observed))

        names: list[llvm.GlobalOp] = []
        lowered: list[tuple[Operation, Operation]] = []
        for node in tuple(op.body.block.ops):
            if isinstance(node, ProcessOp):
                lowered.append(
                    (node, _lower_process(node, node.sym_name.data in observed))
                )
            elif isinstance(node, RegionOp):
                lowered.append((node, _lower_region(node, names)))

        for node, replacement in lowered:
            Rewriter.replace_op(node, replacement)
        if names:
            Rewriter.insert_op(names, InsertPoint.at_start(op.body.block))
