from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from xdsl.dialects.builtin import (
    FileLineColLoc,
    FlatSymbolRefAttrConstr,
    FunctionType,
    IntAttr,
    IntegerAttr,
    ModuleOp,
    StringAttr,
    SymbolNameConstraint,
    SymbolRefAttr,
    i32,
)
from xdsl.ir import (
    Attribute,
    Block,
    BlockArgument,
    Region,
    SSAValue,
    TypeAttribute,
)
from xdsl.irdl import (
    AttrSizedOperandSegments,
    IRDLOperation,
    irdl_op_definition,
    operand_def,
    opt_prop_def,
    prop_def,
    region_def,
    result_def,
    traits_def,
    var_operand_def,
)
from xdsl.parser import Parser, UnresolvedOperand
from xdsl.pattern_rewriter import (
    PatternRewriter,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.printer import Printer
from xdsl.traits import (
    HasCanonicalizationPatternsTrait,
    HasParent,
    IsolatedFromAbove,
    NoTerminator,
    SymbolOpInterface,
    SymbolTable,
)
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.lexer import Span

from .types import InputType, OutputType, _DFGType


class _DFGNodeOp(IRDLOperation):

    @property
    def _port_values(self) -> Sequence[SSAValue]:
        raise NotImplementedError(
            f"'{self.name}' does not say where its port values live"
        )

    @property
    def node_name(self) -> str:
        return self.sym_name.data  # pyright: ignore

    @property
    def num_input_ports(self) -> int:
        return len(self.function_type.inputs)  # pyright: ignore

    @property
    def num_output_ports(self) -> int:
        return len(self.function_type.outputs)  # pyright: ignore

    @property
    def input_ports(self) -> tuple[SSAValue, ...]:
        return tuple(self._port_values[: self.num_input_ports])

    @property
    def output_ports(self) -> tuple[SSAValue, ...]:
        return tuple(
            self._port_values[
                self.num_input_ports : self.num_input_ports + self.num_output_ports
            ]
        )

    def get_input_port(self, index: int) -> SSAValue:
        return self._port_values[index]

    def get_output_port(self, index: int) -> SSAValue:
        return self._port_values[self.num_input_ports + index]

    @staticmethod
    def _as_port_type(t: Attribute, port_type: type[_DFGType]) -> Attribute:
        if isinstance(t, _DFGType):
            return t
        return port_type(t)

    @staticmethod
    def _as_bare_type(t: Attribute) -> Attribute:
        return t.get_element_type() if isinstance(t, _DFGType) else t

    @classmethod
    def _as_port(
        cls, arg: Parser.Argument, port_type: type[_DFGType]
    ) -> Parser.Argument:
        return Parser.Argument(
            arg.name, cls._as_port_type(arg.type, port_type), arg.location
        )

    def _verify_node_ports(self, op_name: str) -> None:
        for t in self.function_type.inputs:  # pyright: ignore
            if not isinstance(t, OutputType):
                raise VerifyException(
                    f"'{op_name}' inputs must be of '!dfg.output' type, but got {t}"
                )
        for t in self.function_type.outputs:  # pyright: ignore
            if not isinstance(t, InputType):
                raise VerifyException(
                    f"'{op_name}' outputs must be of '!dfg.input' type, but got {t}"
                )
        if not self.regions:
            return
        block = self.regions[0].blocks.first
        if block is None:
            return
        expected = (
            *self.function_type.inputs,  # pyright: ignore
            *self.function_type.outputs,  # pyright: ignore
        )
        if tuple(block.arg_types) != expected:
            raise VerifyException(
                f"'{op_name}' entry block argument types must match the function type"
            )


class ProcessCanonicalizationPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        # Resolved when the pass runs, so the patterns may be defined further down.
        return (RemoveUninstantiatedProcess(),)


@irdl_op_definition
class ProcessOp(_DFGNodeOp):
    name = "dfg.process"
    traits = traits_def(
        IsolatedFromAbove(),
        HasParent(ModuleOp),
        NoTerminator(),
        ProcessCanonicalizationPatterns(),
        SymbolOpInterface(),
    )

    sym_name = prop_def(SymbolNameConstraint())
    function_type = prop_def(FunctionType)
    body = region_def()

    def __init__(
        self,
        sym_name: str | StringAttr,
        function_type: FunctionType,
        region: Region,
    ):
        if isinstance(sym_name, str):
            sym_name = StringAttr(sym_name)
        if region is None:
            region = Region(
                Block(arg_types=(*function_type.inputs, *function_type.outputs))
            )
        super().__init__(
            properties={
                "sym_name": sym_name,
                "function_type": function_type,
            },
            regions=[region],
        )

    @property
    def _port_values(self) -> Sequence[SSAValue]:
        return self.body.block.args

    @classmethod
    def parse(cls, parser: Parser) -> ProcessOp:
        sym_name = parser.parse_symbol_name()

        input_args: list[Parser.Argument] = []
        if parser.parse_optional_keyword("inputs") is not None:
            input_args = [
                cls._as_port(arg, OutputType)
                for arg in parser.parse_comma_separated_list(
                    Parser.Delimiter.PAREN, parser.parse_argument
                )
            ]

        output_args: list[Parser.Argument] = []
        if parser.parse_optional_keyword("outputs") is not None:
            output_args = [
                cls._as_port(arg, InputType)
                for arg in parser.parse_comma_separated_list(
                    Parser.Delimiter.PAREN, parser.parse_argument
                )
            ]

        function_type = FunctionType.from_lists(
            [arg.type for arg in input_args], [arg.type for arg in output_args]
        )
        extra_attrs = parser.parse_optional_attr_dict_with_keyword(
            reserved_attr_names=("sym_name", "function_type")
        )
        region = parser.parse_optional_region([*input_args, *output_args])

        op = cls(
            sym_name,
            function_type,
            region=region if region is not None else Region(),
        )
        if extra_attrs is not None:
            op.attributes |= extra_attrs.data
        return op

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_symbol_name(self.sym_name.data)

        block = self.body.blocks.first

        def print_port(arg: BlockArgument) -> None:
            printer.print_block_argument(arg, print_type=False)
            printer.print_string(": ")
            printer.print_attribute(self._as_bare_type(arg.type))

        def print_ports(keyword: str, count: int, offset: int) -> None:
            if not count or block is None:
                return
            printer.print_string(f" {keyword}(")
            printer.print_list(block.args[offset : offset + count], print_port)
            printer.print_string(")")

        num_inputs = len(self.function_type.inputs)
        print_ports("inputs", num_inputs, 0)
        print_ports("outputs", len(self.function_type.outputs), num_inputs)

        printer.print_op_attributes(self.attributes, print_keyword=True)
        printer.print_string(" ")
        printer.print_region(
            self.body, print_entry_block_args=False, print_empty_block=False
        )

    def verify_(self) -> None:
        self._verify_node_ports("dfg.process")
        block = self.body.blocks.first
        if block is None or not block.ops:
            raise VerifyException("'dfg.process' body must be non-empty")
        loops = sum(isinstance(op, LoopOp) for op in block.ops)
        if loops > 1:
            raise VerifyException(
                f"'dfg.process' body must hold at most one 'dfg.loop', but has {loops}"
            )


class RemoveUninstantiatedProcess(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ProcessOp, rewriter: PatternRewriter, /) -> None:
        module = op.parent_op()
        if module is None:
            return
        name = op.sym_name.data
        for other in module.walk():
            if (
                isinstance(other, InstantiateOp)
                and other.callee.root_reference.data == name
            ):
                return
        rewriter.erase_op(op)


@irdl_op_definition
class RegionOp(_DFGNodeOp):
    """
    A dataflow graph: the channels, and the processes instantiated on them.
    Like a process, it is a module-level symbol with ports.

    TODO (Task 1): complete this operation, with `ProcessOp` above as the
    reference. `parse` and `print` are given; they show which fields and which
    builder the rest of the code expects.
    Check: `xdsl-dfg build examples/arithmetic/arith.mlir --emit ir` prints the
    module back.
    """

    name = "dfg.region"

    # TODO (Task 1.1): declare the traits. A region
    #   - cannot use the values defined outside of it,
    #   - sits directly in the module,
    #   - needs no terminator at the end of its body,
    #   - is a symbol, known by its name.
    # Unlike a process, it has no canonicalization patterns.
    traits = traits_def()

    # TODO (Task 1.2): declare the properties `sym_name` and `function_type`,
    # and the region `body`.

    def __init__(
        self,
        sym_name: str | StringAttr,
        function_type: FunctionType,
        region: Region | None = None,
    ):
        # TODO (Task 1.3): build the operation.
        #   - `sym_name` may come as a `str`; store it as a `StringAttr`.
        #   - Without a `region`, create one whose entry block takes one
        #     argument per port, the inputs first.
        raise NotImplementedError("Task 1.3: 'dfg.region' cannot be built yet")

    @property
    def _port_values(self) -> Sequence[SSAValue]:
        # TODO (Task 1.4): return the SSA values of the ports, the inputs first.
        # `_DFGNodeOp` derives `input_ports` and `output_ports` from them.
        raise NotImplementedError("Task 1.4: 'dfg.region' has no port values yet")

    @classmethod
    def parse(cls, parser: Parser) -> RegionOp:
        sym_name = parser.parse_symbol_name()

        input_args: list[Parser.Argument] = []
        if parser.parse_optional_keyword("inputs") is not None:
            input_args = [
                cls._as_port(arg, OutputType)
                for arg in parser.parse_comma_separated_list(
                    Parser.Delimiter.PAREN, parser.parse_argument
                )
            ]

        output_args: list[Parser.Argument] = []
        if parser.parse_optional_keyword("outputs") is not None:
            output_args = [
                cls._as_port(arg, InputType)
                for arg in parser.parse_comma_separated_list(
                    Parser.Delimiter.PAREN, parser.parse_argument
                )
            ]

        function_type = FunctionType.from_lists(
            [arg.type for arg in input_args], [arg.type for arg in output_args]
        )
        extra_attrs = parser.parse_optional_attr_dict_with_keyword(
            reserved_attr_names=("sym_name", "function_type")
        )
        region = parser.parse_optional_region([*input_args, *output_args])

        op = cls(
            sym_name,
            function_type,
            region=region if region is not None else Region(),
        )
        if extra_attrs is not None:
            op.attributes |= extra_attrs.data
        return op

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_symbol_name(self.sym_name.data)

        block = self.body.blocks.first

        def print_port(arg: BlockArgument) -> None:
            printer.print_block_argument(arg, print_type=False)
            printer.print_string(": ")
            printer.print_attribute(self._as_bare_type(arg.type))

        def print_ports(keyword: str, count: int, offset: int) -> None:
            if not count or block is None:
                return
            printer.print_string(f" {keyword}(")
            printer.print_list(block.args[offset : offset + count], print_port)
            printer.print_string(")")

        num_inputs = len(self.function_type.inputs)
        print_ports("inputs", num_inputs, 0)
        print_ports("outputs", len(self.function_type.outputs), num_inputs)

        printer.print_op_attributes(self.attributes, print_keyword=True)
        printer.print_string(" ")
        printer.print_region(
            self.body, print_entry_block_args=False, print_empty_block=False
        )

    def verify_(self) -> None:
        # TODO (Task 1.5): verify the operation.
        #   - Check the ports with `_verify_node_ports`.
        #   - Reject an empty body with a `VerifyException`.
        # A region holds no `dfg.loop`, so there is nothing to count here.
        raise NotImplementedError("Task 1.5: 'dfg.region' is not verified yet")


@irdl_op_definition
class LoopOp(IRDLOperation):
    name = "dfg.loop"
    traits = traits_def(
        HasParent(ProcessOp),
        NoTerminator(),
    )

    inputs = var_operand_def(OutputType)
    outputs = var_operand_def(InputType)
    body = region_def()

    irdl_options = (AttrSizedOperandSegments(as_property=True),)

    def __init__(
        self,
        inputs: Sequence[SSAValue],
        outputs: Sequence[SSAValue],
        region: Region | None = None,
    ):
        if region is None:
            region = Region(Block())
        super().__init__(
            operands=[inputs, outputs],
            regions=[region],
        )

    @classmethod
    def parse(cls, parser: Parser) -> LoopOp:
        inputs: list[SSAValue] = []
        if parser.parse_optional_keyword("inputs") is not None:
            inputs = parser.parse_comma_separated_list(
                Parser.Delimiter.PAREN, parser.parse_operand
            )

        outputs: list[SSAValue] = []
        if parser.parse_optional_keyword("outputs") is not None:
            outputs = parser.parse_comma_separated_list(
                Parser.Delimiter.PAREN, parser.parse_operand
            )

        extra_attrs = parser.parse_optional_attr_dict_with_keyword()
        region = parser.parse_region()

        op = cls(inputs, outputs, region)
        if extra_attrs is not None:
            op.attributes |= extra_attrs.data
        return op

    def print(self, printer: Printer) -> None:
        for keyword, operands in (("inputs", self.inputs), ("outputs", self.outputs)):
            printer.print_string(f" {keyword}(")
            printer.print_list(operands, printer.print_operand)
            printer.print_string(")")

        printer.print_op_attributes(self.attributes, print_keyword=True)
        printer.print_string(" ")
        printer.print_region(self.body)


@irdl_op_definition
class PullOp(IRDLOperation):
    name = "dfg.pull"
    traits = traits_def(
        HasParent(LoopOp, ProcessOp),
    )

    read_port = operand_def(OutputType)
    token = result_def()

    def __init__(self, read_port: SSAValue):
        read_port = SSAValue.get(read_port)
        super().__init__(
            operands=[read_port],
            result_types=[cast(OutputType, read_port.type).element_type],
        )

    @classmethod
    def parse(cls, parser: Parser) -> PullOp:
        unresolved_port = parser.parse_unresolved_operand()
        extra_attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")

        pos = parser.pos
        port_type = _DFGNodeOp._as_port_type(parser.parse_type(), OutputType)
        (read_port,) = parser.resolve_operands([unresolved_port], [port_type], pos)

        op = cls(read_port)
        op.attributes |= extra_attrs
        return op

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_operand(self.read_port)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(_DFGNodeOp._as_bare_type(self.read_port.type))


@irdl_op_definition
class PushOp(IRDLOperation):
    name = "dfg.push"
    traits = traits_def(
        HasParent(LoopOp, ProcessOp),
    )

    token = operand_def()
    write_port = operand_def(InputType)

    def __init__(self, token: SSAValue, write_port: SSAValue):
        super().__init__(operands=[SSAValue.get(token), SSAValue.get(write_port)])

    @classmethod
    def parse(cls, parser: Parser) -> PushOp:
        unresolved_token = parser.parse_unresolved_operand()
        parser.parse_keyword("to")
        unresolved_port = parser.parse_unresolved_operand()
        extra_attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")

        pos = parser.pos
        element_type = _DFGNodeOp._as_bare_type(parser.parse_type())
        token, write_port = parser.resolve_operands(
            [unresolved_token, unresolved_port],
            [element_type, _DFGNodeOp._as_port_type(element_type, InputType)],
            pos,
        )

        op = cls(token, write_port)
        op.attributes |= extra_attrs
        return op

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_operand(self.token)
        printer.print_string(" to ")
        printer.print_operand(self.write_port)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(_DFGNodeOp._as_bare_type(self.write_port.type))

    def verify_(self) -> None:
        element_type = cast(InputType, self.write_port.type).element_type
        if self.token.type != element_type:
            raise VerifyException(
                f"'dfg.push' pushes a {self.token.type} into a port carrying "
                f"{element_type}"
            )


class ChannelCanonicalizationPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        return (RemoveUnusedChannel(),)


@irdl_op_definition
class ChannelOp(IRDLOperation):
    name = "dfg.channel"
    traits = traits_def(
        ChannelCanonicalizationPatterns(),
        HasParent(RegionOp),
    )

    buffer_size = opt_prop_def(IntegerAttr.constr(type=i32))
    in_port = result_def(InputType)
    out_port = result_def(OutputType)

    def __init__(
        self,
        element_type: TypeAttribute,
        buffer_size: int | IntegerAttr | None = None,
    ):
        if isinstance(buffer_size, int):
            buffer_size = IntegerAttr(buffer_size, i32)
        super().__init__(
            properties={"buffer_size": buffer_size},
            result_types=[InputType(element_type), OutputType(element_type)],
        )

    @property
    def element_type(self) -> Attribute:
        return cast(InputType, self.in_port.type).element_type

    @classmethod
    def parse(cls, parser: Parser) -> ChannelOp:
        buffer_size = None
        parser.parse_punctuation("(")
        if parser.parse_optional_punctuation(")") is None:
            buffer_size = parser.parse_integer(
                allow_boolean=False, allow_negative=False
            )
            parser.parse_punctuation(")")

        extra_attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        element_type = _DFGNodeOp._as_bare_type(parser.parse_type())

        op = cls(cast(TypeAttribute, element_type), buffer_size)
        op.attributes |= extra_attrs
        return op

    def print(self, printer: Printer) -> None:
        printer.print_string("(")
        if self.buffer_size is not None:
            printer.print_string(str(self.buffer_size.value.data))
        printer.print_string(")")
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.element_type)


class RemoveUnusedChannel(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ChannelOp, rewriter: PatternRewriter, /) -> None:
        if op.in_port.uses or op.out_port.uses:
            return
        rewriter.erase_op(op)


@irdl_op_definition
class InstantiateOp(_DFGNodeOp):
    name = "dfg.instantiate"
    traits = traits_def(
        HasParent(RegionOp),
    )

    callee = prop_def(FlatSymbolRefAttrConstr)
    inputs = var_operand_def(OutputType)
    outputs = var_operand_def(InputType)

    irdl_options = (AttrSizedOperandSegments(as_property=True),)

    def __init__(
        self,
        callee: str | StringAttr | SymbolRefAttr,
        inputs: Sequence[SSAValue],
        outputs: Sequence[SSAValue],
    ):
        if not isinstance(callee, SymbolRefAttr):
            callee = SymbolRefAttr(callee)
        super().__init__(
            properties={"callee": callee},
            operands=[inputs, outputs],
        )

    @property
    def function_type(self) -> FunctionType:
        return FunctionType.from_lists(
            [v.type for v in self.inputs], [v.type for v in self.outputs]
        )

    @property
    def _port_values(self) -> Sequence[SSAValue]:
        return (*self.inputs, *self.outputs)

    @classmethod
    def parse(cls, parser: Parser) -> InstantiateOp:
        where = Span(parser.pos, parser.pos, parser.lexer.input).get_location()
        callee = parser.parse_symbol_name()

        input_operands: list[UnresolvedOperand] = []
        if parser.parse_optional_keyword("inputs") is not None:
            input_operands = parser.parse_comma_separated_list(
                Parser.Delimiter.PAREN, parser.parse_unresolved_operand
            )

        output_operands: list[UnresolvedOperand] = []
        if parser.parse_optional_keyword("outputs") is not None:
            output_operands = parser.parse_comma_separated_list(
                Parser.Delimiter.PAREN, parser.parse_unresolved_operand
            )

        extra_attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        pos = parser.pos
        function_type = parser.parse_function_type()

        op = cls(
            callee,
            parser.resolve_operands(
                input_operands,
                [cls._as_port_type(t, OutputType) for t in function_type.inputs],
                pos,
            ),
            parser.resolve_operands(
                output_operands,
                [cls._as_port_type(t, InputType) for t in function_type.outputs],
                pos,
            ),
        )
        op.attributes |= extra_attrs
        op.location = FileLineColLoc(
            StringAttr(where.file), IntAttr(where.line), IntAttr(where.col)
        )
        return op

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_attribute(self.callee)

        for keyword, operands in (("inputs", self.inputs), ("outputs", self.outputs)):
            printer.print_string(f" {keyword}(")
            printer.print_list(operands, printer.print_operand)
            printer.print_string(")")

        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_function_type(
            [self._as_bare_type(v.type) for v in self.inputs],
            [self._as_bare_type(v.type) for v in self.outputs],
        )

    def verify_(self) -> None:
        self._verify_node_ports("dfg.instantiate")

        callee = SymbolTable.lookup_symbol(self, self.callee)
        if callee is None:
            raise VerifyException(f"'{self.callee}' could not be found in symbol table")
        if not isinstance(callee, ProcessOp | RegionOp):
            raise VerifyException(
                f"'{self.callee}' does not reference a 'dfg.process' or 'dfg.region'"
            )
        if callee.function_type != self.function_type:  # pyright: ignore
            raise VerifyException(
                f"'{self.callee}' has signature {callee.function_type}, but is "
                f"instantiated with {self.function_type}"
            )
