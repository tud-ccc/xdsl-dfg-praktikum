"""
Translate the dfg graphs of a module to Graphviz dot.
Every `dfg.region` nobody instantiates becomes a digraph: a process instance is
a box, a channel an edge, and an instantiated region a nested cluster reached
through its ports.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from xdsl.dialects.builtin import ModuleOp
from xdsl.ir import SSAValue

from xdsl_dfg.dialects.dfg.ops import ChannelOp, InstantiateOp, RegionOp
from xdsl_dfg.dialects.dfg.types import OutputType

__all__ = ["translate_dfg_to_dot"]

INDENT = "  "
_PLAIN_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _ident(text: str) -> str:
    return text if _PLAIN_ID.fullmatch(text) else _quote(text)


def _indent(lines: Sequence[str]) -> list[str]:
    return [INDENT + line for line in lines]


class _DotEmitter:
    def __init__(self, regions: dict[str, RegionOp]):
        self.regions = regions
        self.taken: set[str] = set()

    def _fresh(self, stem: str) -> str:
        """`stem` under the lowest number nothing else in the digraph has."""
        number = 0
        while (name := f"{stem}_{number}") in self.taken:
            number += 1
        self.taken.add(name)
        return name

    def cluster(
        self, region: RegionOp, stack: tuple[str, ...] = ()
    ) -> tuple[list[str], list[str]]:
        """The cluster of one instance of `region`, and the nodes standing for
        its ports, inputs first."""
        name = region.node_name
        if name in stack:
            raise ValueError(f"@{name} instantiates itself")
        graph = self._fresh(name)
        ins = [_ident(self._fresh(f"{graph}_in")) for _ in region.input_ports]
        outs = [_ident(self._fresh(f"{graph}_out")) for _ in region.output_ports]

        body = [f"label={_quote(name)};"]
        for rank, side, ports in (("source", "in", ins), ("sink", "out", outs)):
            body += [
                f'{port} [label="{side}_{index}", shape=ellipse];'
                for index, port in enumerate(ports)
            ]
            if ports:
                members = " ".join(f"{port};" for port in ports)
                body.append(f"{{rank={rank}; {members}}}")

        def node(label: str, shape: str) -> str:
            ident = _ident(self._fresh(f"{graph}_{label}"))
            body.append(f"{ident} [label={_quote(label)}, shape={shape}];")
            return ident

        subgraphs: list[str] = []
        channels: list[ChannelOp] = []
        readers: dict[SSAValue, list[str]] = {}
        writers: dict[SSAValue, list[str]] = {}
        for op in region.body.block.ops:
            if isinstance(op, ChannelOp):
                channels.append(op)
                continue
            if not isinstance(op, InstantiateOp):
                continue
            callee = op.callee.string_value()
            if callee in self.regions:
                lines, ends = self.cluster(self.regions[callee], (*stack, name))
                subgraphs += lines
            else:
                ends = [node(callee, "box")] * len(op.operands)
            for value, end in zip(op.operands, ends):
                side = readers if isinstance(value.type, OutputType) else writers
                side.setdefault(value, []).append(end)

        edges: list[str] = []

        def connect(sources: Sequence[str], targets: Sequence[str]) -> None:
            edges.extend(f"{s} -> {t};" for s in sources for t in targets)

        for channel in channels:
            connect(writers.get(channel.in_port, ()), readers.get(channel.out_port, ()))
        for port, value in zip(ins, region.input_ports):
            connect((port,), readers.get(value, ()))
        for port, value in zip(outs, region.output_ports):
            connect(writers.get(value, ()), (port,))

        lines = [
            f"subgraph {_ident(f'cluster_{graph}')} {{",
            *_indent([*body, *subgraphs, *edges]),
            "}",
        ]
        return lines, ins + outs


def translate_dfg_to_dot(module: ModuleOp) -> str:
    regions = {
        op.node_name: op for op in module.body.block.ops if isinstance(op, RegionOp)
    }
    instantiated = {
        op.callee.string_value()
        for op in module.walk()
        if isinstance(op, InstantiateOp)
    }
    roots = [region for name, region in regions.items() if name not in instantiated]
    if not roots:
        raise ValueError("the module holds no top-level 'dfg.region' to draw")

    lines: list[str] = []
    for index, root in enumerate(roots):
        cluster, _ = _DotEmitter(regions).cluster(root)
        lines += [
            f"digraph G_{index} {{",
            INDENT + "rankdir=LR;",
            *_indent(cluster),
            "}",
        ]
    return "\n".join(lines) + "\n"
