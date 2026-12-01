"""Part 2 — DFG."""

from xdsl.ir import Dialect

from .ops import (
    ChannelOp,
    InstantiateOp,
    LoopOp,
    ProcessOp,
    PullOp,
    PushOp,
    RegionOp,
)
from .types import InputType, OutputType

__all__ = [
    "DFG",
    "InputType",
    "OutputType",
]

DFG = Dialect(
    "dfg",
    [
        ChannelOp,
        InstantiateOp,
        LoopOp,
        ProcessOp,
        PullOp,
        PushOp,
        RegionOp,
    ],
    [
        InputType,
        OutputType,
    ],
)
