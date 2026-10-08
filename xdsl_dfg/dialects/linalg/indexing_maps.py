"""Fill in the linalg indexing maps that xDSL declares but never implements."""

import inspect
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from xdsl.dialects.builtin import (
    AffineMapAttr,
    ArrayAttr,
    DenseIntOrFPElementsAttr,
    ShapedType,
)
from xdsl.dialects.linalg.abstract_ops import (
    ConvOperation,
    NamedOperation,
    PoolingOperation,
)
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import FillOp, SelectOp
from xdsl.ir.affine import AffineExpr, AffineMap

__all__ = ["CONVOLUTIONS", "POOLINGS", "LoopStructure", "install"]

PARALLEL = IteratorTypeAttr.parallel()
REDUCTION = IteratorTypeAttr.reduction()

Window = tuple[int, int, int, int]
"""(stride_h, stride_w, dilation_h, dilation_w)."""

MapBuilder = Callable[[tuple[AffineExpr, ...], Window], tuple[AffineMap, ...]]


@dataclass(frozen=True)
class LoopStructure:
    """One layout's loop nest, and how its operands index into it."""

    parallel: int
    reduction: int
    maps: MapBuilder

    @property
    def loops(self) -> int:
        return self.parallel + self.reduction

    @property
    def iterators(self) -> tuple[IteratorTypeAttr, ...]:
        return (PARALLEL,) * self.parallel + (REDUCTION,) * self.reduction


def _nchw_fchw(dims: tuple[AffineExpr, ...], window: Window) -> tuple[AffineMap, ...]:
    n, f, oh, ow, c, kh, kw = dims
    sh, sw, dh, dw = window
    rank = len(dims)
    return (
        AffineMap(rank, 0, (n, c, oh * sh + kh * dh, ow * sw + kw * dw)),
        AffineMap(rank, 0, (f, c, kh, kw)),
        AffineMap(rank, 0, (n, f, oh, ow)),
    )


def _nhwc_hwcf(dims: tuple[AffineExpr, ...], window: Window) -> tuple[AffineMap, ...]:
    n, oh, ow, f, kh, kw, c = dims
    sh, sw, dh, dw = window
    rank = len(dims)
    return (
        AffineMap(rank, 0, (n, oh * sh + kh * dh, ow * sw + kw * dw, c)),
        AffineMap(rank, 0, (kh, kw, c, f)),
        AffineMap(rank, 0, (n, oh, ow, f)),
    )


def _nhwc_fhwc(dims: tuple[AffineExpr, ...], window: Window) -> tuple[AffineMap, ...]:
    n, oh, ow, f, kh, kw, c = dims
    sh, sw, dh, dw = window
    rank = len(dims)
    return (
        AffineMap(rank, 0, (n, oh * sh + kh * dh, ow * sw + kw * dw, c)),
        AffineMap(rank, 0, (f, kh, kw, c)),
        AffineMap(rank, 0, (n, oh, ow, f)),
    )


def _ngchw_fgchw(dims: tuple[AffineExpr, ...], window: Window) -> tuple[AffineMap, ...]:
    n, g, f, oh, ow, c, kh, kw = dims
    sh, sw, dh, dw = window
    rank = len(dims)
    return (
        AffineMap(rank, 0, (n, g, c, oh * sh + kh * dh, ow * sw + kw * dw)),
        AffineMap(rank, 0, (f, g, c, kh, kw)),
        AffineMap(rank, 0, (n, g, f, oh, ow)),
    )


def _ngchw_gfchw(dims: tuple[AffineExpr, ...], window: Window) -> tuple[AffineMap, ...]:
    n, g, f, oh, ow, c, kh, kw = dims
    sh, sw, dh, dw = window
    rank = len(dims)
    return (
        AffineMap(rank, 0, (n, g, c, oh * sh + kh * dh, ow * sw + kw * dw)),
        AffineMap(rank, 0, (g, f, c, kh, kw)),
        AffineMap(rank, 0, (n, g, f, oh, ow)),
    )


def _nhwgc_gfhwc(dims: tuple[AffineExpr, ...], window: Window) -> tuple[AffineMap, ...]:
    n, oh, ow, g, f, kh, kw, c = dims
    sh, sw, dh, dw = window
    rank = len(dims)
    return (
        AffineMap(rank, 0, (n, oh * sh + kh * dh, ow * sw + kw * dw, g, c)),
        AffineMap(rank, 0, (g, f, kh, kw, c)),
        AffineMap(rank, 0, (n, oh, ow, g, f)),
    )


CONVOLUTIONS: dict[str, LoopStructure] = {
    "linalg.conv_2d_nchw_fchw": LoopStructure(4, 3, _nchw_fchw),
    "linalg.conv_2d_nhwc_hwcf": LoopStructure(4, 3, _nhwc_hwcf),
    "linalg.conv_2d_nhwc_fhwc": LoopStructure(4, 3, _nhwc_fhwc),
    "linalg.conv_2d_ngchw_fgchw": LoopStructure(5, 3, _ngchw_fgchw),
    "linalg.conv_2d_ngchw_gfchw": LoopStructure(5, 3, _ngchw_gfchw),
    "linalg.conv_2d_nhwgc_gfhwc": LoopStructure(5, 3, _nhwgc_gfhwc),
}


def _nchw_pool(dims: tuple[AffineExpr, ...], window: Window) -> tuple[AffineMap, ...]:
    n, c, oh, ow, kh, kw = dims
    sh, sw, dh, dw = window
    rank = len(dims)
    return (
        AffineMap(rank, 0, (n, c, oh * sh + kh * dh, ow * sw + kw * dw)),
        AffineMap(rank, 0, (kh, kw)),
        AffineMap(rank, 0, (n, c, oh, ow)),
    )


POOLINGS: dict[str, LoopStructure] = {
    "linalg.pooling_nchw_max": LoopStructure(4, 2, _nchw_pool),
}


def _structure(op: NamedOperation, table: dict[str, LoopStructure]) -> LoopStructure:
    structure = table.get(op.name)
    if structure is None:
        raise NotImplementedError(f"no indexing maps are known for {op.name}")
    return structure


def _spatial_pair(attr: DenseIntOrFPElementsAttr) -> tuple[int, int]:
    """The two spatial entries of a `strides` or `dilations` attribute."""
    values: list[int] = []
    for value in attr.get_values():
        if not isinstance(value, int):
            raise NotImplementedError(
                f"a convolution with a non-integer stride or dilation ({value})"
            )
        values.append(value)

    if len(values) == 1:
        return values[0], values[0]
    if len(values) == 2:
        return values[0], values[1]
    raise NotImplementedError(
        f"a convolution over {len(values)} spatial dimensions is not supported"
    )


def _window(op: NamedOperation) -> Window:
    strides = op.properties["strides"]
    dilations = op.properties["dilations"]
    assert isinstance(strides, DenseIntOrFPElementsAttr)
    assert isinstance(dilations, DenseIntOrFPElementsAttr)
    return (*_spatial_pair(strides), *_spatial_pair(dilations))


def _windowed_maps(op: NamedOperation, table: dict[str, LoopStructure]):
    structure = _structure(op, table)
    dims = tuple(map(AffineExpr.dimension, range(structure.loops)))
    return structure.maps(dims, _window(op))


def _convolution_maps(self: ConvOperation) -> Sequence[AffineMap]:
    return _windowed_maps(self, CONVOLUTIONS)


def _convolution_iterators(self: ConvOperation) -> ArrayAttr[IteratorTypeAttr]:
    return ArrayAttr(_structure(self, CONVOLUTIONS).iterators)


def _pooling_maps(self: PoolingOperation) -> Sequence[AffineMap]:
    return _windowed_maps(self, POOLINGS)


def _pooling_iterators(self: PoolingOperation) -> ArrayAttr[IteratorTypeAttr]:
    return ArrayAttr(_structure(self, POOLINGS).iterators)


def _destination_rank(op: NamedOperation) -> int:
    destination = op.outputs[0].type
    assert isinstance(destination, ShapedType)
    return len(destination.get_shape())


def _fill_maps(self: FillOp) -> Sequence[AffineMap]:
    """The value is a scalar broadcast over every point of the destination."""
    rank = _destination_rank(self)
    return AffineMap(rank, 0, ()), AffineMap.identity(rank)


def _fill_iterators(self: FillOp) -> ArrayAttr[IteratorTypeAttr]:
    return ArrayAttr((PARALLEL,) * _destination_rank(self))


def _select_maps(self: SelectOp) -> Sequence[AffineMap]:
    """Elementwise over four operands of one shape: condition, both arms and
    the destination, each walking the loop nest the same way."""
    identity = AffineMap.identity(_destination_rank(self))
    return (identity,) * (len(self.inputs) + len(self.outputs))


def _select_iterators(self: SelectOp) -> ArrayAttr[IteratorTypeAttr]:
    return ArrayAttr((PARALLEL,) * _destination_rank(self))


def _select_indexing_maps(self: SelectOp) -> ArrayAttr[AffineMapAttr]:
    return ArrayAttr(AffineMapAttr(m) for m in _select_maps(self))


_PATCHES: tuple[tuple[type, str, Any], ...] = (
    (ConvOperation, "get_default_indexing_maps", _convolution_maps),
    (ConvOperation, "get_iterator_types", _convolution_iterators),
    (PoolingOperation, "get_default_indexing_maps", _pooling_maps),
    (PoolingOperation, "get_iterator_types", _pooling_iterators),
    (FillOp, "get_default_indexing_maps", _fill_maps),
    (FillOp, "get_iterator_types", _fill_iterators),
    (SelectOp, "get_indexing_maps", _select_indexing_maps),
    (SelectOp, "get_default_indexing_maps", _select_maps),
    (SelectOp, "get_iterator_types", _select_iterators),
)


def _is_stub(method: Any) -> bool:
    """Whether a method is still xDSL's `raise NotImplementedError` placeholder."""
    try:
        source = textwrap.dedent(inspect.getsource(method))
    except (OSError, TypeError):
        return False
    body = [line.strip() for line in source.splitlines()[1:] if line.strip()]
    return body == ["raise NotImplementedError"]


def install() -> list[str]:
    """Patch the missing implementations"""
    installed: list[str] = []
    for owner, name, implementation in _PATCHES:
        if not _is_stub(getattr(owner, name)):
            continue
        setattr(owner, name, implementation)
        installed.append(f"{owner.__name__}.{name}")
    return installed
