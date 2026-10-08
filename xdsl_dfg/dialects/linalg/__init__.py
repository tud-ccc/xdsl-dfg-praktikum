"""linalg dialect patch"""

from .indexing_maps import CONVOLUTIONS, POOLINGS, LoopStructure, install

__all__ = [
    "CONVOLUTIONS",
    "POOLINGS",
    "LoopStructure",
    "install",
]
