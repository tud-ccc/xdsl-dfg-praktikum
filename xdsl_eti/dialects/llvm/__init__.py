"""Project-specific passes for xDSL's llvm dialect.

`AddFileHostPass` generates the executable entry point and connects the graph
to its input and output files.
"""

from .transforms.llvm_add_file_host import AddFileHostPass

__all__ = [
    "AddFileHostPass",
]
