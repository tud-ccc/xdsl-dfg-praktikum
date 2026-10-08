"""What this project adds to xDSL's llvm dialect.

Not a dialect of its own: llvm comes from xDSL, and what lives here are the
transforms this compiler needs over it that xDSL does not carry.
"""

from .transforms.llvm_add_file_host import AddFileHostPass

__all__ = [
    "AddFileHostPass",
]
