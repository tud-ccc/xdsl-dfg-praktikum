from __future__ import annotations

from importlib.resources import files
from pathlib import Path

__all__ = [
    "runtime_root",
    "include_dir",
    "lib_dir",
    "library_path",
    "compile_flags",
    "link_flags",
    "rebuild",
]

LIBRARY_NAME = "libkpn_runtime.so"


def runtime_root() -> Path:
    return Path(str(files("xdsl_eti") / "_runtime"))


def include_dir() -> Path:
    return runtime_root() / "include"


def lib_dir() -> Path:
    return runtime_root() / "lib"


def library_path() -> Path:
    path = lib_dir() / LIBRARY_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"KPN runtime not found at {path}. The package was installed "
            "without building runtime/. Reinstall with cmake and ninja "
            "available."
        )
    return path


def compile_flags() -> list[str]:
    return [f"-I{include_dir()}"]


def link_flags() -> list[str]:
    lib = lib_dir()
    return [f"-L{lib}", "-lkpn_runtime", f"-Wl,-rpath,{lib}"]


def rebuild() -> None:
    import xdsl_eti

    hook = getattr(xdsl_eti.__loader__, "rebuild", None)
    if hook is None:
        raise RuntimeError(
            "rebuild() needs an editable install; run `pip install -e .` to "
            "rebuild a regular one."
        )
    hook()
