"""SHA-256 of whole files, as `sha256sum` gives them (the provenance of checkpoints, frames,
METs and release files), and of Python source normalized by `ast.unparse` (comments and
layout do not count: what identifies the code a computation ran). Standard library only."""

import ast
import hashlib
import inspect
import textwrap
from pathlib import Path


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def source_sha256(obj) -> str:
    """SHA-256 of the normalized source of a module, class or function."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
    return hashlib.sha256(ast.unparse(tree).encode()).hexdigest()
