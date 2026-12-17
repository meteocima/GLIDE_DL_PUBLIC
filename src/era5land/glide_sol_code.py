"""GLIDE-SOL's own code, read from its repository at a commit and never copied (ADR 0011,
ADR 0018 amendment of 2026-12-16).

GLIDE-SOL's working copy moves on (issue #36: 4822883 -> 99027ba during a recompute), so
a file is read through git at a commit (`read_at_commit`). `load_functions` compiles the
functions asked for together with every module function they call, the module's literal
constants they read and the defaults of `config.py` they read through `cfg.NAME`; the
module's imports are run only for the names those functions use, so a dependency the
functions never touch (GDAL, say) need not be installed. Each function is identified by
the SHA-256 of its source normalized by `ast.unparse` (comments and layout do not count;
decorators are left out), the digest recorded in every shadow file since 2026-10-12.

`config.py` reads every setting from the environment with a literal default
(`NAME = _env_bool("NAME", default)`); the default is what the reference runs used, unless
their launcher set the variable (docs/research/glide_sol_tiling.md §4 lists the ones it set:
tiling only).
"""

import ast
import hashlib
import inspect
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ALLOWED_DECORATORS = ([], ["torch.no_grad()"])
# GLIDE-SOL as copied into this repository at the training chain's commit (ADR 0020,
# `scripts/vendor_code.py`): the release reads it without git or the private repository.
VENDOR_ROOT = Path(__file__).resolve().parents[2] / "vendor"
GLIDE_SOL_VENDORED = VENDOR_ROOT / "glide_sol"
VENDORED_MANIFEST = "VENDORED.json"
STRING_METHODS = ("lower", "upper", "strip")


def _git(source: Path) -> list[str]:
    # Read only: the ownership exception is passed per command, no config is written.
    return ["git", "-c", f"safe.directory={source.parent.parent}", "-C", str(source.parent)]


def _commit(source: Path) -> str:
    git = _git(source)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--", source.name], capture_output=True, text=True
    )
    commit = head.stdout.strip() or "unknown"
    return commit + ("-dirty" if dirty.stdout.strip() else "")


def read_at_commit(path: Path, commit: str) -> tuple[str, str]:
    """The file `path` as it is at `commit` of its repository, and the commit's full hash."""
    git = _git(Path(path))
    full = subprocess.run(
        [*git, "rev-parse", "--verify", f"{commit}^{{commit}}"], capture_output=True, text=True
    )
    if full.returncode != 0:
        raise ValueError(f"commit {commit} not resolved for {path}: {full.stderr.strip()}")
    sha = full.stdout.strip()
    text = subprocess.run(
        [*git, "show", f"{sha}:./{Path(path).name}"], capture_output=True, text=True
    )
    if text.returncode != 0:
        raise ValueError(
            f"{Path(path).name} not found in {path.parent} at {commit}: {text.stderr.strip()}"
        )
    return text.stdout, sha


def _vendored(path: Path, vendor_root: Path | None = None):
    """The manifest of the vendored tree holding `path`, and the tree's root; or None. Only a
    `VENDORED.json` under `vendor_root` (this repository's `vendor/` by default) counts, so a
    manifest elsewhere (a temporary copy, a home directory) never captures other files."""
    resolved, vendor_root = Path(path).resolve(), Path(vendor_root or VENDOR_ROOT).resolve()
    if not resolved.is_relative_to(vendor_root):
        return None, None
    for root in resolved.parents:
        if not root.is_relative_to(vendor_root):
            break
        if (root / VENDORED_MANIFEST).exists():
            return json.loads((root / VENDORED_MANIFEST).read_text()), root
    return None, None


def read_vendored(path: Path, commit: str | None, vendor_root: Path | None = None) -> tuple:
    """A vendored file and the commit it was copied at. Raises if `commit` (a full hash, or a
    hex prefix of at least 7 characters) is not that commit, or if the file's bytes are not
    those its manifest records."""
    manifest, root = _vendored(path, vendor_root)
    if manifest is None:
        raise ValueError(f"{path} is not in a vendored tree ({VENDORED_MANIFEST} under vendor/)")
    if commit is not None:
        if len(commit) < 7 or any(c not in "0123456789abcdef" for c in commit.lower()):
            raise ValueError(f"{commit!r} is not a commit hash (full, or 7+ hex characters)")
        if not manifest["commit"].startswith(commit.lower()):
            raise ValueError(f"{path}: vendored at {manifest['commit']}, not {commit}")
    name = Path(path).resolve().relative_to(root).as_posix()
    if name not in manifest["sha256"]:
        raise ValueError(f"{path}: not listed in {VENDORED_MANIFEST}")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["sha256"][name]:
        raise ValueError(f"{path}: differs from {VENDORED_MANIFEST}; re-vendor, never edit")
    return data.decode(), manifest["commit"]


def read_source(path: Path, commit: str | None) -> tuple[str, str]:
    """`path` at `commit`: from the vendored tree (`vendor/`, `VENDORED.json`) as copied, at
    the commit it was copied at whatever `commit` is None or not; elsewhere through git, or
    the working copy with its HEAD ("-dirty" if the file has local changes) when `commit` is
    None."""
    path = Path(path)
    if _vendored(path)[0] is not None:
        return read_vendored(path, commit)
    if commit is None:
        return path.read_text(), _commit(path)
    return read_at_commit(path, commit)


def _digest(node: ast.FunctionDef) -> str:
    bare = ast.FunctionDef(**{**node.__dict__, "decorator_list": []})
    return hashlib.sha256(ast.unparse(bare).encode()).hexdigest()


def _functions(tree: ast.Module) -> dict:
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def function_digest(path: Path, name: str, commit: str | None) -> str:
    """SHA-256 of one function's normalized source at `commit`, without compiling it: for the
    GLIDE-SOL functions whose steps a computed input reproduces rather than calls."""
    text, _ = read_source(path, commit)
    found = _functions(ast.parse(text)).get(name)
    if found is None:
        raise ValueError(f"{name} not found in {path} at {commit or 'the working copy'}")
    return _digest(found)


def _literal_assignments(tree: ast.Module) -> dict:
    """Module-level `NAME = value`: the literal value, or the node if it is not a literal."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    out[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    out[target.id] = _arithmetic(node.value, node)
    return out


ARITHMETIC = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.operator, ast.unaryop)


def _arithmetic(value: ast.expr, node: ast.Assign):
    """The value of plain arithmetic on numbers (`1.225 * 1005.0`), or `node` if it is
    anything else (a name, a call): such an expression has no other meaning to lose."""
    expression = ast.Expression(body=value)
    nodes = list(ast.walk(expression))
    numbers = all(
        isinstance(n.value, (int, float)) and not isinstance(n.value, bool)
        for n in nodes
        if isinstance(n, ast.Constant)
    )
    if numbers and all(isinstance(n, ARITHMETIC) for n in nodes):
        return eval(compile(expression, "<constant>", "eval"), {"__builtins__": {}})
    return node


def _config_default(tree: ast.Module, name: str, path: Path):
    """`NAME = _env_xxx("NAME", default)` or `NAME = literal` in `config.py`: the default."""
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            value, methods = node.value, []
            # `_env_str("NAME", "fp32").lower().strip()`: string methods applied afterwards
            while (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr in STRING_METHODS
                and not value.args
            ):
                methods.insert(0, value.func.attr)
                value = value.func.value
            if isinstance(value, ast.Call):
                # only GLIDE-SOL's environment readers, called with their own name
                called = value.func.id if isinstance(value.func, ast.Name) else ""
                if not (
                    called.startswith("_env_")
                    and len(value.args) >= 2
                    and isinstance(value.args[0], ast.Constant)
                    and value.args[0].value == name
                ):
                    break
                value = value.args[1]
            try:
                result = ast.literal_eval(value)
            except ValueError:
                break
            for method in methods:
                result = getattr(result, method)()
            return result
    raise ValueError(f"{path}: no literal value or default for {name}")


def read_settings(path: Path, names: list, commit: str | None) -> dict:
    """Module-level values of a GLIDE-SOL file at `commit`: a literal (`walllimit = 1.0`)
    or, in `config.py`, the default of an environment setting (`NAME = _env_int("NAME",
    10)`). For values GLIDE-SOL uses in the steps a computed input reproduces."""
    tree = ast.parse(read_source(path, commit)[0])
    return {n: _config_default(tree, n, Path(path)) for n in names}


def _imports(tree: ast.Module) -> dict:
    """Module-level imports, by the name they bind."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                out[bound] = ast.Module(
                    body=[type(node)(**{**node.__dict__, "names": [alias]})], type_ignores=[]
                )
    return out


@dataclass(frozen=True)
class GlideSolFunctions:
    """Compiled GLIDE-SOL functions and what identifies them."""

    functions: dict
    sha256: dict  # function name -> digest, for every function compiled
    constants: dict  # module constants and `cfg.NAME` defaults the functions read
    source: Path
    commit: str
    decorated: list = field(default_factory=list)

    def __getitem__(self, name):
        return self.functions[name]


def _describe(value) -> object:
    """How a provided name is recorded: a module by its name, anything else as it is."""
    return f"module {value.__name__}" if inspect.ismodule(value) else value


def load_functions(
    path: Path,
    roots: list,
    commit: str | None,
    provide: dict | None = None,
    log_decorators: tuple = (),
) -> GlideSolFunctions:
    """The functions `roots` of the GLIDE-SOL file `path` at `commit`, compiled with the
    module functions they call. Raises on a module-level assignment they read whose value is
    not a literal, on a decorator other than `torch.no_grad()` (which is reapplied) and on a
    relative import other than `config` (as `cfg`). Names bound otherwise at module level (a
    class, an annotated or conditional assignment) are not provided: they fail with a
    `NameError` when called, which the checks against GLIDE-SOL's runs would show.

    `provide` binds names the module binds at import otherwise than by a literal (a library
    taken from a dependency loader, a setting read from the environment): they are used as
    given and recorded under `constants["provided:NAME"]`, so a run states them.
    `log_decorators` names decorators the caller has read and judged to only log (a
    timer): they are dropped, and recorded under `constants["dropped_decorators"]`."""
    provide = dict(provide or {})
    path = Path(path)
    text, recorded = read_source(path, commit)
    tree = ast.parse(text)
    defs, assigned, imports = _functions(tree), _literal_assignments(tree), _imports(tree)
    missing = [r for r in roots if r not in defs]
    if missing:
        raise ValueError(f"{missing} not found in {path} at {commit or 'the working copy'}")

    wanted, queue, names, cfg_names = set(), list(roots), set(), set()
    while queue:
        name = queue.pop()
        if name in wanted:
            continue
        wanted.add(name)
        for node in ast.walk(defs[name]):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in defs:
                    queue.append(node.id)
                else:
                    names.add(node.id)
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "cfg"
            ):
                cfg_names.add(node.attr)

    # GLIDE-SOL's modules all import these three; preloaded so a function needs no import
    namespace, constants = {"math": math, "np": np, "torch": torch}, {}
    for name in sorted(names):
        if name in provide:
            namespace[name] = provide[name]
            constants[f"provided:{name}"] = _describe(provide[name])
        elif name in assigned:
            value = assigned[name]
            if isinstance(value, ast.Assign):
                raise ValueError(
                    f"{path}: {name} is read by {sorted(wanted)} but not a literal; provide it"
                )
            namespace[name] = constants[name] = value
        elif name == "cfg":
            config_path = path.parent / "config.py"
            config_tree = ast.parse(read_source(config_path, commit)[0])
            settings = {n: _config_default(config_tree, n, config_path) for n in cfg_names}
            constants |= {f"cfg.{n}": v for n, v in settings.items()}
            namespace["cfg"] = type("Config", (), settings)
        elif name in imports and name not in namespace:
            statement = imports[name].body[0]
            if isinstance(statement, ast.ImportFrom) and statement.level:
                raise ValueError(f"{path}: relative import of {name} is not supported")
            exec(compile(imports[name], str(path), "exec"), namespace)

    decorated, dropped = [], {}
    for name in sorted(wanted):
        decorators = [ast.unparse(d) for d in defs[name].decorator_list]
        logging = [d for d in decorators if d.split("(")[0] in log_decorators]
        if logging:
            dropped[name] = logging
            decorators = [d for d in decorators if d not in logging]
        if decorators not in ALLOWED_DECORATORS:
            raise ValueError(f"{name} has unexpected decorators {decorators}")
        if decorators:
            decorated.append(name)
        bare = ast.FunctionDef(**{**defs[name].__dict__, "decorator_list": []})
        exec(compile(ast.Module(body=[bare], type_ignores=[]), str(path), "exec"), namespace)
    if dropped:
        constants["dropped_decorators"] = dropped
    functions = {n: namespace[n] for n in wanted}
    for name in decorated:
        functions[name] = torch.no_grad()(functions[name])
        namespace[name] = functions[name]
    return GlideSolFunctions(
        functions=functions,
        sha256={n: _digest(defs[n]) for n in sorted(wanted)},
        constants=constants,
        source=path,
        commit=recorded,
        decorated=decorated,
    )
