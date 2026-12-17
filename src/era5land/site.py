"""The machine the ERA5-Land code runs on and that machine's roots (issue #61): one codebase on
the machines that have a file of roots in `configs/site/` (`{site}.yaml`; `hosts.yaml` says
which hosts are which site), and anywhere else from a file of roots named by `GLIDE_SITE_FILE`
(ADR 0020: the release names no machine and runs on machines we do not know).

On a machine that is none of these, nothing raises at import: every root is missing and
raises `MissingRoot`, saying how to set it, once it is used. The model needs no root."""

import os
import socket
import sys
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "site"
# Kept as strings: MLflow takes URIs and locations, ssh an address, not paths.
STRING_KEYS = {"tracking_uri", "artifact_root", "ssh_address"}


class MissingRoot(KeyError):
    """A root the current machine does not have (e.g. the reference archive on Leonardo)."""


class Roots(dict):
    """A site's roots. Indexing a root the site lacks (`null` or absent) raises
    `MissingRoot`; `.optional` defers that to the first use, for module-level defaults that
    must not fail at import on a machine that will never use them."""

    def __init__(self, name: str, roots: dict, missing: str | None = None):
        super().__init__(roots)
        self.name = name
        self._missing_hint = missing

    def _missing(self, key) -> str:
        if self._missing_hint is not None:
            return f"{key}: {self._missing_hint}"
        return (
            f"{key} is not available on {self.name}: neither configs/site/{self.name}.yaml "
            f"nor the untracked configs/site/{self.name}.local.yaml sets it"
        )

    def __getitem__(self, key):
        value = super().get(key)
        if value is None:
            raise MissingRoot(self._missing(key))
        return value

    def optional(self, key):
        """The root, or a `MissingPath` that raises `MissingRoot` only once it is used."""
        value = super().get(key)
        return MissingPath(self._missing(key)) if value is None else value


class MissingPath:
    """Stands in for a root the machine lacks, where a default must exist at import (a
    function's default argument, a script's argparse default). Joining it with `/` gives
    another missing path and printing it says what is missing; using it as a path
    (`os.fspath`, `Path(...)`, `.exists()`, opening it) raises `MissingRoot`."""

    def __init__(self, message: str):
        self._message = message

    def __fspath__(self):
        raise MissingRoot(self._message)

    def __truediv__(self, other):
        return self

    def __getattr__(self, name):
        # Private and dunder lookups (pickle's __setstate__, copy, hasattr probes) answer
        # "no such attribute"; only a path method (.exists(), .parent, ...) means a use.
        if name.startswith("_"):
            raise AttributeError(name)
        raise MissingRoot(self._message)

    def __str__(self):
        # Deliberately not raising: argparse help, logs and MLflow params print it.
        return f"<missing: {self._message}>"

    __repr__ = __str__


class UnknownSite(RuntimeError):
    """No site's host rule matches the host, and GLIDE_SITE does not name a site."""


NOT_SITES = {"hosts", "example"}


def sites(config_dir: Path = CONFIG_DIR) -> tuple:
    """The sites with a file of roots in `config_dir` (`{site}.yaml`)."""
    names = (p.stem for p in Path(config_dir).glob("*.yaml"))
    return tuple(sorted(n for n in names if n not in NOT_SITES and not n.endswith(".local")))


def detect(hostname: str, environ, config_dir: Path = CONFIG_DIR) -> str:
    """`GLIDE_SITE` if set; otherwise the site whose rule in `hosts.yaml` matches the host
    (`hostname:` exact, or `suffix:`, e.g. every node of a cluster). Any other host raises:
    guessing a site would put the store, the runs and MLflow under paths that do not exist
    there."""
    known = sites(config_dir)
    named = environ.get("GLIDE_SITE")
    if named is not None:
        if named not in known:
            raise UnknownSite(f"GLIDE_SITE={named!r}: not one of {known}")
        return named
    rules = Path(config_dir) / "hosts.yaml"
    for rule in yaml.safe_load(rules.read_text()) or [] if rules.exists() else []:
        if hostname == rule.get("hostname") or (
            rule.get("suffix") and hostname.endswith(rule["suffix"])
        ):
            return rule["site"]
    raise UnknownSite(f"{hostname!r} is not a known machine; set GLIDE_SITE to one of {known}")


def load(name: str, config_dir: Path = CONFIG_DIR) -> Roots:
    """The roots of a site: `{name}.yaml` (tracked), overlaid by `{name}.local.yaml` if it
    exists (untracked, see .gitignore), which holds what must not enter the repository: the
    ssh address and key of the transfer to Leonardo."""
    raw = yaml.safe_load((config_dir / f"{name}.yaml").read_text())
    local = config_dir / f"{name}.local.yaml"
    if local.exists():
        raw.update(yaml.safe_load(local.read_text()) or {})
    return Roots(name, {k: _value(k, v) for k, v in raw.items()})


def _value(key, value):
    """Paths become `Path`; URIs, the ssh address and lists (e.g. `fast_cities`) stay as read."""
    if value is None or key in STRING_KEYS or isinstance(value, list):
        return value
    return Path(value)


USER_FILE = "GLIDE_SITE_FILE"


def load_file(path: Path) -> Roots:
    """The roots in a user's own file (the keys of `configs/site/example.yaml`)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    return Roots(
        path.stem,
        {k: _value(k, v) for k, v in raw.items()},
        missing=f"not set in {path} ({USER_FILE})",
    )


def current(config_dir: Path = CONFIG_DIR) -> Roots:
    """The roots of the machine this process runs on: the file `GLIDE_SITE_FILE` names, else
    the known site; on an unknown machine, or a known one whose file is not in this tree (the
    public release carries none, ADR 0020 D6), no roots (each raises when used)."""
    if os.environ.get(USER_FILE):
        return load_file(Path(os.environ[USER_FILE]))
    try:
        name = detect(socket.gethostname(), os.environ, config_dir)
    except UnknownSite as e:
        if os.environ.get("GLIDE_SITE") is not None:
            raise  # a site named on purpose must exist
        return Roots("unknown", {}, missing=_roots_hint(e.args[0]))
    return load(name, config_dir)


def _roots_hint(reason: str) -> str:
    return f"{reason}; set {USER_FILE} to a file of roots (configs/site/example.yaml)"


def main(argv) -> int:
    """`python -m src.era5land.site <key>`: one root of the current site, for shell scripts."""
    (key,) = argv
    try:
        value = current()[key]
    except (KeyError, UnknownSite) as e:  # MissingRoot is a KeyError too
        print(f"site: {e.args[0]}", file=sys.stderr)
        return 1
    print(" ".join(value) if isinstance(value, list) else value)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
