"""The pre-registration, made checkable outside this repository (manuscript README Q44,
manuscript_plan.md §14 and §17).

The public repository has a fresh history, so the tags that date the protocol
(`preregistration-*` and the amendments of the Methods' Table M1) exist only here. Publishing a
git bundle of them would publish the whole private history, so the data record carries instead,
for each tag or commit, its hash and dates and the text of the protocol files at that commit,
with their git blob hashes and sha256: anyone with access to this repository (editors and
reviewers, in confidence) recomputes them with `check`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def _exists(repo: Path, commit: str, path: str) -> bool:
    return bool(_git(repo, "ls-tree", "--name-only", commit, "--", path).strip())


def collect(repo, refs, paths) -> list[dict]:
    """For each ref (a tag or a commit): its full commit hash, commit date, and for an
    annotated tag its date and message; for each of `paths` present at that commit, its text,
    git blob hash and sha256. A path absent at that commit is skipped."""
    repo = Path(repo)
    entries = []
    for ref in refs:
        commit = _git(repo, "rev-parse", f"{ref}^{{commit}}").strip()
        is_tag = _git(repo, "cat-file", "-t", ref).strip() == "tag"
        entry = {
            "ref": ref,
            "commit": commit,
            "commit_date": _git(repo, "log", "-1", "--format=%cI", commit).strip(),
            "tag_date": None,
            "tag_message": None,
            "paths": list(paths),
            "files": {},
        }
        if is_tag:
            entry["tag_date"] = _git(
                repo, "for-each-ref", "--format=%(taggerdate:iso-strict)", f"refs/tags/{ref}"
            ).strip()
            entry["tag_message"] = _git(
                repo, "for-each-ref", "--format=%(contents)", f"refs/tags/{ref}"
            ).strip()
        for path in paths:
            if not _exists(repo, commit, path):
                continue
            blob = _git(repo, "rev-parse", f"{commit}:{path}").strip()
            data = subprocess.run(
                ["git", "cat-file", "blob", blob], cwd=repo, check=True, capture_output=True
            ).stdout
            entry["files"][path] = {
                "blob": blob,
                "sha256": hashlib.sha256(data).hexdigest(),
                "text": data.decode("utf-8"),
            }
        entries.append(entry)
    return entries


INDEX = "index.json"
README = "README.md"  # the archive's own note, not an archived text


def write(entries: list[dict], out) -> None:
    """The archive: `index.json` (every entry without its texts, and the paths asked for) and
    each text at `{ref}/{path}`, as it is in the repository."""

    out = Path(out)
    paths = sorted({p for e in entries for p in e["paths"]})
    index = []
    for e in entries:
        for path, f in e["files"].items():
            target = out / e["ref"] / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f["text"].encode("utf-8"))
        index.append(
            {k: v for k, v in e.items() if k != "files"}
            | {
                "files": {
                    p: {k: v for k, v in f.items() if k != "text"} for p, f in e["files"].items()
                }
            }
        )
    (out / INDEX).write_text(
        json.dumps({"paths": paths, "entries": index}, indent=1) + "\n", encoding="utf-8"
    )


def check(repo, archive) -> list[str]:
    """Differences between `archive` and `repo`: a file the index does not list, an archived
    text that is not the one indexed, a ref the repository no longer has, or an entry whose
    commit, dates, tag message, files or hashes the repository no longer gives. Empty when the
    archive is what the repository holds."""
    archive = Path(archive)
    index = json.loads((archive / INDEX).read_text(encoding="utf-8"))
    problems = []
    indexed = {Path(s["ref"]) / path for s in index["entries"] for path in s["files"]}
    for stored_file in sorted(archive.rglob("*")):
        relative = stored_file.relative_to(archive)
        if stored_file.is_file() and relative not in {Path(INDEX), Path(README)} | indexed:
            problems.append(f"{relative}: in the archive but not in {INDEX}")
    for stored in index["entries"]:
        ref = stored["ref"]
        for path, f in stored["files"].items():
            data = (archive / ref / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != f["sha256"]:
                problems.append(f"{ref}: archived text of {path} differs from its sha256")
        try:
            (now,) = collect(repo, [ref], index["paths"])
        except subprocess.CalledProcessError:
            problems.append(f"{ref}: not found in the repository")
            continue
        for key in ("commit", "commit_date", "tag_date", "tag_message"):
            if now[key] != stored[key]:
                problems.append(
                    f"{ref}: {key} is {now[key]!r} in the repository, {stored[key]!r} archived"
                )
        if set(now["files"]) != set(stored["files"]):
            problems.append(
                f"{ref}: files {sorted(now['files'])} in the repository, {sorted(stored['files'])} archived"
            )
        for path in set(now["files"]) & set(stored["files"]):
            for key in ("blob", "sha256"):
                if now["files"][path][key] != stored["files"][path][key]:
                    problems.append(f"{ref}: {path} {key} differs from the repository")
    return problems
