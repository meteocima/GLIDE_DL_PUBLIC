"""The pre-registration archive (src/era5land/preregistration_archive.py): seams agreed with the
user on 2026-12-17, both on a throwaway git repository built here."""

import os
import subprocess

import pytest

HELLO_BLOB = "ce013625030ba8dba906f756967f9e9ca394464a"  # `git hash-object` of b"hello\n"
HELLO_SHA256 = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"


def _git(repo, *args, date="2026-10-15T10:00:00+02:00"):
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_DATE": date,
        "PATH": os.environ["PATH"],
        "HOME": str(repo),
        "GIT_CONFIG_NOSYSTEM": "1",  # no signing or other system settings
    }
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.md").write_text("hello\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "first")
    _git(
        tmp_path, "tag", "-a", "prereg-1", "-m", "criteria fixed", date="2026-10-15T11:00:00+02:00"
    )
    (tmp_path / "docs/b.md").write_text("later\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "second", date="2026-10-16T09:00:00+02:00")
    return tmp_path


def test_collect_records_commit_dates_tag_and_the_files_present_with_their_hashes(repo):
    from src.era5land.preregistration_archive import collect

    (entry,) = collect(repo, ["prereg-1"], ["docs/a.md", "docs/b.md"])
    assert entry["ref"] == "prereg-1"
    assert len(entry["commit"]) == 40
    assert entry["commit_date"] == "2026-10-15T10:00:00+02:00"
    assert entry["tag_date"] == "2026-10-15T11:00:00+02:00"
    assert entry["tag_message"] == "criteria fixed"
    # b.md did not exist at the tag: skipped, not an error
    assert list(entry["files"]) == ["docs/a.md"]
    a = entry["files"]["docs/a.md"]
    assert (a["blob"], a["sha256"], a["text"]) == (HELLO_BLOB, HELLO_SHA256, "hello\n")


def test_check_passes_on_an_intact_archive_and_names_an_altered_text_and_a_moved_tag(
    repo, tmp_path_factory
):
    from src.era5land.preregistration_archive import check, collect, write

    out = tmp_path_factory.mktemp("archive")
    write(collect(repo, ["prereg-1"], ["docs/a.md", "docs/b.md"]), out)
    assert check(repo, out) == []

    (out / "prereg-1" / "docs/a.md").write_text("hello, edited\n")
    assert any("prereg-1" in p and "docs/a.md" in p for p in check(repo, out))

    write(collect(repo, ["prereg-1"], ["docs/a.md", "docs/b.md"]), out)
    _git(repo, "tag", "-f", "-a", "prereg-1", "-m", "moved", date="2026-10-17T09:00:00+02:00")
    assert any("prereg-1" in p and "commit" in p for p in check(repo, out))


def test_check_reports_a_vanished_ref_a_changed_tag_message_and_a_stray_file(
    repo, tmp_path_factory
):
    from src.era5land.preregistration_archive import check, collect, write

    out = tmp_path_factory.mktemp("archive")
    write(collect(repo, ["prereg-1"], ["docs/a.md"]), out)
    (out / "prereg-1" / "docs" / "stray.md").write_text("not indexed\n")
    assert any("stray.md" in p for p in check(repo, out))

    (out / "prereg-1" / "docs" / "stray.md").unlink()
    date = "2026-10-15T11:00:00+02:00"  # same date, new message: only the message differs
    _git(repo, "tag", "-f", "-a", "prereg-1", "-m", "criteria refixed", "HEAD~1", date=date)
    assert any("prereg-1" in p and "tag_message" in p for p in check(repo, out))

    _git(repo, "tag", "-d", "prereg-1")
    assert any("prereg-1" in p and "not found" in p for p in check(repo, out))
