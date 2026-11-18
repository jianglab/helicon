"""A command that updates helicon to a release, GitHub HEAD, or a specific commit.

By default, only releases count (not the commits between them). The newest
release is looked up on PyPI when helicon is published there, otherwise among
the version tags of the public GitHub repository. ``--to`` also accepts
``HEAD`` (the default branch head on GitHub) or a commit hash. How it is then
installed depends on how helicon was installed: from PyPI, from a git URL, or
as a git checkout (pip install -e).
"""

import json
import logging
import re
import subprocess
import sys
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path

from helicon.lib.exceptions import HeliconError

logger = logging.getLogger(__name__)

GITHUB_URL = "https://github.com/jianglab/helicon.git"
PYPI_URL = "https://pypi.org/pypi/helicon/json"
TIMEOUT = 20  # seconds, for each network request
_COMMIT_RE = re.compile(r"[0-9a-fA-F]{7,40}")


def _version(text: str):
    """A comparable version from ``text`` such as ``v2026.10`` or ``2026.9.dev3``."""
    from packaging.version import InvalidVersion, Version

    try:
        return Version(text.removeprefix("v"))
    except InvalidVersion:
        return None


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    """Run a command and return its output; a failure raises HeliconError."""
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        raise HeliconError(f"cannot run {' '.join(cmd[:2])}: {e}") from e
    if out.returncode != 0:
        raise HeliconError(f"{' '.join(cmd[:3])} failed: {out.stderr.strip()}")
    return out.stdout


def latest_on_pypi() -> str | None:
    """The newest version helicon has on PyPI, or None if it is not there."""
    try:
        with urllib.request.urlopen(PYPI_URL, timeout=TIMEOUT) as r:
            info = json.load(r)["info"]
    except (OSError, ValueError, KeyError):  # 404, no network, odd reply
        return None
    # a project of the same name that is not ours is not an update
    ours = [info.get("home_page") or ""] + list(
        (info.get("project_urls") or {}).values()
    )
    if not any("jianglab" in (u or "") for u in ours):
        return None
    return info.get("version")


def tags_on_github() -> list[str]:
    """The release tags (``v...``) of the public repository, oldest first."""
    out = _run(["git", "ls-remote", "--tags", "--refs", GITHUB_URL, "v[0-9]*"])
    tags = [line.split("refs/tags/")[-1] for line in out.splitlines() if line.strip()]
    # release candidates (v2026.10rc1) are tags too, but not releases
    return sorted(
        (t for t in tags if _version(t) and not _version(t).is_prerelease),
        key=_version,
    )


def head_on_github() -> str:
    """The current HEAD commit hash of the public repository."""
    out = _run(["git", "ls-remote", GITHUB_URL, "HEAD"])
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "HEAD":
            return parts[0]
    raise HeliconError(f"HEAD not found at {GITHUB_URL}")


def latest_release() -> tuple[str, str]:
    """The newest release as (version, where it was found: "pypi" or "github")."""
    version = latest_on_pypi()
    if version:
        return version, "pypi"
    tags = tags_on_github()
    if not tags:
        raise HeliconError(f"no release tags found at {GITHUB_URL}")
    return tags[-1].removeprefix("v"), "github"


def _parse_target(target: str) -> tuple[str, str]:
    """Classify ``--to`` as ``("head", "HEAD")``, ``("commit", sha)``, or ``("release", ver)``."""
    cleaned = target.strip()
    if cleaned.upper() == "HEAD":
        return "head", "HEAD"
    if _COMMIT_RE.fullmatch(cleaned):
        return "commit", cleaned.lower()
    if _version(cleaned):
        return "release", cleaned.removeprefix("v")
    raise HeliconError(
        f"{target!r} is not a release (such as v2026.10), HEAD, or commit"
    )


def _same_commit(installed_commit: str | None, target_commit: str) -> bool:
    """Whether ``installed_commit`` and ``target_commit`` refer to the same SHA prefix."""
    if not installed_commit:
        return False
    a, b = installed_commit.lower(), target_commit.lower()
    return a.startswith(b) or b.startswith(a)


def install_kind() -> str:
    """How this helicon is installed: "checkout", "git" or "pip"."""
    if (Path(__file__).resolve().parents[3] / ".git").exists():
        return "checkout"
    try:
        direct = metadata.distribution("helicon").read_text("direct_url.json")
        if direct and "vcs_info" in json.loads(direct):
            return "git"
    except (metadata.PackageNotFoundError, ValueError):
        pass
    return "pip"


def _resolve_checkout_commit(root: Path, commit: str) -> str:
    """Ensure ``commit`` is in ``root``'s object database and return its full SHA."""

    def _lookup() -> str | None:
        out = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip() if out.returncode == 0 else None

    found = _lookup()
    if found:
        return found
    _run(["git", "fetch", "--no-tags", GITHUB_URL, "HEAD"], root)
    found = _lookup()
    if found:
        return found
    if len(commit) == 40:
        subprocess.run(
            ["git", "fetch", "--no-tags", GITHUB_URL, commit],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=300,
        )
        found = _lookup()
        if found:
            return found
    heads_out = _run(["git", "ls-remote", "--heads", GITHUB_URL])
    branch_refs = [
        line.split()[1] for line in heads_out.splitlines() if len(line.split()) >= 2
    ]
    if branch_refs:
        _run(["git", "fetch", "--no-tags", GITHUB_URL, *branch_refs], root)
        found = _lookup()
        if found:
            return found
    raise HeliconError(f"commit {commit!r} not found at {GITHUB_URL}")


def update_checkout(target: str) -> str:
    """Bring the git checkout to ``target`` (a tag, ``HEAD``, or commit); returns what was done."""
    root = Path(__file__).resolve().parents[3]
    if _run(["git", "status", "--porcelain", "--untracked-files=all"], root).strip():
        raise HeliconError(
            f"{root} has uncommitted changes; commit or stash them, then update"
        )
    # fetched by name from the public repository, whatever "origin" is
    if target.upper() == "HEAD":
        _run(["git", "fetch", "--no-tags", GITHUB_URL, "HEAD"], root)
        resolved = _run(["git", "rev-parse", "FETCH_HEAD"], root).strip()
        label = f"HEAD ({resolved[:7]})"
    elif _COMMIT_RE.fullmatch(target):
        resolved = _resolve_checkout_commit(root, target)
        label = target
    else:
        _run(
            [
                "git",
                "fetch",
                "--no-tags",
                GITHUB_URL,
                f"refs/tags/{target}:refs/tags/{target}",
            ],
            root,
        )
        resolved = target
        label = target

    if (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", resolved, "HEAD"], cwd=root
        ).returncode
        == 0
    ):
        return f"{root} already contains {label}"
    before = _run(["git", "rev-parse", "HEAD"], root).strip()
    on_branch = (
        subprocess.run(
            ["git", "symbolic-ref", "-q", "HEAD"], cwd=root, capture_output=True
        ).returncode
        == 0
    )
    # a branch moves forward to the target, never merges or rewrites; a checkout
    # that is not on a branch (it sits on an older tag/commit) moves to it
    if on_branch:
        _run(["git", "merge", "--ff-only", resolved], root)
    else:
        _run(["git", "checkout", "--quiet", resolved], root)
    note = f"{root} is now at {label}"
    changed = _run(
        ["git", "diff", "--name-only", before, "HEAD", "--", "pyproject.toml"], root
    )
    if changed.strip():
        note += (
            "\npyproject.toml changed: run 'pip install -e .' in that folder "
            "to bring the dependencies up to date"
        )
    return note


def update_installed(
    target: str, source: str, kind: str, *, is_tag: bool = True
) -> str:
    """Install release or git ``target`` with pip; returns what was done."""
    pip = [sys.executable, "-m", "pip", "install", "--upgrade"]
    if is_tag and source == "pypi" and kind == "pip":
        version = target.removeprefix("v")
        _run(pip + [f"helicon=={version}"])
        return f"installed helicon {version}"
    ref = f"v{target.removeprefix('v')}" if is_tag else target
    _run(pip + [f"git+{GITHUB_URL}@{ref}"])
    return f"installed helicon {target}"


def add_args(parser):
    """Add CLI arguments for the update command.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The argument parser to attach arguments to.
    """
    parser.add_argument(
        "--check",
        action="store_true",
        help="only report whether a newer release exists, change nothing",
    )
    parser.add_argument(
        "--to",
        metavar="<target>",
        type=str,
        help=(
            "update to this release (for example v2026.10), HEAD, or commit "
            "instead of the newest release"
        ),
        default="",
    )
    parser.add_argument(
        "--yes", action="store_true", help="do not ask before updating", default=False
    )


def main(args):
    """Check for a newer release, HEAD, or commit and install it.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Raises
    ------
    HeliconError
        If the target cannot be found or installed.
    """
    from helicon._versioninfo import describe, version_info

    current = version_info()
    kind = install_kind()
    if args.to:
        target_kind, value = _parse_target(args.to)
    else:
        target_kind, (value, source) = "release", latest_release()

    if target_kind == "release":
        if args.to:
            source = "pypi" if kind == "pip" and latest_on_pypi() else "github"
        print(f"installed: {describe(current)}")
        print(f"release:   {value} (from {source})")

        have = _version(current["version"])
        want = _version(value)
        if not args.to and have is not None:
            released = _version(have.base_version)  # 2026.10.dev3 follows 2026.10
            if want <= released:
                print(
                    "this helicon is past the newest release; nothing to update"
                    if have.is_devrelease
                    else "helicon is up to date"
                )
                return
        if args.check:
            print(f"a newer release is available: run 'helicon update' to get {value}")
            return
        prompt_label = value
        checkout_target = f"v{value}"
        is_tag = True
    else:
        source = "github"
        if target_kind == "head":
            commit = head_on_github()
            target_label = f"HEAD ({commit[:7]})"
            check_cmd = "helicon update --to HEAD"
        else:
            commit = value
            target_label = commit
            check_cmd = f"helicon update --to {commit}"
        print(f"installed: {describe(current)}")
        print(f"target:    {target_label} (from {source})")

        if not current["modified"] and _same_commit(current["commit"], commit):
            print(f"helicon is already at {target_label}")
            return
        if args.check:
            print(f"run '{check_cmd}' to update to {target_label}")
            return
        prompt_label = target_label
        checkout_target = commit
        is_tag = False

    if not args.yes:
        if not sys.stdin.isatty():
            raise HeliconError("not a terminal: add --yes to update without asking")
        if input(f"update to {prompt_label}? [y/N] ").strip().lower() not in (
            "y",
            "yes",
        ):
            print("not updated")
            return
    if kind == "checkout":
        print(update_checkout(checkout_target))
    else:
        print(update_installed(checkout_target, source, kind, is_tag=is_tag))
