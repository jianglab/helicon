"""Run the GitHub Actions CI checks locally before pushing or merging."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    """Run ``cmd`` from the repository root, exiting on failure."""
    print(f"+ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main(argv: list[str] | None = None) -> None:
    """Run lint, fast tests, and optional browser/full/docs checks.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--range",
        default="",
        help="Git commit range (e.g. origin/main..HEAD) for private-data check.",
    )
    parser.add_argument(
        "--shinylive",
        action="store_true",
        help="Also run tests/test_shinylive_build.py.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the entire pytest suite including slow and browser tests.",
    )
    parser.add_argument(
        "--docs",
        action="store_true",
        help="Build Sphinx docs with warnings treated as errors.",
    )
    args = parser.parse_args(argv)

    py = sys.executable
    _run([py, "-m", "black", "--check", "src", "tests", "tools"])
    _run([py, "-m", "ruff", "check", "src", "tests", "tools"])
    if args.range:
        _run([py, "tools/check_private_names.py", "--range", args.range])

    if args.full:
        _run([py, "-m", "pytest", "tests", "-n", "auto", "-p", "no:cacheprovider"])
    else:
        _run(
            [
                py,
                "-m",
                "pytest",
                "tests",
                "-n",
                "auto",
                "-m",
                "not slow and not browser",
                "-p",
                "no:cacheprovider",
            ]
        )
        if args.shinylive:
            _run(
                [
                    py,
                    "-m",
                    "pytest",
                    "tests/test_shinylive_build.py",
                    "-p",
                    "no:cacheprovider",
                    "-v",
                ]
            )

    if args.docs:
        sphinx = shutil.which("sphinx-build")
        if sphinx is None:
            print("sphinx-build not found on PATH; skipping docs build")
        else:
            _run([sphinx, "-b", "html", "docs", "docs/_build", "-W", "--keep-going"])


if __name__ == "__main__":
    main()
