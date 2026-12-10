#!/usr/bin/env python3
"""Verify that built distributions install and run outside this checkout.

Usage:
    verify-package.py WHEEL VENV_PYTHON WORKDIR [SDIST]

The wheel is installed into a fresh virtual environment, then the console
script is checked for a working ``--version`` and a real index/search/stats
cycle over a two-document Markdown corpus. When an sdist is supplied it is
installed into a second fresh environment, which exercises the sdist build
path without trusting the wheel that was built beside it.

Exits 0 on success and 1 with a readable message on the first failure.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

SMOKE_DOCS = {
    "a.md": "The GNU linker extracts a static archive member only when it already needs a symbol that member defines.\n",
    "b.md": "Semantic retrieval needs a calibrated distance threshold, not only cosine similarity.\n",
}
QUERY = "archive member extraction order"


def fail(message: str) -> NoReturn:
    print(f"verify-package: {message}", file=sys.stderr)
    raise SystemExit(1)


def run(cmd: list[str], *, cwd: Path | None = None) -> str:
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        fail(
            f"command failed ({exc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{exc.stdout}\nstderr:\n{exc.stderr}"
        )
    return completed.stdout


def console_script(venv_dir: Path) -> Path:
    candidates = [venv_dir / "bin" / "corpusvault", venv_dir / "Scripts" / "corpusvault.exe"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    fail(f"no corpusvault console script in {venv_dir}")


def install(venv_python: Path, artifact: Path, venv_dir: Path) -> Path:
    run([str(venv_python), "-m", "venv", str(venv_dir)])
    target_python = venv_dir / "bin" / "python"
    if not target_python.exists():
        target_python = venv_dir / "Scripts" / "python.exe"
    run([str(target_python), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(target_python), "-m", "pip", "install", str(artifact)])
    return console_script(venv_dir)


def check_version(script: Path, expected: str) -> None:
    reported = run([str(script), "--version"]).strip()
    if reported != f"corpusvault {expected}":
        fail(f"--version reported {reported!r}, expected 'corpusvault {expected}'")
    print(f"version ok: {reported}")


def check_smoke(script: Path, workdir: Path) -> None:
    for name, text in SMOKE_DOCS.items():
        (workdir / name).write_text(text, encoding="utf-8")
    db = workdir / "vault.db"
    run(
        [
            str(script), "index",
            "--corpus", str(workdir),
            "--db", str(db),
            "--cleaner", "auto",
            "--chunker", "structured",
            "--extensions", ".md",
        ]
    )
    hits = run([str(script), "search", "--db", str(db), QUERY, "--mode", "hybrid"])
    if "a.md" not in hits:
        fail(f"hybrid search did not return a.md for {QUERY!r}:\n{hits}")
    stats = json.loads(run([str(script), "stats", "--db", str(db)]))
    if stats.get("documents") != len(SMOKE_DOCS):
        fail(f"stats reported {stats.get('documents')!r} documents, expected {len(SMOKE_DOCS)}")
    print(f"smoke ok: indexed {stats['documents']} documents, hybrid search returned a.md")


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        fail("usage: verify-package.py WHEEL VENV_PYTHON WORKDIR [SDIST]")

    wheel = Path(argv[1]).resolve()
    venv_python = Path(argv[2]).resolve()
    workdir = Path(argv[3]).resolve()
    sdist = Path(argv[4]).resolve() if len(argv) > 4 else None

    if not wheel.is_file():
        fail(f"wheel not found: {wheel}")
    expected = os.environ.get("EXPECTED_VERSION", "").strip()
    if not expected:
        fail("EXPECTED_VERSION is not set")

    workdir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="verify-package-"))

    print(f"wheel: {wheel.name}")
    script = install(venv_python, wheel, scratch / "wheel-venv")
    check_version(script, expected)
    check_smoke(script, workdir)

    if sdist is not None:
        if not sdist.is_file():
            fail(f"sdist not found: {sdist}")
        print(f"sdist: {sdist.name}")
        sdist_script = install(venv_python, sdist, scratch / "sdist-venv")
        check_version(sdist_script, expected)
        sdist_workdir = workdir / "sdist-check"
        sdist_workdir.mkdir(exist_ok=True)
        check_smoke(sdist_script, sdist_workdir)

    shutil.rmtree(scratch, ignore_errors=True)
    print("verify-package: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
