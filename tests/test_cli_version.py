"""Top-level CLI behavior: --version must work without a subcommand."""

from __future__ import annotations

import pytest

from corpusvault import __version__
from corpusvault.cli import main


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"corpusvault {__version__}"


def test_version_flag_does_not_require_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    # The subcommand is required for real work, but --version must short-circuit that check.
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])

    assert excinfo.value.code == 0
    err = capsys.readouterr().err
    assert "required" not in err.lower()
