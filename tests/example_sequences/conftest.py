# From mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Fixtures for the tests of the example sequences."""

from copy import deepcopy
from pathlib import Path

import pytest

import mr1.seq as pp
from examples.components.system_defaults import sys_defaults


@pytest.fixture(autouse=True)
def _output_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test in a temporary directory: the sequences write .seq and header files to ./output."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def system_defaults() -> pp.Opts:
    """System defaults for sequence generation."""
    return deepcopy(sys_defaults)
