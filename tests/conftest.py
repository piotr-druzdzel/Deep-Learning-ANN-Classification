from __future__ import annotations

from pathlib import Path

import pytest

from cancer_ann import data

ROOT = Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def from_the_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The code reads ``data/`` and ``legacy/`` relative to the repository, as the CLI does."""
    monkeypatch.chdir(ROOT)


@pytest.fixture(scope="session")
def tumours() -> data.Tumours:
    return data.load(ROOT / data.DATA_FILE)
