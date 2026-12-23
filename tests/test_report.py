from __future__ import annotations

from pathlib import Path

import pytest

from cancer_ann import report
from cancer_ann.models import TITLES

ROOT = Path(__file__).parents[1]


def test_the_models_table_has_one_row_per_model_best_first() -> None:
    table = report.models_table(ROOT / "results").splitlines()

    assert len(table) == 2 + len(TITLES)
    accuracies = [float(line.split("|")[2].strip().rstrip("%")) for line in table[2:]]
    assert accuracies == sorted(accuracies, reverse=True)
    assert 'Always answer "benign"' in table[-1]


def test_the_features_table_has_one_row_per_group() -> None:
    assert len(report.features_table(ROOT / "results").splitlines()) == 2 + len(report.GROUPS)


def test_the_readme_shows_exactly_what_the_results_say() -> None:
    assert report.update_readme(ROOT / "README.md", ROOT / "results", check=True) is False


def test_updating_writes_once_and_checking_never_writes(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n\n{report.START}\nstale\n{report.END}\n\noutro\n", encoding="utf-8")

    assert report.update_readme(readme, ROOT / "results", check=True) is True
    assert "stale" in readme.read_text(encoding="utf-8")
    assert report.update_readme(readme, ROOT / "results") is True
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("intro\n\n") and text.endswith("\n\noutro\n")
    assert "stale" not in text
    assert report.update_readme(readme, ROOT / "results") is False


def test_a_readme_without_markers_is_an_error(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("no table here", encoding="utf-8")

    with pytest.raises(ValueError, match="results:start"):
        report.update_readme(readme, ROOT / "results")
