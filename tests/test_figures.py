from __future__ import annotations

from pathlib import Path

from cancer_ann import data, figures

ROOT = Path(__file__).parents[1]


def test_every_figure_is_drawn_from_the_results_and_the_data(
    tumours: data.Tumours, tmp_path: Path
) -> None:
    paths = figures.draw_all(tumours, ROOT / "results", tmp_path)

    assert [path.stem for path in paths] == [
        "models", "labels", "training", "lottery", "thresholds", "confidence", "hard-cases", "features", "learning",
    ]  # fmt: skip
    assert all(path.stat().st_size > 20_000 for path in paths)


def test_small_counts_are_written_as_words() -> None:
    assert figures._count(4) == "Four"
    assert figures._count(0) == "No"
    assert figures._count(23) == "23"
