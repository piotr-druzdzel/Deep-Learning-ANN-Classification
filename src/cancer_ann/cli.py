"""Command line: ``cancer-ann run | figures | report``."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

RESULTS = Path("results")
IMAGES = Path("images")


def _run(arguments: argparse.Namespace) -> None:
    from cancer_ann import data, experiments

    tumours = data.load()
    results: Path = arguments.results
    quick: bool = arguments.quick
    chosen = experiments.EXPERIMENTS if arguments.experiment == "all" else (arguments.experiment,)
    for name in chosen:
        started = time.perf_counter()
        if name == "labels":
            experiments.labels(tumours, results)
        elif name == "replay":
            experiments.replay(tumours, results, seeds=3 if quick else 30)
        elif name == "lottery":
            experiments.lottery(tumours, results, splits=5 if quick else 200)
        elif name == "compare":
            if quick:
                experiments.compare(tumours, results, repeats=1, folds=5, seeds=2)
            else:
                experiments.compare(tumours, results)
        elif name == "decisions":
            experiments.decisions(tumours, results)
        elif name == "features":
            experiments.features(
                tumours, results, repeats=1 if quick else 10, folds=5 if quick else 10
            )
        elif name == "learning":
            experiments.learning(tumours, results, draws=4 if quick else 200)
        print(f"{name}: done in {time.perf_counter() - started:.0f} s")


def _figures(arguments: argparse.Namespace) -> None:
    from cancer_ann import data, figures

    for path in figures.draw_all(data.load(), arguments.results, arguments.images):
        print(f"  {path}")


def _report(arguments: argparse.Namespace) -> None:
    from cancer_ann import report

    changed = report.update_readme(Path("README.md"), RESULTS, check=arguments.check)
    if arguments.check and changed:
        raise SystemExit("README.md does not match results/. Run `cancer-ann report`.")
    print("README.md is up to date" if not changed else "README.md updated")


def main() -> None:
    from cancer_ann.experiments import EXPERIMENTS

    parser = argparse.ArgumentParser(prog="cancer-ann", description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("run", help="run one experiment, or all seven (about a minute)")
    run.add_argument("experiment", choices=(*EXPERIMENTS, "all"))
    run.add_argument("--quick", action="store_true", help="a small version, to see that it runs")
    run.add_argument("--results", type=Path, default=RESULTS, help="where to write the numbers")
    run.set_defaults(run=_run)
    figures = commands.add_parser("figures", help="draw the figures of the README")
    figures.add_argument("--results", type=Path, default=RESULTS)
    figures.add_argument("--images", type=Path, default=IMAGES)
    figures.set_defaults(run=_figures)
    report = commands.add_parser("report", help="write the numbers of results/ into the README")
    report.add_argument("--check", action="store_true", help="fail if the README is out of date")
    report.set_defaults(run=_report)
    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
