.DEFAULT_GOAL := help
.PHONY: help setup experiments figures report all keras-check test lint format typecheck ci

help: ## Show this list
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

experiments: ## Run the seven experiments (about a minute on a dozen cores, no GPU needed)
	uv run cancer-ann run all

figures: ## Draw the figures of the README from results/
	uv run cancer-ann figures

report: ## Write the numbers of results/ into the README
	uv run cancer-ann report

all: experiments figures report ## Everything, from the data file to the README

keras-check: ## Run the notebook's own Keras code 30 times (installs TensorFlow for this alone)
	uv run checks/keras_replay.py

test: ## Run the tests
	uv run pytest

lint: ## Lint and check the formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix what the linter can fix and reformat
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Check the types
	uv run mypy

ci: lint typecheck test ## Everything the CI runs
	uv run cancer-ann report --check
