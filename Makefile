.PHONY: setup

setup:
	uv python install
	uv sync --locked
	uv run --locked --no-sync pre-commit install
