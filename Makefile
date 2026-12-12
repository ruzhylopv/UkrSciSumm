.PHONY: setup test jobs jobs-watch

setup:
	uv python install
	uv sync --locked
	uv run --locked --no-sync pre-commit install

test:
	uv run --locked pytest

# JUPITER: your jobs since today (SINCE=YYYY-MM-DD[THH:MM]; ACTIVE=1 hides finished ones), with
# the estimated start of pending jobs and the last log line of running ones.
jobs:
	@ACTIVE=$(ACTIVE) bash scripts/jupiter/jobs.sh $(SINCE)

# make jobs redrawn every EVERY seconds (default 60, please not below 30); Ctrl-C stops it.
jobs-watch:
	@if command -v watch >/dev/null; then \
		watch -t -n $(or $(EVERY),60) "date '+%F %T'; ACTIVE=$(ACTIVE) bash scripts/jupiter/jobs.sh $(SINCE)"; \
	else \
		while true; do clear; date '+%F %T'; ACTIVE=$(ACTIVE) bash scripts/jupiter/jobs.sh $(SINCE); sleep $(or $(EVERY),60); done; \
	fi
