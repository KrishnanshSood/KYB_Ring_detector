# Uses `uv run` when uv is installed, otherwise the active Python environment.
RUN := $(shell command -v uv >/dev/null 2>&1 && echo "uv run ringdetect" || echo "python -m ringdetect")
PYTEST := $(shell command -v uv >/dev/null 2>&1 && echo "uv run pytest" || echo "python -m pytest")

FROM ?= 2026-11-01
TO   ?= 2026-11-01

.PHONY: synth eval fetch detect report test lint

synth:
	$(RUN) synth

eval:
	$(RUN) eval --preset default
	$(RUN) eval --preset realistic

fetch:
	$(RUN) fetch --from $(FROM) --to $(TO)

detect:
	$(RUN) detect

report:
	$(RUN) report

test:
	$(PYTEST)

lint:
	ruff check src tests
