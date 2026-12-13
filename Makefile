PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
CP ?= CP1

.PHONY: setup preflight gen-data check test all hint init-report submit-check clean evaluate
setup:
	@if command -v uv >/dev/null; then uv sync --locked; else python -m venv .venv && .venv/bin/python -m pip install --require-hashes -r requirements.lock; fi
preflight test all init-report submit-check clean:
	$(PYTHON) run.py $@
gen-data:
	$(PYTHON) run.py gen-data
check hint:
	$(PYTHON) run.py $@ $(CP)
evaluate:
	$(PYTHON) evaluate.py
