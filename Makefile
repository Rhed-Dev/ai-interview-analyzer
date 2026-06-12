VENV := .venv
PY := $(VENV)/bin/python

.PHONY: install lint type test demo run check

install:
	uv venv --python 3.12 $(VENV)
	uv pip install -e ".[dev]"

lint:
	$(VENV)/bin/ruff check .

type:
	$(VENV)/bin/mypy src

test:
	$(VENV)/bin/pytest -q

check: lint type test

demo:
	$(PY) -m ai_interview_analyzer demo \
		--transcript fixtures/interview_transcript.json \
		--rubric config/rubric.yaml \
		--out artifacts/demo

run:
	$(PY) -m ai_interview_analyzer serve --host 127.0.0.1 --port 8000
