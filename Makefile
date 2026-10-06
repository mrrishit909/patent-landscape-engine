export DATABASE_URL ?= postgresql://app:app-dev-only@127.0.0.1:55350/app
PY = ./venv/bin/python
BASE = http://127.0.0.1:8350

bootstrap:      ## local virtualenv + database container
	python3 -m venv venv && ./venv/bin/pip install -q -r requirements-dev.txt
	docker compose up -d db
seed:           ## migrate and load the synthetic world (no-op if already seeded)
	$(PY) -m pl.seed --if-empty
dev:            ## API with reload on :8350, jobs run by a local worker
	($(PY) -m core.jobs pl.api &) && $(PY) -m uvicorn pl.api:app --reload --port 8350
test:
	$(PY) -m pytest --cov=pl --cov=core --cov-report=term-missing
demo:           ## the full stack in Docker, then the demo scenario against it
	docker compose up --build -d --wait && $(PY) -m core.scenario $(BASE)
load-test:      ## run `make demo` first
	$(PY) -m core.loadtest $(BASE) ipteam-viewer-demo 32 10 "GET /v1/patents/US10400021/graph" "GET /v1/assignees/Kestrel%20Motors/portfolio" 
evaluate:       ## held-out corpora -> docs/evaluation.md
	$(PY) -m pl.evaluate > docs/evaluation.md
reset:          ## drop all data (volume included)
	docker compose down -v
.PHONY: bootstrap seed dev test demo load-test evaluate reset
