# Common tasks. PROFILE selects the Databricks CLI profile (databricks auth profiles).
PROFILE ?= DEFAULT
TARGET ?= dev
PY = .venv/bin/python
BUNDLE = databricks --profile $(PROFILE) bundle

.PHONY: install lint test deploy app-build app-deploy app-grants app-local smoke monitoring gate clean

install:  ## Create .venv and install the framework with all extras (uses your configured package index)
	uv venv --python 3.12 .venv
	uv pip install --python .venv -e ".[langgraph,app,dev]"

lint:
	.venv/bin/ruff check .

test:  ## Unit tests (no workspace needed)
	.venv/bin/pytest -q

deploy: app-build  ## Deploy the backend (schema, model service, Lakebase, experiment, jobs, app)
	$(BUNDLE) deploy -t $(TARGET)

app-build:  ## Copy the framework package next to the app (the app runs the same code as the tests)
	rm -rf apps/showcase/framework
	cp -R framework apps/showcase/framework
	find apps/showcase/framework -name __pycache__ -prune -exec rm -rf {} +

app-deploy: deploy  ## Deploy and start the showcase app
	$(BUNDLE) run -t $(TARGET) showcase

app-grants:  ## Least-privilege grants for the app's service principal
	DATABRICKS_CONFIG_PROFILE=$(PROFILE) $(PY) scripts/grant_app_access.py --target $(TARGET)  # after the app's first turn, so trace tables exist

app-local:  ## Run the showcase app locally on port 3001 against your workspace
	cd apps/showcase && PYTHONPATH=../.. DATABRICKS_CONFIG_PROFILE=$(PROFILE) ../../.venv/bin/uvicorn app:app --port 3001 --reload

smoke:  ## Live end-to-end check of every backend capability
	DATABRICKS_CONFIG_PROFILE=$(PROFILE) $(PY) scripts/smoke_test.py --target $(TARGET)

monitoring:  ## Register and start production scorers on the trace experiment
	$(BUNDLE) run -t $(TARGET) start_monitoring

gate:  ## Run the evaluation quality gate job
	$(BUNDLE) run -t $(TARGET) quality_gate

clean:
	rm -rf apps/showcase/framework dist build .pytest_cache mlruns mlflow.db
