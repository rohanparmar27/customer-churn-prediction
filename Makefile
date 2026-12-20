PY ?= python
export PYTHONPATH := src

.PHONY: install eda train predict test all

install:   ## install dependencies
	$(PY) -m pip install -r requirements.txt

eda:       ## figures + reports/eda_summary.md (downloads the dataset on first run)
	$(PY) -m churn.eda

train:     ## compare models, tune XGBoost, choose threshold, write reports/model_report.md
	$(PY) -m churn.train --n-iter 40

predict:   ## score customers -> predictions.csv
	$(PY) -m churn.predict tests/fixtures/sample.csv -o predictions.csv

test:
	$(PY) -m pytest -q

all: eda train predict
