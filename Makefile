# Reproduce every artefact from scratch.
#
#   make all   -> features table, validation report, design shortlist
#
# Ordering is a real dependency chain, not documentation: the shortlist needs
# the surrogate, which needs the features table, which needs the structures.

VENV := .venv/bin
PY   := $(VENV)/python
CACHE := .cache

.PHONY: all setup data features validate design test clean

all: validate design

setup:
	python3.13 -m venv .venv
	$(VENV)/pip install -q --upgrade pip
	$(VENV)/pip install -q -r requirements.txt pytest

data:
	$(PY) scripts/fetch_data.py

features: data
	$(PY) -m abopt.cli build

validate: features
	$(PY) -m abopt.cli validate --out docs/VALIDATION.txt

design: features
	$(PY) -m abopt.cli design --run-dir runs/latest

test:
	$(VENV)/pytest

clean:
	rm -rf runs/latest data/abbind_features.csv
	# VALIDATION.txt is committed; regenerate it with `make validate`, don't delete it.

clean-cache:
	rm -rf $(CACHE)
