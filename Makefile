# Reproduce every artefact from scratch.
#
#   make all   -> features table, validation report, design shortlist
#
# Ordering is a real dependency chain, not documentation: the shortlist needs
# the surrogate, which needs the features table, which needs the structures.

VENV := .venv/bin
PY   := $(VENV)/python
CACHE := .cache

.PHONY: all setup setup-plm data features validate design test clean clean-cache

all: validate design

# Core install only: no torch, so it cannot be broken by a torch wheel that
# does not exist for your Python yet. Enough for `make test` and `abopt scan`.
setup:
	python3 -m venv .venv
	$(VENV)/pip install -q --upgrade pip
	$(VENV)/pip install -q -e . pytest

# Adds torch + transformers. Needed for `make features` and `abopt scan --plm`.
setup-plm: setup
	$(VENV)/pip install -q -e ".[plm]"

data:
	$(PY) scripts/fetch_data.py

features: data
	@$(PY) -c "import torch" 2>/dev/null || { echo "need torch: run 'make setup-plm'"; exit 1; }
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
