.PHONY: install check test reproduce serve

install:
	pip install -c constraints.txt -e ".[dev,serve]"

check:
	ruff check .
	ruff format --check .
	mypy

test:
	pytest --cov=govtype

reproduce:  ## Rebuild every number, model file and figure (about five minutes on two cores)
	govtype experiment
	govtype train
	govtype figures

serve:
	govtype serve
