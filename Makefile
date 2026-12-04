# DRAFT - research code, results unreviewed.
.PHONY: install model test parity sensitivity report
install:
	python -m pip install -e .[test]
model:
	python -m tinyinfer.download
test:
	python -m pytest -rs
parity:
	python -m bench.parity
sensitivity:
	python -m bench.parity_sensitivity
report:
	python -m bench.report
