# DRAFT - research code, results unreviewed.
.PHONY: install engine model test parity sensitivity engine-parity speed report
install:
	python -m pip install -e .[test]
engine:
	cargo build --release
model:
	python -m tinyinfer.download
test:
	python -m pytest -rs
parity:
	python -m bench.parity
sensitivity:
	python -m bench.parity_sensitivity
engine-parity:
	python -m bench.engine_parity
speed:
	python -m bench.engine_speed threads
	python -m bench.engine_speed steps
report:
	python -m bench.report
