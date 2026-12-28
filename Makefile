# Shortcuts. Every target is also explained in README.md.
# (On Windows without `make`, use: python run_all.py)

PY = .venv/bin/python

.PHONY: all quick setup data test experiment charts demo compare clean

all:            ## everything: setup, data, tests, full experiment, charts (~5 min)
	python3 run_all.py

quick:          ## everything, but small and fast (~1 min)
	python3 run_all.py --quick

setup:          ## create .venv and install requirements
	python3 -m venv .venv && $(PY) -m pip install -r requirements.txt

data:           ## download + verify the NSL-KDD dataset
	$(PY) -m poisonguard.data

test:           ## run the automated tests
	$(PY) -m pytest

experiment:     ## run the full experiment and draw the charts
	$(PY) -m poisonguard.experiment && $(PY) -m poisonguard.charts

charts:         ## redraw the charts from results/summary.csv
	$(PY) -m poisonguard.charts

demo:           ## the 3-step live demo
	$(PY) -m poisonguard.demo

compare:        ## every defence side by side
	$(PY) -m poisonguard.demo --compare

clean:          ## delete caches and quick results (keeps the real results)
	rm -rf .pytest_cache results/quick __pycache__ */__pycache__
