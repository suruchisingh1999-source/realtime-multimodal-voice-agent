# Shortcuts. On Windows without make, run the commands after each colon line directly.
.PHONY: setup run test bench bench-barge ablation vad report all-evidence

setup:
	pip install -r requirements.txt && python scripts/download_model.py

run:
	python -m server.main

test:
	python -m pytest -q

bench:            # server must be running
	python -m bench.run_bench --runs 5

bench-barge:      # server must be running
	python -m bench.run_bench --runs 2 --barge-in

ablation:
	python -m bench.ablation_vision --repeats 3

vad:
	python -m bench.vad_eval

report:
	python -m bench.report results/bench-*.jsonl
