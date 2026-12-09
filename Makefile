.PHONY: test demo bench fault-replay shadow-demo dual-bench serve

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m brine_cell_align.cli demo

bench:
	PYTHONPATH=src python3 -m brine_cell_align.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=src python3 -m brine_cell_align.cli fault-replay

shadow-demo:
	PYTHONPATH=src python3 -m brine_cell_align.cli shadow-demo

dual-bench:
	PYTHONPATH=src python3 -m brine_cell_align.cli dual-bench --items 800 --batch-size 40

serve:
	PYTHONPATH=src python3 -m brine_cell_align.cli serve --host 0.0.0.0 --port 8000
