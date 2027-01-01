install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	python3 -m pdb fly_in.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

	find data/processed -mindepth 1 -delete
	find data/output -mindepth 1 -delete

lint:
	flake8 src
	mypy src --explicit-package-bases --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs