PYTHON = python3
UV = uv
SRC = src

install:
	$(UV) sync

run:
	@$(UV) run $(PYTHON) -m $(SRC) $(ARGS)

debug:
	$(UV) run $(PYTHON) -m pdb -m $(SRC) $(ARGS)

clean:
	@rm -rf src/__pycache__
	@rm -rf src/.mypy_cache

lint:
	@$(UV) run flake8 $(SRC)/
	@$(UV) run mypy $(SRC)/
