PYTHON = python3
UV = uv
SRC = src

install:
	$(UV) sync

run:
	@$(UV) run $(PYTHON) -m $(SRC)

debug:
	$(PYTHON) -m pdb $(SRC)

clean:
	@rm -rf src/__pycache__ data/.DS_Store data/raw/.DS_Store .DS_Store data/raw/vllm-demo/.DS_Store src/.DS_Store

# lint:
# 	@flake8 . --exclude=
# 	@mypy .  --exclude '' --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs 