.PHONY: help install install-dev format lint typecheck test test-cov clean run run-eval docs

# Default target
help:
	@echo "Available targets:"
	@echo "  install     - Install the package"
	@echo "  install-dev - Install with development dependencies"
	@echo "  format      - Format code with black and ruff"
	@echo "  lint        - Run ruff linter"
	@echo "  typecheck   - Run mypy type checker"
	@echo "  test        - Run pytest"
	@echo "  test-cov    - Run pytest with coverage"
	@echo "  clean       - Clean temporary files"
	@echo "  run         - Run training with default CartPole config"
	@echo "  run-eval    - Run evaluation"
	@echo "  docs        - Build documentation"

# Installation
install:
	python -m pip install -e .

install-dev:
	python -m pip install -e ".[dev]"

# Code quality
format:
	python -m black wavejepa tests examples
	python -m ruff check --fix wavejepa tests examples

lint:
	python -m ruff check wavejepa tests examples

typecheck:
	python -m mypy wavejepa

# Testing
test:
	python -m pytest tests/ -v

test-cov:
	python -m pytest tests/ --cov=wavejepa --cov-report=term-missing --cov-report=html

# Cleanup
clean:
	python -c "import shutil; import os; [shutil.rmtree(p, ignore_errors=True) for p in ['build', 'dist', '*.egg-info', '__pycache__', '.pytest_cache', '.mypy_cache', '.coverage', 'htmlcov']]"
	find . -type f -name "*.pyc" -delete 2>nul || true
	find . -type d -name "__pycache__" -delete 2>nul || true

# Running
run:
	python -m wavejepa.cli.train --config examples/config_cartpole.yaml

run-eval:
	python -m wavejepa.cli.eval --config examples/config_cartpole.yaml

# Documentation
docs:
	@echo "Documentation files:"
	@echo "  README.md"
	@echo "  ARCHITECTURE.md"
	@echo "  CONTRIBUTING.md"

# Development workflow
dev-setup: install-dev
	pre-commit install

# Full check (CI-like)
check: format lint typecheck test

# Quick development check
quick-check: lint typecheck
