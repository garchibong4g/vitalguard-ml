.PHONY: help install test lint format clean

help:
	@echo "Available targets:"
	@echo "  install   - Install dependencies"
	@echo "  test      - Run tests"
	@echo "  lint      - Run linting"
	@echo "  format    - Format code"
	@echo "  clean     - Clean build artifacts"

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v --cov=src

lint:
	python -m pylint src/ --exit-zero
	python -m flake8 src/ --exit-zero

format:
	python -m black src/ tests/
	python -m isort src/ tests/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ .coverage htmlcov/
