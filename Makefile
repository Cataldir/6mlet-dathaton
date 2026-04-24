.PHONY: install dev test lint type-check security train serve data clean docker

install:
	pip install -e .

dev:
	pip install -e ".[dev,test]"

test:
	pytest tests/ -x --cov=src --cov-report=html --cov-fail-under=60

lint:
	ruff check src/ tests/ evaluation/

format:
	ruff format src/ tests/ evaluation/

type-check:
	mypy src/ --ignore-missing-imports

security:
	bandit -r src/ -c pyproject.toml

train:
	python -m src.models.train

serve:
	uvicorn src.serving.app:app --reload --host 0.0.0.0 --port 8000

data:
	dvc pull

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ .pytest_cache/ .coverage coverage.xml test-results.xml

docker:
	docker compose up --build

eval:
	python -m evaluation.ragas_eval
	python -m evaluation.llm_judge
