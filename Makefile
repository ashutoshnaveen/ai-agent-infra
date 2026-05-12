.PHONY: install serve test lint clean docker-build docker-run

install:
	pip install -r requirements.txt

serve:
	PYTHONPATH=. uvicorn src.serving.api:app --host 0.0.0.0 --port 8000 --reload

test:
	PYTHONPATH=. pytest tests/ -v --tb=short

test-cov:
	PYTHONPATH=. pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	ruff check src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage

docker-build:
	docker build -t ai-agent-infra .

docker-run:
	docker-compose up -d

docker-stop:
	docker-compose down

health:
	curl -s http://localhost:8000/health | python3 -m json.tool

query:
	curl -s -X POST http://localhost:8000/agent/query \
		-H "Content-Type: application/json" \
		-d '{"query": "$(Q)", "use_tools": true}' | python3 -m json.tool
