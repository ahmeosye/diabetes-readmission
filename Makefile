.PHONY: install data train serve test lint docker-build docker-up clean

install:
	uv sync

data:
	python scripts/download_data.py

train:
	python scripts/train.py --config configs/training.yaml

serve:
	MODEL_VERSION=v0.1.0 uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest -v

lint:
	ruff check src/ api/ scripts/ tests/

docker-build:
	docker build -t diabetes-readmission:latest .

docker-up:
	docker compose up

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
