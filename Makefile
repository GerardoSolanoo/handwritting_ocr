.PHONY: prepare train api frontend

prepare:
	python ml/dataset/prepare_dataset.py

train:
	python ml/training/train.py

api:
	uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

frontend:
	cd frontend && npm run dev
