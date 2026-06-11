# Handwriting OCR

End-to-end handwritten word recognition: IAM Words → CRNN (CTC loss) → FastAPI.

## Prerequisites

- [pyenv](https://github.com/pyenv/pyenv) with Python 3.12.9 installed
- IAM Words dataset (manual download required)

## Dataset Setup

1. Register and download the IAM Words dataset from https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
2. Place the following under `data/iam_words/`:
   - `words.txt` — the annotation file
   - `words/` — the image directory

## Environment Setup

```bash
pyenv local 3.12.9
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r ml/requirements.txt
pip install -r backend/requirements.txt
```

## Quickstart

```bash
# 1. Parse dataset → train/val/test CSVs (~4k/500/500 rows)
make prepare

# 2. Train CRNN (~20 epochs, early stopping)
make train

# 3. Start API
make api
```

## API Usage

```bash
# Health check
curl http://localhost:8000/health

# Predict from file
curl -F "file=@path/to/word.png" http://localhost:8000/predict

# Predict from base64
IMAGE=$(base64 -i path/to/word.png)
curl -X POST http://localhost:8000/predict-base64 \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$IMAGE\"}"
```

## Tests & Lint

```bash
pytest          # full test suite
ruff check .    # lint
```

## Architecture

```
Input [B,1,32,128]
  → 4× CNN block (Conv+BN+ReLU+MaxPool2×2)
  → AdaptiveAvgPool2d((1,None))   ← collapses H to 1
  → BiLSTM (2 layers, hidden=256)
  → Linear + log_softmax
Output [T, B, vocab_size]
```

CTC greedy decode: collapse consecutive duplicates, strip `<blank>` tokens.
