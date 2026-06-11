# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

End-to-end handwritten OCR pipeline: IAM Words images → CRNN model (CTC loss) → FastAPI service → predicted text. Target: Apple Silicon M4 (MPS). PoC only.

## Environment Setup

```bash
pyenv local 3.12.9            # pins .python-version (run once)
python -m venv .venv           # create isolated venv (run once)
source .venv/bin/activate      # activate before any work
pip install -e . --break-system-packages
pip install -r ml/requirements.txt
pip install -r backend/requirements.txt
```

`.venv/` lives inside project root — VS Code / PyCharm / Claude Code detect it automatically. Never install into global Python.

## Commands

```bash
make prepare    # parse IAM dataset → train/val/test CSVs
make train      # train CRNN, saves checkpoint + vocab
make api        # start FastAPI server (uvicorn)
pytest          # full test suite
pytest ml/tests/test_inference.py::test_model_output_shape  # single test
ruff check .    # lint
```

## Package Architecture

Single root `pyproject.toml` installs two editable packages: `ml/` and `backend/`. `backend/app/main.py` imports directly from `ml/inference/predict.py` — no `sys.path` hacks.

## ML Core

**CRNN** (`ml/training/model.py`): `[B,1,32,128]` → 4 CNN blocks → `AdaptiveAvgPool2d((1,None))` collapses H to 1 → permute `[T,B,512]` → BiLSTM (2 layers, hidden=256, dropout=0.3) → Linear + log_softmax → `[T,B,vocab_size]`.

**Vocabulary**: Built from training label chars. `<blank>` at index 0. Saved to `ml/exports/vocabulary.json` *before* training loop — API loads it independently of checkpoints.

**CTC**: Greedy decode only (collapse duplicates, strip blanks). Use `CTCLoss(zero_infinity=True)`. On MPS, move loss to CPU: `criterion(log_probs.cpu(), targets.cpu(), ...)`.

**Checkpoint format**: `{epoch, model_state_dict, optimizer_state_dict, val_loss, vocab_size}`. `load_model` reads `vocab_size` from vocabulary file, not checkpoint.

**`collate_fn`**: `targets_flat` is concatenated, not padded — CTCLoss requirement. `ToTensor()` already normalizes to `[0,1]`; no separate Normalize needed.

## Backend

**`create_app(ocr_service=None)`** factory (`backend/app/main.py`): injects mock service in tests, loads real model via lifespan otherwise. Module-level `app = create_app()` for uvicorn. `MODEL_PATH`/`VOCAB_PATH` via env vars.

**`predict.py`** (`ml/inference/predict.py`): no module-level globals — model/vocab passed as params for testability and FastAPI `app.state` compatibility.

**Endpoints**: `GET /health`, `POST /predict` (multipart, jpeg/png only), `POST /predict-base64` (JSON `{image: base64}`).

## Data Setup

Download IAM dataset manually from fki.tic.heia-fr.ch. Place `words.txt` + `words/` under `data/iam_words/`. `make prepare` produces ~4k/500/500 train/val/test rows. Image path convention: `a01-000u-00-00` → `words_dir/a01/a01-000u/a01-000u-00-00.png`. Lines with `#` prefix or `segmentation == 'err'` are skipped.
