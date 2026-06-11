# Handwritten Word Recognition System — Architecture Plan
> CRNN + FastAPI · Proof of Concept

---

## Context

Build an end-to-end OCR pipeline on a fresh directory:
`~/Dev/Proyectos/handwritting_ocr/` 

**Flow:** IAM Words image → CRNN model (CTC loss) → FastAPI service → predicted text

**Target hardware:** Apple Silicon M4 (MPS acceleration). Not production-ready — a complete, reproducible PoC.

**Python version manager:** `pyenv` — versión fijada en `.python-version` en la raíz del proyecto.

**Entorno aislado:** `venv` creado dentro del proyecto en `.venv/` — nunca instalar dependencias en el Python global.

---

## Architectural Decisions

### 1. Cross-package imports (critical)

`backend/app/main.py` must import from `ml/inference/predict.py`. Solution: single root-level `pyproject.toml` that installs both `ml` and `backend` as editable packages via `pip install -e .`. No `sys.path` hacks.

### 2. CTC decoder

Greedy decode only (collapse consecutive duplicates, remove blanks). Sufficient for PoC; beam search adds complexity without meaningful benefit.

### 3. Vocabulary

Build from all unique characters in training labels. Blank token `<blank>` at index 0 (CTC convention). Saved to `ml/exports/vocabulary.json`.

### 4. CRNN architecture

```
Input: [B, 1, 32, 128]  (grayscale, height=32, width=128)
  → 4 CNN conv blocks (Conv + BN + ReLU + MaxPool)
  → AdaptiveAvgPool2d((1, None))  — collapses H to 1
  → Squeeze H, permute to [T, B, 512]
  → BiLSTM (2 layers, hidden=256, dropout=0.3) → output [T, B, 512]
  → Linear(512, vocab_size) + log_softmax
Output: [T, B, vocab_size]
```

Pooling schedule to get T=32 from W=128: 4 × MaxPool(2,2) → W=8, but use `AdaptiveAvgPool2d((1, None))` only for H. For W, end up with ~32 time steps suitable for word labels (1–20 chars).

### 5. MPS + CTC fallback

PyTorch `CTCLoss` may fail on MPS. Move loss computation to CPU if needed:

```python
loss = criterion(log_probs.cpu(), targets.cpu(), input_lengths.cpu(), target_lengths.cpu())
```

---

## Implementation Sequence

### Phase 1 — Foundation

1. `.python-version` — fija la versión de Python vía `pyenv` (`pyenv local 3.12.x`)
2. `.venv/` — entorno virtual creado con `python -m venv .venv` y activado con `source .venv/bin/activate`
3. `pyproject.toml` — root package config, makes all imports work
4. `ml/requirements.txt` and `backend/requirements.txt`
5. `Makefile`
6. All `__init__.py` stubs:
   - `ml/`, `ml/dataset/`, `ml/training/`, `ml/inference/`, `ml/tests/`
   - `backend/`, `backend/app/`, `backend/app/api/`, `backend/app/schemas/`, `backend/app/services/`, `backend/tests/`
7. Directory stubs: `ml/checkpoints/.gitkeep`, `ml/exports/.gitkeep`, `data/iam_words/.gitkeep`, `docs/.gitkeep`

### Phase 2 — ML Core

6. `ml/training/model.py` — `Vocabulary` class + `CRNN` model
7. `ml/dataset/prepare_dataset.py` — IAM parsing and CSV generation
8. `ml/training/train.py` — dataset, dataloader, training loop
9. `ml/inference/predict.py` — model loading and prediction functions

### Phase 3 — Backend

10. `backend/app/schemas/predict.py` — Pydantic models
11. `backend/app/services/ocr_service.py` — wraps inference module
12. `backend/app/api/routes.py` — `/health`, `/predict`, `/predict-base64`
13. `backend/app/main.py` — lifespan model loading, `create_app()` factory

### Phase 4 — Tests

14. `ml/tests/test_dataset.py` — vocab encode/decode/roundtrip/CTC collapse
15. `ml/tests/test_inference.py` — model output shape, preprocess shape, `predict_bytes`
16. `backend/tests/conftest.py` — mock OCR service fixture
17. `backend/tests/test_health.py` — `GET /health`
18. `backend/tests/test_predict.py` — `POST /predict`, invalid format, base64

### Phase 5 — Docs

19. `README.md` — IAM dataset download instructions, quickstart, curl examples

---

## File Details

### `.python-version`

```
3.12.9
```

Generado con `pyenv local 3.12.9` en la raíz del proyecto. `pyenv` lee este archivo automáticamente al entrar al directorio, garantizando que todos usen exactamente la misma versión.

> Prerequisito: tener pyenv instalado y la versión disponible (`pyenv install 3.12.9`).

---

### `.venv/` — entorno virtual

No es un archivo sino un directorio. Se crea una sola vez:

```bash
# Con pyenv activo (verifica con: python --version)
python -m venv .venv

# Activar (siempre antes de trabajar)
source .venv/bin/activate

# Instalar todo
pip install -e . --break-system-packages
pip install -r ml/requirements.txt
pip install -r backend/requirements.txt
```

El directorio `.venv/` va en `.gitignore`. Nunca se versiona.

---

### `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.backends.legacy:build"

[project]
name = "handwriting-ocr"
version = "0.1.0"
requires-python = ">=3.12"

[tool.setuptools.packages.find]
where = ["."]
include = ["ml*", "backend*"]

[tool.pytest.ini_options]
testpaths = ["ml/tests", "backend/tests"]

[tool.ruff]
line-length = 88
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I"]
```

---

### `ml/training/model.py` — key signatures

```python
class Vocabulary:
    BLANK_TOKEN = "<blank>"

    def __init__(self, chars: list[str] | None = None): ...

    @classmethod
    def from_labels(cls, labels: list[str]) -> "Vocabulary": ...

    def encode(self, text: str) -> list[int]: ...
    def decode(self, indices: list[int]) -> str: ...  # CTC collapse logic here
    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> "Vocabulary": ...

    def __len__(self) -> int: ...


class CRNN(nn.Module):
    def __init__(self, vocab_size: int, img_height: int = 32, img_width: int = 128): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
    # x: [B, 1, 32, 128] → output: [T, B, vocab_size]
```

---

### `ml/dataset/prepare_dataset.py` — key functions

```python
def parse_words_txt(words_txt_path: Path) -> list[dict]: ...
# Skips lines starting with # and lines where segmentation == 'err'

def build_image_path(word_id: str, words_dir: Path) -> Path: ...
# a01-000u-00-00 → words_dir/a01/a01-000u/a01-000u-00-00.png

def filter_and_sample(records, max_samples=10000, seed=42) -> list[dict]: ...
def split_records(records, train_ratio=0.8, val_ratio=0.1, seed=42): ...
def write_csv(records, output_path: Path) -> None: ...
# Writes image_path,label CSV with paths relative to project root
```

---

### `ml/training/train.py` — key pieces

```python
class IAMWordDataset(Dataset):
    # Returns (image_tensor [1,32,128], encoded_label list[int], label_length int)

def collate_fn(batch) -> tuple:
    # Returns (images [B,1,32,128], targets_flat IntTensor, input_lengths [B], target_lengths [B])
    # targets_flat is concatenated (not padded) — required by CTCLoss

class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4): ...
    def step(self, val_loss: float) -> bool: ...

# Config: batch_size=64, epochs=20, lr=1e-3
# Device: 'mps' if torch.backends.mps.is_available() else 'cpu'
# Saves: ml/checkpoints/best_model.pth, ml/exports/vocabulary.json, ml/exports/training_metrics.json
```

---

### `ml/inference/predict.py` — key signatures

```python
def load_model(model_path, vocab_path, device=None) -> tuple[CRNN, Vocabulary]: ...
def predict_image(path, model, vocab, device) -> str: ...
def predict_bytes(image_bytes, model, vocab, device) -> str: ...
# No globals — model/vocab passed as params for testability and FastAPI state compatibility
```

---

### `backend/app/main.py` — testable factory pattern

```python
def create_app(ocr_service=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if ocr_service is not None:
            app.state.ocr_service = ocr_service
        else:
            model, vocab = load_model(MODEL_PATH, VOCAB_PATH)
            app.state.ocr_service = OCRService(model, vocab, device)
        yield
    ...

app = create_app()  # module-level, for uvicorn
# Paths configurable via env vars: MODEL_PATH, VOCAB_PATH
```

---

### `backend/app/api/routes.py` — endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | `{"status": "ok"}` |
| `POST` | `/predict` | Multipart file; validates `image/jpeg` or `image/png` only |
| `POST` | `/predict-base64` | JSON `{"image": "<base64>"}`, Pydantic validates base64 |

---

### `backend/app/schemas/predict.py`

```python
class PredictBase64Request(BaseModel):
    image: str  # base64; validated with field_validator

class PredictResponse(BaseModel):
    text: str

class HealthResponse(BaseModel):
    status: str
```

---

## Non-Obvious Details

- **`.python-version` fija la versión exacta** — `pyenv` lo lee automáticamente al entrar al directorio. Sin esto, distintas máquinas pueden usar versiones diferentes de Python 3.12.x con comportamientos distintos.
- **`.venv/` siempre dentro del proyecto** — facilita que herramientas como VS Code, PyCharm y Claude Code lo detecten automáticamente. Nunca crear el venv fuera del directorio raíz.
- **`pip install -e .` dentro del venv activado** — instala `ml` y `backend` como paquetes editables, resolviendo todos los cross-package imports sin `sys.path` hacks.

- **Vocabulary saved before training loop starts** — `train.py` saves `vocabulary.json` immediately after building vocab from training labels, so the API can load it independently of checkpoints.
- **Model checkpoint format:** `{"epoch", "model_state_dict", "optimizer_state_dict", "val_loss", "vocab_size"}` — `load_model` reads `vocab_size` from the vocabulary file, not the checkpoint, so it can instantiate `CRNN(vocab_size)` before loading the state dict.
- **`ToTensor()` already normalizes** `[0, 255] → [0.0, 1.0]`. No separate `Normalize` transform needed.
- **`CTCLoss(zero_infinity=True)`** silently skips invalid sequences (target longer than T). Essential with variable-length word labels.
- **`AdaptiveAvgPool2d((1, None))`** after CNN blocks collapses H to exactly 1 regardless of rounding, making the model robust to non-standard input heights.
- **IAM dataset must be downloaded manually** from [fki.tic.heia-fr.ch](https://fki.tic.heia-fr.ch). Place `words.txt` and `words/` folder under `data/iam_words/`.

---

## Verification Steps

```bash
# 0. Entorno
pyenv local 3.12.9           # crea .python-version
python -m venv .venv          # crea entorno aislado
source .venv/bin/activate     # activa (prompt cambia a (.venv))
python --version              # debe mostrar Python 3.12.9
pip install -e . --break-system-packages
pip install -r ml/requirements.txt
pip install -r backend/requirements.txt
# 1. Dataset prep
make prepare
# → should produce data/iam_words/train.csv, val.csv, test.csv with ~4000/500/500 rows

# 2. Model shape test
pytest ml/tests/test_inference.py::test_model_output_shape
# → verifies CRNN output is [T, B, vocab_size]

# 3. Training
make train
# → should print epoch loss/CER, checkpoint saved to ml/checkpoints/best_model.pth

# 4. API smoke test
make api &
curl http://localhost:8000/health
curl -F "file=@some_word.png" http://localhost:8000/predict

# 5. Full test suite
pytest
# → target >80% coverage

# 6. Lint
ruff check .
# → zero errors
```