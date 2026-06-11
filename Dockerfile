FROM python:3.12-slim

WORKDIR /app

# CPU-only torch — no MPS/GPU on Render
RUN pip install --no-cache-dir \
    torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml .
COPY ml/ ml/
COPY backend/ backend/

RUN pip install --no-cache-dir \
    -r ml/requirements.txt \
    -r backend/requirements.txt \
    && pip install --no-cache-dir -e . --no-deps

ENV MODEL_PATH=/app/ml/checkpoints/best_model.pth \
    VOCAB_PATH=/app/ml/exports/vocabulary.json

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
