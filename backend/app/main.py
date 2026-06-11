import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.services.ocr_service import OCRService

MODEL_PATH = os.environ.get("MODEL_PATH", "ml/checkpoints/best_model.pth")
VOCAB_PATH = os.environ.get("VOCAB_PATH", "ml/exports/vocabulary.json")


def create_app(ocr_service=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if ocr_service is not None:
            app.state.ocr_service = ocr_service
        else:
            from ml.inference.predict import load_model

            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            model, vocab = load_model(MODEL_PATH, VOCAB_PATH, device)
            app.state.ocr_service = OCRService(model, vocab, device)
        yield

    application = FastAPI(title="Handwriting OCR", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()
