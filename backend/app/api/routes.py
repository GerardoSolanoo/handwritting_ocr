import base64

from fastapi import APIRouter, HTTPException, Request, UploadFile

from backend.app.schemas.predict import (
    HealthResponse,
    PredictBase64Request,
    PredictResponse,
)

router = APIRouter()

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/predict", response_model=PredictResponse)
async def predict(request: Request, file: UploadFile) -> PredictResponse:
    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail="Only image/jpeg and image/png are supported",
        )
    image_bytes = await file.read()
    text = request.app.state.ocr_service.predict(image_bytes)
    return PredictResponse(text=text)


@router.post("/predict-base64", response_model=PredictResponse)
async def predict_base64(
    request: Request, body: PredictBase64Request
) -> PredictResponse:
    image_bytes = base64.b64decode(body.image)
    text = request.app.state.ocr_service.predict(image_bytes)
    return PredictResponse(text=text)
