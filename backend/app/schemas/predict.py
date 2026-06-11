import base64

from pydantic import BaseModel, field_validator


class PredictBase64Request(BaseModel):
    image: str

    @field_validator("image")
    @classmethod
    def validate_base64(cls, v: str) -> str:
        try:
            base64.b64decode(v, validate=True)
        except Exception:
            raise ValueError("image must be valid base64")
        return v


class PredictResponse(BaseModel):
    text: str


class HealthResponse(BaseModel):
    status: str
