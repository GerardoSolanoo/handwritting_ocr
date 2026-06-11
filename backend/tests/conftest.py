import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app


class MockOCRService:
    def predict(self, image_bytes: bytes) -> str:
        return "mock_text"


@pytest.fixture
def mock_ocr_service():
    return MockOCRService()


@pytest.fixture
def test_client(mock_ocr_service):
    app = create_app(ocr_service=mock_ocr_service)
    with TestClient(app) as client:
        yield client
