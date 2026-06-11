import base64
import io

from PIL import Image


def _make_png_bytes() -> bytes:
    img = Image.new("L", (128, 32), color=200)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_predict_valid_png(test_client):
    png = _make_png_bytes()
    response = test_client.post(
        "/predict",
        files={"file": ("word.png", png, "image/png")},
    )
    assert response.status_code == 200
    assert "text" in response.json()


def test_predict_invalid_format(test_client):
    response = test_client.post(
        "/predict",
        files={"file": ("doc.pdf", b"%PDF-fake", "application/pdf")},
    )
    assert response.status_code == 422


def test_predict_base64_valid(test_client):
    png = _make_png_bytes()
    encoded = base64.b64encode(png).decode()
    response = test_client.post("/predict-base64", json={"image": encoded})
    assert response.status_code == 200
    assert response.json()["text"] == "mock_text"


def test_predict_base64_invalid(test_client):
    response = test_client.post(
        "/predict-base64", json={"image": "not-valid-base64!!!"}
    )
    assert response.status_code == 422
