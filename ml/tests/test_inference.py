import io

import torch
from PIL import Image

from ml.inference.predict import _tensor_from_image, predict_bytes
from ml.training.model import CRNN, Vocabulary


def _make_vocab() -> Vocabulary:
    return Vocabulary.from_labels(["hello world"])


def _make_model(vocab: Vocabulary) -> CRNN:
    model = CRNN(vocab_size=len(vocab))
    model.eval()
    return model


def _synthetic_png() -> bytes:
    img = Image.new("L", (128, 32), color=200)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_model_output_shape():
    vocab = _make_vocab()
    model = _make_model(vocab)
    x = torch.zeros(2, 1, 32, 128)
    with torch.no_grad():
        out = model(x)
    T, B, V = out.shape
    assert B == 2
    assert V == len(vocab)
    assert T > 0


def test_preprocess_shape():
    img = Image.new("RGB", (200, 50))
    tensor = _tensor_from_image(img)
    assert tensor.shape == (1, 1, 32, 128)


def test_predict_bytes_returns_string():
    vocab = _make_vocab()
    model = _make_model(vocab)
    device = torch.device("cpu")
    result = predict_bytes(_synthetic_png(), model, vocab, device)
    assert isinstance(result, str)
