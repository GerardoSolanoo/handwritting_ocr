import io
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from ml.training.model import CRNN, Vocabulary

IMG_H, IMG_W = 32, 128

_preprocess = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMG_H, IMG_W)),
    transforms.ToTensor(),
])


def load_model(
    model_path: str | Path,
    vocab_path: str | Path,
    device: torch.device | str | None = None,
) -> tuple[CRNN, Vocabulary]:
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    vocab = Vocabulary.load(Path(vocab_path))
    model = CRNN(vocab_size=len(vocab)).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab


def _tensor_from_image(img: Image.Image) -> torch.Tensor:
    return _preprocess(img).unsqueeze(0)   # [1, 1, 32, 128]


def predict_image(
    path: str | Path,
    model: CRNN,
    vocab: Vocabulary,
    device: torch.device,
) -> str:
    img = Image.open(path)
    return _run(img, model, vocab, device)


def predict_bytes(
    image_bytes: bytes,
    model: CRNN,
    vocab: Vocabulary,
    device: torch.device,
) -> str:
    img = Image.open(io.BytesIO(image_bytes))
    return _run(img, model, vocab, device)


def _run(img: Image.Image, model: CRNN, vocab: Vocabulary, device: torch.device) -> str:
    tensor = _tensor_from_image(img).to(device)
    with torch.no_grad():
        log_probs = model(tensor)           # [T, 1, vocab_size]
    indices = log_probs[:, 0, :].argmax(dim=1).tolist()
    return vocab.decode(indices)
