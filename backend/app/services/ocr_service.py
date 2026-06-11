import torch

from ml.inference.predict import predict_bytes
from ml.training.model import CRNN, Vocabulary


class OCRService:
    def __init__(self, model: CRNN, vocab: Vocabulary, device: torch.device):
        self.model = model
        self.vocab = vocab
        self.device = device

    def predict(self, image_bytes: bytes) -> str:
        return predict_bytes(image_bytes, self.model, self.vocab, self.device)
