import json
from itertools import groupby
from pathlib import Path

import torch
import torch.nn as nn


class Vocabulary:
    BLANK_TOKEN = "<blank>"

    def __init__(self, chars: list[str] | None = None):
        chars = chars or []
        self._chars = [self.BLANK_TOKEN] + [c for c in chars if c != self.BLANK_TOKEN]
        self._char2idx = {c: i for i, c in enumerate(self._chars)}

    @classmethod
    def from_labels(cls, labels: list[str]) -> "Vocabulary":
        chars = sorted(set("".join(labels)))
        return cls(chars)

    def encode(self, text: str) -> list[int]:
        return [self._char2idx[c] for c in text if c in self._char2idx]

    def decode(self, indices: list[int]) -> str:
        # CTC collapse: remove consecutive duplicates, then strip blanks
        collapsed = [k for k, _ in groupby(indices)]
        blank_idx = self._char2idx[self.BLANK_TOKEN]
        return "".join(self._chars[i] for i in collapsed if i != blank_idx)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"chars": self._chars}, f)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        with open(path) as f:
            data = json.load(f)
        chars = [c for c in data["chars"] if c != cls.BLANK_TOKEN]
        return cls(chars)

    def __len__(self) -> int:
        return len(self._chars)


def _cnn_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
    )


class CRNN(nn.Module):
    def __init__(self, vocab_size: int, img_height: int = 32, img_width: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            _cnn_block(1, 64),
            _cnn_block(64, 128),
            _cnn_block(128, 256),
            _cnn_block(256, 512),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            dropout=0.3,
            batch_first=False,
        )
        self.fc = nn.Linear(512, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, H, W]
        x = self.cnn(x)                     # [B, 512, H', W']
        x = self.adaptive_pool(x)           # [B, 512, 1, W'']
        x = x.squeeze(2)                    # [B, 512, W'']
        x = x.permute(2, 0, 1)             # [T, B, 512]
        x, _ = self.rnn(x)                  # [T, B, 512]
        x = self.fc(x)                      # [T, B, vocab_size]
        return torch.log_softmax(x, dim=2)
