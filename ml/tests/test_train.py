import csv
from pathlib import Path

import torch
from PIL import Image

from ml.training.model import Vocabulary
from ml.training.train import IAMWordDataset, levenshtein


def test_levenshtein_identical():
    assert levenshtein("hello", "hello") == 0


def test_levenshtein_empty():
    assert levenshtein("", "") == 0
    assert levenshtein("abc", "") == 3
    assert levenshtein("", "abc") == 3


def test_levenshtein_substitution_insertion_deletion():
    assert levenshtein("ball", "bal") == 1     # deletion
    assert levenshtein("cat", "cut") == 1      # substitution
    assert levenshtein("cat", "cart") == 1     # insertion
    assert levenshtein("kitten", "sitting") == 3


def test_levenshtein_symmetric():
    assert levenshtein("sunday", "saturday") == levenshtein("saturday", "sunday")


def _make_dataset(tmp_path: Path, augment: bool) -> IAMWordDataset:
    img_path = tmp_path / "word.png"
    Image.new("L", (90, 40), color=255).save(img_path)
    csv_path = tmp_path / "train.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label"])
        writer.writeheader()
        writer.writerow({"image_path": str(img_path), "label": "ball"})
    vocab = Vocabulary.from_labels(["ball"])
    return IAMWordDataset(csv_path, vocab, augment=augment)


def test_dataset_shape_without_augment(tmp_path):
    ds = _make_dataset(tmp_path, augment=False)
    img, encoded, length = ds[0]
    assert img.shape == (1, 32, 128)
    assert length == len("ball")
    assert len(encoded) == length


def test_dataset_shape_with_augment(tmp_path):
    ds = _make_dataset(tmp_path, augment=True)
    img, _, _ = ds[0]
    assert img.shape == (1, 32, 128)
    assert img.dtype == torch.float32
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_dataset_without_augment_is_deterministic(tmp_path):
    ds = _make_dataset(tmp_path, augment=False)
    first, _, _ = ds[0]
    second, _, _ = ds[0]
    assert torch.equal(first, second)
