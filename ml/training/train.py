import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from ml.training.model import CRNN, Vocabulary

TRAIN_CSV = Path("data/iam_words/train.csv")
VAL_CSV = Path("data/iam_words/val.csv")
CHECKPOINT_PATH = Path("ml/checkpoints/best_model.pth")
VOCAB_PATH = Path("ml/exports/vocabulary.json")
METRICS_PATH = Path("ml/exports/training_metrics.json")

BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3
IMG_H, IMG_W = 32, 128


class IAMWordDataset(Dataset):
    def __init__(self, csv_path: Path, vocab: Vocabulary, augment: bool = False):
        import csv

        self.vocab = vocab
        steps = [
            transforms.Grayscale(),
            transforms.Resize((IMG_H, IMG_W)),
        ]
        if augment:
            steps += [
                # fill=255: IAM word crops have white background
                transforms.RandomAffine(
                    degrees=2, translate=(0.02, 0.05), shear=5, fill=255
                ),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        steps.append(transforms.ToTensor())
        self.transform = transforms.Compose(steps)
        self.records: list[dict] = []
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.records.append(row)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        row = self.records[idx]
        img = Image.open(row["image_path"]).convert("L")
        img_tensor = self.transform(img)           # [1, 32, 128]
        label = row["label"]
        encoded = self.vocab.encode(label)
        return img_tensor, encoded, len(encoded)


def collate_fn(batch):
    images, labels, lengths = zip(*batch)
    images = torch.stack(images)                           # [B, 1, 32, 128]
    targets_flat = torch.IntTensor([i for seq in labels for i in seq])
    input_lengths = torch.IntTensor([images.shape[3] // 16] * len(images))
    target_lengths = torch.IntTensor(lengths)
    return images, targets_flat, input_lengths, target_lengths


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


def _build_vocab() -> Vocabulary:
    import csv

    labels = []
    with open(TRAIN_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(row["label"])
    return Vocabulary.from_labels(labels)


def train() -> None:
    device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    print(f"Device: {device}")

    vocab = _build_vocab()
    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    vocab.save(VOCAB_PATH)
    print(f"Vocabulary saved ({len(vocab)} chars) → {VOCAB_PATH}")

    train_ds = IAMWordDataset(TRAIN_CSV, vocab, augment=True)
    val_ds = IAMWordDataset(VAL_CSV, vocab)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    model = CRNN(vocab_size=len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    early_stop = EarlyStopping(patience=5)

    best_val_loss = float("inf")
    metrics = []
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for images, targets, input_lengths, target_lengths in tqdm(
            train_loader, desc=f"Epoch {epoch}/{EPOCHS}"
        ):
            images = images.to(device)
            log_probs = model(images)
            loss = criterion(
                log_probs.cpu(),
                targets.cpu(),
                input_lengths.cpu(),
                target_lengths.cpu(),
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        total_edits = 0
        total_chars = 0
        correct_words = 0
        total_words = 0
        with torch.no_grad():
            for images, targets, input_lengths, target_lengths in val_loader:
                images = images.to(device)
                log_probs = model(images)
                loss = criterion(
                    log_probs.cpu(),
                    targets.cpu(),
                    input_lengths.cpu(),
                    target_lengths.cpu(),
                )
                val_loss += loss.item()

                # val_loader has shuffle=False, so batch order follows val_ds.records;
                # truth must come from the CSV — vocab.decode would CTC-collapse
                # repeated letters ("ball" → "bal")
                preds = log_probs.argmax(dim=2).cpu()      # [T, B]
                for b in range(preds.shape[1]):
                    truth = val_ds.records[total_words]["label"]
                    pred = vocab.decode(preds[:, b].tolist())
                    total_edits += levenshtein(pred, truth)
                    total_chars += len(truth)
                    correct_words += pred == truth
                    total_words += 1
        val_loss /= len(val_loader)
        val_cer = total_edits / max(total_chars, 1)
        word_acc = correct_words / max(total_words, 1)

        print(
            f"  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}"
            f"  val_cer={val_cer:.4f}  word_acc={word_acc:.4f}"
        )
        metrics.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_cer": val_cer,
            "word_acc": word_acc,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "vocab_size": len(vocab),
                },
                CHECKPOINT_PATH,
            )
            print(f"  Checkpoint saved → {CHECKPOINT_PATH}")

        if early_stop.step(val_loss):
            print("Early stopping triggered.")
            break

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {METRICS_PATH}")


if __name__ == "__main__":
    train()
