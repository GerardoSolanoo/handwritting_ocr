import csv
import random
from pathlib import Path

from PIL import Image, UnidentifiedImageError

DATA_DIR = Path("data/iam_words")
WORDS_TXT = DATA_DIR / "words.txt"
WORDS_DIR = DATA_DIR / "words"


def parse_words_txt(words_txt_path: Path) -> list[dict]:
    records = []
    with open(words_txt_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 9:
                continue
            word_id, _, segmentation = parts[0], parts[1], parts[2]
            if segmentation == "err":
                continue
            label = parts[-1]
            records.append({"word_id": word_id, "label": label})
    return records


def build_image_path(word_id: str, words_dir: Path) -> Path:
    # a01-000u-00-00 → words_dir/a01/a01-000u/a01-000u-00-00.png
    parts = word_id.split("-")
    folder1 = parts[0]
    folder2 = f"{parts[0]}-{parts[1]}"
    return words_dir / folder1 / folder2 / f"{word_id}.png"


def filter_and_sample(
    records: list[dict],
    words_dir: Path,
    max_samples: int = 100000,
    seed: int = 42,
) -> list[dict]:
    valid = []
    for r in records:
        path = build_image_path(r["word_id"], words_dir)
        if not path.exists() or len(r["label"]) == 0:
            continue
        try:
            with Image.open(path) as img:
                img.verify()
        except (UnidentifiedImageError, Exception):
            continue
        valid.append({**r, "image_path": str(path)})
    if len(valid) > max_samples:
        rng = random.Random(seed)
        valid = rng.sample(valid, max_samples)
    return valid


def split_records(
    records: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return (
        shuffled[:n_train],
        shuffled[n_train : n_train + n_val],
        shuffled[n_train + n_val :],
    )


def write_csv(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label"])
        writer.writeheader()
        for r in records:
            writer.writerow({"image_path": r["image_path"], "label": r["label"]})


def main() -> None:
    print("Parsing words.txt…")
    records = parse_words_txt(WORDS_TXT)
    print(f"  Raw records: {len(records)}")

    records = filter_and_sample(records, WORDS_DIR)
    print(f"  Valid records after filtering: {len(records)}")

    train, val, test = split_records(records)
    print(f"  Split → train={len(train)}, val={len(val)}, test={len(test)}")

    write_csv(train, DATA_DIR / "train.csv")
    write_csv(val, DATA_DIR / "val.csv")
    write_csv(test, DATA_DIR / "test.csv")
    print("CSVs written to data/iam_words/")


if __name__ == "__main__":
    main()
