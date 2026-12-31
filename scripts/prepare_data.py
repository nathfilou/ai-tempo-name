"""Encode independent documents and split by document to prevent validation leakage."""
import argparse
import json
import random
import re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer


def read_documents(path: Path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                value = record.get("text") if isinstance(record, dict) else None
                if isinstance(value, str) and value.strip():
                    yield value.strip()
    else:
        text = path.read_text(encoding="utf-8").strip()
        # Blank-line separated paragraphs become independent samples, allowing a single
        # plain-text corpus to be split without placing its tail in validation.
        for document in re.split(r"\\n\\s*\\n", text):
            if document.strip():
                yield document.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.val_ratio < 0.5:
        raise ValueError("val-ratio must be > 0 and < 0.5")

    tokenizer = Tokenizer.from_file(args.tokenizer)
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("Tokenizer must define the [EOS] special token")

    documents = []
    for name in args.input:
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        documents.extend(read_documents(path))
    if len(documents) < 2:
        raise ValueError("At least two independent documents are required for a leak-free split")

    order = list(range(len(documents)))
    random.Random(args.seed).shuffle(order)
    val_count = max(1, round(len(order) * args.val_ratio))
    val_indices = set(order[:val_count])
    train_ids, val_ids = [], []
    for index, document in enumerate(documents):
        encoded = tokenizer.encode(document).ids + [eos_id]
        (val_ids if index in val_indices else train_ids).extend(encoded)

    if not train_ids or not val_ids:
        raise ValueError("Split produced an empty partition")
    if max(train_ids + val_ids) > 65535:
        dtype = np.uint32
    else:
        dtype = np.uint16
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.asarray(train_ids, dtype=dtype).tofile(output / "train.bin")
    np.asarray(val_ids, dtype=dtype).tofile(output / "val.bin")
    print(f"documents={len(documents)} train_tokens={len(train_ids):,} val_tokens={len(val_ids):,}")
    print(f"storage_dtype={np.dtype(dtype)}")


if __name__ == "__main__":
    main()
