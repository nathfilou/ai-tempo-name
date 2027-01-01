"""Prepare leak-resistant pretraining streams with explicit splits and provenance."""
import argparse
import hashlib
import json
import random
import re
import unicodedata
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
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{path}:{line_number}: expected a non-empty text field")
                yield value.strip()
    else:
        text = path.read_text(encoding="utf-8").strip()
        for document in re.split(r"\n\s*\n", text):
            if document.strip():
                yield document.strip()


def normalized_digest(document: str) -> str:
    normalized = unicodedata.normalize("NFKC", document)
    normalized = " ".join(normalized.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_partition(paths):
    documents, seen, duplicates, file_records = [], set(), 0, []
    for name in paths:
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        file_records.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                             "bytes": len(raw)})
        for document in read_documents(path):
            digest = normalized_digest(document)
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            documents.append(document)
    return documents, seen, duplicates, file_records


def encode_documents(documents, tokenizer, eos_id):
    token_ids = []
    for document in documents:
        encoded = tokenizer.encode(document).ids
        if encoded:
            token_ids.extend(encoded)
            token_ids.append(eos_id)
    if not token_ids:
        raise ValueError("A data partition encoded to zero tokens")
    return token_ids


def write_tokens(token_ids, path):
    dtype = np.uint32 if max(token_ids) > 65535 else np.uint16
    np.asarray(token_ids, dtype=dtype).tofile(path)
    return {"tokens": len(token_ids), "dtype": str(np.dtype(dtype)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs="+", help="Legacy input; documents are split by seed")
    source.add_argument("--train-input", nargs="+", help="Pre-separated training files")
    parser.add_argument("--val-input", nargs="+", help="Required with --train-input")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    explicit = args.train_input is not None
    if explicit and not args.val_input:
        parser.error("--val-input is required with --train-input")
    if not explicit and args.val_input:
        parser.error("--val-input can only be used with --train-input")
    if not explicit and not 0 < args.val_ratio < 0.5:
        parser.error("--val-ratio must be > 0 and < 0.5")

    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    tokenizer_bytes = tokenizer_path.read_bytes()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("Tokenizer must define the [EOS] special token")

    if explicit:
        train_docs, train_hashes, train_duplicates, train_files = load_partition(args.train_input)
        val_docs, val_hashes, val_duplicates, val_files = load_partition(args.val_input)
        overlap = train_hashes & val_hashes
        if overlap:
            raise ValueError(f"Train/validation leakage: {len(overlap)} exact normalized "
                             "document(s) appear in both partitions")
        split_method = "explicit_files"
    else:
        docs, _, duplicates, input_files = load_partition(args.input)
        if len(docs) < 2:
            raise ValueError("At least two unique documents are required for a leak-free split")
        order = list(range(len(docs)))
        random.Random(args.seed).shuffle(order)
        val_count = max(1, round(len(order) * args.val_ratio))
        val_indices = set(order[:val_count])
        train_docs = [doc for i, doc in enumerate(docs) if i not in val_indices]
        val_docs = [doc for i, doc in enumerate(docs) if i in val_indices]
        train_duplicates, val_duplicates = 0, 0
        train_files = val_files = input_files
        split_method = "seeded_document_split"

    if not train_docs or not val_docs:
        raise ValueError("Both train and validation partitions must contain documents")
    train_ids = encode_documents(train_docs, tokenizer, eos_id)
    val_ids = encode_documents(val_docs, tokenizer, eos_id)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_meta = write_tokens(train_ids, output / "train.bin")
    val_meta = write_tokens(val_ids, output / "val.bin")
    manifest = {
        "schema_version": 1, "split_method": split_method,
        "seed": args.seed if not explicit else None,
        "validation_ratio": args.val_ratio if not explicit else None,
        "tokenizer": {"path": str(tokenizer_path),
                      "sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
                      "vocab_size": tokenizer.get_vocab_size()},
        "inputs": {"train": train_files, "validation": val_files},
        "duplicates_removed_before_split": duplicates if not explicit else 0,
        "partitions": {
            "train": {"documents": len(train_docs), "duplicates_removed": train_duplicates,
                      **train_meta},
            "validation": {"documents": len(val_docs), "duplicates_removed": val_duplicates,
                           **val_meta}},
        "deduplication": "exact NFKC + whitespace normalization + casefold SHA-256",
        "near_deduplication": False}
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"split={split_method} train_documents={len(train_docs)} val_documents={len(val_docs)}")
    print(f"train_tokens={len(train_ids):,} val_tokens={len(val_ids):,}")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
