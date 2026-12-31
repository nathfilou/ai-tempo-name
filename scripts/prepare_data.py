"""Encode plain text or JSONL records into flat uint16 token streams."""
import argparse
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer


def read_text(path: Path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                value = obj.get("text")
                if isinstance(value, str) and value.strip():
                    yield value
    else:
        yield path.read_text(encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    p.add_argument("--output-dir", default="data")
    p.add_argument("--val-ratio", type=float, default=0.02)
    args = p.parse_args()
    if not 0 <= args.val_ratio < 0.5:
        raise ValueError("val-ratio must be in [0, 0.5)")
    tok = Tokenizer.from_file(args.tokenizer)
    ids = []
    for name in args.input:
        for text in read_text(Path(name)):
            ids.extend(tok.encode(text).ids)
    if not ids:
        raise ValueError("No text found. Expected .txt or JSONL records with a 'text' field.")
    if max(ids) > 65535:
        raise ValueError("Tokenizer vocabulary too large for uint16; use uint32.")
    split = max(1, int(len(ids) * (1 - args.val_ratio)))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.asarray(ids[:split], dtype=np.uint16).tofile(out / "train.bin")
    np.asarray(ids[split:], dtype=np.uint16).tofile(out / "val.bin")
    print(f"tokens={len(ids):,} train={split:,} val={len(ids)-split:,}")


if __name__ == "__main__":
    main()
