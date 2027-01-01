"""Train a byte-level BPE tokenizer from plain text or JSONL corpus files."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def iter_training_text(files):
    for filename in files:
        path = Path(filename)
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                    text = record.get("text") if isinstance(record, dict) else None
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(
                            f"{path}:{line_number}: expected a JSON object with non-empty 'text'"
                        )
                    yield text
        else:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield line.rstrip("\\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--output", default="artifacts/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    if args.vocab_size < 260:
        parser.error("--vocab-size must be at least 260 for the byte-level alphabet")
    for name in args.files:
        if not Path(name).is_file():
            raise FileNotFoundError(name)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(iter_training_text(args.files), trainer=trainer)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    print(f"Saved {out}; vocab={tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()
