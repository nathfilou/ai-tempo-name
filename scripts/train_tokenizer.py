"""Train a byte-level BPE tokenizer from local UTF-8 text files."""
import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--output", default="artifacts/tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=8192)
    args = p.parse_args()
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
    tokenizer.train(args.files, trainer)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    print(f"Saved {out}; vocab={tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()
