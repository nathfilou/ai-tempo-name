"""Prepare leak-resistant, assistant-only SFT token streams from conversation JSONL.

Accepted JSONL formats:
  {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
  {"instruction":"...","input":"optional context","output":"..."}

Only assistant response tokens (plus their EOS markers) receive a training label.
All prompt, system, user and tool tokens are masked with -100.
"""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def clean_text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value.strip()


def load_conversations(paths):
    conversations = []
    seen = set()
    duplicates = 0
    for filename in paths:
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                if isinstance(record.get("messages"), list):
                    messages = []
                    for index, message in enumerate(record["messages"]):
                        if not isinstance(message, dict):
                            raise ValueError(f"{path}:{line_number}: message {index} must be an object")
                        role = str(message.get("role", "")).strip().lower()
                        if role not in {"system", "developer", "user", "assistant", "tool"}:
                            raise ValueError(f"{path}:{line_number}: unsupported role {role!r}")
                        messages.append((role, clean_text(message.get("content"), f"{path}:{line_number} content")))
                elif "instruction" in record and "output" in record:
                    instruction = clean_text(record["instruction"], f"{path}:{line_number} instruction")
                    user_text = instruction
                    if isinstance(record.get("input"), str) and record["input"].strip():
                        user_text += "\n" + record["input"].strip()
                    messages = [
                        ("user", user_text),
                        ("assistant", clean_text(record["output"], f"{path}:{line_number} output")),
                    ]
                else:
                    raise ValueError(
                        f"{path}:{line_number}: expected 'messages' or 'instruction'/'output'"
                    )
                if not any(role == "assistant" for role, _ in messages):
                    raise ValueError(f"{path}:{line_number}: conversation has no assistant response")
                canonical = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
                digest = hashlib.sha256(
                    unicodedata.normalize("NFKC", canonical).casefold().encode("utf-8")
                ).hexdigest()
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
                conversations.append(messages)
    return conversations, duplicates


def encode_conversation(messages, tokenizer, bos_id, eos_id):
    tokens = [bos_id]
    labels = [-100]
    for role, content in messages:
        header = tokenizer.encode(f"\n{role.capitalize()}: ", add_special_tokens=False).ids
        body = tokenizer.encode(content, add_special_tokens=False).ids
        tokens.extend(header)
        labels.extend([-100] * len(header))
        tokens.extend(body)
        if role == "assistant":
            labels.extend(body)
            tokens.append(eos_id)
            labels.append(eos_id)
        else:
            labels.extend([-100] * len(body))
    return tokens, labels


def write_split(conversations, tokenizer, bos_id, eos_id, token_path, label_path):
    token_ids, label_ids = [], []
    for messages in conversations:
        tokens, labels = encode_conversation(messages, tokenizer, bos_id, eos_id)
        token_ids.extend(tokens)
        label_ids.extend(labels)
    if not token_ids or not any(value != -100 for value in label_ids):
        raise ValueError(f"No assistant targets were produced for {token_path}")
    dtype = np.uint32 if tokenizer.get_vocab_size() > 65535 else np.uint16
    np.asarray(token_ids, dtype=dtype).tofile(token_path)
    np.asarray(label_ids, dtype=np.int32).tofile(label_path)
    return len(token_ids), sum(value != -100 for value in label_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Conversation JSONL files")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output-dir", default="data/sft")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.val_ratio < 0.5:
        parser.error("--val-ratio must be > 0 and < 0.5")

    tokenizer = Tokenizer.from_file(args.tokenizer)
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer must define [BOS] and [EOS] special tokens")

    conversations, duplicates = load_conversations(args.input)
    if len(conversations) < 2:
        raise ValueError("At least two unique conversations are required for a leak-free split")
    order = list(range(len(conversations)))
    random.Random(args.seed).shuffle(order)
    val_count = max(1, round(len(order) * args.val_ratio))
    val_set = set(order[:val_count])
    train = [item for index, item in enumerate(conversations) if index not in val_set]
    val = [item for index, item in enumerate(conversations) if index in val_set]

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_tokens, train_targets = write_split(
        train, tokenizer, bos_id, eos_id, output / "train.bin", output / "train_labels.bin"
    )
    val_tokens, val_targets = write_split(
        val, tokenizer, bos_id, eos_id, output / "val.bin", output / "val_labels.bin"
    )
    print(f"conversations={len(conversations)} duplicates_removed={duplicates}")
    print(f"train_tokens={train_tokens:,} assistant_targets={train_targets:,}")
    print(f"val_tokens={val_tokens:,} assistant_targets={val_targets:,}")
    print(f"output={output.resolve()}")


if __name__ == "__main__":
    main()
