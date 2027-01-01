"""Curate a UTF-8 corpus with lightweight language and quality filters.

Supports plain text (blank-line separated documents) and JSONL objects containing
a non-empty "text" field. Language detection is a transparent heuristic, not an
ML language identifier. Near-duplicate removal uses 64-bit SimHash over word
trigrams and LSH buckets; it is intended for corpus cleanup, not legal review.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

WORD_RE = re.compile(r"[a-zà-öø-ÿ]+", re.IGNORECASE)

FR_WORDS = set("le la les un une des du de et est sont dans pour avec pas que qui "
               "sur au aux ce cette ces je tu il elle nous vous ils elles mais donc "
               "comme par plus ou en se".split())
EN_WORDS = set("the a an and is are in for with not that which on to of from this "
               "these i you he she we they but as by be was were it".split())


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def read_documents(path):
    suffix = path.suffix.lower()
    if suffix == '.json':
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise ValueError(f'{path}: invalid JSON') from exc
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            records = next((payload[k] for k in ('data', 'examples', 'records', 'train') if isinstance(payload.get(k), list)), None)
            if records is None:
                records = [payload]
        else:
            raise ValueError(f'{path}: expected a JSON array or object')
        for index, record in enumerate(records, 1):
            if not isinstance(record, dict):
                raise ValueError(f'{path}: record {index} must be an object')
            if isinstance(record.get('text'), str):
                text = record['text']
            elif isinstance(record.get('instruction'), str):
                parts = ['Instruction : ' + record['instruction'].strip()]
                extra = record.get('input', '')
                output = record.get('output', record.get('response', ''))
                if not isinstance(extra, str) or not isinstance(output, str):
                    raise ValueError(f'{path}: Alpaca input/output must be strings')
                if extra.strip():
                    parts.append('Contexte : ' + extra.strip())
                if output.strip():
                    parts.append('Réponse : ' + output.strip())
                text = '\n'.join(parts)
            else:
                raise ValueError(f'{path}: record {index} needs text or Alpaca instruction/output')
            domain = record.get('domain') or record.get('category') or 'unknown'
            yield text, str(domain).strip().lower() or 'unknown'
    elif suffix == '.jsonl':
        with path.open(encoding='utf-8') as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
                if not isinstance(record, dict) or not isinstance(record.get('text'), str):
                    raise ValueError(f'{path}:{line_no}: expected an object with string text')
                domain = record.get('domain') or record.get('category') or 'unknown'
                yield record['text'], str(domain).strip().lower() or 'unknown'
    else:
        raw = path.read_text(encoding='utf-8')
        for chunk in re.split(r'\n\s*\n', raw):
            if chunk.strip():
                yield chunk, 'unknown'


def detect_language(words, text):
    lowered = [word.casefold() for word in words]
    fr = sum(word in FR_WORDS for word in lowered)
    en = sum(word in EN_WORDS for word in lowered)
    accents = sum(char in "àâçéèêëîïôùûüÿœ" for char in text.casefold())
    fr += min(3, accents)
    if fr == en == 0:
        return "unknown", 0.0
    total = fr + en
    confidence = abs(fr - en) / total
    if fr == en or confidence < 0.18:
        return "unknown", confidence
    return ("fr" if fr > en else "en"), confidence


def quality_metrics(text):
    words = WORD_RE.findall(text)
    chars = [c for c in text if not c.isspace()]
    alpha = sum(c.isalpha() for c in chars)
    alpha_ratio = alpha / max(1, len(chars))
    compact = re.sub(r"\s+", "", text)
    repeated = max((len(m.group(0)) for m in re.finditer(r"(.)\1+", compact)), default=1)
    word_counts = Counter(w.casefold() for w in words)
    repetition_ratio = max(word_counts.values(), default=0) / max(1, len(words))
    return words, alpha_ratio, repeated, repetition_ratio


def simhash64(text):
    words = [w.casefold() for w in WORD_RE.findall(text)]
    shingles = [" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))]
    if not shingles:
        shingles = words
    weights = [0] * 64
    for shingle in shingles:
        digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return result


def hamming_distance(left, right):
    return (left ^ right).bit_count()


class NearDuplicateIndex:
    def __init__(self, threshold=3):
        self.threshold = threshold
        self.buckets = defaultdict(list)
        self.signatures = []

    def add_or_match(self, text):
        signature = simhash64(text)
        candidates = set()
        for band in range(4):
            key = (band, (signature >> (band * 16)) & 0xFFFF)
            candidates.update(self.buckets[key])
        for index in candidates:
            if hamming_distance(signature, self.signatures[index]) <= self.threshold:
                return True
        index = len(self.signatures)
        self.signatures.append(signature)
        for band in range(4):
            key = (band, (signature >> (band * 16)) & 0xFFFF)
            self.buckets[key].append(index)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", default="data/curated/corpus.jsonl")
    parser.add_argument("--report", default="data/curated/report.json")
    parser.add_argument("--languages", nargs="+", choices=["fr", "en"], default=["fr", "en"])
    parser.add_argument("--keep-unknown", action="store_true")
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument("--min-alpha-ratio", type=float, default=0.65)
    parser.add_argument("--max-repetition-ratio", type=float, default=0.25)
    parser.add_argument("--simhash-distance", type=int, default=3)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.min_chars < 1 or args.min_words < 1:
        parser.error("--min-chars and --min-words must be positive")
    if not 0 <= args.min_alpha_ratio <= 1 or not 0 < args.max_repetition_ratio <= 1:
        parser.error("quality ratios must be between 0 and 1")
    if not 0 <= args.simhash_distance <= 8:
        parser.error("--simhash-distance must be between 0 and 8")
    if not 0 < args.val_ratio < 0.5:
        parser.error("--val-ratio must be > 0 and < 0.5")

    inputs = []
    for filename in args.input:
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        inputs.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                       "bytes": len(raw)})

    output = Path(args.output).resolve()
    report_path = Path(args.report).resolve()
    input_paths = {Path(name).resolve() for name in args.input}
    split_paths = {
        output.with_name(output.stem + ".train.jsonl"),
        output.with_name(output.stem + ".validation.jsonl"),
    }
    output_paths = {output, report_path, *split_paths}
    if input_paths & output_paths or len(output_paths) != 4:
        parser.error("output, split and report paths must not overwrite inputs or each other")
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    train_path = output.with_name(output.stem + ".train.jsonl")
    val_path = output.with_name(output.stem + ".validation.jsonl")
    train_tmp = train_path.with_suffix(train_path.suffix + ".tmp")
    val_tmp = val_path.with_suffix(val_path.suffix + ".tmp")
    seen_exact = set()
    near_index = NearDuplicateIndex(args.simhash_distance)
    reasons = Counter()
    languages = Counter()
    domains = Counter()
    kept = 0
    chars_kept = words_kept = 0
    train_count = val_count = 0
    with output.open("w", encoding="utf-8") as out, train_tmp.open("w", encoding="utf-8") as train_out, val_tmp.open("w", encoding="utf-8") as val_out:
        for filename in args.input:
            path = Path(filename)
            for doc_index, (raw_text, domain) in enumerate(read_documents(path), 1):
                text = normalize(raw_text)
                if not text:
                    reasons["empty"] += 1
                    continue
                digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
                if digest in seen_exact:
                    reasons["exact_duplicate"] += 1
                    continue
                seen_exact.add(digest)
                words, alpha_ratio, repeated, repetition_ratio = quality_metrics(text)
                if len(text) < args.min_chars:
                    reasons["too_short_chars"] += 1
                    continue
                if len(words) < args.min_words:
                    reasons["too_few_words"] += 1
                    continue
                if alpha_ratio < args.min_alpha_ratio:
                    reasons["low_alpha_ratio"] += 1
                    continue
                if repeated >= 10:
                    reasons["repeated_character_run"] += 1
                    continue
                if repetition_ratio > args.max_repetition_ratio:
                    reasons["repetitive_vocabulary"] += 1
                    continue
                language, confidence = detect_language(words, text)
                if language == "unknown" and not args.keep_unknown:
                    reasons["unknown_language"] += 1
                    continue
                if language not in args.languages and language != "unknown":
                    reasons["language_not_selected"] += 1
                    continue
                if near_index.add_or_match(text):
                    reasons["near_duplicate_simhash"] += 1
                    continue
                record = {
                    "text": text,
                    "language": language,
                    "domain": domain,
                    "language_confidence_heuristic": round(confidence, 4),
                    "char_count": len(text),
                    "word_count": len(words),
                    "source_file": str(path),
                    "source_document_index": doc_index,
                    "quality": {
                        "alpha_ratio": round(alpha_ratio, 4),
                        "max_repeated_char_run": repeated,
                        "max_word_frequency_ratio": round(repetition_ratio, 4),
                    },
                }
                serialized = json.dumps(record, ensure_ascii=False) + "\n"
                out.write(serialized)
                split_key = f"{args.seed}:{digest}".encode("utf-8")
                split_value = int.from_bytes(hashlib.sha256(split_key).digest()[:8], "big") / 2**64
                if split_value < args.val_ratio:
                    val_out.write(serialized)
                    val_count += 1
                else:
                    train_out.write(serialized)
                    train_count += 1
                kept += 1
                languages[language] += 1
                domains[domain] += 1
                chars_kept += len(text)
                words_kept += len(words)

    # Keep an inspectable report even when filtering leaves too little data to train.
    if kept == 0:
        train_tmp.write_text("", encoding="utf-8")
        val_tmp.write_text("", encoding="utf-8")
    elif kept == 1:
        only_line = (train_tmp if train_count else val_tmp).read_text(encoding="utf-8")
        train_tmp.write_text(only_line, encoding="utf-8")
        val_tmp.write_text("", encoding="utf-8")
        train_count, val_count = 1, 0
    # Guarantee non-empty partitions for usable tiny pilot corpora.
    elif val_count == 0:
        lines = train_tmp.read_text(encoding="utf-8").splitlines(keepends=True)
        val_tmp.write_text(lines.pop(), encoding="utf-8")
        train_tmp.write_text("".join(lines), encoding="utf-8")
        train_count -= 1
        val_count += 1
    elif train_count == 0:
        lines = val_tmp.read_text(encoding="utf-8").splitlines(keepends=True)
        train_tmp.write_text(lines.pop(), encoding="utf-8")
        val_tmp.write_text("".join(lines), encoding="utf-8")
        val_count -= 1
        train_count += 1
    train_tmp.replace(train_path)
    val_tmp.replace(val_path)
    split_metadata = {
        "seed": args.seed,
        "validation_ratio_target": args.val_ratio,
        "train": {"path": str(train_path), "documents": train_count,
                  "sha256": hashlib.sha256(train_path.read_bytes()).hexdigest()},
        "validation": {"path": str(val_path), "documents": val_count,
                       "sha256": hashlib.sha256(val_path.read_bytes()).hexdigest()},
        "method": "deterministic per-document SHA-256 assignment after deduplication",
    }
    report = {
        "schema_version": 1,
        "inputs": inputs,
        "output": {"path": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                   "documents": kept, "bytes": output.stat().st_size},
        "split": split_metadata,
        "filters": {
            "languages": args.languages, "keep_unknown": args.keep_unknown,
            "min_chars": args.min_chars, "min_words": args.min_words,
            "min_alpha_ratio": args.min_alpha_ratio,
            "max_repetition_ratio": args.max_repetition_ratio,
            "simhash_distance": args.simhash_distance,
            "language_detection": "heuristic stopword and accent scoring; not a trained classifier",
            "near_deduplication": "64-bit SimHash over word trigrams with 4x16-bit LSH buckets",
        },
        "statistics": {
            "documents_kept": kept, "documents_rejected": sum(reasons.values()),
            "languages": dict(languages), "domains": dict(domains),
            "rejection_reasons": dict(reasons),
            "characters_kept": chars_kept, "words_kept": words_kept,
            "mean_words_per_document": round(words_kept / max(1, kept), 2),
        },
        "limitations": [
            "Language detection is heuristic and may misclassify short, mixed or technical text.",
            "SimHash is approximate and can miss or falsely match near-duplicates.",
            "This tool does not verify copyright, license, privacy, factuality or safety.",
            "A filtered corpus still requires human sampling and source-level split review.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"kept={kept} rejected={sum(reasons.values())} languages={dict(languages)}")
    print(f"corpus={output} train={train_path} validation={val_path}")
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
