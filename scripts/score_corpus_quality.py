"""Annotate curated documents with transparent semantic-quality proxies.

This is a deterministic linguistic/information-density heuristic, not an embedding
model, fact checker, or substitute for human review. It does not claim to understand
meaning. By default it annotates every input row; an optional threshold filters rows.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒ]+", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
FR_CONNECTORS = {
    "donc", "cependant", "pourtant", "ainsi", "parce", "puisque", "ensuite",
    "premièrement", "finalement", "notamment", "également", "mais", "car",
    "lorsque", "toutefois", "contrairement", "enfin",
}
EN_CONNECTORS = {
    "therefore", "however", "although", "because", "since", "thus", "then",
    "first", "finally", "especially", "also", "but", "whereas", "instead",
    "moreover", "furthermore", "for", "example",
}
FR_FUNCTION = set("le la les un une des du de et est sont dans pour avec pas que qui sur au aux ce cette ces je tu il elle nous vous ils elles mais donc comme par plus ou en se".split())
EN_FUNCTION = set("the a an and is are in for with not that which on to of from this these i you he she we they but as by be was were it".split())


def clamp(value):
    return max(0.0, min(1.0, value))


def score_document(text, language):
    words = [word.casefold() for word in WORD_RE.findall(text)]
    sentences = [part.strip() for part in SENTENCE_RE.split(text.strip()) if part.strip()]
    if not sentences and text.strip():
        sentences = [text.strip()]
    sentence_lengths = [len(WORD_RE.findall(sentence)) for sentence in sentences]
    unique_ratio = len(set(words)) / max(1, len(words))
    function_words = FR_FUNCTION if language == "fr" else EN_FUNCTION if language == "en" else FR_FUNCTION | EN_FUNCTION
    function_ratio = sum(word in function_words for word in words) / max(1, len(words))
    connectors = FR_CONNECTORS if language == "fr" else EN_CONNECTORS if language == "en" else FR_CONNECTORS | EN_CONNECTORS
    connector_ratio = sum(word in connectors for word in words) / max(1, len(words))
    mean_sentence = statistics.fmean(sentence_lengths) if sentence_lengths else 0.0
    sentence_variation = statistics.pstdev(sentence_lengths) if len(sentence_lengths) > 1 else 0.0

    # A healthy document tends to mix function/content words, sentence lengths,
    # and explicit discourse relations. These are weak signals, not semantics.
    lexical = clamp((unique_ratio - 0.20) / 0.55)
    grammar = clamp((function_ratio - 0.08) / 0.24)
    discourse = clamp(connector_ratio / 0.035)
    sentence_shape = clamp(1.0 - abs(mean_sentence - 20.0) / 35.0)
    sentence_diversity = clamp(sentence_variation / 12.0)
    endings = sum(bool(re.search(r"[.!?…][\"'»)]*$", s)) for s in sentences) / max(1, len(sentences))
    paragraph_count = len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    structure = clamp((endings * 0.7) + (min(paragraph_count, 4) / 4 * 0.3))
    fourgrams = Counter(tuple(words[i:i + 4]) for i in range(max(0, len(words) - 3)))
    repeated_phrase = any(count >= 3 for count in fourgrams.values())
    repeated_chars = bool(re.search(r"(.)\\1{5,}", text, re.IGNORECASE))
    repetition_penalty = 0.0 if repeated_phrase or repeated_chars else 1.0
    # Short one-sentence snippets cannot earn a high score on structure alone.
    multi_sentence = clamp(len(sentences) / 4.0)
    score = (
        0.20 * lexical + 0.16 * grammar + 0.18 * discourse
        + 0.16 * sentence_shape + 0.10 * sentence_diversity
        + 0.12 * structure + 0.08 * multi_sentence
    ) * (0.65 + 0.35 * repetition_penalty)
    components = {
        "lexical_diversity": round(lexical, 4),
        "function_word_signal": round(grammar, 4),
        "discourse_connectors": round(discourse, 4),
        "sentence_shape": round(sentence_shape, 4),
        "sentence_length_diversity": round(sentence_diversity, 4),
        "sentence_structure": round(structure, 4),
        "multi_sentence_coverage": round(multi_sentence, 4),
        "repetition_penalty": round(repetition_penalty, 4),
    }
    warnings = []
    if len(sentences) < 2:
        warnings.append("very_few_sentences")
    if unique_ratio < 0.3:
        warnings.append("low_lexical_diversity")
    if function_ratio < 0.08:
        warnings.append("few_function_words")
    if connector_ratio == 0:
        warnings.append("no_detected_discourse_connectors")
    if endings < 0.5:
        warnings.append("few_sentence_endings")
    if repetition_penalty == 0:
        warnings.append("repeated_character_or_phrase_pattern")
    return {
        "semantic_quality_proxy": round(clamp(score), 4),
        "semantic_quality_components": components,
        "semantic_quality_warnings": warnings,
        "semantic_quality_stats": {
            "sentence_count": len(sentences),
            "mean_sentence_words": round(mean_sentence, 2),
            "lexical_diversity": round(unique_ratio, 4),
            "function_word_ratio": round(function_ratio, 4),
            "connector_ratio": round(connector_ratio, 4),
            "paragraph_count": paragraph_count,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/curated/corpus.scored.jsonl")
    parser.add_argument("--report", default="data/curated/semantic_quality_report.json")
    parser.add_argument("--min-semantic-score", type=float, default=None,
                        help="Optional 0..1 threshold; without it, only annotate")
    args = parser.parse_args()
    if args.min_semantic_score is not None and not 0 <= args.min_semantic_score <= 1:
        parser.error("--min-semantic-score must be between 0 and 1")
    source, output, report_path = map(lambda value: Path(value).resolve(),
                                      (args.input, args.output, args.report))
    if not source.is_file():
        raise FileNotFoundError(source)
    if len({source, output, report_path}) != 3:
        parser.error("input, output and report paths must be different")

    total = kept = 0
    scores = []
    languages = defaultdict(list)
    domains = defaultdict(list)
    warnings = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as src, output.open("w", encoding="utf-8") as dst:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_no}: invalid JSON") from exc
            if not isinstance(record, dict) or not isinstance(record.get("text"), str) or not record["text"].strip():
                raise ValueError(f"{source}:{line_no}: expected a non-empty string 'text'")
            result = score_document(record["text"], str(record.get("language", "unknown")).lower())
            record["quality"] = dict(record.get("quality") or {})
            record["quality"].update(result)
            total += 1
            score = result["semantic_quality_proxy"]
            scores.append(score)
            language = str(record.get("language", "unknown")).lower()
            domain = str(record.get("domain", "unknown")).lower()
            languages[language].append(score)
            domains[domain].append(score)
            warnings.update(result["semantic_quality_warnings"])
            if args.min_semantic_score is not None and score < args.min_semantic_score:
                continue
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    if total == 0:
        raise ValueError("Input corpus is empty")
    output_hash = hashlib.sha256(output.read_bytes()).hexdigest()

    def summarize(groups):
        return {key: {"documents": len(values), "mean_score": round(statistics.fmean(values), 4)}
                for key, values in sorted(groups.items())}

    report = {
        "schema_version": 1,
        "method": "transparent linguistic and information-density proxy; not semantic understanding",
        "input": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "documents": total},
        "output": {"path": str(output), "sha256": output_hash, "documents": kept},
        "threshold": args.min_semantic_score,
        "statistics": {
            "mean_score": round(statistics.fmean(scores), 4),
            "median_score": round(statistics.median(scores), 4),
            "min_score": round(min(scores), 4),
            "max_score": round(max(scores), 4),
            "languages": summarize(languages),
            "domains": summarize(domains),
            "warning_counts": dict(sorted(warnings.items())),
            "documents_filtered": total - kept,
        },
        "limitations": [
            "This is not an embedding model, true semantic understanding, fact checker or safety classifier.",
            "Discourse markers and function-word lists are small hand-built French/English vocabularies.",
            "Good concise answers, poetry, dialogue, code and technical lists may score poorly.",
            "A fluent but false or irrelevant document may score highly; human review remains required.",
            "Do not use the score as the sole acceptance criterion for training data.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"scored={total} kept={kept} mean={report['statistics']['mean_score']}")
    print(f"output={output} report={report_path}")


if __name__ == "__main__":
    main()
