"""Select a quality-ranked, reproducibly balanced subset from curated JSONL.

By default, language groups are balanced to equal proportions. Domain balancing is
optional because sparse domains can otherwise discard a large amount of data.
This is downsampling only: the tool never duplicates or synthesizes documents.
"""
import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def load_records(path):
    records = []
    seen = set()
    duplicates_removed = 0
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                raise ValueError(f"{path}:{line_no}: expected an object with string 'text'")
            if not record["text"].strip():
                raise ValueError(f"{path}:{line_no}: empty text")
            normalized = " ".join(unicodedata.normalize("NFKC", record["text"]).split()).casefold()
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates_removed += 1
                continue
            seen.add(digest)
            records.append(record)
    return records, duplicates_removed


def parse_targets(value, available, label):
    if value is None:
        return {key: 1.0 / len(available) for key in available}
    result = {}
    for part in value.split(","):
        try:
            key, raw_weight = part.split("=", 1)
            weight = float(raw_weight)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid {label} target {part!r}; expected name=weight") from exc
        key = key.strip().lower()
        if not key or key in result or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid or duplicate {label} target {part!r}")
        result[key] = weight
    unknown = set(result) - set(available)
    if unknown:
        raise ValueError(f"{label} targets absent from corpus: {sorted(unknown)}")
    total = sum(result.values())
    return {key: weight / total for key, weight in result.items()}


def quality_score(record):
    quality = record.get("quality") or {}
    alpha = float(quality.get("alpha_ratio", 0.0))
    repetition = float(quality.get("max_word_frequency_ratio", 1.0))
    confidence = float(record.get("language_confidence_heuristic", 0.0))
    semantic = quality.get("semantic_quality_proxy")
    words = int(record.get("word_count", len(record["text"].split())))
    values = (alpha, repetition, confidence) + (() if semantic is None else (float(semantic),))
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Non-finite quality metadata")
    # Prefer readable, substantive, non-repetitive documents without overvaluing
    # very long texts. Language confidence is only a weak signal.
    length_score = min(1.0, math.log1p(max(0, words)) / math.log1p(1000))
    base_score = 0.45 * alpha + 0.25 * (1.0 - min(1.0, repetition)) + 0.20 * length_score + 0.10 * confidence
    if semantic is not None:
        return 0.70 * base_score + 0.30 * max(0.0, min(1.0, float(semantic)))
    return base_score


def allocate_quotas(groups, weights, total):
    """Largest-remainder allocation with capacity-aware redistribution."""
    quotas = {key: 0 for key in groups}
    remaining = min(total, sum(len(items) for items in groups.values()))
    active = {key for key in groups if weights.get(key, 0) > 0 and groups[key]}
    while remaining and active:
        weight_sum = sum(weights[key] for key in active)
        ideal = {key: remaining * weights[key] / weight_sum for key in active}
        saturated = {key for key in active if ideal[key] >= len(groups[key]) - quotas[key]}
        if saturated:
            for key in saturated:
                capacity = len(groups[key]) - quotas[key]
                quotas[key] += capacity
                remaining -= capacity
                active.remove(key)
            continue
        floors = {key: math.floor(value) for key, value in ideal.items()}
        for key, count in floors.items():
            quotas[key] += count
        remaining -= sum(floors.values())
        order = sorted(active, key=lambda key: (-(ideal[key] - floors[key]), str(key)))
        for key in order[:remaining]:
            quotas[key] += 1
        remaining = 0
    return quotas


def stable_tie(record, seed):
    digest = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/curated/corpus.balanced.jsonl")
    parser.add_argument("--report", default="data/curated/balance_report.json")
    parser.add_argument("--max-docs", type=int, default=0,
                        help="Maximum selected documents; 0 chooses the largest fully balanced subset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--language-target", default=None,
                        help="Comma-separated proportions, e.g. fr=0.6,en=0.4; default equal")
    parser.add_argument("--balance-domains", action="store_true",
                        help="Also balance language/domain combinations equally")
    parser.add_argument("--domain-target", default=None,
                        help="Optional domain proportions when --balance-domains is enabled")
    args = parser.parse_args()
    if args.domain_target and not args.balance_domains:
        parser.error("--domain-target requires --balance-domains")
    if args.max_docs < 0:
        parser.error("--max-docs cannot be negative")
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    report_path = Path(args.report).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if len({source, output, report_path}) != 3:
        parser.error("input, output and report paths must be different")
    records, duplicates_removed = load_records(source)
    if not records:
        raise ValueError("Input corpus is empty")

    languages = sorted({str(r.get("language", "unknown")).lower() for r in records})
    language_weights = parse_targets(args.language_target, languages, "language")
    selected_domains = sorted({
        str(record.get("domain", "unknown")).lower()
        for record in records
        if str(record.get("language", "unknown")).lower() in language_weights
    })
    domain_weights = parse_targets(args.domain_target, selected_domains, "domain") if args.domain_target else {
        key: 1.0 / len(selected_domains) for key in selected_domains
    }

    groups = defaultdict(list)
    for record in records:
        language = str(record.get("language", "unknown")).lower()
        domain = str(record.get("domain", "unknown")).lower()
        key = (language, domain) if args.balance_domains else language
        groups[key].append(record)

    if args.balance_domains:
        weights = {(lang, domain): language_weights[lang] * domain_weights[domain]
                   for lang in language_weights for domain in domain_weights}
    else:
        weights = language_weights

    active_groups = {key: items for key, items in groups.items() if key in weights}
    if not active_groups:
        raise ValueError("No documents match the requested balance targets")
    missing_strata = set(weights) - set(active_groups)
    if missing_strata:
        raise ValueError(
            "Requested balance contains empty strata: "
            + ", ".join(map(str, sorted(missing_strata, key=str)))
            + ". Collect more examples or adjust the targets."
        )
    if args.max_docs:
        total = min(args.max_docs, len(records))
    else:
        # Largest subset that can meet every requested stratum proportion without
        # oversampling. Sparse/absent strata are intentionally not fabricated.
        total = min(math.floor(len(items) / weights[key]) for key, items in active_groups.items())
    if total < 1:
        raise ValueError("Insufficient examples to satisfy requested balance targets; "
                         "collect more data or provide --max-docs with feasible targets")
    quotas = allocate_quotas(active_groups, weights, total)
    selected = []
    for key, items in active_groups.items():
        ranked = sorted(items, key=lambda record: (
            -quality_score(record), stable_tie(record, args.seed)))
        selected.extend(ranked[:quotas[key]])

    # Stable output order avoids accidental dependence on dictionary iteration.
    selected.sort(key=lambda record: stable_tie(record, args.seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def counts(rows, field):
        return dict(sorted(Counter(str(row.get(field, "unknown")).lower()
                                   for row in rows).items()))

    selected_keys = {
        f"{key[0]}|{key[1]}" if isinstance(key, tuple) else key: quota
        for key, quota in quotas.items()
    }
    report = {
        "schema_version": 1,
        "input": {"path": str(source),
                  "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "documents": len(records)},
        "output": {"path": str(output),
                   "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                   "documents": len(selected)},
        "selection": {
            "method": "quality-ranked deterministic downsampling; no oversampling",
            "seed": args.seed, "max_docs": args.max_docs or None,
            "balance_domains": args.balance_domains,
            "language_target": language_weights,
            "domain_target": domain_weights if args.balance_domains else None,
            "stratum_quotas": selected_keys,
        },
        "statistics": {
            "input_languages": counts(records, "language"),
            "output_languages": counts(selected, "language"),
            "input_domains": counts(records, "domain"),
            "output_domains": counts(selected, "domain"),
            "mean_quality_score_input": round(sum(map(quality_score, records)) / len(records), 5),
            "mean_quality_score_output": round(sum(map(quality_score, selected)) / len(selected), 5),
            "documents_removed_by_selection": len(records) - len(selected),
            "exact_duplicates_removed": duplicates_removed,
        },
        "limitations": [
            "Quality score is a heuristic ranking, not a measure of truth, usefulness or safety.",
            "Language labels are inherited from the upstream heuristic detector.",
            "Default balancing controls language only; domain counts are reported, not equalized.",
            "With --balance-domains, sparse language/domain combinations can sharply reduce retained data.",
            "Selection is downsampling only and cannot create missing language or domain coverage.",
            "Per-document splitting upstream can leak author/source style across train and validation.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"selected={len(selected)}/{len(records)} languages={counts(selected, 'language')}")
    print(f"corpus={output} report={report_path}")


if __name__ == "__main__":
    main()
