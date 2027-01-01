"""Stream a bounded, pinned French/English corpus from Hugging Face.

Large sources are never downloaded in full. Pretraining text and assistant
conversations are written to separate JSONL files with source provenance.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path


LUCIOLE = "OpenLLM-France/Luciole-Training-Dataset"
TRANSLATION = "OpenLLM-France/Translation-Instruct"
LANGUAGES = ("fr", "en")


def clean_text(value):
    if not isinstance(value, str):
        return ""
    return " ".join(value.replace("\x00", " ").split()).strip()


def extract_text(record):
    for key in ("text", "content", "document", "body", "article"):
        value = record.get(key)
        if isinstance(value, str) and len(value.strip()) >= 120:
            return clean_text(value)[:12000]
    return ""


def extract_messages(record):
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    result = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        content = clean_text(item.get("content", ""))
        if role in {"system", "developer", "user", "assistant"} and content:
            result.append({"role": role, "content": content[:12000]})
    if len(result) < 2 or not any(m["role"] == "assistant" for m in result):
        return None
    return result


def alpaca_messages(record):
    instruction = clean_text(record.get("instruction", ""))
    output = clean_text(record.get("output", record.get("response", "")))
    extra = clean_text(record.get("input", ""))
    if not instruction or not output:
        return None
    user = instruction + (("\n" + extra) if extra else "")
    return [{"role": "user", "content": user[:12000]},
            {"role": "assistant", "content": output[:12000]}]


def load_revision(repo_id):
    try:
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(repo_id, repo_type="dataset")
        return info.sha or "main"
    except Exception as exc:
        print(f"[AVERTISSEMENT] Révision de {repo_id} non résolue ({exc}); utilisation de main.")
        return "main"


def write_jsonl(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def iter_local_records(path):
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            yield from payload
        elif isinstance(payload, dict):
            records = next((payload[k] for k in ("data", "examples", "records", "train")
                            if isinstance(payload.get(k), list)), None)
            yield from (records if records is not None else [payload])
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain-output", default="data/streamed/pretrain.jsonl")
    parser.add_argument("--sft-output", default="data/streamed/sft.jsonl")
    parser.add_argument("--manifest", default="data/streamed/sources.json")
    parser.add_argument("--max-docs-per-language", type=int, default=25000)
    parser.add_argument("--max-sft-per-source", type=int, default=12000)
    parser.add_argument("--local-files", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_docs_per_language < 1 or args.max_sft_per_source < 1:
        parser.error("document limits must be positive")

    pretrain_path, sft_path, manifest_path = map(
        Path, (args.pretrain_output, args.sft_output, args.manifest)
    )
    for path in (pretrain_path, sft_path, manifest_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    revisions = {LUCIOLE: load_revision(LUCIOLE),
                 TRANSLATION: load_revision(TRANSLATION)}
    stats = {"sources": [], "pretraining_documents": 0, "sft_conversations": 0}
    seen_pretrain, seen_sft = set(), set()

    with pretrain_path.open("w", encoding="utf-8") as pretrain, \
            sft_path.open("w", encoding="utf-8") as sft:
        # Luciole's "full" config exposes explicit French and English splits.
        # Streaming + take-by-iteration bounds both network use and local storage.
        for language in LANGUAGES:
            source_name = f"{LUCIOLE}:full:{language}"
            count = 0
            try:
                stream = load_dataset(
                    LUCIOLE, "full", split=language, streaming=True,
                    revision=revisions[LUCIOLE]
                ).shuffle(seed=args.seed, buffer_size=10000)
                for row in stream:
                    text = extract_text(row)
                    if not text:
                        continue
                    digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
                    if digest in seen_pretrain:
                        continue
                    seen_pretrain.add(digest)
                    write_jsonl(pretrain, {
                        "text": text, "language": language, "domain": "luciole-mixed",
                        "source": source_name,
                    })
                    count += 1
                    if count >= args.max_docs_per_language:
                        break
                print(f"[PRETRAIN] {source_name}: {count:,} documents")
            except Exception as exc:
                print(f"[AVERTISSEMENT] Source ignorée {source_name}: {type(exc).__name__}: {exc}")
            stats["sources"].append({
                "dataset": LUCIOLE, "config": "full", "split": language,
                "revision": revisions[LUCIOLE], "declared_license": "CC-BY-SA-4.0",
                "purpose": "pretraining", "documents": count,
            })
            stats["pretraining_documents"] += count

        # Curated conversational subsets. Rows without actual assistant messages
        # are not converted into fake conversations.
        sft_sources = [
            (LUCIOLE, "Aya", "fr"), (LUCIOLE, "Aya", "en"),
            (LUCIOLE, "Claire", "fr"), (LUCIOLE, "Claire", "en"),
        ]
        for repo_id, config, language in sft_sources:
            source_name = f"{repo_id}:{config}:{language}"
            count = 0
            try:
                stream = load_dataset(
                    repo_id, config, split=language, streaming=True,
                    revision=revisions[repo_id]
                ).shuffle(seed=args.seed, buffer_size=5000)
                for row in stream:
                    messages = extract_messages(row)
                    if not messages:
                        continue
                    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                    digest = hashlib.sha256(canonical.casefold().encode("utf-8")).hexdigest()
                    if digest in seen_sft:
                        continue
                    seen_sft.add(digest)
                    write_jsonl(sft, {"messages": messages, "source": source_name})
                    count += 1
                    if count >= args.max_sft_per_source:
                        break
                print(f"[SFT] {source_name}: {count:,} conversations")
            except Exception as exc:
                print(f"[AVERTISSEMENT] Source SFT ignorée {source_name}: {type(exc).__name__}: {exc}")
            stats["sources"].append({
                "dataset": repo_id, "config": config, "split": language,
                "revision": revisions[repo_id], "declared_license": "CC-BY-SA-4.0",
                "purpose": "sft", "conversations": count,
            })
            stats["sft_conversations"] += count

        # Translation-Instruct is explicitly conversational (messages schema).
        translation_count = 0
        try:
            stream = load_dataset(
                TRANSLATION, split="train", streaming=True,
                revision=revisions[TRANSLATION]
            ).shuffle(seed=args.seed, buffer_size=5000)
            for row in stream:
                messages = extract_messages(row)
                if not messages:
                    continue
                canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                digest = hashlib.sha256(canonical.casefold().encode("utf-8")).hexdigest()
                if digest in seen_sft:
                    continue
                seen_sft.add(digest)
                write_jsonl(sft, {"messages": messages, "source": TRANSLATION})
                translation_count += 1
                if translation_count >= args.max_sft_per_source:
                    break
            print(f"[SFT] {TRANSLATION}: {translation_count:,} conversations")
        except Exception as exc:
            print(f"[AVERTISSEMENT] Traduction ignorée: {type(exc).__name__}: {exc}")
        stats["sources"].append({
            "dataset": TRANSLATION, "config": "default", "split": "train",
            "revision": revisions[TRANSLATION], "declared_license": "CC-BY-SA-4.0",
            "purpose": "sft", "conversations": translation_count,
        })
        stats["sft_conversations"] += translation_count

        # Reuse user-provided files already present in Drive, without forcing uploads.
        for filename in args.local_files:
            path = Path(filename)
            if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
                continue
            count = 0
            try:
                for row in iter_local_records(path):
                    if not isinstance(row, dict):
                        continue
                    messages = extract_messages(row) or alpaca_messages(row)
                    if not messages:
                        continue
                    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                    digest = hashlib.sha256(canonical.casefold().encode("utf-8")).hexdigest()
                    if digest in seen_sft:
                        continue
                    seen_sft.add(digest)
                    write_jsonl(sft, {"messages": messages, "source": f"local:{path.name}"})
                    count += 1
                print(f"[SFT] Fichier local {path.name}: {count:,} conversations")
            except Exception as exc:
                print(f"[AVERTISSEMENT] Fichier local ignoré {path}: {exc}")
            stats["sources"].append({
                "dataset": str(path), "revision": None, "declared_license": "user-supplied; verify",
                "purpose": "sft", "conversations": count,
            })
            stats["sft_conversations"] += count

    if stats["pretraining_documents"] < 100:
        raise RuntimeError(
            "Moins de 100 textes de pré-entraînement ont été récupérés. "
            "Vérifie l'accès Hugging Face et les sources."
        )
    stats["limits"] = {
        "max_docs_per_language": args.max_docs_per_language,
        "max_sft_per_source": args.max_sft_per_source,
        "seed": args.seed,
        "streaming": True,
    }
    stats["notes"] = [
        "Only bounded samples were streamed; the full multi-terabyte datasets were not downloaded.",
        "Dataset card license declarations are recorded, not independently legally validated.",
        "Inspect each upstream dataset card and source-level terms before commercial use.",
        "The language split is inherited from the upstream dataset; it is not independently verified.",
        "SFT examples are retained only when an assistant message is present.",
    ]
    manifest_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"\nTotal pré-entraînement: {stats['pretraining_documents']:,}")
    print(f"Total conversations SFT: {stats['sft_conversations']:,}")
    print(f"Manifeste des sources: {manifest_path}")


if __name__ == "__main__":
    main()
