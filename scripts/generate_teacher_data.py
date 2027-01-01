"""Generate teacher demonstrations for sequence-level knowledge distillation.

Input JSONL: one record per prompt, either {"prompt":"..."} or
{"messages":[{"role":"user","content":"..."}]}.
Output JSONL is compatible with scripts/prepare_sft_data.py.
"""
import argparse
import hashlib
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path


def read_prompts(path):
    prompts = []
    seen = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if isinstance(record, dict) and isinstance(record.get("prompt"), str) and record["prompt"].strip():
                messages = [{"role": "user", "content": record["prompt"].strip()}]
            elif isinstance(record, dict) and isinstance(record.get("messages"), list):
                messages = record["messages"]
                if not messages or not all(
                    isinstance(m, dict) and m.get("role") in {"system", "user"}
                    and isinstance(m.get("content"), str) and m["content"].strip()
                    for m in messages
                ):
                    raise ValueError(f"{path}:{line_no}: messages must contain only non-empty system/user messages")
                if not any(m["role"] == "user" for m in messages):
                    raise ValueError(f"{path}:{line_no}: at least one user message is required")
            else:
                raise ValueError(f"{path}:{line_no}: expected prompt or messages")
            key = hashlib.sha256(
                json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if key not in seen:
                seen.add(key)
                prompts.append(messages)
    if not prompts:
        raise ValueError("No unique prompts found")
    return prompts


def render_prompt(tokenizer, messages):
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in messages
    ) + "\nAssistant:"


def generate_ollama_answer(base_url, model, messages, max_new_tokens,
                           temperature, top_p, seed, timeout):
    """Call Ollama's local /api/chat endpoint without adding a Python dependency."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "num_predict": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        },
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {base_url}. Start Ollama and check the URL: {exc}"
        ) from exc
    if result.get("error"):
        raise RuntimeError(f"Ollama error: {result['error']}")
    answer = result.get("message", {}).get("content", "")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Ollama returned an empty assistant response")
    return answer.strip()


def make_record(messages, answer, teacher, backend, args, prompt_hash):
    return {
        "messages": messages + [{"role": "assistant", "content": answer}],
        "teacher": teacher,
        "backend": backend,
        "prompt_sha256": prompt_hash,
        "generation": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, help="JSONL file of diverse prompts")
    parser.add_argument("--teacher", required=True, help="Hugging Face model ID/path or Ollama model tag")
    parser.add_argument("--backend", choices=("transformers", "ollama"), default="transformers")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out", default="data/distillation/teacher.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Skip prompt hashes already present in output")
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.max_input_tokens <= 0 or args.batch_size <= 0:
        parser.error("token limits and batch size must be positive")
    if not 0 < args.temperature or not 0 < args.top_p <= 1:
        parser.error("temperature must be positive and top-p must be in (0, 1]")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.backend == "ollama" and args.batch_size != 1:
        parser.error("Ollama backend currently requires --batch-size 1")

    random.seed(args.seed)
    prompts = read_prompts(args.prompts)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.resume:
        raise FileExistsError(f"{output} already exists; choose a new --out path or pass --resume")
    completed = set()
    if args.resume and output.exists():
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    completed.add(item["prompt_sha256"])
    prompts = [
        messages for messages in prompts
        if hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        not in completed
    ]
    if not prompts:
        print("All prompts already generated.")
        return

    generated = 0
    started = time.time()
    if args.backend == "ollama":
        with output.open("a", encoding="utf-8") as handle:
            for messages in prompts:
                answer = generate_ollama_answer(
                    args.ollama_url, args.teacher, messages, args.max_new_tokens,
                    args.temperature, args.top_p, args.seed, args.timeout,
                )
                prompt_hash = hashlib.sha256(
                    json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()
                record = make_record(
                    messages, answer, args.teacher, "ollama", args, prompt_hash
                )
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                generated += 1
                print(f"generated={generated}/{len(prompts)} elapsed={time.time() - started:.1f}s")
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = {
            "auto": "auto",
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[args.dtype]
        tokenizer = AutoTokenizer.from_pretrained(
            args.teacher, trust_remote_code=args.trust_remote_code
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=dtype, device_map="auto" if device == "cuda" else None,
            trust_remote_code=args.trust_remote_code,
        )
        if device == "cpu":
            model.to(device)
        model.eval()
        if tokenizer.padding_side != "left":
            tokenizer.padding_side = "left"

        with output.open("a", encoding="utf-8") as handle, torch.inference_mode():
            for offset in range(0, len(prompts), args.batch_size):
                group = prompts[offset:offset + args.batch_size]
                rendered = [render_prompt(tokenizer, messages) for messages in group]
                encoded = tokenizer(
                    rendered, return_tensors="pt", padding=True, truncation=True,
                    max_length=args.max_input_tokens,
                )
                encoded = {key: value.to(model.device) for key, value in encoded.items()}
                input_width = encoded["input_ids"].shape[1]
                sequences = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                for messages, sequence in zip(group, sequences):
                    answer = tokenizer.decode(
                        sequence[input_width:], skip_special_tokens=True
                    ).strip()
                    if not answer:
                        continue
                    prompt_hash = hashlib.sha256(
                        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    ).hexdigest()
                    record = make_record(
                        messages, answer, args.teacher, "transformers", args, prompt_hash
                    )
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    generated += 1
                print(f"generated={generated}/{len(prompts)} elapsed={time.time() - started:.1f}s")

    print(f"teacher={args.teacher} backend={args.backend} generated={generated} output={output}")


if __name__ == "__main__":
    main()
