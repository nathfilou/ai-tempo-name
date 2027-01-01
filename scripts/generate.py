"""Run text generation from a FilouLM checkpoint."""
import argparse

import torch
from tokenizers import Tokenizer

from filouai.model import FilouLM, ModelConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    p.add_argument("--prompt", required=True)
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.08)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ModelConfig(**state["config"])
    model = FilouLM(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    prompt_ids = tokenizer.encode(args.prompt).ids
    if not prompt_ids:
        raise ValueError("Prompt produced no tokens")
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model.generate(
            x, max_new_tokens=args.tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
