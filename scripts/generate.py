"""Run text generation from a FilouLM checkpoint."""
import argparse

import torch
from tokenizers import Tokenizer

from filouai.model import FilouLM, ModelConfig


def build_prompt_ids(tokenizer, prompt, chat=False):
    """Encode a prompt using the exact role prefix used by the SFT pipeline."""
    if chat:
        bos_id = tokenizer.token_to_id("[BOS]")
        if bos_id is None:
            raise ValueError("Chat mode requires a tokenizer with a [BOS] token")
        chat_prompt = f"\\nUser: {prompt}\\nAssistant: "
        return [bos_id] + tokenizer.encode(
            chat_prompt, add_special_tokens=False
        ).ids
    return tokenizer.encode(prompt).ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--chat", action="store_true",
        help="Wrap the prompt in the same User/Assistant format used by SFT data",
    )
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--threads", type=int, default=0,
        help="CPU threads (0 = PyTorch default; tune e.g. 4, 6 or 8)",
    )
    parser.add_argument(
        "--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto"
    )
    parser.add_argument(
        "--quantize-int8", action="store_true",
        help="Dynamically quantize CPU Linear layers to INT8; benchmark quality/speed first",
    )
    args = parser.parse_args()

    if args.tokens < 0:
        parser.error("--tokens must be >= 0")
    if args.threads < 0:
        parser.error("--threads must be >= 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if args.quantize_int8 and device.type != "cpu":
        parser.error("--quantize-int8 is CPU-only")
    if device.type == "cpu":
        if args.threads:
            torch.set_num_threads(args.threads)
        torch.backends.mkldnn.enabled = True

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**state["config"])
    model = FilouLM(cfg)
    model.load_state_dict(state["model"])
    model.eval()

    if args.quantize_int8:
        engines = torch.backends.quantized.supported_engines
        engine = "x86" if "x86" in engines else "fbgemm" if "fbgemm" in engines else None
        if engine is None:
            parser.error("This PyTorch build has no supported INT8 CPU quantization engine")
        torch.backends.quantized.engine = engine
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        print(f"cpu_int8_engine={engine}")

    model = model.to(device)
    precision = args.precision
    if precision == "auto":
        precision = (
            "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else "fp16" if device.type == "cuda" else "fp32"
        )
    if precision == "fp16" and device.type != "cuda":
        parser.error("--precision fp16 requires CUDA")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("BF16 was requested but this CUDA device does not support it")
    amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = Tokenizer.from_file(args.tokenizer)
    prompt_ids = build_prompt_ids(tokenizer, args.prompt, chat=args.chat)
    if not prompt_ids:
        raise ValueError("Prompt produced no tokens")

    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.token_to_id("[EOS]")
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            output = model.generate(
                x, max_new_tokens=args.tokens, temperature=args.temperature,
                top_k=args.top_k, top_p=args.top_p,
                repetition_penalty=args.repetition_penalty, eos_token_id=eos_id,
            )
    print(tokenizer.decode(output[0].tolist()))
    if device.type == "cpu":
        print(
            f"device=cpu threads={torch.get_num_threads()} "
            f"mkldnn={torch.backends.mkldnn.enabled} precision={precision}"
        )
    else:
        print(f"device=cuda precision={precision}")


if __name__ == "__main__":
    main()
