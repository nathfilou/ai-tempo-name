"""Minimal, resumable next-token pretraining loop for FilouLM."""
import argparse
import math
import random
from pathlib import Path
import numpy as np
import torch
import yaml
from filouai.model import FilouLM, ModelConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tiny.yaml")
    p.add_argument("--out", default="runs/tiny")
    p.add_argument("--resume", default=None)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    tc, mc, dc = cfg["training"], cfg["model"], cfg["data"]
    seed = int(tc.get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = ModelConfig(**mc)
    model = FilouLM(model_cfg).to(device)
    print(f"device={device} parameters={model.parameter_count():,}")
    train = np.memmap(dc["train_bin"], dtype=np.uint16, mode="r")
    val = np.memmap(dc["val_bin"], dtype=np.uint16, mode="r")
    seq = model_cfg.max_seq_len
    if len(train) <= seq or len(val) <= seq:
        raise ValueError("train.bin and val.bin must each contain more than max_seq_len tokens")

    def batch(source):
        starts = torch.randint(0, len(source) - seq - 1, (int(tc["batch_size"]),))
        x = torch.stack([torch.from_numpy(np.array(source[s:s+seq], dtype=np.int64)) for s in starts])
        y = torch.stack([torch.from_numpy(np.array(source[s+1:s+seq+1], dtype=np.int64)) for s in starts])
        return x.to(device), y.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc["learning_rate"]),
                                  weight_decay=float(tc.get("weight_decay", 0.1)), betas=(0.9, 0.95))
    scaler_enabled = device.type == "cuda" and tc.get("precision", "bf16") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"]) + 1
        print(f"Resuming at step {start_step}")

    precision = tc.get("precision", "bf16")
    use_bf16 = device.type == "cuda" and precision == "bf16" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and precision == "fp16"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    accum = int(tc.get("gradient_accumulation_steps", 1))
    max_steps = int(tc["max_steps"])
    for step in range(start_step, max_steps):
        progress = step / max(1, max_steps)
        warmup = min(1.0, (step + 1) / max(1, int(tc.get("warmup_steps", 0))))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        lr = float(tc["min_learning_rate"]) + (float(tc["learning_rate"]) - float(tc["min_learning_rate"])) * cosine
        lr *= warmup
        for group in optimizer.param_groups: group["lr"] = lr
        model.train(); optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = batch(train)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=use_bf16 or use_fp16):
                _, loss = model(x, y)
                loss = loss / accum
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.get("grad_clip", 1.0)))
        scaler.step(optimizer); scaler.update()
        if step % 20 == 0:
            print(f"step={step} loss={loss.item()*accum:.4f} lr={lr:.2e} vram={torch.cuda.max_memory_allocated()/2**30:.2f}GiB" if device.type == "cuda" else f"step={step} loss={loss.item()*accum:.4f} lr={lr:.2e}")
        if step % int(tc.get("eval_interval", 100)) == 0:
            model.eval()
            with torch.no_grad():
                vals = []
                for _ in range(10):
                    x, y = batch(val)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=use_bf16 or use_fp16):
                        _, vl = model(x, y)
                    vals.append(vl.item())
            print(f"validation_loss={sum(vals)/len(vals):.4f}")
        if step > 0 and step % int(tc.get("save_interval", 500)) == 0:
            torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": mc}, out / f"step-{step}.pt")
    torch.save({"step": max_steps - 1, "model": model.state_dict(), "config": mc}, out / "final.pt")
    print(f"Training finished: {out / 'final.pt'}")


if __name__ == "__main__":
    main()
