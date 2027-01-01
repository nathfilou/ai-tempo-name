"""Memory-aware next-token training loop with mixed precision and resumable checkpoints."""
import argparse
import inspect
import hashlib
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from filouai.model import FilouLM, ModelConfig, compress_teacher_logits, distillation_kl_loss, distillation_topk_kl_from_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None, help="Override the device selected by the config.")
    parser.add_argument("--out", default="runs/tiny")
    parser.add_argument("--resume", default=None, help="Resume model, optimizer and RNG state.")
    parser.add_argument("--init-from", default=None, help="Initialize model weights only from a compatible checkpoint.")
    parser.add_argument("--teacher-checkpoint", default=None, help="Optional FilouLM teacher checkpoint.")
    parser.add_argument("--kd-alpha", type=float, default=0.5, help="KL loss weight in [0, 1].")
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--kd-top-k", type=int, default=64, help="Teacher tokens retained per position; 0 uses full KL.")
    args = parser.parse_args()
    if args.resume and args.init_from:
        parser.error("--resume and --init-from cannot be used together.")
    if not 0.0 <= args.kd_alpha <= 1.0 or not math.isfinite(args.kd_temperature) or args.kd_temperature <= 0:
        parser.error("KD alpha must be in [0,1] and temperature must be positive.")
    if args.kd_top_k < 0:
        parser.error("--kd-top-k must be >= 0.")
    if args.teacher_checkpoint and args.kd_alpha <= 0:
        parser.error("--kd-alpha must be greater than zero with a teacher.")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tc, mc, dc = cfg["training"], cfg["model"], cfg["data"]

    batch_size = int(tc["batch_size"])
    accumulation = int(tc.get("gradient_accumulation_steps", 1))
    max_steps = int(tc["max_steps"])
    warmup_steps = int(tc.get("warmup_steps", 0))
    eval_batches = int(tc.get("eval_batches", 10))
    log_interval = int(tc.get("log_interval", 20))
    eval_interval = int(tc.get("eval_interval", 100))
    save_interval = int(tc.get("save_interval", 500))
    max_lr = float(tc["learning_rate"])
    min_lr = float(tc["min_learning_rate"])
    precision = str(tc.get("precision", "bf16")).lower()
    if min(batch_size, accumulation, max_steps, eval_batches, log_interval) <= 0:
        raise ValueError("batch_size, accumulation, max_steps, eval_batches and log_interval must be positive")
    if float(tc.get("grad_clip", 1.0)) <= 0:
        raise ValueError("grad_clip must be positive")
    if warmup_steps < 0 or warmup_steps >= max_steps or max_lr <= 0 or min_lr < 0 or min_lr > max_lr:
        raise ValueError("invalid warmup or learning-rate configuration (warmup must be less than max_steps)")
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("precision must be one of: fp32, bf16, fp16")

    seed = int(tc.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    runtime_cfg = cfg.get("runtime", {})
    requested_device = args.device or runtime_cfg.get("device", "auto")
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("runtime.device must be auto, cpu or cuda")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is not available.")
    device = torch.device(
        "cuda" if requested_device == "cuda" or
        (requested_device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if device.type == "cpu":
        cpu_threads = int(runtime_cfg.get("cpu_threads", min(8, os.cpu_count() or 2)))
        if cpu_threads <= 0:
            raise ValueError("runtime.cpu_threads must be positive")
        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(max(1, min(4, cpu_threads)))
        except RuntimeError:
            pass
        if hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = True
        print(f"cpu_threads={torch.get_num_threads()} mkldnn={getattr(torch.backends.mkldnn, 'enabled', False)}")
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    model_cfg = ModelConfig(**mc)
    model = FilouLM(model_cfg).to(device)
    tokenizer_path = Path(dc.get("tokenizer", "artifacts/tokenizer.json"))
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    teacher = None
    if args.teacher_checkpoint:
        teacher_state = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
        teacher_cfg_data = teacher_state.get("config")
        if not isinstance(teacher_cfg_data, dict):
            raise ValueError("Teacher checkpoint is missing its model config.")
        teacher_cfg = ModelConfig(**teacher_cfg_data)
        if teacher_cfg.vocab_size != model_cfg.vocab_size:
            raise ValueError("Teacher and student vocab_size differ.")
        if teacher_cfg.max_seq_len < model_cfg.max_seq_len:
            raise ValueError("Teacher max_seq_len must cover the student context.")
        if teacher_state.get("tokenizer_sha256") != tokenizer_sha256:
            raise ValueError("Teacher checkpoint tokenizer fingerprint is missing or does not match the student tokenizer.")
        teacher = FilouLM(teacher_cfg).to(device)
        teacher.load_state_dict(teacher_state["model"])
        teacher.eval()
        teacher.requires_grad_(False)
        if args.kd_top_k and args.kd_top_k >= model_cfg.vocab_size:
            raise ValueError("--kd-top-k must be smaller than vocab_size.")
        print(f"teacher_parameters={teacher.parameter_count():,} kd_top_k={args.kd_top_k}")
    print(f"device={device} parameters={model.parameter_count():,}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"gpu={props.name} vram={props.total_memory / 2**30:.2f} GiB")

    train_path, val_path = Path(dc["train_bin"]), Path(dc["val_bin"])
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError("Run scripts/prepare_data.py before training.")
    dtype = np.uint32 if model_cfg.vocab_size > 65535 else np.uint16
    train = np.memmap(train_path, dtype=dtype, mode="r")
    val = np.memmap(val_path, dtype=dtype, mode="r")
    # Optional assistant-only SFT labels. -100 means "do not train on this token".
    train_labels = val_labels = None
    if dc.get("train_labels_bin") or dc.get("val_labels_bin"):
        if not dc.get("train_labels_bin") or not dc.get("val_labels_bin"):
            raise ValueError("Both train_labels_bin and val_labels_bin must be configured.")
        train_labels = np.memmap(dc["train_labels_bin"], dtype=np.int32, mode="r")
        val_labels = np.memmap(dc["val_labels_bin"], dtype=np.int32, mode="r")
        if len(train_labels) != len(train) or len(val_labels) != len(val):
            raise ValueError("SFT token and label files must have matching lengths.")
        for name, labels in (("train", train_labels), ("validation", val_labels)):
            supervised_labels = labels[labels != -100]
            if not supervised_labels.size:
                raise ValueError(f"{name} SFT split has no supervised targets.")
            if int(supervised_labels.min()) < 0 or int(supervised_labels.max()) >= model_cfg.vocab_size:
                raise ValueError(f"{name} SFT labels contain token IDs outside model vocab_size.")
    seq = model_cfg.max_seq_len
    if len(train) <= seq + 1 or len(val) <= seq + 1:
        raise ValueError("Both splits need more than max_seq_len + 1 tokens.")
    if int(train.max()) >= model_cfg.vocab_size or int(val.max()) >= model_cfg.vocab_size:
        raise ValueError("Dataset contains token IDs outside model vocab_size.")

    train_supervised = (
        None if train_labels is None else np.flatnonzero(train_labels[1:] != -100) + 1
    )
    val_supervised = (
        None if val_labels is None else np.flatnonzero(val_labels[1:] != -100) + 1
    )
    if train_supervised is not None and (not train_supervised.size or not val_supervised.size):
        raise ValueError("Both SFT splits must contain supervised assistant tokens.")

    # Vectorized memmap gather avoids Python slicing/stacking per sample.
    offsets = np.arange(seq, dtype=np.int64)
    def batch(source, labels=None, supervised=None):
        if labels is None:
            starts = np.random.randint(0, len(source) - seq, size=batch_size, dtype=np.int64)
        else:
            positions = supervised[np.random.randint(0, supervised.size, size=batch_size)]
            lows = np.maximum(0, positions - seq)
            highs = np.minimum(positions - 1, len(source) - seq - 1)
            random_offsets = (
                np.random.random(size=batch_size) * (np.maximum(highs - lows, 0) + 1)
            ).astype(np.int64)
            starts = np.where(
                highs >= lows,
                lows + random_offsets,
                np.maximum(0, np.minimum(positions - 1, len(source) - seq - 1)),
            )
        indices = starts[:, None] + offsets[None, :]
        x_np = np.asarray(source[indices], dtype=np.int64)
        y_source = source if labels is None else labels
        y_np = np.asarray(y_source[indices + 1], dtype=np.int64)
        x, y = torch.from_numpy(x_np), torch.from_numpy(y_np)
        return x.to(device, non_blocking=device.type == "cuda"), y.to(device, non_blocking=device.type == "cuda")

    # AdamW decay is applied to matrix weights, not normalization vectors.
    decay, no_decay = [], []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": float(tc.get("weight_decay", 0.1))},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    fused = device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
    optimizer = torch.optim.AdamW(
        groups, lr=float(tc["learning_rate"]), betas=(0.9, 0.95), fused=fused
    )

    use_bf16 = device.type == "cuda" and precision == "bf16" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    if precision == "bf16" and device.type == "cuda" and not use_bf16:
        print("BF16 unavailable: using FP32 for numerical safety.")
    use_amp = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("config") != mc:
            raise ValueError("Checkpoint model config does not match the selected training config")
        if state.get("tokenizer_sha256") != tokenizer_sha256:
            raise ValueError("Resume checkpoint tokenizer fingerprint is missing or does not match.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        start_step = int(state["step"]) + 1
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if "numpy_rng" in state:
            np.random.set_state(state["numpy_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        if device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resuming at step {start_step}")
    elif args.init_from:
        state = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if state.get("config") != mc:
            raise ValueError("Initialization checkpoint model config does not match the selected config")
        model.load_state_dict(state["model"])
        print(f"Initialized model weights from {args.init_from}; optimizer starts fresh.")

    if tc.get("compile", False) and hasattr(torch, "compile"):
        print("Compiling model (first step will take longer)...")
        model = torch.compile(model)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(path, step):
        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        state = {
            "step": step,
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": mc,
            "tokenizer_sha256": tokenizer_sha256,
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }
        if device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        checkpoint_path = Path(path)
        temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        torch.save(state, temporary_path)
        temporary_path.replace(checkpoint_path)

    if start_step >= max_steps:
        raise ValueError(f"resume step {start_step} is already at or beyond max_steps={max_steps}")

    for step in range(start_step, max_steps):
        if warmup_steps and step < warmup_steps:
            lr = max_lr * (step + 1) / warmup_steps
        else:
            decay_progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, decay_progress)))
            lr = min_lr + (max_lr - min_lr) * cosine
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        step_start = time.perf_counter()
        for _ in range(accumulation):
            inputs, targets = batch(train, train_labels, train_supervised)
            teacher_targets = None
            teacher_logits = None
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    teacher_logits, _ = teacher(inputs)
                    if args.kd_top_k:
                        teacher_targets = compress_teacher_logits(
                            teacher_logits, args.kd_temperature, args.kd_top_k
                        )
                        del teacher_logits
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                student_logits, loss = model(inputs, targets)
                if teacher is not None:
                    kd_mask = None if train_labels is None else (targets != -100)
                    if args.kd_top_k:
                        kd_loss = distillation_topk_kl_from_targets(
                            student_logits, teacher_targets, args.kd_temperature, kd_mask
                        )
                    else:
                        kd_loss = distillation_kl_loss(
                            student_logits, teacher_logits, args.kd_temperature, kd_mask
                        )
                    loss = (1.0 - args.kd_alpha) * loss + args.kd_alpha * kd_loss
                scaled_loss = loss / accumulation
            scaler.scale(scaled_loss).backward()
            total_loss += loss.detach().float().item()
        if not math.isfinite(total_loss):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Non-finite training loss at step {step}: {total_loss}")

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(tc.get("grad_clip", 1.0)),
            error_if_nonfinite=False,
        )
        gradients_finite = bool(torch.isfinite(torch.as_tensor(grad_norm)).item())
        if not gradients_finite and not use_fp16:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                f"Non-finite gradient norm at step {step}: {float(grad_norm)}"
            )
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer_skipped = use_fp16 and (not gradients_finite or scaler.get_scale() < old_scale)

        if step % log_interval == 0:
            elapsed = time.perf_counter() - step_start
            vram = (
                f" vram={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB"
                if device.type == "cuda" else ""
            )
            print(
                f"step={step} train_loss={total_loss / accumulation:.4f} "
                f"grad_norm={float(grad_norm):.3f} lr={lr:.2e} "
                f"step_time={elapsed:.2f}s skipped_update={optimizer_skipped}{vram}"
            )

        if eval_interval > 0 and step % eval_interval == 0:
            model.eval()
            losses = []
            with torch.inference_mode():
                for _ in range(eval_batches):
                    inputs, targets = batch(val, val_labels, val_supervised)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        _, val_loss = model(inputs, targets)
                    losses.append(val_loss.float().item())
            mean_loss = sum(losses) / len(losses)
            print(f"validation_loss={mean_loss:.4f} perplexity={math.exp(min(mean_loss, 20)):.2f}")

        if save_interval > 0 and step > 0 and step % save_interval == 0:
            # Keep one rolling, atomically replaced checkpoint on Drive.
            # Older numbered checkpoints remain valid recovery points.
            save_checkpoint(output / "latest.pt", step)

    save_checkpoint(output / "final.pt", max_steps - 1)
    print(f"Training finished: {output / 'final.pt'}")


if __name__ == "__main__":
    main()
