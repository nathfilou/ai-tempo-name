from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_pretraining_pilot_is_a_bounded_smoke_run():
    config = load_config("pretrain_pilot.yaml")
    training = config["training"]
    assert config["model"]["vocab_size"] == 16384
    assert config["model"]["max_seq_len"] == 1024
    assert training["max_steps"] == 1000
    assert training["batch_size"] * training["gradient_accumulation_steps"] == 32
    assert training["learning_rate"] > training["min_learning_rate"]
    assert config["data"]["train_bin"] != config["data"]["val_bin"]


def test_distillation_config_matches_sft_architecture_and_uses_lower_lr():
    sft = load_config("sft.yaml")
    distill = load_config("distill.yaml")
    assert distill["model"] == sft["model"]
    assert distill["training"]["learning_rate"] < sft["training"]["learning_rate"]
    assert distill["data"]["train_labels_bin"]
    assert distill["data"]["val_labels_bin"]
    assert "distillation" in distill["data"]["train_bin"]


def test_cpu_finetuning_profiles_match_cpu_pretraining_architecture():
    pretrain = load_config("pretrain_cpu.yaml")["model"]
    for name in ("sft_cpu.yaml", "distill_cpu.yaml"):
        config = load_config(name)
        assert config["model"] == pretrain
        assert config["training"]["precision"] == "fp32"
        assert config["training"]["batch_size"] == 1
        assert config["training"]["gradient_accumulation_steps"] == 32


def test_training_configs_use_supported_precision_and_positive_schedule():
    for name in ("pretrain_pilot.yaml", "distill.yaml"):
        training = load_config(name)["training"]
        assert training["precision"] in {"fp32", "fp16", "bf16"}
        assert 0 < training["warmup_steps"] < training["max_steps"]
        assert training["batch_size"] > 0
        assert training["gradient_accumulation_steps"] > 0


def test_cpu_and_gpu_profiles_are_distinct_and_hardware_safe():
    cpu = load_config("pretrain_cpu.yaml")
    gpu = load_config("pretrain_gpu.yaml")
    assert cpu["runtime"]["device"] == "cpu"
    assert cpu["training"]["precision"] == "fp32"
    for key in ("vocab_size", "max_seq_len", "dim", "n_layers", "n_heads", "n_kv_heads", "multiple_of", "tie_embeddings"):
        assert cpu["model"][key] == gpu["model"][key]
    assert cpu["model"]["max_seq_len"] == 1024
    assert cpu["model"]["dim"] == 512
    assert cpu["model"]["n_layers"] == 12
    assert cpu["model"]["gradient_checkpointing"] is True
    assert gpu["runtime"]["device"] == "cuda"
    assert gpu["training"]["batch_size"] == 1
    assert gpu["model"]["gradient_checkpointing"] is True
    assert cpu["training"]["batch_size"] * cpu["training"]["gradient_accumulation_steps"] == 32
    assert gpu["training"]["batch_size"] * gpu["training"]["gradient_accumulation_steps"] == 32
