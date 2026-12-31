from scripts.evaluate_public import DEFAULT_TASKS, build_parser


def test_public_suite_includes_english_and_french_benchmarks():
    assert {
        "mmlu", "gsm8k", "ifeval", "arc_challenge",
        "hellaswag", "truthfulqa_mc2", "french_bench",
        "belebele_fra_Latn", "belebele_eng_Latn",
        "mgsm_direct_fr", "mgsm_direct_en", "hendrycks_math", "mmlu_pro", "bbh",
    }.issubset(set(DEFAULT_TASKS))


def test_public_runner_defaults_to_native_filou_backend():
    args = build_parser().parse_args(["--checkpoint", "runs/model.pt"])
    assert args.backend == "filou"
    assert args.limit is None
    assert args.tasks == DEFAULT_TASKS


def test_public_runner_accepts_integer_smoke_limit():
    args = build_parser().parse_args(["--checkpoint", "model.pt", "--limit", "5"])
    assert args.limit == 5.0


def test_default_task_names_resolve_in_the_pinned_harness():
    import pytest
    pytest.importorskip("lm_eval")
    from lm_eval.tasks import TaskManager

    loaded = TaskManager().load(DEFAULT_TASKS)
    assert loaded["tasks"] or loaded["groups"]
