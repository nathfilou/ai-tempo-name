# FilouAI (working name)

> Compact, general-purpose language-model research project. The project name is temporary and will be changed later.

**Status:** foundation / research phase — no trained model is published yet.

## Mission

Research and build a compact general-purpose language model that offers the strongest practical quality per parameter, byte of memory, and unit of compute. The project will investigate Marlin-style recurrent reasoning and adaptive inference, while validating every improvement with reproducible experiments.

This is a research goal, not a claim that a small model already matches larger models.

## Principles

- **Measure before claiming:** publish benchmark protocols, baselines, hardware, and limitations.
- **Reproduce before modifying:** establish a faithful baseline of the reference method before proposing changes.
- **Separate model quality from inference tricks:** report base-model and reasoning-enabled results independently.
- **Keep experiments reproducible:** version datasets, configs, seeds, checkpoints, and evaluation scripts.
- **Respect data and licenses:** track every dataset/model source and its license; do not train on unverified data.
- **Build for constrained hardware:** make memory, speed, and quality first-class metrics.
- **French-first quality, general-purpose scope:** prioritize strong French and English while retaining broad capabilities.

## Initial research direction

1. Survey and reproduce the relevant Marlin method and its official evaluation setup.
2. Benchmark small open-weight base models that fit the available development hardware.
3. Build a clean training and evaluation pipeline.
4. Test supervised fine-tuning and carefully filtered distillation.
5. Investigate recurrent latent reasoning / memory and adaptive compute as separate experiments.
6. Quantize and measure deployment performance only after quality baselines are stable.

The exact base model, architecture changes, and model sizes remain decisions to make from evidence. No compatibility with a specific runtime is assumed until tested.

## Repository layout

```text
configs/       Experiment configurations
docs/          Research notes, decisions, roadmap
src/filouai/   Python package and experiment code
tests/         Automated tests
scripts/       Reproducible command-line helpers
data/          Local-only datasets (never commit raw/private data)
checkpoints/   Local-only model weights
```

## Development setup

Python 3.11 or newer is the initial target. Training dependencies will be added only when the first baseline is selected.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
```

## Project status

See [the roadmap](docs/ROADMAP.md) and [research principles](docs/RESEARCH.md).

## License

A license has not yet been selected. Until one is added, all rights are reserved by default. Check the licenses of all upstream models, code, and datasets before reuse or redistribution.
