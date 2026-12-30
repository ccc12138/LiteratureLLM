# Contributing

Thanks for helping improve LiteratureLLM. Contributions should keep the project dataset-agnostic and should not require a particular novel, corpus encoding, GPU vendor, or model provider.

Participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). For sensitive reports, follow [Security reporting guidance](SECURITY.md).

## Development setup

Use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests
```

For model-training work, use the optional `training` dependencies in a compatible GPU environment. CPU-only pull requests should cover data preparation and validation without downloading model weights.

## Changes to data contracts

- Update the relevant JSON Schema, Python validator, examples, and documentation together.
- Preserve deterministic behavior and source lineage when changing segmentation, preparation, or split logic.
- For breaking schema changes, increment the schema version and document migration expectations.
- Add tests for malformed input, leakage boundaries, and supported legacy inputs where applicable.
- Do not add literary source text, private derived text, credentials, model caches, adapter weights, or private evaluation cases to pull requests.

## Training and model changes

Training changes should record the configuration, data and split fingerprints, model and tokenizer revisions, dependency versions, random seeds, and runtime hardware. Treat generated adapters and model outputs as private by default. Keep training out of routine CI unless a small deterministic CPU test can exercise the code path without downloading weights.

## Pull requests

Run tests and the style check before submitting. Describe the affected workflow, new dependencies, compatibility implications, and any manual validation that requires Colab or a GPU. Include only synthetic or openly redistributable fixtures.
