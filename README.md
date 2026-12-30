# LiteratureLLM

[![CI](https://github.com/ccc12138/LiteratureLLM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ccc12138/LiteratureLLM/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

Dataset-general tools for preparing literary text collections, building reviewable training and evaluation splits, and adapting open-weight language models with QLoRA.

**Research software in active development.** The data pipeline and CPT/SFT runners are implemented. Model quality, benchmark results, and training recipes still need validation for each dataset and base model.

[中文快速开始](docs/QUICKSTART.md) · [Full documentation](docs/README.md) · [Colab QLoRA notebook](notebooks/colab_qlora_workflow.ipynb)

## What it does

- Ingests a single text file, a directory, or a JSON dataset manifest
- Keeps document offsets and source hashes separate across files
- Groups volumes and chapter files by explicit `work_id`
- Produces structural indexes and draft splits for human review
- Provides validated contracts for semantic research, SFT data, and evaluation sets
- Runs continued pretraining and supervised fine-tuning with QLoRA, including a Colab workflow

The core pipeline is dataset-driven. Work-specific rules live in the dataset manifest or its private overrides.

```mermaid
flowchart LR
    A[Dataset manifest or text files] --> B[Audit and source-linked segmentation]
    B --> C[Review groups and freeze split]
    C --> D[CPT with QLoRA]
    D --> E[Optional curated SFT]
    E --> F[Dataset-specific evaluation]
```

## Quick start

Python 3.11 or newer is required. Data preparation runs on CPU. QLoRA training needs a compatible GPU or a Colab runtime.

```bash
git clone https://github.com/ccc12138/LiteratureLLM.git
cd LiteratureLLM
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Prepare a dataset from a JSON manifest

```bash
literature-corpus-prepare \
  --dataset-manifest path/to/dataset.json \
  --output-dir data/private/my-dataset
```

A manifest lists documents and their logical works. Paths are relative to `root`, which defaults to the manifest directory.

```json
{
  "schema_version": "1.0",
  "dataset_id": "my-literary-library",
  "root": "../my-literature",
  "documents": [
    {
      "document_id": "work-a/volume-01",
      "path": "work-a/volume-01.txt",
      "work_id": "work-a",
      "encoding": "utf-8-sig",
      "order": 0,
      "role": "primary_text"
    },
    {
      "document_id": "work-a/volume-02",
      "path": "work-a/volume-02.txt",
      "work_id": "work-a",
      "encoding": "utf-8-sig",
      "order": 1,
      "role": "primary_text"
    },
    {
      "document_id": "work-b",
      "path": "work-b.txt",
      "work_id": "work-b",
      "encoding": "utf-8",
      "order": 2,
      "role": "primary_text"
    },
    {
      "document_id": "work-c",
      "path": "work-c.txt",
      "work_id": "work-c",
      "encoding": "utf-8",
      "order": 3,
      "role": "primary_text"
    }
  ]
}
```

Both volumes share a `work_id`, so work-level holdout keeps them in the same split. Three independent works are listed so the example can supply a group to each split. Directory discovery is available for quick inventory and treats each discovered file as a separate work. Use a manifest when files belong together or use different encodings.

The convenience form for one file is

```bash
literature-corpus-prepare path/to/book.txt \
  --dataset-id my-book \
  --encoding utf-8-sig \
  --output-dir data/private/my-book
```

Preparation writes an input manifest, per-document audit, source-linked segments, and draft split files. Review `split-manifest.review.json`, then freeze the split explicitly

```bash
literature-corpus-split-review \
  data/private/my-dataset/split-manifest.json \
  --output data/private/my-dataset/split-manifest.reviewed.json
```

The review command asks for `REVIEWED`. Training data preparation refuses a draft split. A three-way split also needs enough independent source groups for the chosen strategy.

Follow the [quickstart](docs/QUICKSTART.md) for the full workflow, or use the [Colab notebook](notebooks/colab_qlora_workflow.ipynb) after reviewing the [training guide](docs/COLAB_TRAINING.md).

## Input formats and privacy

The current input layer reads plain text, Markdown, and text files with explicitly selected encodings. JSONL, EPUB, PDF, and HTML need a format adapter before segmentation. The system does not infer relationships between works from filenames.

Source texts, processed corpus data, split manifests, training outputs, and model weights are excluded from Git by default. The repository includes generic fixtures and a small Dragon Raja example override, but not the source novel or its segmented corpus. Audit reports can include source paths and detected headings, so keep them in a private directory.

Check the rights for source texts and generated data before training or redistribution. The MIT license applies to project code and documentation. Base-model licenses and dataset rights must be reviewed separately. See the [data and model policy](docs/DATA_AND_MODEL_POLICY.md).

## Documentation

- [Dataset input and manifest format](docs/DATASET_INPUT.md)
- [Corpus preparation and split strategy](docs/CORPUS_PREPARATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Training and evaluation](docs/TRAINING_AND_EVALUATION.md)
- [Colab QLoRA training](docs/COLAB_TRAINING.md)
- [Evaluation set design](docs/EVALUATION_SET.md)
- [Project roadmap](docs/ROADMAP.md)

## Development

```bash
python -m pytest -q
ruff check src tests scripts
```

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), the [code of conduct](CODE_OF_CONDUCT.md), and [security reporting guidance](SECURITY.md).
