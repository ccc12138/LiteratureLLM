# LiteratureLLM

LiteratureLLM is a dataset-agnostic research and engineering project for preparing literary corpora and fine-tuning open-weight language models. It is designed to support different works, languages, source formats, and levels of analysis. No single novel or corpus defines the project.

The current research direction is corpus-driven model training without RAG. The repository includes corpus auditing, multi-granularity segmentation, semantic research and training-data contracts, grouped data splits, QLoRA CPT/SFT runners, and held-out development checks.

## Design documents

Read the [design index](docs/README.md) for the project core, system architecture, data design, training and evaluation plan, and implementation roadmap.

Community and release guidance is in [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md).

Before publishing datasets or model artifacts, review the [data and model use policy](docs/DATA_AND_MODEL_POLICY.md). The repository license covers project code and documentation only.

## Project status

- Phase 01: generic text-corpus auditing is implemented.
- Phase 02: structural and paragraph segmentation with source-location tracking is implemented as an initial version. Semantic scene and event boundaries still need a reviewable workflow.
- Phase 03: the first version of the semantic-asset contract and validator is implemented.
- Phase 04: the first version of SEE task contracts, pass prompts, scheduling rules, and stopping criteria is implemented.
- Phase 05: the first version of TDE record contracts, path prompts, and dataset validation/export is implemented.
- Phase 06: the first version of accepted-record gates and deterministic quality-review reports is implemented. Semantic review and reviewer calibration remain to be validated.
- Phase 07: the first version of evaluation-record contracts, split manifests, and lineage validation is implemented. Real sealed cases, scoring calibration, and baseline results remain to be established per dataset.
- Phase 08: QLoRA continued pretraining and supervised fine-tuning runners plus a Colab workflow are implemented. GPU runs, capability benchmarks, and model quality still require user-specific experiments.
- Phase 09: full semantic extraction, larger controlled experiments, and final model evaluation remain to be completed.

Corpus-specific assumptions belong in dataset adapters or example documentation, not in the core project.

## Quick start

Use Python 3.11 or newer. The current audit command uses only the Python standard library.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
literature-corpus-audit path/to/corpus.txt --encoding utf-8-sig --dataset-name my-corpus --output data/private/my-corpus-audit.json
```

You can also run the tool from the source tree without installing it:

```bash
PYTHONPATH=src python -m literature_llm.corpus_audit path/to/corpus.txt --encoding utf-8-sig --output data/private/corpus-audit.json
```

The audit tool reads the source file without modifying or copying it. Encoding is configurable. Generic Chinese, English, and Markdown headings are detected automatically, and `--heading-pattern` can add a dataset-specific rule. Optional `--start-marker` and `--end-marker` arguments record known wrapper boundaries without assuming that every dataset uses them. Audit reports can contain detected title text and a local source path, so keep them in the ignored private-data directory.

Build a structural/paragraph index with exact decoded-source offsets:

```bash
literature-corpus-segment path/to/corpus.txt --encoding utf-8-sig --output-dir data/processed/my-corpus
```

The segmenter writes `segments.jsonl` and `segmentation-report.json`. Headings can be corrected through a dataset-specific overrides JSON. Paragraphs default to blank-line grouping. Use `--paragraph-mode line` for sources where each physical line is a paragraph. Sentence spans are optional heuristic candidates. Scene and event segmentation are not inferred by this tool.

`literature-corpus-prepare` accepts a single text file, a directory, or an explicit dataset manifest. It combines audit, per-document segmentation, and draft split generation in one private output directory. It never freezes the split or starts training.

```bash
literature-corpus-prepare path/to/corpus.txt \
  --dataset-id my-corpus \
  --encoding utf-8-sig \
  --output-dir data/private/my-corpus
```

For a dataset with several files, use a manifest when files belong to logical
works or when encodings differ. Paths are relative to `root`. Files sharing a
`work_id` stay together for the default work holdout strategy.

```bash
literature-corpus-prepare \
  --dataset-manifest configs/my-literary-dataset.json \
  --output-dir data/private/my-literary-dataset
```

The manifest can list one file per chapter, several volumes of one work, or
many independent works. Directory discovery is available for a quick inventory
and conservatively treats each discovered file as its own work.

```json
{
  "schema_version": "1.0",
  "dataset_id": "my-literary-dataset",
  "root": "../raw",
  "documents": [
    {"document_id": "work-a/01", "path": "work-a/01.txt", "work_id": "work-a", "encoding": "utf-8-sig", "order": 0, "role": "primary_text"},
    {"document_id": "work-b", "path": "work-b.txt", "work_id": "work-b", "encoding": "gb18030", "order": 1, "role": "primary_text"}
  ]
}
```

The private output includes `input-manifest.json`, document-level audit
records, local source offsets, document and work IDs, and a dataset fingerprint.
The source files are never concatenated, so an offset in one file cannot be
mistaken for an offset in another file.

Validate a JSONL file of semantic assets:

```bash
literature-semantic-assets-validate examples/semantic-assets/semantic-assets.example.jsonl --closed-references
```

Use `--source DOCUMENT_ID=PATH` to also verify source file hashes and decoded offset bounds. Repeat that option for multiple documents.

Validate a SEE research-task queue against the frozen training split:

```bash
literature-semantic-research-validate examples/semantic-research/research-tasks.example.jsonl --closed-lineage --split-manifest examples/evaluation/split-manifest.example.json
```

The task contract restricts SEE scopes to the training split and requires finite call/token budgets. See the [SEE research spec](docs/SEE_RESEARCH_SPEC.md) and [prompt pack](prompts/semantic-research/README.md).

Validate and export accepted TDE records against the frozen split manifest:

```bash
literature-training-data-validate examples/training-data/training-examples.example.jsonl \
  --split-manifest examples/evaluation/split-manifest.example.json \
  --available-assets examples/training-data/available-assets.example.json \
  --source example-document=tests/fixtures/source.txt \
  --export-accepted data/processed/accepted-training-examples.jsonl
```

TDE supports six independent paths and multiple payload formats, including source prose, instructions, dialogue, completion, transformation, simulation, critique/correction, and DPO pairs. See [training-data design](docs/TRAINING_DATA_ENGINE.md) and the [quality-review rules](docs/QUALITY_REVIEW.md).

Validate an open evaluation development set against its group manifest and training lineage:

```bash
PYTHONPATH=src python -m literature_llm.evaluation_data \
  examples/evaluation/development-examples.example.jsonl \
  --split-manifest examples/evaluation/split-manifest.example.json \
  --training-data examples/training-data/training-examples.example.jsonl
```

The evaluation contract supports six benchmark categories and separates open development cases from restricted sealed-test artifacts. See [evaluation-set design](docs/EVALUATION_SET.md).

Create and review deterministic source-group split assignments for a corpus:

```bash
literature-corpus-split data/processed/my-corpus/segments.jsonl \
  --source-corpus path/to/my-corpus.txt \
  --dataset-id my-corpus \
  --output data/private/my-corpus-split-manifest.json
```

By default `auto` keeps source sections in order and creates contiguous train/development/test regions, with one whole group excluded on both sides of each boundary. If there are too few usable sections, it creates consecutive character-sized blocks instead. This is a structural heuristic and still requires review. The command writes a review inventory beside the manifest, including each group's order, source offsets, size, assignment, and any excluded boundary groups. Review both files before training. Then freeze the reviewed manifest without overwriting the draft.

```bash
literature-corpus-split-review data/private/my-corpus-split-manifest.json \
  --output data/private/my-corpus-split-manifest.reviewed.json
```

Use `--split-mode work_holdout` when complete logical works should stay together, or `balanced_groups` when source groups are independent and randomized assignment fits the evaluation goal. Group overrides must preserve contiguous order when a contiguous mode is selected. The end-to-end audit, segment, split, review, and Colab workflow is in the [quickstart](docs/QUICKSTART.md). The CLI accepts a single file, a directory, or a JSON dataset manifest. Files sharing a `work_id` remain together under work holdout, and each document keeps its own source-offset space.

## Train on your corpus

Start with the [quickstart](docs/QUICKSTART.md) for an end-to-end path from your own text through audit, segmentation, split review, and training. The [Colab training guide](docs/COLAB_TRAINING.md) and [QLoRA notebook](notebooks/colab_qlora_workflow.ipynb) cover CPT, optional curated SFT, resumable Drive checkpoints, development loss, and private qualitative samples. The notebook defaults to a pinned 4B base model when the assigned GPU has at least 16 GiB, with a pinned 1.7B fallback below that threshold. Colab hardware availability varies by session.

The training code uses `train` for optimizer updates and `development` for loss and sample review. `sealed_test` is excluded from the runner's model inputs. The complete source corpus and segment index are still present in the Colab workspace, so this split is an experimental leakage guard rather than an access-control boundary. Keep the original corpus, generated datasets, adapters, and evaluation materials private.

## Repository layout

- `src/literature_llm/` contains reusable project code.
- `data/raw/` is a local location for source corpora. Corpus files are ignored by Git.
- `data/processed/` is reserved for generated datasets and is ignored by Git.
- `examples/` contains generic contract fixtures and dataset-specific examples.
- `data/private/` contains local audit reports, segmentation outputs, split drafts, and other sensitive artifacts. Its contents are ignored by Git.

Dragon Raja is one example dataset. Its encoding, title markers, and observed boundary issues are documented under `examples/dragon-raja/` and are not project-wide defaults.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and pull-request guidance, and [SECURITY.md](SECURITY.md) for private vulnerability and sensitive-data reports.
