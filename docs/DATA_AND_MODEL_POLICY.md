# Data and model use

## Separate permissions

The repository's MIT license applies to its code and documentation. It does not grant rights to literary works supplied by users, model weights obtained from third parties, or adapters and generated artifacts. Each source corpus, base model, tokenizer, adapter, and redistributed output may have separate terms. Check the applicable terms before processing, sharing, publishing, or hosting those materials. This project does not determine whether a particular use is permitted.

The Dragon Raja files are not included in the repository. Its example documentation and audit metadata exist to exercise generic tooling. Users provide their own corpus files and decide where their data and generated artifacts are stored.

## Private data handling

- Keep source texts, tokenized text, derived datasets, split manifests, adapters, checkpoints, and private evaluation cases in ignored `data/private/`, `data/raw/`, `data/processed/`, or `runs/` paths, or in an equivalent private location.
- Do not commit absolute paths that disclose a local username or machine layout. Redact paths from reports before publishing them.
- Avoid printing source passages or secrets in notebook outputs. Clear notebook outputs before committing notebooks.
- Do not push corpora, adapters, or evaluation artifacts to model or dataset hosting services unless their terms and the relevant data permissions have been reviewed.

## Colab and external services

Colab notebooks execute in a Google-hosted runtime. Mounting Drive gives that runtime access to the mounted files according to the permissions granted in the notebook session. Model downloads contact the configured model host. Keep private corpus data in the runtime or private Drive paths, and do not enable external logging or publishing integrations unless intentionally configured.

Google AI Pro availability does not guarantee a particular GPU, memory size, runtime duration, or quota. Training notebooks should inspect the assigned runtime and save resumable outputs to the user's chosen private location.

## Model artifacts

Fine-tuning adapters depend on the selected base model and are governed by that model's distribution terms in addition to the data used to create them. The training pipeline should record immutable model and tokenizer revisions, data fingerprints, training configuration, and runtime details. Keep artifacts private by default and review them for memorized or reproduced source text before considering any distribution.
