# Training Data Engine prompt pack

**Prompt pack version**: `tde-0.1`

The six paths are independent generators. Select a path and task because the source assets support it, not because every scene must produce one example of every type. Prompts generate model-visible payloads only. Source references, teacher identity, review notes, difficulty basis, and split lineage remain in the training record envelope.

The generator should return a candidate record conforming to `schemas/training-example.schema.json`. New records start as `candidate`. Only reviewed `accepted` records may enter CPT/SFT/DPO exports. Rejected records and reasons remain available for error analysis.

- [Native corpus](01-native-corpus.md)
- [Knowledge reconstruction](02-knowledge-reconstruction.md)
- [Comprehension and reasoning](03-comprehension-reasoning.md)
- [Transfer](04-transfer.md)
- [Creative generation](05-creative-generation.md)
- [Critique and correction](06-critique-correction.md)

Do not use sealed test material or development artifacts that can expose evaluation answers. Validate source-group assignments against the approved training manifest. Use a bounded generation budget and stop when marginal novelty or coverage gain is low.
