# Dragon Raja example dataset

This directory documents one example corpus used to exercise the general LiteratureLLM tooling. It does not define project scope or default behavior. The source TXT is supplied locally by the user and is not copied into this repository.

The sample file decodes strictly as GB18030 and uses CRLF line endings. It contains 26,900 lines and 1,919,880 decoded characters. The current structural index detects 94 headings, including the act headings in Parts I and II. It does not yet identify the Part III labels for its prequel, main story, and epilogue, so the chapter hierarchy still needs manual review.

Run the generic audit with an example-specific heading pattern and wrapper markers:

```bash
PYTHONPATH=src python -m literature_llm.corpus_audit \
  "path/to/your-corpus.txt" \
  --dataset-name dragon-raja-example \
  --encoding gb18030 \
  --heading-pattern '^龙族(?:[ⅠⅡⅢIVX]+|[123])?·.*$' \
  --start-marker '用户上传之内容开始' \
  --end-marker '用户上传之内容结束' \
  --output data/private/dragon-raja-corpus-audit.json
```

The report records file statistics, generic heading candidates, and custom title-marker candidates. It does not contain the novel's body text.

Write the dataset-specific anomaly report to a private path. The report records line numbers, reasons, lengths, and hashes without copying source lines. The command refuses to overwrite an existing report.

```bash
literature-dragon-raja-findings \
  "path/to/your-corpus.txt" \
  --encoding gb18030 \
  --output data/private/dragon-raja-corpus-findings.json
```

## Structural segmentation example

The sample uses one paragraph per physical line and has repeated/conflicting volume title lines. The example override file accepts five manually checked volume boundaries and excludes the upload wrapper, synopsis/front matter, and duplicate-title lines. It demonstrates a dataset-specific review file rather than Dragon Raja logic in the reusable segmenter.

```bash
PYTHONPATH=src python -m literature_llm.segment_corpus \
  "path/to/your-corpus.txt" \
  --dataset-name dragon-raja-example \
  --encoding gb18030 \
  --paragraph-mode line \
  --overrides examples/dragon-raja/segmentation-overrides.json \
  --include-sentences \
  --output-dir data/processed/dragon-raja-example
```

Output files are ignored by Git. Sentence spans use general punctuation heuristics. Scene and event boundaries remain unannotated for this pass.

## Split review finding

The current index detects the Part I and II act boundaries and chapter headings in Part III, but leaves three Part III narrative labels unindexed. These omissions create undersized residual groups and can distort split balancing. The first split review had only one development group. A later version improved the numeric balance, but still contains tiny residual groups. Neither manifest is an approved training or evaluation split.

Before training, add and review the missing boundaries, then choose a split strategy such as holding out a complete work. Do not treat the generated split as an approved benchmark. Keep the source text, materialized records, and all private review reports outside the public repository.
