# 从自有文学语料到训练

这条流程适用于用户自己的 TXT 或其他纯文本文学语料。项目不会上传原文，也不会把未审核的切分结果直接用于训练。

## 1. 安装

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
```

训练依赖可以在 Colab 中单独安装：

```bash
python -m pip install -r requirements/colab-training.txt
```

## 2. 审计原文

先使用严格编码读取原文。编码不确定时，先用文本编辑器或系统工具确认，不要用替换字符继续处理。

```bash
literature-corpus-audit path/to/my-corpus.txt \
  --dataset-name my-literary-corpus \
  --encoding utf-8-sig \
  --output data/private/my-literary-corpus/audit.json
```

审阅报告中的文件指纹、行数、换行格式、标题候选和包装标记。候选标题只是线索，不能自动视为可靠章节边界。

也可以使用 `literature-corpus-prepare` 一次性生成审计报告、结构索引和切分草案。它不会覆盖已有产物，也不会冻结切分或启动训练。对于章节很少的短文本，报告可能警告开发集或测试集来源组过少，这时只能作为有限诊断，不能宣称稳定评估。

```bash
literature-corpus-prepare path/to/my-corpus.txt \
  --dataset-id my-literary-corpus \
  --encoding utf-8-sig \
  --output-dir data/private/my-literary-corpus
```

使用这个组合命令后可以直接从第 5 步开始审核和冻结。需要人工覆盖或想逐阶段检查时，继续使用下面的独立命令。

数据集也可以是目录或 JSON 清单。目录发现适合快速清点，默认把每个文本文件当作独立作品。分卷、章节文件或不同编码文件应写清单，并让同一作品共享 `work_id`。

```bash
literature-corpus-prepare \
  --dataset-manifest configs/my-literary-dataset.json \
  --output-dir data/private/my-literary-dataset
```

清单的每条 `documents` 记录至少指定 `path`。推荐同时指定稳定的
`document_id`、`work_id`、`encoding`、`order` 和 `role`。同一 `work_id`
的多条记录会保留独立的源偏移，并在默认作品留出策略中进入同一个集合。

## 3. 建立结构索引

```bash
literature-corpus-segment path/to/my-corpus.txt \
  --dataset-name my-literary-corpus \
  --encoding utf-8-sig \
  --paragraph-mode blank \
  --output-dir data/private/my-literary-corpus/segments
```

如果每个非空物理行就是一个段落，使用 `--paragraph-mode line`。按需添加 `--include-sentences` 生成启发式句子候选。人工覆盖文件可确认标题层级、排除站点包装或忽略错误标题，格式见[结构切分规范](SEGMENTATION.md)。

## 4. 生成待审核切分

```bash
literature-corpus-split data/private/my-literary-corpus/segments/segments.jsonl \
  --source-corpus path/to/my-corpus.txt \
  --dataset-id my-literary-corpus \
  --grouping-level 2 \
  --split-mode auto \
  --embargo-groups 1 \
  --output data/private/my-literary-corpus/split-manifest.json
```

`auto` 会在识别到足够多且按原文连续的章节组时使用连续章节留出，否则建立连续文本区块。该判断是结构启发式，不代表标题已确认。边界两侧默认各排除一个完整来源组作为隔离带。结果会同时生成 `split-manifest.review.json`，其中包含组顺序、原文偏移、行号、字符量和排除原因。

可选模式如下。

- `contiguous_sections` 适用于已确认章节或卷边界的单部作品。
- `contiguous_blocks` 适用于没有可靠标题的长文本。可用 `--block-size-characters` 调整区块大小。
- `balanced_groups` 只在来源组近似独立同分布时使用。它会平衡体量，但不保证集合在原文中连续。

先人工检查审阅清单，再决定是否使用私有来源组覆写文件。覆写只能移动已分配组，连续模式下不能破坏顺序或隔离带。

## 5. 检查并冻结训练输入

审阅组清单后，运行冻结命令并明确输入 `REVIEWED`。它会生成独立的新文件，不覆盖草案。

```bash
literature-corpus-split-review \
  data/private/my-literary-corpus/split-manifest.json \
  --output data/private/my-literary-corpus/split-manifest.reviewed.json
```

冻结的 manifest 绑定原文 SHA-256、分段内容 SHA-256、切分模式、比例、隔离配置和来源组分配。训练材料化与语义数据生成会拒绝仍处于草案状态的新 manifest。改变原文、分段覆盖规则或切分策略时生成新的草案，不覆盖旧版本。

训练前至少确认以下事项。

- 站点声明、目录、广告和其他非正文内容已排除或明确保留。
- 同一作品的多个文件没有被误当成独立作品。
- 训练、开发和封存测试来源组互不重叠。
- 隔离组没有进入 `train_segment_ids`。
- 开发集和封存测试集有足够独立来源组。否则只报告有限的诊断结果。
- 原文许可、基础模型许可和生成数据许可分别核对。

## 6. 在 Colab 训练

在 Colab 打开[`Colab QLoRA 工作流`](../notebooks/colab_qlora_workflow.ipynb)，将运行时切换为 GPU，并把数据集放进私有 Drive。对《龙族》示例，将 TXT 和 `data/private/dragon-raja-example/segmentation-overrides.json` 放在 `MyDrive/LiteratureLLM/datasets/dragon-raja-example/`，设置 `DATASET_ID="dragon-raja-example"`、`SOURCE_CORPUS` 为该目录中的 TXT、`ENCODING="gb18030"`、`PARAGRAPH_MODE="blank"`，并让 `SEGMENTATION_OVERRIDES` 指向覆盖 JSON。

从上到下运行 notebook，检查审计和切分表。确认分组无误后才输入 `REVIEWED`。默认 `MAX_STEPS=-1` 表示训练一轮，运行 CPT 单元即可开始训练。检查点和适配器会保存到 Drive 的 `runs/dragon-raja-example/cpt/`。Colab 中断时，使用同一数据、设置和目录重新运行，notebook 会从最近检查点恢复。SFT 是可选的后续步骤，需要另行准备通过审核的指令样例。

## 7. 失败时的处理

- 编码失败：停止，确认编码后重新运行。
- 标题候选明显错误：修改私有覆盖文件并重新生成分段索引。
- 来源组太少：减少评估目标，或明确标记无法建立可信三分集。不要随机拆段凑比例。
- 隔离带导致数据量不足：降低隔离组数、改用仅开发集诊断，或增加合法语料。不要把隔离内容塞回训练集。
- 训练前后语料或 manifest 变更：创建新的实验目录和新的 manifest ID。

更完整的边界原则和当前实现限制见[通用语料处理与切分策略](CORPUS_PREPARATION.md)。
