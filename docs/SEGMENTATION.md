# 结构切分规范

**实现状态**：初版。当前工具建立可复现的物理结构索引，不声称自动理解完整叙事语义。

## 目标

为后续语义研究提供稳定、可回溯的文本跨度和层级索引。切分结果不覆盖源文件，所有标题规则和人工修订都应可保存、复跑和审查。

索引到 train/development/sealed_test 的通用流程见[语料处理与切分策略](CORPUS_PREPARATION.md)。本页只定义文本结构索引，不单独决定评估目标或切分模式。

## 输入与输出

输入是任意可按指定编码严格解码的文本文件。工具记录源文件 SHA-256、解码编码、字符数、行数、段落模式和标题规则结果。

输出目录包含：

- `segments.jsonl`：逐行 JSON 片段对象。
- `segmentation-report.json`：总体计数、结构标题、覆盖规则来源和未匹配的人工覆盖行。

段落与句子记录包含实际文本和源码定位。文档与标题记录只存标题及定位，避免把整篇正文在 JSONL 中复制多次。

## 片段对象

```json
{
  "segment_id": "deterministic-id",
  "parent_id": "parent-segment-id",
  "segment_type": "paragraph",
  "text": "source text",
  "source_ref": {
    "document_id": "document-segment-id",
    "start_offset": 120,
    "end_offset": 138,
    "offset_unit": "unicode_code_point",
    "line_start": 8,
    "line_end": 8
  }
}
```

偏移采用严格解码后字符串中的 0-based 半开区间 `[start_offset, end_offset)`，单位为 Unicode 码点。调用方可直接用同一解码文本切片复原 `text`。行号从 1 开始。来源文件哈希写入报告，确保偏移引用对应的具体文件版本。

片段 ID 由源文件哈希、片段类型和起止偏移确定。同名标题不会合并，重复标题仍保留独立 ID。父子关系仅表示文本包含关系，跨章节或非包含关联应放入后续语义资产的关联字段。

## 当前分段规则

1. 先对标题行分类。通用规则识别中文章/节/回/幕/卷/部/篇、序章/序幕/楔子/引子/尾声/后记，英文 Chapter/Section/Part/Volume/Book，以及 Markdown 标题。
2. 卷/部/篇和 Part/Volume/Book 默认作为层级 1，章/节/回和 Chapter/Section 默认作为层级 2。Markdown 使用井号数量表示层级。
3. 重复标题允许存在。若自动规则误判，使用数据集级 JSON 覆盖文件确认标题层级或排除行。
4. 标题建立嵌套 section 索引。下一条相同或更高层级标题会结束当前 section。
5. 段落默认按空行分组。对于每个非空物理行就是一个文本段落的文件，可设置 `--paragraph-mode line`。
6. 可选句子跨度由多语言终止标点规则产生，属于启发式边界，需按具体语言和语料校准。

场景和事件依赖叙事理解，当前版本不从物理空行或固定长度自动推断。应在后续加入可审核的候选边界、人工修订或语义标注流程。

通用规则不能覆盖所有作品特有的卷内结构。像“前传”或“正传”这样的标签需要通过数据集覆盖文件补充，并在训练切分前核对其父子层级。

## 人工覆盖格式

数据集覆盖文件采用 UTF-8 JSON：

```json
{
  "headings": [
    {"line": 100, "level": 1, "title": "Part One"}
  ],
  "ignore_lines": [12],
  "ignore_ranges": [[1, 8]]
}
```

行号以原始解码文本的物理行计数。人工标题覆盖该行自动识别结果。忽略行和范围不会作为标题或段落输出。覆盖文件属于数据集配置，核心代码不包含作品专用标题。

## 验收检查

- 对每个带文本的片段，`source[start_offset:end_offset]` 必须与输出文本完全一致。
- 每个非根片段的 `parent_id` 必须存在，ID 在单个索引内唯一。
- section 区间须包住其子片段，且同级边界单调前进。
- 重复标题不造成 ID 冲突。
- 人工覆盖中的超范围行和未匹配标题应报告。
- 原始文件哈希、编码、偏移单位和段落模式写入报告。
- 语义场景和事件边界单独标识，不由本规范的物理结构推断。

## 运行

```bash
literature-corpus-segment path/to/corpus.txt \
  --encoding utf-8-sig \
  --paragraph-mode blank \
  --overrides path/to/dataset-overrides.json \
  --output-dir data/processed/dataset-name
```

添加 `--include-sentences` 会在段落之下输出启发式句子片段。生成的语料建议放在被 Git 忽略的 `data/processed/` 中。
