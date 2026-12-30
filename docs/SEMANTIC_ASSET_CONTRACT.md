# 语义资产契约

**契约状态**：Schema 1.0 初版。共同元数据字段相对稳定，领域 payload 保持开放。应通过少量异构研究样本验证后再冻结版本。

## 设计目标

- 用共同元数据实现检索、版本管理、来源追踪和跨资产关联。
- 保持 `payload` 开放，使事实、人物研究、因果关系、情绪序列和长篇文学分析使用适合其语义的表达。
- 将原文明确内容、推断、解读和合成内容分开标记。
- 让主要字段可由 JSON Schema 和项目校验器验证。

## 必需字段

| 字段 | 说明 |
|---|---|
| `schema_version` | 契约版本。当前为 `1.0` |
| `asset_id` | 数据集中唯一的稳定 ID |
| `asset_type` | 开放字符串，如 `event_analysis` 或 `literary_report` |
| `evidence_type` | `explicit`、`inferred`、`interpretive` 或 `synthetic` |
| `source_refs` | 原文来源引用数组。非合成资产至少需要一个引用 |
| `provenance` | 生产方式与生产者，模型生产时记录模型标识 |
| `payload` | 与 `asset_type` 对应的开放对象 |

## 推荐元数据

- `granularity` 使用 `L1`–`L8`，可记录多个粒度。
- `understanding_depth` 使用 `D1`–`D6`。
- `domain_tags` 使用开放标签，而非固定封闭枚举。
- `related_assets` 记录 `target_id` 和关系类型。跨文件引用存在性由 `--closed-references` 批次检查。
- `confidence` 为 0–1 或 `null`。它表示当前分析者置信度，不是客观正确概率。
- `review_status` 为 `draft`、`pending`、`accepted` 或 `rejected`。

## 来源定位

每个来源引用必须包含语料 ID、文档 ID、原始文件 SHA-256、解码编码、起止偏移和偏移单位。当前只支持切分器采用的 `unicode_code_point`，即严格解码后的字符串中 0-based 半开区间。可选行号必须成对出现且范围有序。

来源引用不必嵌入大段原文。训练导出时可通过文档 ID 和偏移按需回查。数据集级校验器可用原始文件检查哈希与偏移上限。

## 认识状态约束

- `explicit`、`inferred`、`interpretive` 需要至少一个 `source_ref`。
- `synthetic` 可以没有原文来源，但必须记录其生成者与生成过程。
- `inferred` 与 `interpretive` 的具体依据、替代解释、反例和不确定性放在 `payload` 内。
- `synthetic` 不能伪装成原著事实。来源资产通过 `related_assets` 标记。
- 关系目标存在性只有在批次包含完整引用集合时才开启闭合引用检查。

## Provenance

`provenance.kind` 支持 `human`、`model`、`rule`、`pipeline` 和 `imported`。所有类型都需要 `producer`。`model` 生产必须额外提供 `model_id`。可选记录 `prompt_id` 和 `method`，以支持生成流程复现。

## 开放 Payload

顶层外壳采用明确字段集合，以便发现元数据拼写错误。内容载荷只约束为 JSON 对象，其字段由 `asset_type` 和对应的领域规范定义。不要为每种语义资产加入一堆空值字段，也不要强迫长篇分析压缩成固定短字段。

当前通用样例包含事实、文学解读和原创迁移任务，见 [`examples/semantic-assets/semantic-assets.example.jsonl`](../examples/semantic-assets/semantic-assets.example.jsonl)。

## 校验

```bash
PYTHONPATH=src python -m literature_llm.semantic_assets \
  examples/semantic-assets/semantic-assets.example.jsonl \
  --closed-references
```

验证指定源文件的摘要和字符偏移范围：

```bash
PYTHONPATH=src python -m literature_llm.semantic_assets \
  path/to/assets.jsonl \
  --source document-id=path/to/source.txt
```

当提供 `--source` 时，所有被引用的 `document_id` 都必须通过该参数映射到相应文件。多个文件可以重复传参。

项目校验器还检查资产 ID 唯一性、偏移非空、行号范围、元数据枚举、关系字段以及可选的闭合引用。JSON Schema 文件位于 [`schemas/semantic-asset.schema.json`](../schemas/semantic-asset.schema.json)。

## 暂不定义

本契约不规定每种文学语义内容的内部结构，不规定数据库，也不规定训练样本格式。正式的语义资产 Schema 升级应提升 `schema_version`，并保留对应迁移说明。
