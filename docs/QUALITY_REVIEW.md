# 训练数据质量审核规范

**规范状态**：质量审核 v0.1。首版落实确定性契约门控和数据集审核清单。事实判断、表达质量、近重复和学习价值仍需人工或模型实验验证。

## 审核决定

每条记录的 `quality_control.status` 只能是 `candidate`、`accepted` 或 `rejected`。

- `candidate` 表示仍需审核或存在未完成检查。
- `accepted` 表示已完成记录中声明的检查，所有检查均为 `pass`，且至少有一条检查记录。
- `rejected` 表示保留记录和拒绝原因，用于后续误差分析，不进入训练导出。

三种状态都必须提供非空 `decision_reasons`。拒绝和候选记录保存在审核数据中。通过导出器只会将 `accepted` 记录写入训练文件。

## 门控层级

### 自动确定性门控

训练数据校验器负责检查：

1. 训练样本契约、字段类型、格式与 CPT/DPO 约束。
2. 样本 ID 唯一、来源资产可用、来源组处于训练白名单。
3. 原文哈希、偏移范围、编码和来源引用结构。
4. 训练记录只标记为 `train`，不接受验证集或测试集记录。
5. 被接受记录的质检检查已全部通过。
6. 空白归一化后相同的 DPO `chosen` 和 `rejected` 不能构成偏好对。

所有确定性检查通过后，才允许导出 accepted 数据。审核清单不会覆盖或修改输入记录。

### 内容与任务审核

人工审核须检查记录适用的维度，并保存检查名称、结果、审核者和必要说明：

- 来源证据能否支持事实、关系、人物心理和因果陈述。
- 任务输入是否充分，回答是否切题，结论是否保留合理的不确定性。
- 时间线、人物视角、场景逻辑和作品内一致性是否成立。
- 文本是否自然、连贯，人物声音和创作要求是否得到遵守。
- 错误示例、纠正目标及偏好理由是否准确，是否把有问题的回答作为训练目标。
- 生成模型和模板是否造成机械复述、风格趋同或原文近似复制。

自动规则不能证明语义正确性。语义争议应记录证据和审核理由，不能仅凭教师模型一致性决定接受。

## 审核报告

可在 TDE 校验命令中附加 `--quality-report`。报告符合 [`quality-review-report.schema.json`](../schemas/quality-review-report.schema.json)，绑定输入 JSONL 的 SHA-256，并汇总审核状态、训练阶段、生成路径、来源组覆盖、决定理由和完全相同的 payload。

```bash
PYTHONPATH=src python -m literature_llm.training_data \
  examples/training-data/training-examples.example.jsonl \
  --split-manifest examples/evaluation/split-manifest.example.json \
  --available-assets examples/training-data/available-assets.example.json \
  --source example-document=tests/fixtures/source.txt \
  --quality-report data/private/training-data-review.json
```

完全相同 payload 按排序后的 JSON 字段计算指纹。报告会列出重复记录，供审核者判断是否冗余。该检查不等于近重复或语义矛盾检测。来源组覆盖只描述当前数据中的分布，不会替项目推断目标覆盖率。

报告用于定位审核工作，不授予数据集质量通过状态。通过样本导出仍以逐条 accepted 决定为准。学习价值、迁移能力和通用能力退化只能由受控训练与评估实验判断。

## 版本与拒绝记录

审核报告以输入文件哈希识别具体数据版本。修改记录后应重新生成报告，不沿用旧报告的统计结论。Prompt、生成器和模型版本记录在样本 `provenance` 中。

拒绝记录及其理由保存在审核数据中，便于发现系统性失败。对审核标准的变更应提升规范版本，并保留足以复现历史审核结果的输入版本和记录元数据。

## 暂未自动化

本版不自动判断事实正确性、证据充分性、人物一致性、文风质量或学习增益，也不对相似度设固定拒绝阈值。近重复与语义冲突仍需要审核工具和人工抽查方案迭代。
