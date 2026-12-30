# 独立评估集规范

**规范状态**：评估集 v0.1。首版定义评估样本、分割清单、来源组隔离和封存文件指纹。真实测试内容、评分校准和基线结果须按具体数据集建立。

## 目标边界

评估集衡量模型能力，不进入 SEE 的语义研究、TDE 的样本生成或任何训练数据池。开发集可用于诊断和调整流程。封存测试集只用于阶段性最终报告，不用于反复修改提示、样本或训练方案。

评估契约覆盖六类基准：

| 类别 | 目标 |
|---|---|
| A | 闭卷知识调用 |
| B | 来源作品留出内容理解 |
| C | 陌生情境中的理解和迁移 |
| D | 开放创作 |
| E | 对抗条件和认知边界 |
| F | 通用能力保持 |

记忆、理解、泛化和创造分别分析。初版不要求统一总分或固定各评分维度的权重。

## 评估样本契约

机器可读记录定义在 [`schemas/evaluation-example.schema.json`](../schemas/evaluation-example.schema.json)。每条记录包括：

- 稳定 case ID、数据集、基准类别、开发或封存测试分割及访问级别。
- 指令、响应类型、能力标签、提示和可选上下文或对话。
- 参考答案、期望证据、期望行为或已知限制，可按任务选择。
- 一个或多个开放评分维度及说明，不要求数值权重。
- 来源组、可选原文定位和题目生成沿袭。

开发记录标记为 `open`。封存测试记录标记为 `restricted`，交给日常 SEE/TDE 工作流之前不得解封。

## 分组清单

[`schemas/evaluation-split-manifest.schema.json`](../schemas/evaluation-split-manifest.schema.json) 为每个数据集指定训练、开发和封存测试来源组。一个来源组只能属于一个分割。拆分单位应覆盖共享事件、场景及其改写，避免相同信息跨分割变形泄漏。

作品留出、单作品连续章节留出和无标题长文本的区块留出适用不同评估目标。清单生成前应按[通用语料处理与切分策略](CORPUS_PREPARATION.md)确定模式。只满足字符比例而没有独立来源组或隔离边界的清单不能支持可靠泛化结论。

清单记录源语料指纹、版本化清单 ID、封存文件哈希与记录数。单文件便捷模式仍使用文件原始字节的 SHA-256。数据集模式使用 canonical input fingerprint，它按文档 ID、相对 POSIX 路径、作品归属、编码、处理配置和每个文件的 SHA-256 计算，因此文件排列顺序不会改变指纹。哈希绑定文件内容并支持完整性检查。它不能单独提供操作系统层的访问控制，也不能证明历史上从未有人查看过文件。真实封存题目应放在训练和研究工作区之外的受控存储。

示例清单位于 [`examples/evaluation/split-manifest.example.json`](../examples/evaluation/split-manifest.example.json)。其中的语料哈希和封存文件指纹是占位值，不可用于真实数据。

## 校验

源码树下运行：

```bash
PYTHONPATH=src python -m literature_llm.evaluation_data \
  examples/evaluation/development-examples.example.jsonl \
  --split-manifest examples/evaluation/split-manifest.example.json \
  --training-data examples/training-data/training-examples.example.jsonl
```

校验器检查样本契约、ID 唯一、数据集和分割分配、训练与评估来源组交集，以及训练记录是否全部属于 `train`。`--source-corpus` 可核对单文件或目录语料指纹。输入 `sealed_test` 文件时，会额外核对清单中的 SHA-256 和记录数。命令不会解封或载入外部封存数据。

与来源定位绑定的真实数据应在开发样本生成前冻结分组清单。已有 SEE/TDE 校验器均限制记录位于 `train`，提交训练数据时还应提供相应清单执行来源组核验。`--training-data` 用于逐记录核查训练沿袭，不能替代上游对清单版本、原文来源或文件可访问权限的管理。

## 开发与封存流程

1. 先按来源组生成并审核分割清单，再运行 SEE/TDE。
2. 只将训练分割提供给语义研究和训练数据生成。
3. 使用开放开发集定位错误和校准评分规程。
4. 训练方案冻结后，受控评估流程读取封存测试文件并生成最终报告。
5. 报告记录清单 ID、测试文件 SHA-256、模型权重、推理配置、评审规则及分项结果。

开发集可以被迭代使用，因此需监控反复调参造成的适配。封存测试结果只用于阶段报告。若封存测试集被用于调试，应创建新版本并将该版本改为开发用途。

## 评分与报告

评分规程可包含事实和证据准确性、逻辑一致性、深度、不确定性、语言自然度、指令遵循和任务相关的创作维度。每个 case 可选择适用维度。评审者记录原始判断与分歧，开放任务可使用匿名成对盲评。AI 评审只作为辅助。

机器可读运行报告结构位于 [`schemas/evaluation-run-report.schema.json`](../schemas/evaluation-run-report.schema.json)。报告按模型和 case 记录分项评分、评审来源、错误标签及未评分原因。可选汇总结果记录样本数、统计区间及评审分歧摘要。报告必须绑定评估文件哈希、数据分割清单版本、模型权重和推理配置。基线需在微调之前使用同一评估版本测量。项目暂不固化统一分值阈值、统计方法和维度权重。

校验评估样本和运行报告：

```bash
PYTHONPATH=src python -m literature_llm.evaluation_data \\
  examples/evaluation/development-examples.example.jsonl \\
  --split-manifest examples/evaluation/split-manifest.example.json \\
  --training-data examples/training-data/training-examples.example.jsonl \\
  --run-report path/to/evaluation-run-report.json
```

## 当前实现限制

初版提供评估记录 Schema、分割清单 Schema、开发集样例和来源组校验命令。测试题实际保密需要由使用方的文件权限和存储边界实现，仓库代码只能核对公开记录和封存文件哈希。真实评估题、人工校准和基线测量仍待按目标数据集落实。
