# 设计文档索引

LiteratureLLM 是面向多种文学语料的通用研究与工程项目。本文档集记录项目目标、架构边界、数据策略、评估机制和交付阶段。各项规模数字与方法建议均标注为已确认原则或待验证方案。

- [项目核心设计](PROJECT_CORE.md) 说明项目目标、范围、成功标准与设计原则。
- [快速开始](QUICKSTART.md) 提供从自有文本审计、分段、切分审核到 Colab 训练的完整操作路径。
- [系统架构](ARCHITECTURE.md) 说明五个引擎、数据资产层、训练隔离和推理边界。
- [数据设计](DATA_DESIGN.md) 说明多粒度语义、证据模型、数据生产路径与质量控制。
- [语义资产契约](SEMANTIC_ASSET_CONTRACT.md) 给出机器可读 Schema、示例资产和验证规则。
- [SEE 研究规范](SEE_RESEARCH_SPEC.md) 说明研究任务、九轮 Prompt、队列调度、证据协议和停止条件。
- [TDE 训练数据规范](TRAINING_DATA_ENGINE.md) 说明六条生产路径、样本契约、难度、来源沿袭和质检导出。
- [质量审核规范](QUALITY_REVIEW.md) 说明通过门控、人工审核维度、确定性审核报告和版本规则。
- [结构切分规范](SEGMENTATION.md) 说明当前结构索引工具、偏移语义、覆盖文件和验收条件。
- [通用语料处理与切分策略](CORPUS_PREPARATION.md) 说明原文保护、边界审核、切分模式、泄漏检查和当前实现差距。
- [训练与评估](TRAINING_AND_EVALUATION.md) 说明训练路线、基准集、实验设计和反馈闭环。
- [Colab QLoRA 训练](COLAB_TRAINING.md) 说明 CPT→SFT 阶段、私有 Drive 检查点、恢复和 Colab 硬件配置。
- [独立评估集规范](EVALUATION_SET.md) 说明评估记录、来源组隔离、封存文件指纹、运行报告和测试流程。
- [数据与模型使用说明](DATA_AND_MODEL_POLICY.md) 说明项目代码、用户语料、基础模型、适配器和 Colab 运行环境的边界。
- [实施路线图](ROADMAP.md) 说明阶段产物、依赖关系和当前状态。

龙族是项目中的一个示例数据集，示例特定的编码、卷标题和边界观察记录在 [示例说明](../examples/dragon-raja/README.md)。
