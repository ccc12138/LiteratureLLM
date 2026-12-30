# Colab QLoRA 训练

本页说明如何用自有文学语料，在 Colab GPU 上运行可复现的 CPT 与 SFT 适配器训练。完整单元、Drive 检查点恢复和 development 样例生成见 [`notebooks/colab_qlora_workflow.ipynb`](../notebooks/colab_qlora_workflow.ipynb)。龙族仅为一个示例数据集，项目入口不包含作品专用逻辑。

## 训练阶段

1. 对自有数据集的每个文档严格解码、审查结构标题，并生成保留独立文件偏移的索引。
2. 在审阅来源组后冻结 `train`、`development`、`sealed_test` 切分清单。
3. CPT 仅使用 `train` 来源组更新参数。基础模型与 CPT 适配器在同一 development 语料上报告训练前后 loss。
4. 可选 SFT 继续训练已完成的 CPT 适配器。只使用质量状态为 `accepted` 且所有检查通过的 SFT 样例。样例来源组必须属于 `train`。
5. SFT 前后仍使用 development 原文语料评估 loss。笔记本从相同的 development 提示生成基础模型与适配模型的配对样例，使用确定性解码并标记为非 sealed 测试。正式封存评估另行管理。

CPT 与 SFT 是训练目标。QLoRA 是本入口采用的参数更新方式。CPT 主要适应原生文本分布，单独 CPT 不能证明模型已经掌握文学分析、推理或创作任务。若要评估这些能力，需审核并提供 SFT 任务样例，再按 [`QUALITY_REVIEW.md`](QUALITY_REVIEW.md) 人工检查输出。

当前入口尚未实现 DPO 优化器，也没有完成通用能力基准、原文留出基准或人工盲评的自动化运行器。训练损失和少量 development 样例只能帮助诊断，不代表整体能力提升或已达到高质量结果。DPO 样本格式契约已定义，可待 CPT/SFT 与正式评估得到可信结果后再加入训练阶段。

## Colab 设置

- 运行时使用 Colab GPU。Google AI Pro 不保证某一种 GPU、显存或时长，笔记本会读取真实硬件信息。
- 默认建议使用已核验 Apache-2.0 的 `Qwen/Qwen3-4B-Base`，revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`。至少 16 GiB 显存时先尝试序列长度 1,024、单样本 batch 和梯度检查点。显存低于 16 GiB 时笔记本改用 `Qwen/Qwen3-1.7B-Base`，revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`。实际是否可训练仍取决于 runtime。
- 每次使用前复核基础模型的上游模型卡、许可证和使用条款。模型许可证与语料处理权是不同事项。
- 原文、数据集清单、分段索引、切分清单、训练样例、检查点、适配器和生成审核文件保存在用户自己的私有 Drive。代码不会将语料复制到仓库或推送模型到 Hub。
- 首次正式训练前完成编码、分段和切分审核。默认 `auto` 模式按原文顺序分配连续章节组，边界两侧各排除一个完整组；章节组不足时改用连续文本块。生成的清单先处于 `draft` 状态。审核清单并输入 `REVIEWED` 后，Notebook 会创建绑定原文和分段内容哈希的 reviewed manifest。当前系统尚未执行跨集合近重复检查，标题识别也不代表边界已获确认。通用原则和实现边界见[语料处理与切分策略](CORPUS_PREPARATION.md)。
- 如果需要手动调整完整章节/故事线的 split，可在私有 JSON 文件中把来源组 ID 映射到目标 split，例如 `{"chapter-group-001": "development"}`。命令行使用 `--group-overrides path/to/private-overrides.json`，Notebook 则把 `GROUP_SPLIT_OVERRIDES_FILE` 指向私有 Drive 文件。覆写会重新计算训练 segment 白名单和 manifest ID，也会拒绝未知来源组或清空任一 split。

## 检查点与恢复

训练默认每 100 个 optimizer steps 保存检查点，并保留最近两个。Colab 断线后，笔记本从 Drive 中选择最新检查点。恢复时复用原 run 目录。运行器会校验基础模型及 revision、原文哈希、分段文件哈希、规范化分段内容哈希、split manifest、训练配置和初始适配器哈希。任一 provenance 不同都会拒绝恢复。完成的 run 不可恢复，新的实验应使用新的 run 目录。

检查点用于应对 runtime 中断，不是完整的训练托管服务。Google Drive 需要保持挂载，等待写入完成。运行器在当前环境中提供 CPU 单元测试，实际量化、训练速度和 Colab 显存仍需由用户在目标 GPU 上验证。

## 命令行入口

安装仓库和 Colab 训练依赖后可在 Colab Python 单元调用 `run_cpt_qlora(CPTConfig(...))` 与 `run_sft_qlora(SFTConfig(...))`。两个入口都需要数据集输入清单、segments 和已审阅 split manifest。SFT 还需要 accepted training examples 文件与已完成的 CPT 适配器目录。

命令行也可从本地 CUDA 环境运行：

```bash
literature-train-qlora corpus.txt segments.jsonl split-manifest.json \
  --output-dir runs/my-dataset/cpt-001 \
  --dataset-id my-dataset \
  --model-id Qwen/Qwen3-4B-Base \
  --model-revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 \
  --model-license Apache-2.0

literature-train-sft-qlora corpus.txt segments.jsonl split-manifest.json accepted-sft.jsonl \
  --cpt-adapter-dir runs/my-dataset/cpt-001/adapter \
  --output-dir runs/my-dataset/sft-001 \
  --dataset-id my-dataset \
  --model-id Qwen/Qwen3-4B-Base \
  --model-license Apache-2.0
```

首轮建议用短 `--max-steps` 验证完整链路，再运行目标训练预算。`--save-steps` 和 `--save-total-limit` 可调节检查点间隔与保留数。恢复时向同一输出目录传入该目录 `adapter/checkpoint-N` 下的 `--resume-from-checkpoint`。原文、SFT 数据和本地输入路径不会写入 run manifest，数据哈希及配置会记录。
