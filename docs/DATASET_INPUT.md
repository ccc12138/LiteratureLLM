# 数据集输入层

文学素材的输入单位是**数据集**。一个数据集可以只有一个 TXT，也可以包含多部作品、分卷文件、章节文件、不同编码的文本和附加元数据。`corpus_input` 只负责清点文件、严格解码配置和作品归组，后续的结构识别、切分和训练仍然分阶段执行。

`corpus_input` 是准备、分段和训练流程使用的规范输入层。仓库中保留的
`dataset_manifest.py` 只提供旧版 provenance 清单的独立审计兼容接口，不是另一套训练入口。

## 三种输入方式

### 单文件

单文件是便捷写法。系统会创建一个文档和一个同名来源组，保持对旧命令的兼容。

```python
from pathlib import Path
from literature_llm.corpus_input import resolve_dataset_input

dataset = resolve_dataset_input(
    Path("data/raw/my-book.txt"),
    dataset_id="my-book",
    encoding="utf-8-sig",
)
```

### 目录发现

目录会递归发现 `.txt`、`.text`、`.md` 和 `.markdown` 文件。常见的 `README`、许可证和封面文件会被默认排除，显式 `--include` 可以覆盖这个便捷过滤。每个保留下来的文件默认是一个独立作品来源组，这个保守默认避免把同一作品的分卷错误地当成独立评估作品，也避免同名文件被悄悄合并。

```python
dataset = resolve_dataset_input(
    Path("data/raw/my-library"),
    dataset_id="my-library",
    include=["novels/**/*.txt"],
    exclude=["**/draft/**", "**/*.bak.txt"],
)
```

目录发现适合快速审计。若多个文件属于同一作品，使用下面的清单显式声明 `work_id`。

### JSON 清单

清单是可复现运行的推荐方式。路径相对于 `root`，不把原文复制进仓库。`work_id` 表示逻辑作品，同一作品的多个文件可以共享它。

```json
{
  "schema_version": "1.0",
  "dataset_id": "my-literary-library",
  "root": "../raw",
  "defaults": {
    "encoding": "utf-8-sig",
    "format": "text"
  },
  "documents": [
    {
      "document_id": "book-a/volume-01",
      "path": "book-a/volume-01.txt",
      "work_id": "book-a",
      "title": "Book A, volume 1",
      "metadata": {"language": "zh"}
    },
    {
      "document_id": "book-a/volume-02",
      "path": "book-a/volume-02.txt",
      "work_id": "book-a",
      "title": "Book A, volume 2"
    },
    {
      "document_id": "book-b",
      "path": "book-b.md",
      "work_id": "book-b",
      "encoding": "utf-8"
    }
  ],
  "works": [
    {"work_id": "book-a", "title": "Book A", "order": 1},
    {"work_id": "book-b", "title": "Book B", "order": 2}
  ],
  "metadata": {"license_review": "pending"}
}
```

加载清单：

```python
from literature_llm.corpus_input import load_dataset_manifest

dataset = load_dataset_manifest(Path("configs/my-library.dataset.json"))
print(dataset.document_ids)
print(dataset.work_ids)
print(dataset.fingerprint())
```

也可以用 `literature_llm.corpus_input` 生成带 SHA-256 和字节数的输入清单：

```bash
PYTHONPATH=src python -m literature_llm.corpus_input \
  data/raw/my-library \
  --dataset-id my-library \
  --output data/private/my-library/input-manifest.json
```

## 统一对象

解析结果为 `DatasetSpec`，包含：

- `dataset_id` 数据集稳定名称。
- `documents` 文档列表。每条记录包含 `document_id`、文件路径、`work_id`、编码、格式和可选元数据。
- `works` 逻辑作品列表。一个作品可包含多个文档。
- `root` 路径基准。
- `fingerprint()` 输入指纹。它由清单配置、文档元数据和每个文件的 SHA-256 共同决定，不包含机器相关的绝对根路径。

`read_document(document)` 对原始字节进行严格解码。编码错误会停止处理，不使用替换字符。返回的快照含原始 SHA-256、字节数和解码文本，供审计与分段适配器使用。

## 归组与切分原则

- 一个 `document_id` 只对应一个文件版本。相同作品的分卷文件使用不同 `document_id`，共享 `work_id`。
- `work_id` 是切分层的逻辑来源组候选。切分器接入数据集输入后，应优先将完整作品分配给同一个集合。
- 一个包含多个文档但只有一个 `work_id` 的数据集，默认不会自动拆到多个集合。若研究目标确实是同一作品内部的连续留出，需要显式选择 `contiguous_sections` 或 `contiguous_blocks`。
- 目录自动发现不猜测作品关系。需要合并时写清单并审核。
- 文件名、目录名和扩展名不能证明作品边界。翻译版、修订版、章节拆分和重复副本需要在清单中显式记录。
- 物理文件边界保留在 `document_id` 中。后续拼接文本时不能跨 `work_id` 连接 CPT 窗口。

## 当前格式边界

首版实现支持严格解码的纯文本格式。`format` 当前支持 `text`、`plain_text` 和 `markdown`，包括 TXT、Markdown 和其他可按编码读取的纯文本文件。JSONL、EPUB、PDF、HTML 等格式应由独立适配器先转换为带稳定 `document_id`、原始文件哈希和来源定位的文本文档，再进入这一层。这样不会把格式解析规则混入通用分段器。

机器可读契约位于 [`schemas/dataset-input.schema.json`](../schemas/dataset-input.schema.json)。
