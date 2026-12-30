from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

QUALITY_STATUSES = ("candidate", "accepted", "rejected")
TRAINING_STAGES = ("CPT", "SFT", "DPO")


def build_quality_report(examples: list[Any], dataset_sha256: str) -> dict[str, Any]:
    status_counts = Counter()
    stage_counts = Counter()
    path_counts = Counter()
    source_groups: dict[str, dict[str, set[str] | int]] = {}
    payload_examples: dict[str, list[str]] = defaultdict(list)
    reason_counts = Counter()

    for example in examples:
        status = example["quality_control"]["status"]
        stage = example["training_stage"]
        path = example["path"]
        example_id = example["example_id"]
        status_counts[status] += 1
        stage_counts[stage] += 1
        path_counts[path] += 1

        payload_text = json.dumps(
            example["payload"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        payload_digest = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
        payload_examples[payload_digest].append(example_id)

        for group_id in example["source_group_ids"]:
            coverage = source_groups.setdefault(
                group_id,
                {"example_count": 0, "training_stages": set(), "paths": set()},
            )
            coverage["example_count"] += 1
            coverage["training_stages"].add(stage)
            coverage["paths"].add(path)

        for reason in example["quality_control"]["decision_reasons"]:
            reason_counts[(status, reason)] += 1

    duplicate_payloads = [
        {"payload_sha256": digest, "example_ids": sorted(example_ids)}
        for digest, example_ids in payload_examples.items()
        if len(example_ids) > 1
    ]
    duplicate_payloads.sort(key=lambda item: item["example_ids"])

    return {
        "report_schema_version": "1.0",
        "source_dataset_sha256": dataset_sha256,
        "record_count": len(examples),
        "counts": {
            "quality_status": {
                status: status_counts[status] for status in QUALITY_STATUSES
            },
            "training_stage": {
                stage: stage_counts[stage] for stage in TRAINING_STAGES
            },
            "path": dict(sorted(path_counts.items())),
        },
        "source_group_coverage": [
            {
                "source_group_id": group_id,
                "example_count": coverage["example_count"],
                "training_stages": sorted(coverage["training_stages"]),
                "paths": sorted(coverage["paths"]),
            }
            for group_id, coverage in sorted(source_groups.items())
        ],
        "exact_payload_duplicates": duplicate_payloads,
        "decision_reasons": [
            {"status": status, "reason": reason, "count": count}
            for (status, reason), count in sorted(reason_counts.items())
        ],
    }


def write_quality_report(
    examples: list[Any], dataset_sha256: str, destination: Path
) -> None:
    report = build_quality_report(examples, dataset_sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
