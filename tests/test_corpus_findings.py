from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from literature_llm.corpus_findings import build_corpus_findings, main


class CorpusFindingsTests(unittest.TestCase):
    def test_private_findings_report_records_integrity_and_manual_review_items(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.txt"
            source_bytes = (
                "声明\r\nDISTINCTIVE_PRIVATE_BODY_SENTENCE\r\n"
                "DISTINCTIVE_PRIVATE_BODY_SENTENCE\r\n"
            ).encode("gb18030")
            source.write_bytes(source_bytes)
            report = build_corpus_findings(source, "gb18030")

        self.assertEqual(report["raw_bytes"], len(source_bytes))
        self.assertEqual(report["decoded_character_count"], len(source_bytes.decode("gb18030")))
        self.assertEqual(report["line_endings"]["crlf"], 3)
        self.assertEqual(report["manual_review_findings"], [])
        self.assertEqual(report["duplicate_line_candidates"][0]["count"], 2)
        self.assertNotIn("DISTINCTIVE_PRIVATE_BODY_SENTENCE", str(report))

    def test_cli_rejects_an_unreviewed_source_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.txt"
            output = Path(temp_dir) / "report.json"
            source.write_text("different corpus", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                status = main([str(source), "--encoding", "utf-8", "--output", str(output)])

        self.assertEqual(status, 2)
        self.assertFalse(output.exists())

    def test_findings_detect_known_synthetic_anomalies_without_global_replacement(self) -> None:
        lines = ["x"] * 14440
        lines[12] = "屠龙’之路"
        lines[718] = "Lve"
        lines[14439] = "广告 t x t 8 0"
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.txt"
            source.write_text("\n".join(lines), encoding="utf-8")
            report = build_corpus_findings(source, "utf-8")

        line_numbers = {item["line"] for item in report["manual_review_findings"]}
        self.assertIn(13, line_numbers)
        self.assertIn(719, line_numbers)
        self.assertEqual(report["advertisement_line"]["line"], 14440)
