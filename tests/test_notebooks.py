from __future__ import annotations

import ast
import unittest
from pathlib import Path

import nbformat

ROOT = Path(__file__).parents[1]


class NotebookTests(unittest.TestCase):
    def test_colab_training_notebook_is_valid_and_contains_no_saved_outputs(self) -> None:
        notebook_path = ROOT / "notebooks/colab_qlora_workflow.ipynb"
        notebook = nbformat.read(notebook_path, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            with self.subTest(cell=index):
                self.assertEqual(cell.get("outputs", []), [])
                self.assertIsNone(cell.get("execution_count"))
                source = "\n".join(
                    line
                    for line in cell.source.splitlines()
                    if not line.lstrip().startswith(("%", "!"))
                )
                ast.parse(source, filename=f"{notebook_path.name}:cell-{index}")


if __name__ == "__main__":
    unittest.main()
