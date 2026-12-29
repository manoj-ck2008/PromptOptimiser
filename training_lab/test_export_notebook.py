"""Offline tests for the 1-click Colab GGUF export notebook builder."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from build_notebooks import DATAPREP_BOOK, TRAIN_BOOK, verify_notebook_bundle
from build_oneclick import ONECLICK_BOOK
from contract import ROOT, parse, sha


class ExportNotebookTests(unittest.TestCase):
    def test_export_notebook_builds_verifies_and_preserves_other_notebooks(self):
        from build_export_notebook import EXPORT_BOOK, EXPORT_MODULES, build_export_notebook

        preserved = {
            name: sha((ROOT / name).read_bytes())
            for name in (DATAPREP_BOOK, TRAIN_BOOK, ONECLICK_BOOK, "PromptOptimiser-Colab-Kaggle.ipynb")
        }

        with tempfile.TemporaryDirectory() as td:
            out = build_export_notebook(ROOT, out_dir=Path(td))
            built_path = Path(out["export_path"])
            self.assertEqual(built_path.name, EXPORT_BOOK)
            self.assertTrue(built_path.is_file())

            info = verify_notebook_bundle(built_path, source_root=ROOT)
            self.assertEqual(info["em_dash_count"], 0)
            self.assertTrue(info["all_module_hashes_match"])
            self.assertTrue(info["ast_valid"])
            self.assertTrue(info["clean_outputs"])
            self.assertEqual(tuple(info["embedded_modules"]), EXPORT_MODULES)

            repo_nb = ROOT / EXPORT_BOOK
            self.assertTrue(repo_nb.is_file())
            self.assertEqual(repo_nb.read_bytes(), built_path.read_bytes())

            raw = repo_nb.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", raw)
            self.assertIn("export_gguf_via_llamacpp", raw)
            self.assertIn("1.7b-bf16-rslora-v3-e2-s42", raw)
            self.assertIn("Q4_K_M", raw)
            self.assertIn("Q8_0", raw)
            self.assertIn("SHA256SUMS", raw)
            self.assertIn("--grammar-file", raw)

            for name, digest in preserved.items():
                self.assertEqual(sha((ROOT / name).read_bytes()), digest)

    def test_export_notebook_bootstrap_extracts_all_embedded_modules(self):
        from build_export_notebook import EXPORT_BOOK, EXPORT_MODULES

        nb = parse((ROOT / EXPORT_BOOK).read_bytes())
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 2 + len(EXPORT_MODULES))

        with tempfile.TemporaryDirectory() as td:
            import os

            ns = {}
            orig = Path.cwd()
            try:
                os.chdir(td)
                for idx in range(2 + len(EXPORT_MODULES)):
                    exec(compile(code_cells[idx], f"export-cell-{idx}", "exec"), ns)
                lab = ns["LAB"]
                for mod in EXPORT_MODULES:
                    extracted = lab / mod
                    self.assertTrue(extracted.is_file(), f"Missing module {mod}")
                    self.assertEqual(extracted.read_bytes(), (ROOT / mod).read_bytes())
            finally:
                os.chdir(orig)

    def test_export_config_defaults_target_trained_run_safely(self):
        from build_export_notebook import EXPORT_BOOK

        nb = parse((ROOT / EXPORT_BOOK).read_bytes())
        first_code = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        tree = ast.parse(first_code)
        assigns = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                try:
                    assigns[stmt.targets[0].id] = ast.literal_eval(stmt.value)
                except (ValueError, TypeError):
                    pass
        self.assertEqual(assigns["RUN_NAME"], "1.7b-bf16-rslora-v3-e2-s42")
        self.assertEqual(assigns["QUANTS"], ("Q8_0", "Q4_K_M"))
        self.assertIs(assigns["RUN_SMOKE_TEST"], True)
        self.assertIs(assigns["SYNC_TO_DRIVE"], True)


if __name__ == "__main__":
    unittest.main()
