"""Unit tests for build_notebooks.py and the generated DataPrep/Train notebooks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import ROOT, parse


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _exec_bootstrap_cells(nb_path: Path, temp_dir: Path, expected_modules: tuple[str, ...]) -> dict:
    book = parse(nb_path.read_bytes().decode("utf-8"))
    ns: dict = {}
    original_cwd = Path.cwd()
    os.chdir(temp_dir)
    try:
        for idx, cell in enumerate(book["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            # Execute config, bootstrap, and folded #@title embedded module cells only.
            is_config_or_bootstrap = idx <= 4
            is_embedded_module = src.lstrip().startswith("#@title ")
            if is_config_or_bootstrap or is_embedded_module:
                exec(compile(src, f"{nb_path.name}:cell-{idx}", "exec"), ns)
            if all((ns["LAB"] / name).is_file() for name in expected_modules if "LAB" in ns):
                if not is_embedded_module and idx > 4:
                    break
    finally:
        os.chdir(original_cwd)
    return ns


class NotebookBuildTests(unittest.TestCase):
    def test_both_notebooks_build_in_tempdir_and_match_repo_notebooks_readonly(self) -> None:
        from build_notebooks import (
            DATAPREP_BOOK,
            DATAPREP_MODULES,
            TRAIN_BOOK,
            TRAIN_MODULES,
            build_all_notebooks,
            verify_notebook_bundle,
        )

        self.assertEqual(
            DATAPREP_MODULES,
            (
                "contract.py",
                "probes.py",
                "synthesize.py",
                "schemas.py",
                "audit.py",
                "metrics.py",
                "verifier.py",
                "corpus_v3.py",
            ),
        )
        self.assertEqual(
            TRAIN_MODULES,
            (
                "contract.py",
                "probes.py",
                "synthesize.py",
                "schemas.py",
                "audit.py",
                "metrics.py",
                "artifacts_audit.py",
                "drive_cache.py",
                "experiment.py",
                "verifier.py",
                "corpus_v3.py",
                "train_specialist.py",
                "export_runtime.py",
            ),
        )

        # Build into a TemporaryDirectory so running unit tests never mutates repo files.
        with TemporaryDirectory() as td:
            built = build_all_notebooks(ROOT, out_dir=Path(td))
            dataprep_path = Path(built["dataprep_path"])
            train_path = Path(built["train_path"])
            self.assertTrue(dataprep_path.is_file())
            self.assertTrue(train_path.is_file())
            self.assertEqual(_sha256_bytes(dataprep_path.read_bytes()), built["dataprep_sha256"])
            self.assertEqual(_sha256_bytes(train_path.read_bytes()), built["train_sha256"])

            # Verify both temp-built notebooks and committed repo notebooks read-only.
            for nb_path, expected_mods in (
                (dataprep_path, DATAPREP_MODULES),
                (train_path, TRAIN_MODULES),
                (ROOT / DATAPREP_BOOK, DATAPREP_MODULES),
                (ROOT / TRAIN_BOOK, TRAIN_MODULES),
            ):
                self.assertTrue(nb_path.is_file(), f"missing notebook: {nb_path}")
                report = verify_notebook_bundle(nb_path, source_root=ROOT)
                self.assertEqual(report["em_dash_count"], 0, f"em-dash found in {nb_path.name}")
                self.assertTrue(report["all_module_hashes_match"], report)
                self.assertTrue(report["ast_valid"], report)
                self.assertTrue(report["clean_outputs"], report)
                self.assertTrue(report["safe_defaults_verified"], report)
                self.assertEqual(tuple(report["embedded_modules"]), expected_mods)

                raw_text = nb_path.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", raw_text)
                for forbidden in (".private", "C:\\Users", "/Users/", "AgreliusLabs"):
                    self.assertNotIn(forbidden, raw_text, f"private path leak {forbidden!r} in {nb_path.name}")

            self.assertEqual((ROOT / DATAPREP_BOOK).read_bytes(), dataprep_path.read_bytes())
            self.assertEqual((ROOT / TRAIN_BOOK).read_bytes(), train_path.read_bytes())

    def test_dataprep_bootstrap_extracts_verified_modules_in_tempdir(self) -> None:
        from build_notebooks import DATAPREP_BOOK, DATAPREP_MODULES

        dataprep_path = ROOT / DATAPREP_BOOK

        with TemporaryDirectory() as td:
            temp_dir = Path(td)
            ns = _exec_bootstrap_cells(dataprep_path, temp_dir, DATAPREP_MODULES)
            lab_dir = ns["LAB"]
            self.assertTrue(lab_dir.is_dir())
            self.assertTrue(str(lab_dir.resolve()).startswith(str(temp_dir.resolve())))

            for name in DATAPREP_MODULES:
                extracted = lab_dir / name
                self.assertTrue(extracted.is_file(), f"missing extracted module {name}")
                self.assertEqual(
                    extracted.read_bytes(),
                    (ROOT / name).read_bytes(),
                    f"byte mismatch for {name}",
                )

            with self.assertRaises(ValueError):
                ns["write_module"]("tampered.py", "print(1)\n", "0" * 64)

    def test_train_bootstrap_extracts_verified_modules_in_tempdir(self) -> None:
        from build_notebooks import TRAIN_BOOK, TRAIN_MODULES

        train_path = ROOT / TRAIN_BOOK

        with TemporaryDirectory() as td:
            temp_dir = Path(td)
            ns = _exec_bootstrap_cells(train_path, temp_dir, TRAIN_MODULES)
            lab_dir = ns["LAB"]
            self.assertTrue(lab_dir.is_dir())
            self.assertTrue(str(lab_dir.resolve()).startswith(str(temp_dir.resolve())))

            self.assertEqual(ns["STUDENT"], "1.7b")
            self.assertEqual(ns["METHOD"], "rslora")
            self.assertEqual(ns["PRECISION"], "auto")
            self.assertFalse(ns["ENABLE_GKD"])
            self.assertFalse(ns["ENABLE_GRPO"])
            self.assertFalse(ns["ENABLE_QAT"])
            self.assertFalse(ns["ALLOW_SEALED_TEST"])
            self.assertNotIn("/content/drive/MyDrive", ns["MODEL_SEARCH_ROOTS"])
            self.assertIn("/content/drive/MyDrive/models", ns["MODEL_SEARCH_ROOTS"])

            for name in TRAIN_MODULES:
                extracted = lab_dir / name
                self.assertTrue(extracted.is_file(), f"missing extracted module {name}")
                self.assertEqual(
                    extracted.read_bytes(),
                    (ROOT / name).read_bytes(),
                    f"byte mismatch for {name}",
                )

            with self.assertRaises(ValueError):
                ns["write_module"]("tampered.py", "print(1)\n", "0" * 64)

    def test_notebook_hardening_invariants(self) -> None:
        from build_notebooks import DATAPREP_BOOK, TRAIN_BOOK

        dp_book = json.loads((ROOT / DATAPREP_BOOK).read_text(encoding="utf-8"))
        dp_code = "\n".join("".join(c["source"]) for c in dp_book["cells"] if c["cell_type"] == "code")
        self.assertIn("ENABLE_EXTERNAL_SEEDS=True is not wired", dp_code)
        self.assertIn("raise NotImplementedError", dp_code)

        tr_book = json.loads((ROOT / TRAIN_BOOK).read_text(encoding="utf-8"))
        tr_code = "\n".join("".join(c["source"]) for c in tr_book["cells"] if c["cell_type"] == "code")
        self.assertIn("pip-constraints.txt", tr_code)
        self.assertIn('METHOD == "full"', tr_code)
        self.assertIn('"-c", str(constraints_path)', tr_code)
        self.assertIn("pre_resolved_source=student_source", tr_code)
        self.assertIn('Path("/content/drive/MyDrive").is_dir()', tr_code)
        self.assertNotIn("drive_root.parent.is_dir()", tr_code)
        self.assertIn("WARNING: Google Drive is NOT mounted", tr_code)
        self.assertIn("/kaggle/working/work", tr_code)
        self.assertIn("model_name=run_name", tr_code)
        self.assertIn("-summary.zip", tr_code)
        self.assertIn('endswith(".gguf")', tr_code)

    def test_verify_notebook_bundle_rejects_tampered_digest_and_emdash(self) -> None:
        from build_notebooks import TRAIN_BOOK, verify_notebook_bundle

        train_path = ROOT / TRAIN_BOOK
        book = json.loads(train_path.read_text(encoding="utf-8"))

        with TemporaryDirectory() as td:
            bad_em = Path(td) / "bad_em.ipynb"
            em_book = json.loads(json.dumps(book))
            em_book["cells"][0]["source"].append("\nBad \u2014 dash\n")
            bad_em.write_text(json.dumps(em_book, ensure_ascii=False, indent=2), encoding="utf-8")
            rep = verify_notebook_bundle(bad_em, source_root=ROOT)
            self.assertGreater(rep["em_dash_count"], 0)

            bad_unsafe = Path(td) / "bad_unsafe.ipynb"
            unsafe_book = json.loads(json.dumps(book))
            unsafe_book["cells"][1]["source"] = [
                line.replace("ALLOW_SEALED_TEST = False", "ALLOW_SEALED_TEST = True")
                for line in unsafe_book["cells"][1]["source"]
            ]
            bad_unsafe.write_text(json.dumps(unsafe_book, ensure_ascii=False, indent=2), encoding="utf-8")
            rep_unsafe = verify_notebook_bundle(bad_unsafe, source_root=ROOT)
            self.assertFalse(rep_unsafe["safe_defaults_verified"])

            bad_hash = Path(td) / "bad_hash.ipynb"
            hash_book = json.loads(json.dumps(book))
            actual_prefix = _sha256_bytes((ROOT / "contract.py").read_bytes())[:6]
            tampered_prefix = "ffffff" if actual_prefix == "000000" else "000000"
            for c in hash_book["cells"]:
                if c["cell_type"] == "code" and "".join(c["source"]).startswith("#@title contract.py"):
                    c["source"][-1] = c["source"][-1].replace(actual_prefix, tampered_prefix)
                    break
            bad_hash.write_text(json.dumps(hash_book, ensure_ascii=False, indent=2), encoding="utf-8")
            rep_hash = verify_notebook_bundle(bad_hash, source_root=ROOT)
            self.assertFalse(rep_hash["all_module_hashes_match"])

            bad_code = Path(td) / "bad_code.ipynb"
            code_book = json.loads(json.dumps(book))
            for c in code_book["cells"]:
                if c["cell_type"] == "code" and "".join(c["source"]).startswith("#@title contract.py"):
                    c["source"] = [
                        line.replace("def read_split", "def read_split_tampered")
                        for line in c["source"]
                    ]
                    break
            bad_code.write_text(json.dumps(code_book, ensure_ascii=False, indent=2), encoding="utf-8")
            rep_code = verify_notebook_bundle(bad_code, source_root=ROOT)
            self.assertFalse(rep_code["all_module_hashes_match"])


if __name__ == "__main__":
    unittest.main()
