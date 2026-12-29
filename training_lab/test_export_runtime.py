"""Unit tests for training_lab.export_runtime."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import ACTIONS, SYSTEM, encode, sha
from export_runtime import (
    GBNF_GRAMMAR,
    check_quant_parity,
    export_gguf_via_llamacpp,
    render_modelfile,
    write_runtime_bundle,
)
from verifier import score_semantic_suite


class ExportRuntimeTest(unittest.TestCase):
    def test_gbnf_and_modelfile_bundle(self) -> None:
        self.assertIn("root ::=", GBNF_GRAMMAR)
        self.assertIn(r'"{\"action\":"', GBNF_GRAMMAR)
        self.assertIn(r'",\"text\":"', GBNF_GRAMMAR)
        self.assertIn(r"\x00-\x1f", GBNF_GRAMMAR)
        for act in ACTIONS:
            self.assertIn(f'\\"{act}\\"', GBNF_GRAMMAR)

        # Every non-terminal referenced in rule bodies must be defined.
        defined = set(re.findall(r"^([a-z][a-z0-9-]*)\s*::=", GBNF_GRAMMAR, flags=re.M))
        self.assertIn("root", defined)
        for line in GBNF_GRAMMAR.splitlines():
            if "::=" not in line:
                continue
            _, rhs = line.split("::=", 1)
            rhs_no_literals = re.sub(r'"(?:\\.|[^"\\])*"', " ", rhs)
            rhs_no_classes = re.sub(r"\[(?:\\.|[^\]\\])*\]", " ", rhs_no_literals)
            refs = set(re.findall(r"\b[a-z][a-z0-9-]*\b", rhs_no_classes))
            self.assertTrue(refs.issubset(defined), f"undefined GBNF symbols: {refs - defined}")

        rendered = render_modelfile("model-Q4_K_M.gguf")
        self.assertIn("FROM ./model-Q4_K_M.gguf\n", rendered)
        self.assertIn("PARAMETER temperature 0\n", rendered)
        self.assertIn("PARAMETER top_k 1\n", rendered)
        self.assertIn('PARAMETER stop "<|im_end|>"\n', rendered)
        self.assertIn("--think=false", rendered)
        self.assertIn('"think": false', rendered)
        self.assertIn("PARAMETER num_ctx 2048\n", rendered)
        self.assertIn("PARAMETER num_predict 256\n", rendered)
        self.assertIn(f'SYSTEM """{SYSTEM}"""', rendered)

        escaped_system = render_modelfile(
            "model-Q8_0.gguf",
            system_prompt='Keep """safe""" quotes"',
            num_ctx=4096,
            num_predict=512,
        )
        self.assertIn("PARAMETER num_ctx 4096\n", escaped_system)
        self.assertIn("PARAMETER num_predict 512\n", escaped_system)
        body = escaped_system.split('SYSTEM """', 1)[1].rsplit('"""', 1)[0]
        self.assertNotIn('"""', body)
        self.assertTrue(body.endswith(r'\"'))

        for bad_name in (
            "../evil.gguf",
            "..\\evil.gguf",
            "sub/model.gguf",
            "sub\\model.gguf",
            "..",
            ".",
            "",
            "C:model.gguf",
            "bad\nname.gguf",
        ):
            with self.subTest(bad_name=bad_name):
                with self.assertRaises(ValueError):
                    render_modelfile(bad_name)

        with TemporaryDirectory() as td:
            out_dir = Path(td)
            gguf_file = out_dir / "model-Q4_K_M.gguf"
            gguf_file.write_bytes(b"GGUF-dummy-payload")

            with self.assertRaises(ValueError):
                write_runtime_bundle(out_dir, "prompt-optimiser-1.7b", "../escape.gguf")

            outside = out_dir.parent / "outside_bundle_probe.txt"
            outside.write_text("nope", encoding="utf-8")
            try:
                with self.assertRaises(ValueError):
                    write_runtime_bundle(
                        out_dir,
                        "prompt-optimiser-1.7b",
                        "model-Q4_K_M.gguf",
                        extra_files=[outside],
                    )
            finally:
                outside.unlink(missing_ok=True)

            res = write_runtime_bundle(
                out_dir,
                "prompt-optimiser-1.7b",
                "model-Q4_K_M.gguf",
                extra_files=[gguf_file],
            )
            self.assertEqual(Path(res["out_dir"]), out_dir)
            self.assertTrue((out_dir / "prompt_optimiser.gbnf").is_file())
            self.assertTrue((out_dir / "Modelfile").is_file())
            self.assertTrue((out_dir / "runtime_metadata.json").is_file())
            self.assertTrue((out_dir / "SHA256SUMS").is_file())

            meta = json.loads((out_dir / "runtime_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["model_name"], "prompt-optimiser-1.7b")
            self.assertEqual(meta["gguf_filename"], "model-Q4_K_M.gguf")
            self.assertEqual(meta["system_sha256"], sha(SYSTEM))
            self.assertEqual(meta["gbnf_sha256"], sha(GBNF_GRAMMAR))
            self.assertEqual(meta["recommended_decode"], "greedy/256")
            self.assertIs(meta["enable_thinking"], False)
            self.assertEqual(meta["ollama_cli_flags"], ["--think=false"])

            sums_lines = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            parsed_sums: dict[str, str] = {}
            for line in sums_lines:
                digest, rel = line.split("  ", 1)
                parsed_sums[rel] = digest

            self.assertEqual(parsed_sums, res["sha256"])
            self.assertNotIn("SHA256SUMS", parsed_sums)
            self.assertIn("prompt_optimiser.gbnf", parsed_sums)
            self.assertIn("Modelfile", parsed_sums)
            self.assertIn("runtime_metadata.json", parsed_sums)
            self.assertIn("model-Q4_K_M.gguf", parsed_sums)
            for rel, digest in parsed_sums.items():
                self.assertEqual(sha((out_dir / rel).read_bytes()), digest)

            leftovers = [p for p in out_dir.rglob("*") if p.name.endswith((".tmp", ".part"))]
            self.assertEqual(leftovers, [])

    def test_quant_parity_flags_qat_only_above_threshold(self) -> None:
        bf16 = {
            "semantic_pass": 0.920,
            "action_accuracy": 0.950,
            "all_four_actions": 0.850,
            "all_four_semantic_pass": 0.820,
        }
        ok_q = {
            "semantic_pass": 0.918,
            "action_accuracy": 0.948,
            "all_four_actions": 0.850,
            "all_four_semantic_pass": 0.818,
        }
        boundary_q = {
            "semantic_pass": 0.915,
            "action_accuracy": 0.950,
            "all_four_actions": 0.850,
            "all_four_semantic_pass": 0.820,
        }
        bad_q = {
            "semantic_pass": 0.890,
            "action_accuracy": 0.930,
            "all_four_actions": 0.780,
            "all_four_semantic_pass": 0.760,
        }

        ok_res = check_quant_parity(bf16, ok_q)
        self.assertFalse(ok_res["recommend_qat"])
        self.assertTrue(ok_res["parity_passed"])
        self.assertEqual(ok_res["worst_drop"], -0.002)
        self.assertEqual(ok_res["deltas"]["semantic_pass"], -0.002)
        self.assertEqual(ok_res["deltas"]["all_four_semantic_pass"], -0.002)

        boundary_res = check_quant_parity(bf16, boundary_q)
        self.assertFalse(boundary_res["recommend_qat"])
        self.assertTrue(boundary_res["parity_passed"])
        self.assertEqual(boundary_res["worst_drop"], -0.005)

        bad_res = check_quant_parity(bf16, bad_q)
        self.assertTrue(bad_res["recommend_qat"])
        self.assertFalse(bad_res["parity_passed"])
        self.assertEqual(bad_res["worst_drop"], -0.07)

        # Challenge split summaries have all_four_actions=None and all_four_semantic_pass=None.
        challenge_rows = [
            {
                "id": "ch-1",
                "family": "ch-fam-1",
                "split": "challenge",
                "origin": "synthetic",
                "kind": "freeform",
                "quad": None,
                "x": {"message": "Thanks!", "history": [], "attachments": []},
                "y": {"action": "chat", "text": "You are welcome."},
                "keep": [],
                "avoid": [],
            }
        ]
        bf16_ch = score_semantic_suite(
            challenge_rows,
            [{"id": "ch-1", "raw": encode({"action": "chat", "text": "You are welcome."})}],
        )
        quant_ch = score_semantic_suite(
            challenge_rows,
            [{"id": "ch-1", "raw": encode({"action": "chat", "text": "Glad to help."})}],
        )
        self.assertIsNone(bf16_ch["all_four_actions"])
        self.assertIsNone(bf16_ch["all_four_semantic_pass"])
        ch_parity = check_quant_parity(bf16_ch, quant_ch)
        self.assertTrue(ch_parity["parity_passed"])
        self.assertFalse(ch_parity["recommend_qat"])
        self.assertEqual(set(ch_parity["deltas"].keys()), {"semantic_pass", "action_accuracy"})

    def test_export_gguf_via_llamacpp_fails_loudly_when_tools_missing(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            hf_dir = root / "prompt-optimiser-1.7b"
            hf_dir.mkdir()
            llamacpp_dir = root / "llama.cpp"
            llamacpp_dir.mkdir()
            out_dir = root / "export_out"

            # Missing config.json in hf_dir.
            with self.assertRaises(FileNotFoundError):
                export_gguf_via_llamacpp(hf_dir, out_dir, llamacpp_dir=llamacpp_dir)

            (hf_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")

            # Missing convert_hf_to_gguf.py.
            with self.assertRaises(FileNotFoundError):
                export_gguf_via_llamacpp(hf_dir, out_dir, llamacpp_dir=llamacpp_dir)

            (llamacpp_dir / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")

            # Missing llama-quantize binary.
            with self.assertRaises(FileNotFoundError):
                export_gguf_via_llamacpp(hf_dir, out_dir, llamacpp_dir=llamacpp_dir)
            self.assertEqual(list(out_dir.glob("*.gguf")), [])

            # Happy path with build/bin/llama-quantize and mocked subprocess.run.
            quant_bin = llamacpp_dir / "build" / "bin" / "llama-quantize"
            quant_bin.parent.mkdir(parents=True, exist_ok=True)
            quant_bin.write_bytes(b"stub-binary")

            recorded_cmds: list[list[str]] = []

            def fake_run(cmd, *args, **kwargs):
                cmd_list = [str(part) for part in cmd]
                recorded_cmds.append(cmd_list)
                if "--outfile" in cmd_list:
                    out_file = Path(cmd_list[cmd_list.index("--outfile") + 1])
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(b"GGUF-F16-BYTES")
                else:
                    out_file = Path(cmd_list[2])
                    quant_tag = cmd_list[3]
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(f"GGUF-{quant_tag}-BYTES".encode("utf-8"))
                return subprocess.CompletedProcess(cmd_list, 0)

            with patch("subprocess.run", side_effect=fake_run):
                result = export_gguf_via_llamacpp(
                    hf_dir,
                    out_dir,
                    quants=("Q8_0", "Q4_K_M"),
                    llamacpp_dir=llamacpp_dir,
                )

            self.assertEqual(len(recorded_cmds), 3)
            self.assertIn("--outtype", recorded_cmds[0])
            self.assertIn("f16", recorded_cmds[0])
            self.assertEqual(recorded_cmds[1][3], "Q8_0")
            self.assertEqual(recorded_cmds[2][3], "Q4_K_M")

            # Intermediate F16 GGUF removed because F16 was not requested.
            self.assertFalse((out_dir / "prompt-optimiser-1.7b-F16.gguf").exists())
            q8_path = out_dir / "prompt-optimiser-1.7b-Q8_0.gguf"
            q4_path = out_dir / "prompt-optimiser-1.7b-Q4_K_M.gguf"
            self.assertTrue(q8_path.is_file())
            self.assertTrue(q4_path.is_file())
            self.assertEqual(result["default_gguf"], q4_path.name)
            self.assertEqual(result["artifacts"][q8_path.name]["size_bytes"], q8_path.stat().st_size)
            self.assertEqual(result["artifacts"][q8_path.name]["sha256"], sha(q8_path.read_bytes()))
            self.assertEqual(result["artifacts"][q4_path.name]["size_bytes"], q4_path.stat().st_size)
            self.assertEqual(result["artifacts"][q4_path.name]["sha256"], sha(q4_path.read_bytes()))
            self.assertIn("prompt_optimiser.gbnf", result["sha256"])
            self.assertIn("Modelfile", result["sha256"])
            self.assertIn(q4_path.name, (out_dir / "Modelfile").read_text(encoding="utf-8"))

            # Verify model_name override names GGUFs after run_name instead of hf_dir.name ("merged_hf").
            merged_dir = root / "merged_hf"
            merged_dir.mkdir()
            (merged_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
            override_out = root / "export_override"
            with patch("subprocess.run", side_effect=fake_run):
                override_res = export_gguf_via_llamacpp(
                    merged_dir,
                    override_out,
                    quants=("Q8_0", "Q4_K_M"),
                    llamacpp_dir=llamacpp_dir,
                    model_name="1.7b-bf16-rslora-v3-e2-s42",
                )
            self.assertEqual(override_res["model_name"], "1.7b-bf16-rslora-v3-e2-s42")
            self.assertEqual(override_res["default_gguf"], "1.7b-bf16-rslora-v3-e2-s42-Q4_K_M.gguf")
            self.assertTrue((override_out / "1.7b-bf16-rslora-v3-e2-s42-Q4_K_M.gguf").is_file())
            self.assertTrue((override_out / "1.7b-bf16-rslora-v3-e2-s42-Q8_0.gguf").is_file())
            self.assertIn(
                "FROM ./1.7b-bf16-rslora-v3-e2-s42-Q4_K_M.gguf",
                (override_out / "Modelfile").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
