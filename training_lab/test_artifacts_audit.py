"""Unit tests for training_lab.artifacts_audit."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from artifacts_audit import audit_local_zips, inspect_drive_run

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ArtifactsAuditTests(unittest.TestCase):
    def test_inspect_drive_run_classifies_complete_and_incomplete_checkpoints(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "small-nf4-full-s42-b2"
            archive_dir = tmp_path / "archive"

            # Complete checkpoints with numeric names out of lexicographical order.
            ckpt90 = run_dir / "checkpoint-90"
            ckpt90.mkdir(parents=True)
            for name, payload in (
                ("optimizer.pt", b"opt-90"),
                ("trainer_state.json", b'{"global_step":90}'),
                ("scheduler.pt", b"sched-90"),
                ("adapter_model.safetensors", b"weights-90"),
            ):
                (ckpt90 / name).write_bytes(payload)

            ckpt100 = run_dir / "checkpoint-100"
            ckpt100.mkdir(parents=True)
            for name, payload in (
                ("optimizer.pt", b"opt-100"),
                ("trainer_state.json", b'{"global_step":100}'),
                ("scheduler.pt", b"sched-100"),
                ("model.safetensors", b"model-100"),
            ):
                (ckpt100 / name).write_bytes(payload)

            # Incomplete checkpoint: scheduler.pt only exists as .part temp file.
            ckpt110 = run_dir / "checkpoint-110"
            ckpt110.mkdir(parents=True)
            (ckpt110 / "optimizer.pt").write_bytes(b"opt-110")
            (ckpt110 / "trainer_state.json").write_bytes(b'{"global_step":110}')
            (ckpt110 / "scheduler.pt.part").write_bytes(b"partial-sched")
            (ckpt110 / "adapter_model.safetensors").write_bytes(b"weights-110")

            # Incomplete checkpoint: missing weights, only .tmp weight file present.
            ckpt5 = run_dir / "checkpoint-5"
            ckpt5.mkdir(parents=True)
            (ckpt5 / "optimizer.pt").write_bytes(b"opt-5")
            (ckpt5 / "trainer_state.json").write_bytes(b'{"global_step":5}')
            (ckpt5 / "scheduler.pt").write_bytes(b"sched-5")
            (ckpt5 / "adapter_model.safetensors.tmp").write_bytes(b"temp-weights")

            # Final adapter directory and top-level temp file.
            adapter_dir = run_dir / "adapter"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_bytes(b'{"r":16}')
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"final-adapter")
            (run_dir / "fit.json").write_bytes(b'{"steps":100}')
            (run_dir / "events.tmp").write_bytes(b"ignore-me")

            before_snapshot = {
                p.relative_to(run_dir).as_posix(): _sha256_file(p)
                for p in sorted(run_dir.rglob("*"))
                if p.is_file()
            }

            report = inspect_drive_run(run_dir, archive_dir=archive_dir)

            self.assertTrue(report["exists"])
            self.assertEqual(report["run_dir"], str(run_dir))
            self.assertEqual(report["complete_checkpoints"], ["checkpoint-90", "checkpoint-100"])
            self.assertEqual(report["incomplete_checkpoints"], ["checkpoint-5", "checkpoint-110"])
            self.assertEqual(report["latest_complete_checkpoint"], "checkpoint-100")
            self.assertTrue(report["adapter_ready"])
            self.assertEqual(report["archived_to"], str(archive_dir))
            self.assertTrue(report["archived_verified"])

            reported_paths = {entry["path"] for entry in report["files"]}
            self.assertNotIn("checkpoint-110/scheduler.pt.part", reported_paths)
            self.assertNotIn("checkpoint-5/adapter_model.safetensors.tmp", reported_paths)
            self.assertNotIn("events.tmp", reported_paths)
            self.assertIn("adapter/adapter_model.safetensors", reported_paths)
            self.assertIn("checkpoint-100/model.safetensors", reported_paths)

            # Verify archive contains every regular non-temp file with matching SHA-256.
            archived_snapshot = {
                p.relative_to(archive_dir).as_posix(): _sha256_file(p)
                for p in sorted(archive_dir.rglob("*"))
                if p.is_file()
            }
            expected_archived = {
                rel: digest
                for rel, digest in before_snapshot.items()
                if not rel.endswith((".part", ".tmp"))
            }
            self.assertEqual(archived_snapshot, expected_archived)

            # Source run_dir must remain completely untouched.
            after_snapshot = {
                p.relative_to(run_dir).as_posix(): _sha256_file(p)
                for p in sorted(run_dir.rglob("*"))
                if p.is_file()
            }
            self.assertEqual(after_snapshot, before_snapshot)

    def test_inspect_drive_run_validates_sharded_checkpoints_and_trainer_state(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "sharded-run"

            def _make_state(ckpt: Path, *, state_bytes: bytes = b'{"global_step":1}', opt_bytes: bytes = b"opt"):
                ckpt.mkdir(parents=True, exist_ok=True)
                (ckpt / "optimizer.pt").write_bytes(opt_bytes)
                (ckpt / "trainer_state.json").write_bytes(state_bytes)
                (ckpt / "scheduler.pt").write_bytes(b"sched")

            # Valid sharded checkpoint
            c10 = run_dir / "checkpoint-10"
            _make_state(c10, state_bytes=b'{"global_step":10}')
            idx10 = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
            (c10 / "model.safetensors.index.json").write_text(json.dumps(idx10), encoding="utf-8")
            (c10 / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
            (c10 / "model-00002-of-00002.safetensors").write_bytes(b"shard2")

            # Incomplete sharded checkpoint: missing second shard
            c20 = run_dir / "checkpoint-20"
            _make_state(c20, state_bytes=b'{"global_step":20}')
            (c20 / "model.safetensors.index.json").write_text(json.dumps(idx10), encoding="utf-8")
            (c20 / "model-00001-of-00002.safetensors").write_bytes(b"shard1")

            # Incomplete sharded checkpoint: empty shard (0 bytes)
            c30 = run_dir / "checkpoint-30"
            _make_state(c30, state_bytes=b'{"global_step":30}')
            (c30 / "model.safetensors.index.json").write_text(json.dumps(idx10), encoding="utf-8")
            (c30 / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
            (c30 / "model-00002-of-00002.safetensors").write_bytes(b"")

            # Unsafe sharded checkpoint: path traversal in weight_map
            (run_dir / "outside.safetensors").write_bytes(b"escape")
            c40 = run_dir / "checkpoint-40"
            _make_state(c40, state_bytes=b'{"global_step":40}')
            (c40 / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "../outside.safetensors"}}),
                encoding="utf-8",
            )

            # Corrupt trainer_state.json (non-JSON and non-dict)
            c50 = run_dir / "checkpoint-50"
            _make_state(c50, state_bytes=b'{"global_step":')
            (c50 / "adapter_model.safetensors").write_bytes(b"weights")

            c60 = run_dir / "checkpoint-60"
            _make_state(c60, state_bytes=b"[1, 2, 3]")
            (c60 / "adapter_model.safetensors").write_bytes(b"weights")

            # Empty optimizer.pt (0 bytes)
            c70 = run_dir / "checkpoint-70"
            _make_state(c70, state_bytes=b'{"global_step":70}', opt_bytes=b"")
            (c70 / "adapter_model.safetensors").write_bytes(b"weights")

            report = inspect_drive_run(run_dir)
            self.assertEqual(report["complete_checkpoints"], ["checkpoint-10"])
            self.assertEqual(
                report["incomplete_checkpoints"],
                [
                    "checkpoint-20",
                    "checkpoint-30",
                    "checkpoint-40",
                    "checkpoint-50",
                    "checkpoint-60",
                    "checkpoint-70",
                ],
            )
            self.assertEqual(report["latest_complete_checkpoint"], "checkpoint-10")

    def test_inspect_drive_run_handles_missing_dir(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing = tmp_path / "does-not-exist"
            archive_dir = tmp_path / "archive"
            report = inspect_drive_run(missing, archive_dir=archive_dir)

            self.assertFalse(report["exists"])
            self.assertEqual(report["run_dir"], str(missing))
            self.assertEqual(report["files"], [])
            self.assertEqual(report["complete_checkpoints"], [])
            self.assertEqual(report["incomplete_checkpoints"], [])
            self.assertIsNone(report["latest_complete_checkpoint"])
            self.assertFalse(report["adapter_ready"])
            self.assertIsNone(report["archived_to"])
            self.assertFalse(report["archived_verified"])
            self.assertFalse(archive_dir.exists())

    def test_audit_local_zips_reproduces_real_workspace_baseline(self):
        local_zips = sorted(WORKSPACE_ROOT.glob("PromptOptimiser-small-nf4-*.zip"))
        if len(local_zips) < 7:
            # Public GitHub clones exclude 450 MB binary Colab ZIP archives; verify empty-root behavior cleanly.
            audit = audit_local_zips(WORKSPACE_ROOT)
            self.assertEqual(audit["zips"], [])
            return

        audit = audit_local_zips(WORKSPACE_ROOT)

        zips = audit["zips"]
        self.assertEqual(len(zips), 7)
        names = [item["name"] for item in zips]
        self.assertEqual(names, sorted(names))
        self.assertNotIn("PromptOptimiser-Pilot.zip", names)
        self.assertNotIn("PromptOptimiser-Kit.zip", names)
        for item in zips:
            self.assertGreater(item["bytes"], 0)
            self.assertEqual(len(item["sha256"]), 64)
            self.assertGreater(item["member_count"], 0)

        parity = audit["smoke_reload_parity"]
        self.assertIsNotNone(parity)
        self.assertEqual(parity["total"], 16)
        self.assertEqual(parity["diffs"], 13)
        self.assertEqual(parity["train_summary"]["n"], 16)
        self.assertEqual(parity["compare_summary"]["n"], 16)

        dev128 = audit["pilot_dev_128"]
        self.assertEqual(dev128["quad_individual_correct"], 28)
        self.assertEqual(dev128["quad_individual_total"], 52)
        self.assertAlmostEqual(dev128["quad_individual_accuracy"], 28 / 52, places=4)
        self.assertEqual(dev128["complete_quads"], 13)
        self.assertAlmostEqual(dev128["all_four_actions"], 1 / 13, places=4)
        self.assertEqual(
            set(dev128["by_kind_quads"].keys()),
            {"conflict", "irrelevant", "missing", "sufficient"},
        )
        self.assertEqual(dev128["fit_metrics"]["gpu"], "NVIDIA L4")
        self.assertGreater(dev128["fit_metrics"]["train_runtime"], 0)
        self.assertGreater(dev128["fit_metrics"]["peak_allocated_bytes"], 0)

        ch24 = audit["pilot_challenge_24"]
        self.assertEqual(ch24["ask_correct"], 1)
        self.assertEqual(ch24["ask_total"], 5)
        self.assertAlmostEqual(ch24["ask_recall"], 0.2, places=4)
        self.assertEqual(len(ch24["failures"]), 7)
        required_failure_keys = {
            "id",
            "expected_action",
            "predicted_action",
            "message",
            "gold_text",
            "pred_raw",
        }
        for fail in ch24["failures"]:
            self.assertEqual(set(fail.keys()), required_failure_keys)

    def test_cli_writes_manifest_json(self):
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "manifest.json"
            missing_drive = Path(tmp) / "missing_drive_run"
            script = Path(__file__).resolve().parent / "artifacts_audit.py"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(script),
                    "--root",
                    str(WORKSPACE_ROOT),
                    "--out",
                    str(out_path),
                    "--drive-run",
                    str(missing_drive),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(out_path.is_file())
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIn("local_audit", data)
            self.assertIn("drive_run", data)
            expected_zips = len(list(WORKSPACE_ROOT.glob("PromptOptimiser-small-nf4-*.zip")))
            self.assertEqual(len(data["local_audit"]["zips"]), expected_zips)
            self.assertFalse(data["drive_run"]["exists"])


if __name__ == "__main__":
    unittest.main()
