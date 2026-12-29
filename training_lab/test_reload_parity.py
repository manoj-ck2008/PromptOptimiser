"""Unit tests for canonical adapter reload parity in training_lab.experiment."""
import importlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import experiment
from contract import encode, parse


class _FakeConfig:
    def __init__(self) -> None:
        self.use_cache = None


class _FakeModel:
    def __init__(self, tag: str = "base") -> None:
        self.tag = tag
        self.config = _FakeConfig()
        self.eval_calls = 0
        self.kbit_prepared = False
        self.peft_wrapped = False
        self.adapter_dir = None
        self.is_trainable = None
        self.saved_dirs: list[Path] = []

    def eval(self) -> "_FakeModel":
        self.eval_calls += 1
        return self

    def print_trainable_parameters(self) -> None:
        pass

    def save_pretrained(self, path: Path, safe_serialization: bool = True) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "adapter_model.safetensors").write_bytes(b"fake-adapter")
        (target / "adapter_config.json").write_text("{}", encoding="utf-8")
        self.saved_dirs.append(target)


class _FakeTokenizer:
    eos_token_id = 256
    pad_token_id = 257

    def apply_chat_template(self, items, **kw):
        return list(encode(items).encode())

    def encode(self, s, **kw):
        return list(s.encode())

    def decode(self, ids, **kw):
        return bytes(ids).decode()

    def save_pretrained(self, path: Path) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _build_fake_ml_modules(records: dict):
    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.long = "long"
    fake_torch.__version__ = "2.6.0"
    fake_torch.version = SimpleNamespace(cuda="12.4")
    fake_torch.tensor = lambda data, dtype=None: data

    def empty_cache() -> None:
        records["empty_cache_calls"] += 1

    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        is_bf16_supported=lambda: True,
        get_device_name=lambda: "FakeGPU",
        max_memory_allocated=lambda: 1024,
        empty_cache=empty_cache,
    )

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            m = _FakeModel(tag=f"base#{len(records['auto_calls'])}")
            records["auto_calls"].append((model_id, kwargs, m))
            return m

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return _FakeTokenizer()

    class _FakeBitsAndBytesConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeTrainerCallback:
        pass

    class _FakeTrainingArguments:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeTrainer:
        def __init__(self, model=None, **kwargs):
            self.model = model
            self.state = SimpleNamespace(
                best_model_checkpoint="checkpoint-1",
                best_metric=0.25,
                log_history=[{"loss": 0.5, "step": 1}],
            )
            records["trainers"].append(self)

        def train(self, resume_from_checkpoint=None):
            return SimpleNamespace(training_loss=0.5, global_step=1, metrics={"train_loss": 0.5})

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = _FakeAutoModelForCausalLM
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer
    fake_transformers.BitsAndBytesConfig = _FakeBitsAndBytesConfig
    fake_transformers.Trainer = _FakeTrainer
    fake_transformers.TrainingArguments = _FakeTrainingArguments
    fake_transformers.TrainerCallback = _FakeTrainerCallback
    fake_transformers.set_seed = lambda seed: None

    fake_trainer_utils = ModuleType("transformers.trainer_utils")
    fake_trainer_utils.get_last_checkpoint = lambda out_dir: None

    fake_hf_hub = ModuleType("huggingface_hub")
    fake_hf_hub.snapshot_download = lambda model_id, **kwargs: "/fake/snapshot"

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(model, adapter_dir, is_trainable=True):
            peft_m = _FakeModel(tag=f"peft#{len(records['peft_calls'])}")
            peft_m.base_ref = model
            peft_m.adapter_dir = adapter_dir
            peft_m.is_trainable = is_trainable
            records["peft_calls"].append((model, adapter_dir, is_trainable, peft_m))
            return peft_m

    def _prepare_kbit(model, **kwargs):
        model.kbit_prepared = True
        records["kbit_prepared_models"].append(model)
        return model

    def _get_peft_model(model, cfg):
        model.peft_wrapped = True
        return model

    fake_peft = ModuleType("peft")
    fake_peft.LoraConfig = lambda **kwargs: kwargs
    fake_peft.PeftModel = _FakePeftModel
    fake_peft.get_peft_model = _get_peft_model
    fake_peft.prepare_model_for_kbit_training = _prepare_kbit

    return {
        "torch": fake_torch,
        "transformers": fake_transformers,
        "transformers.trainer_utils": fake_trainer_utils,
        "huggingface_hub": fake_hf_hub,
        "peft": fake_peft,
    }


class ReloadParityTests(unittest.TestCase):
    def test_assert_reload_parity_detects_drift_and_accepts_match(self):
        self.assertTrue(hasattr(experiment, "assert_reload_parity"))
        rows_a = [
            {"id": "r1", "raw": '{"action":"chat","text":"hello"}'},
            {"id": "r2", "raw": '{"action":"ask","text":"which file?"}'},
        ]
        rows_b = [
            {"id": "r1", "raw": '{"action":"chat","text":"hello"}'},
            {"id": "r2", "raw": '{"action":"ask","text":"which file?"}'},
        ]
        summary = experiment.assert_reload_parity(rows_a, rows_b)
        self.assertEqual(summary, {"checked": 2, "mismatches": 0, "passed": True})
        self.assertEqual(
            experiment.assert_reload_parity([], []),
            {"checked": 0, "mismatches": 0, "passed": True},
        )

        drift_raw = [rows_a[0], {"id": "r2", "raw": '{"action":"draft","text":"drifted"}'}]
        with self.assertRaisesRegex(ValueError, "reload mismatch"):
            experiment.assert_reload_parity(rows_a, drift_raw)

        drift_id = [rows_a[0], {"id": "r99", "raw": rows_a[1]["raw"]}]
        with self.assertRaisesRegex(ValueError, "reload mismatch"):
            experiment.assert_reload_parity(rows_a, drift_id)

        drift_len = [rows_a[0]]
        with self.assertRaisesRegex(ValueError, "reload mismatch"):
            experiment.assert_reload_parity(rows_a, drift_len)

    def test_load_eval_model_sets_eval_and_use_cache(self):
        self.assertTrue(hasattr(experiment, "load_eval_model"))
        records = {
            "auto_calls": [],
            "peft_calls": [],
            "empty_cache_calls": 0,
            "trainers": [],
            "kbit_prepared_models": [],
        }
        fake_mods = _build_fake_ml_modules(records)

        with patch.dict(sys.modules, fake_mods):
            base_model = experiment.load_eval_model(
                "Qwen/Qwen3-1.7B",
                "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "bfloat16",
                "fake-quant",
            )
            self.assertEqual(len(records["auto_calls"]), 1)
            self.assertEqual(len(records["peft_calls"]), 0)
            model_id, kwargs, created_base = records["auto_calls"][0]
            self.assertEqual(model_id, "Qwen/Qwen3-1.7B")
            self.assertEqual(
                kwargs,
                {
                    "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                    "torch_dtype": "bfloat16",
                    "quantization_config": "fake-quant",
                    "device_map": {"": 0},
                    "trust_remote_code": False,
                    "token": False,
                    "use_safetensors": True,
                    "attn_implementation": "sdpa",
                },
            )
            self.assertIs(base_model, created_base)
            self.assertEqual(base_model.eval_calls, 1)
            self.assertIs(base_model.config.use_cache, True)

            adapter_path = Path("/tmp/fake_adapter")
            peft_model = experiment.load_eval_model(
                "Qwen/Qwen3-1.7B",
                "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "bfloat16",
                "fake-quant",
                adapter_dir=adapter_path,
            )
            self.assertEqual(len(records["auto_calls"]), 2)
            self.assertEqual(len(records["peft_calls"]), 1)
            wrapped_base, loaded_dir, is_trainable, created_peft = records["peft_calls"][0]
            self.assertIs(wrapped_base, records["auto_calls"][1][2])
            self.assertEqual(loaded_dir, str(adapter_path))
            self.assertIs(is_trainable, False)
            self.assertIs(peft_model, created_peft)
            self.assertEqual(peft_model.eval_calls, 1)
            self.assertIs(peft_model.config.use_cache, True)

    def test_train_reloads_saved_adapter_via_canonical_eval_loader(self):
        self.assertTrue(hasattr(experiment, "load_eval_model"))
        self.assertTrue(hasattr(experiment, "assert_reload_parity"))

        records = {
            "auto_calls": [],
            "peft_calls": [],
            "empty_cache_calls": 0,
            "trainers": [],
            "kbit_prepared_models": [],
        }
        fake_mods = _build_fake_ml_modules(records)
        infer_calls = []

        def fake_infer(model, tok, rows, target, batch_size=4):
            infer_calls.append(
                {
                    "model": model,
                    "kbit_prepared": getattr(model, "kbit_prepared", False),
                    "peft_wrapped": getattr(model, "peft_wrapped", False),
                    "adapter_dir": getattr(model, "adapter_dir", None),
                    "is_trainable": getattr(model, "is_trainable", None),
                    "eval_calls": getattr(model, "eval_calls", 0),
                    "use_cache": getattr(model.config, "use_cache", None),
                    "target": Path(target),
                }
            )
            out_rows = []
            with Path(target).open("w", encoding="utf-8", newline="\n") as f:
                for r in rows:
                    item = {
                        "id": r["id"],
                        "raw": encode(r["y"]),
                        "ms": 1.0,
                        "concurrent_rows": batch_size,
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "hit_cap": False,
                    }
                    out_rows.append(item)
                    print(encode(item), file=f)
            return out_rows

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs"
            with (
                patch.dict(sys.modules, fake_mods),
                patch.object(experiment.md, "version", return_value="1.0.0"),
                patch.object(experiment, "infer", side_effect=fake_infer),
                patch.object(experiment, "load_eval_model", wraps=experiment.load_eval_model) as load_spy,
            ):
                with (
                    redirect_stdout(io.StringIO()),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "experiment.py",
                            "train",
                            "--run-dir",
                            str(run_dir),
                            "--profile",
                            "smoke",
                            "--model",
                            "small",
                            "--precision",
                            "nf4",
                            "--seed",
                            "42",
                            "--batch",
                            "2",
                            "--max-length",
                            "4096",
                        ],
                    ),
                ):
                    experiment.run()

                # Train stage: 1) base eval load, 2) clean disk reload of saved adapter
                self.assertEqual(len(infer_calls), 2)
                base_eval, adapter_eval = infer_calls
                self.assertIsNone(base_eval["adapter_dir"])
                self.assertFalse(base_eval["kbit_prepared"])

                self.assertEqual(len(records["kbit_prepared_models"]), 1)
                mutated_train_model = records["kbit_prepared_models"][0]
                self.assertIsNot(adapter_eval["model"], mutated_train_model)
                self.assertFalse(adapter_eval["kbit_prepared"])
                self.assertFalse(adapter_eval["peft_wrapped"])
                self.assertIs(adapter_eval["is_trainable"], False)
                self.assertGreaterEqual(adapter_eval["eval_calls"], 1)
                self.assertIs(adapter_eval["use_cache"], True)
                self.assertGreaterEqual(records["empty_cache_calls"], 1)

                out_folder = run_dir / "small-nf4-smoke-s42-b2"
                self.assertEqual(adapter_eval["adapter_dir"], str(out_folder / "adapter"))
                fit_data = parse((out_folder / "fit.json").read_bytes())
                self.assertEqual(fit_data.get("reload_path"), "canonical_disk_reload")

                # Compare stage with existing base JSONL: must NOT reload base weights, only load adapter once
                load_spy.reset_mock()
                infer_calls.clear()
                auto_before_compare = len(records["auto_calls"])
                with (
                    redirect_stdout(io.StringIO()),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "experiment.py",
                            "compare",
                            "--run-dir",
                            str(run_dir),
                            "--profile",
                            "smoke",
                            "--model",
                            "small",
                            "--precision",
                            "nf4",
                            "--seed",
                            "42",
                            "--batch",
                            "2",
                            "--max-length",
                            "4096",
                        ],
                    ),
                ):
                    experiment.run()

                self.assertEqual(len(records["auto_calls"]) - auto_before_compare, 1)
                self.assertEqual(load_spy.call_count, 1)
                self.assertEqual(load_spy.call_args.kwargs.get("adapter_dir"), out_folder / "adapter")
                self.assertEqual(len(infer_calls), 1)
                self.assertEqual(infer_calls[0]["adapter_dir"], str(out_folder / "adapter"))

                # Compare stage on a fresh split without base JSONL: loads base, frees it, then loads adapter
                load_spy.reset_mock()
                infer_calls.clear()
                auto_before_challenge = len(records["auto_calls"])
                empty_before_challenge = records["empty_cache_calls"]
                with (
                    redirect_stdout(io.StringIO()),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "experiment.py",
                            "compare",
                            "--run-dir",
                            str(run_dir),
                            "--profile",
                            "smoke",
                            "--model",
                            "small",
                            "--precision",
                            "nf4",
                            "--seed",
                            "42",
                            "--batch",
                            "2",
                            "--max-length",
                            "4096",
                            "--split",
                            "challenge",
                        ],
                    ),
                ):
                    experiment.run()

                self.assertEqual(len(records["auto_calls"]) - auto_before_challenge, 2)
                self.assertEqual(load_spy.call_count, 2)
                self.assertGreaterEqual(records["empty_cache_calls"] - empty_before_challenge, 1)
                self.assertEqual(len(infer_calls), 2)
                self.assertIsNone(infer_calls[0]["adapter_dir"])
                self.assertEqual(infer_calls[1]["adapter_dir"], str(out_folder / "adapter"))

    def test_transformers_457_and_5x_dtype_and_warmup_compat(self):
        from dataclasses import dataclass

        @dataclass
        class _Args457:
            warmup_ratio: float = 0.0
            warmup_steps: int = 0

        @dataclass
        class _Args5x:
            warmup_steps: float = 0.0

        self.assertEqual(experiment._warmup_kwarg(_Args457, 0.04), {"warmup_ratio": 0.04})
        self.assertEqual(experiment._warmup_kwarg(_Args5x, 0.04), {"warmup_steps": 0.04})

        records = {
            "auto_calls": [],
            "peft_calls": [],
            "empty_cache_calls": 0,
            "trainers": [],
            "kbit_prepared_models": [],
        }
        fake_mods = _build_fake_ml_modules(records)
        fake_mods["transformers"].__version__ = "5.24.1"

        with patch.dict(sys.modules, fake_mods):
            experiment.load_eval_model(
                "Qwen/Qwen3-1.7B",
                "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "bfloat16",
                None,
            )
        _, kwargs_5x, _ = records["auto_calls"][0]
        self.assertEqual(kwargs_5x["dtype"], "bfloat16")
        self.assertNotIn("torch_dtype", kwargs_5x)


if __name__ == "__main__":
    unittest.main()
