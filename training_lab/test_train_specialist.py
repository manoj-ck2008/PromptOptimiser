"""Unit tests for training_lab.train_specialist (offline, zero-GPU, zero-network)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import ROOT, encode, read_split


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TrainSpecialistTests(unittest.TestCase):
    def test_lazy_imports_keep_gpu_packages_unloaded(self):
        heavy_pkgs = ("torch", "transformers", "peft", "trl", "liger_kernel", "bitsandbytes")
        saved = {name: sys.modules.pop(name, None) for name in heavy_pkgs}
        try:
            sys.modules.pop("train_specialist", None)
            import train_specialist  # noqa: F401

            loaded = [pkg for pkg in heavy_pkgs if pkg in sys.modules]
            self.assertEqual(loaded, [], f"unexpected top-level GPU imports: {loaded}")
        finally:
            for name, mod in saved.items():
                if mod is not None:
                    sys.modules[name] = mod

    def test_defaults_keep_advanced_stages_and_sealed_test_off(self):
        from train_specialist import TrainConfig

        cfg = TrainConfig()
        self.assertEqual(cfg.student, "1.7b")
        self.assertEqual(cfg.method, "rslora")
        self.assertEqual(cfg.precision, "auto")
        self.assertEqual(cfg.seed, 42)
        self.assertEqual(cfg.epochs, 2.0)
        self.assertIsNone(cfg.lr)
        self.assertEqual(cfg.lora_r, 32)
        self.assertEqual(cfg.lora_alpha, 64)
        self.assertEqual(cfg.lora_dropout, 0.05)
        self.assertEqual(cfg.neftune_noise_alpha, 5.0)
        self.assertEqual(cfg.max_length, 1536)
        self.assertIsNone(cfg.corpus_dir)
        self.assertEqual(cfg.local_work_dir, Path("/content/work"))
        self.assertIsNone(cfg.drive_dir)
        self.assertEqual(cfg.search_roots, [])
        self.assertTrue(cfg.resume)
        self.assertTrue(cfg.run_throughput_calibration)
        self.assertEqual(cfg.eval_dev_limit, 512)
        self.assertFalse(cfg.enable_gkd)
        self.assertEqual(cfg.gkd_teacher, "teacher_8b")
        self.assertFalse(cfg.gkd_explicit_template_align)
        self.assertFalse(cfg.enable_grpo)
        self.assertFalse(cfg.enable_qat)
        self.assertFalse(cfg.allow_sealed_test)

    def test_hardware_profiles_for_l4_a100_t4(self):
        from train_specialist import select_hardware_profile

        required_keys = {
            "gpu_name",
            "vram_gib",
            "precision",
            "amp_dtype",
            "microbatch",
            "grad_accum",
            "effective_batch",
            "train_eval_batch_size",
            "eval_batch_size",
            "gradient_checkpointing",
            "optimizer",
            "use_liger",
            "group_by_length",
            "tf32",
        }

        # NVIDIA L4 (22.5 GiB, bf16): 1.7b rslora
        l4_rslora = select_hardware_profile("NVIDIA L4", 22.5, True, "1.7b", "rslora")
        self.assertTrue(required_keys.issubset(l4_rslora.keys()))
        self.assertEqual(l4_rslora["precision"], "bf16")
        self.assertEqual(l4_rslora["amp_dtype"], "bfloat16")
        self.assertGreaterEqual(l4_rslora["microbatch"], 4)
        self.assertEqual(l4_rslora["effective_batch"], 32)
        self.assertGreaterEqual(l4_rslora["eval_batch_size"], 32)
        self.assertFalse(l4_rslora["gradient_checkpointing"])
        self.assertEqual(l4_rslora["optimizer"], "adamw_torch_fused")
        self.assertTrue(l4_rslora["use_liger"])
        self.assertTrue(l4_rslora["group_by_length"])
        self.assertTrue(l4_rslora["tf32"])

        # NVIDIA L4: 1.7b full
        l4_full = select_hardware_profile("NVIDIA L4", 22.5, True, "1.7b", "full")
        self.assertEqual(l4_full["precision"], "bf16")
        self.assertEqual(l4_full["microbatch"], 4)
        self.assertEqual(l4_full["grad_accum"], 8)
        self.assertEqual(l4_full["effective_batch"], 32)
        self.assertEqual(l4_full["eval_batch_size"], 32)
        self.assertTrue(l4_full["gradient_checkpointing"])
        self.assertEqual(l4_full["optimizer"], "paged_adamw_8bit")
        self.assertTrue(l4_full["use_liger"])

        # NVIDIA L4: 0.6b rslora and full
        for meth in ("rslora", "full"):
            l4_06 = select_hardware_profile("NVIDIA L4", 22.5, True, "0.6b", meth)
            self.assertEqual(l4_06["microbatch"], 8)
            self.assertEqual(l4_06["grad_accum"], 4)
            self.assertEqual(l4_06["effective_batch"], 32)
            self.assertEqual(l4_06["eval_batch_size"], 32)
            self.assertFalse(l4_06["gradient_checkpointing"])
            self.assertEqual(l4_06["optimizer"], "adamw_torch_fused")

        # NVIDIA A100 40GB: 1.7b rslora & full
        a100_40 = select_hardware_profile("NVIDIA A100-SXM4-40GB", 40.0, True, "1.7b", "rslora")
        self.assertEqual(a100_40["precision"], "bf16")
        self.assertEqual(a100_40["microbatch"], 8)
        self.assertEqual(a100_40["grad_accum"], 4)
        self.assertEqual(a100_40["effective_batch"], 32)
        self.assertEqual(a100_40["eval_batch_size"], 64)
        self.assertFalse(a100_40["gradient_checkpointing"])
        self.assertEqual(a100_40["optimizer"], "adamw_torch_fused")
        self.assertTrue(a100_40["use_liger"])

        a100_40_full = select_hardware_profile("NVIDIA A100-SXM4-40GB", 40.0, True, "1.7b", "full")
        self.assertTrue(a100_40_full["gradient_checkpointing"])
        self.assertEqual(a100_40_full["optimizer"], "adamw_torch_fused")
        self.assertEqual(a100_40_full["eval_batch_size"], 64)

        # NVIDIA A100 80GB: 1.7b full
        a100_80_full = select_hardware_profile("NVIDIA A100-SXM4-80GB", 80.0, True, "1.7b", "full")
        self.assertEqual(a100_80_full["microbatch"], 16)
        self.assertEqual(a100_80_full["grad_accum"], 2)
        self.assertFalse(a100_80_full["gradient_checkpointing"])
        self.assertEqual(a100_80_full["eval_batch_size"], 64)

        # Tesla T4 (15.0 GiB, no bf16): 1.7b rslora -> nf4
        t4_rslora = select_hardware_profile("Tesla T4", 15.0, False, "1.7b", "rslora")
        self.assertEqual(t4_rslora["precision"], "nf4")
        self.assertEqual(t4_rslora["amp_dtype"], "float16")
        self.assertEqual(t4_rslora["microbatch"], 2)
        self.assertEqual(t4_rslora["grad_accum"], 16)
        self.assertEqual(t4_rslora["effective_batch"], 32)
        self.assertEqual(t4_rslora["eval_batch_size"], 16)
        self.assertTrue(t4_rslora["gradient_checkpointing"])
        self.assertEqual(t4_rslora["optimizer"], "paged_adamw_8bit")
        self.assertFalse(t4_rslora["use_liger"])
        self.assertFalse(t4_rslora["tf32"])

        # Tesla T4: 0.6b rslora -> nf4; 0.6b full -> fp16
        t4_06_rslora = select_hardware_profile("Tesla T4", 15.0, False, "0.6b", "rslora")
        self.assertEqual(t4_06_rslora["precision"], "nf4")
        self.assertEqual(t4_06_rslora["microbatch"], 4)
        self.assertEqual(t4_06_rslora["grad_accum"], 8)
        self.assertEqual(t4_06_rslora["eval_batch_size"], 32)

        t4_06_full = select_hardware_profile("Tesla T4", 15.0, False, "0.6b", "full")
        self.assertEqual(t4_06_full["precision"], "fp16")
        self.assertEqual(t4_06_full["microbatch"], 2)
        self.assertEqual(t4_06_full["grad_accum"], 16)
        self.assertEqual(t4_06_full["eval_batch_size"], 32)

        # Tesla T4: 1.7b full -> ValueError
        with self.assertRaises(ValueError):
            select_hardware_profile("Tesla T4", 15.0, False, "1.7b", "full")

        # Invalid student or method -> ValueError
        with self.assertRaises(ValueError):
            select_hardware_profile("NVIDIA L4", 22.5, True, "teacher_8b", "rslora")
        with self.assertRaises(ValueError):
            select_hardware_profile("NVIDIA L4", 22.5, True, "1.7b", "qlora")

    def test_gkd_blocks_unaligned_chat_templates(self):
        from train_specialist import check_gkd_template_alignment

        aligned = check_gkd_template_alignment("1.7b", "teacher_8b")
        self.assertTrue(aligned["aligned"])
        self.assertEqual(aligned["mode"], "identical_template")
        self.assertEqual(aligned["student_sha"], "a55ee1b16601")
        self.assertEqual(aligned["teacher_sha"], "a55ee1b16601")

        with self.assertRaisesRegex(ValueError, "chat template mismatch"):
            check_gkd_template_alignment("1.7b", "teacher_4b")

        explicit = check_gkd_template_alignment("1.7b", "teacher_4b", explicit_align=True)
        self.assertTrue(explicit["aligned"])
        self.assertEqual(explicit["mode"], "explicit_prefix_alignment")
        self.assertEqual(explicit["student_sha"], "a55ee1b16601")
        self.assertEqual(explicit["teacher_sha"], "64f85b198065")

    def test_resume_ignores_incomplete_checkpoint_and_selects_last_complete(self):
        from train_specialist import find_latest_complete_checkpoint

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            self.assertIsNone(find_latest_complete_checkpoint(run_dir))
            run_dir.mkdir(parents=True)
            self.assertIsNone(find_latest_complete_checkpoint(run_dir))

            for step, weight_file in ((90, "adapter_model.safetensors"), (100, "model.safetensors")):
                ckpt = run_dir / f"checkpoint-{step}"
                ckpt.mkdir()
                (ckpt / "trainer_state.json").write_text(f'{{"global_step":{step}}}', encoding="utf-8")
                (ckpt / "optimizer.pt").write_bytes(b"opt")
                (ckpt / "scheduler.pt").write_bytes(b"sched")
                (ckpt / weight_file).write_bytes(b"weights")

            # Incomplete checkpoint-200: missing scheduler.pt and weights only .part
            ckpt_200 = run_dir / "checkpoint-200"
            ckpt_200.mkdir()
            (ckpt_200 / "trainer_state.json").write_text('{"global_step":200}', encoding="utf-8")
            (ckpt_200 / "optimizer.pt").write_bytes(b"opt")
            (ckpt_200 / "adapter_model.safetensors.part").write_bytes(b"partial")

            # Temp checkpoint directory name must be ignored even if complete inside.
            ckpt_tmp = run_dir / "checkpoint-500.tmp"
            ckpt_tmp.mkdir()
            (ckpt_tmp / "trainer_state.json").write_text('{"global_step":500}', encoding="utf-8")
            (ckpt_tmp / "optimizer.pt").write_bytes(b"opt")
            (ckpt_tmp / "scheduler.pt").write_bytes(b"sched")
            (ckpt_tmp / "adapter_model.safetensors").write_bytes(b"weights")

            # Non-ASCII digit suffix must not be accepted as a numeric step.
            ckpt_super = run_dir / "checkpoint-\u00b2\u00b9\u00b9"
            ckpt_super.mkdir()
            (ckpt_super / "trainer_state.json").write_text("{}", encoding="utf-8")
            (ckpt_super / "optimizer.pt").write_bytes(b"opt")
            (ckpt_super / "scheduler.pt").write_bytes(b"sched")
            (ckpt_super / "adapter_model.safetensors").write_bytes(b"weights")

            latest = find_latest_complete_checkpoint(run_dir)
            self.assertEqual(latest, run_dir / "checkpoint-100")

    def test_estimate_wall_time_uses_measured_throughput(self):
        from train_specialist import estimate_wall_time

        est = estimate_wall_time(total_tokens=1_200_000, measured_tok_per_sec=2_000.0, epochs=2.0)
        self.assertEqual(est["total_tokens"], 1_200_000)
        self.assertEqual(est["epochs"], 2.0)
        self.assertEqual(est["processed_tokens"], 2_400_000)
        self.assertEqual(est["measured_tok_per_sec"], 2_000.0)
        self.assertAlmostEqual(est["seconds"], 1200.0)
        self.assertAlmostEqual(est["minutes"], 20.0)
        self.assertAlmostEqual(est["hours"], 1200.0 / 3600.0)

        for kwargs in (
            {"total_tokens": 0, "measured_tok_per_sec": 100.0, "epochs": 1.0},
            {"total_tokens": 100, "measured_tok_per_sec": 0.0, "epochs": 1.0},
            {"total_tokens": 100, "measured_tok_per_sec": 100.0, "epochs": 0.0},
        ):
            with self.assertRaises(ValueError):
                estimate_wall_time(**kwargs)

    def test_sync_dir_atomic_verifies_sha256_and_skips_part_files(self):
        from train_specialist import sync_dir_atomic

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "local_run"
            dst = tmp_path / "drive_run"
            (src / "adapter").mkdir(parents=True)

            payload_a = b'{"steps": 120}\n'
            payload_b = b"safetensors-binary-payload"
            (src / "fit.json").write_bytes(payload_a)
            (src / "adapter" / "adapter_model.safetensors").write_bytes(payload_b)
            (src / "events.part").write_bytes(b"incomplete-part")
            (src / "adapter" / "weights.tmp").write_bytes(b"incomplete-tmp")
            (src / "scratch.tmp").mkdir()
            (src / "scratch.tmp" / "ignored.txt").write_bytes(b"ignored")

            result = sync_dir_atomic(src, dst)

            self.assertEqual(result["copied_files"], 2)
            self.assertEqual(result["total_bytes"], len(payload_a) + len(payload_b))
            self.assertEqual(
                result["sha256_manifest"],
                {
                    "adapter/adapter_model.safetensors": _sha256_bytes(payload_b),
                    "fit.json": _sha256_bytes(payload_a),
                },
            )
            self.assertTrue((dst / "fit.json").is_file())
            self.assertTrue((dst / "adapter" / "adapter_model.safetensors").is_file())
            self.assertFalse((dst / "events.part").exists())
            self.assertFalse((dst / "adapter" / "weights.tmp").exists())
            self.assertFalse((dst / "scratch.tmp").exists())

            leftover_tmp = [p for p in dst.rglob("*") if p.name.endswith((".tmp", ".part"))]
            self.assertEqual(leftover_tmp, [])

    def test_grpo_gate_passes_valid_verifier_and_blocks_failing_gate(self):
        from train_specialist import check_grpo_gate

        challenge_rows = read_split("challenge", ROOT / "data")
        gate = check_grpo_gate(challenge_rows)
        self.assertTrue(gate["passed"])

        # A broken/contradictory NLI scorer fails gold-vs-gold verification and blocks GRPO.
        broken_nli = lambda premise, hypothesis: {"entailment": 0.05, "neutral": 0.05, "contradiction": 0.90}
        with self.assertRaisesRegex(ValueError, "GRPO blocked: corruption gate failed"):
            check_grpo_gate(challenge_rows[:4], nli_scorer=broken_nli)

        with patch("train_specialist.run_corruption_gate", return_value={"passed": False, "gold_failed": 1}):
            with self.assertRaisesRegex(ValueError, "GRPO blocked: corruption gate failed"):
                check_grpo_gate(challenge_rows[:4])

    def test_sealed_test_gate_blocks_unauthorized_test_eval(self):
        from train_specialist import _read_eval_split

        with self.assertRaisesRegex(ValueError, "allow_sealed_test=True"):
            _read_eval_split("test", allow_sealed_test=False)

    def test_run_experiment_gkd_blocks_before_gpu_when_unaligned(self):
        from train_specialist import TrainConfig, run_experiment

        cfg = TrainConfig(
            student="1.7b",
            gkd_teacher="teacher_4b",
            enable_gkd=True,
            gkd_explicit_template_align=False,
        )
        with self.assertRaisesRegex(ValueError, "chat template mismatch"):
            run_experiment(cfg)

    def test_run_experiment_end_to_end_mocked_l4_with_run8_preservation_and_sync(self):
        from drive_cache import MODEL_SPECS
        from train_specialist import TrainConfig, run_experiment

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_root = tmp_path / "cache" / "Qwen3-1.7B"
            cache_root.mkdir(parents=True)
            spec = MODEL_SPECS["1.7b"]
            (cache_root / "config.json").write_text(
                encode(
                    {
                        "architectures": list(spec["architectures"]),
                        "model_type": spec["model_type"],
                        "hidden_size": spec["hidden_size"],
                        "num_hidden_layers": spec["num_hidden_layers"],
                        "vocab_size": spec["vocab_size"],
                        "tie_word_embeddings": spec["tie_word_embeddings"],
                    }
                ),
                encoding="utf-8",
            )
            (cache_root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (cache_root / "tokenizer.json").write_text("{}", encoding="utf-8")
            (cache_root / "model.safetensors").write_bytes(b"fake-weights")

            drive_root = tmp_path / "drive_runs"
            run8_dir = drive_root / "small-nf4-full-s42-b2"
            (run8_dir / "checkpoint-50").mkdir(parents=True)
            (run8_dir / "checkpoint-50" / "trainer_state.json").write_text("{}", encoding="utf-8")
            (run8_dir / "checkpoint-50" / "optimizer.pt").write_bytes(b"opt8")
            (run8_dir / "checkpoint-50" / "scheduler.pt").write_bytes(b"sched8")
            (run8_dir / "checkpoint-50" / "adapter_model.safetensors").write_bytes(b"w8")

            work_dir = tmp_path / "local_work"
            corpus_dir = tmp_path / "corpus_v3"
            corpus_dir.mkdir()
            sample_train = read_split("train", ROOT / "data")[:12]
            raw_v3 = "".join(encode(r) + "\n" for r in sample_train).encode("utf-8")
            (corpus_dir / "train_v3.jsonl").write_bytes(raw_v3)
            from contract import SYSTEM, sha

            (corpus_dir / "DATA_MANIFEST.json").write_text(
                encode(
                    {
                        "system_sha256": sha(SYSTEM),
                        "files": {"train_v3.jsonl": {"rows": len(sample_train), "sha256": sha(raw_v3)}},
                    }
                ),
                encoding="utf-8",
            )

            records: dict = {"liger_calls": 0, "eval_calls": 0}

            class _FakeTensor:
                def __init__(self, data):
                    self.data = data

                def __getitem__(self, item):
                    # Slice tokens[:, width:] -> return deterministic JSON bytes
                    reply = list(b'{"action":"chat","text":"ok"}') + [256]
                    return _FakeTensor([reply for _ in self.data])

                def tolist(self):
                    return self.data

            class _FakeParam:
                def __init__(self):
                    self.requires_grad = True

            class _FakeModel:
                def __init__(self):
                    self.config = SimpleNamespace(use_cache=None)

                def eval(self):
                    records["eval_calls"] += 1
                    return self

                def train(self):
                    return self

                def parameters(self):
                    return [_FakeParam()]

                def __call__(self, **kwargs):
                    return SimpleNamespace(loss=SimpleNamespace(backward=lambda: None))

                def generate(self, input_ids=None, **kwargs):
                    return _FakeTensor(input_ids.data)

                def save_pretrained(self, path, safe_serialization=True):
                    p = Path(path)
                    p.mkdir(parents=True, exist_ok=True)
                    (p / "adapter_model.safetensors").write_bytes(b"adapter-weights")
                    (p / "adapter_config.json").write_text("{}", encoding="utf-8")

            class _FakeTokenizer:
                eos_token_id = 256
                pad_token_id = 257

                def apply_chat_template(self, items, **kw):
                    raw = encode(items).encode()
                    return [b for b in raw[::3]]

                def encode(self, s, **kw):
                    return list(s.encode())

                def decode(self, ids, **kw):
                    return bytes(ids).decode("utf-8", errors="replace")

                def save_pretrained(self, path):
                    p = Path(path)
                    p.mkdir(parents=True, exist_ok=True)
                    (p / "tokenizer_config.json").write_text("{}", encoding="utf-8")

            fake_torch = ModuleType("torch")
            fake_torch.bfloat16 = "bfloat16"
            fake_torch.float16 = "float16"
            fake_torch.long = "long"
            fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
            from contextlib import nullcontext

            fake_torch.inference_mode = lambda: nullcontext()
            fake_torch.backends = SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                cudnn=SimpleNamespace(allow_tf32=False),
            )
            fake_torch.cuda = SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_name=lambda idx=0: "NVIDIA L4",
                get_device_properties=lambda idx=0: SimpleNamespace(total_memory=int(22.5 * (1024**3))),
                is_bf16_supported=lambda: True,
                synchronize=lambda: None,
                max_memory_allocated=lambda: 4096,
                empty_cache=lambda: None,
            )
            fake_torch.optim = SimpleNamespace(
                AdamW=lambda params, lr=1e-4: SimpleNamespace(
                    zero_grad=lambda set_to_none=True: None,
                    step=lambda: None,
                )
            )

            fake_transformers = ModuleType("transformers")
            fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTokenizer())
            fake_transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel())
            fake_transformers.BitsAndBytesConfig = lambda **kw: SimpleNamespace(**kw)
            fake_transformers.TrainerCallback = object
            fake_transformers.TrainingArguments = lambda **kw: SimpleNamespace(**kw)

            class _FakeTrainer:
                def __init__(self, model=None, **kw):
                    self.model = model
                    self.state = SimpleNamespace(best_model_checkpoint="checkpoint-4", best_metric=0.42)

                def train(self, resume_from_checkpoint=None):
                    return SimpleNamespace(training_loss=0.35, global_step=4, metrics={"train_loss": 0.35})

            fake_transformers.Trainer = _FakeTrainer
            fake_transformers.set_seed = lambda seed: None

            fake_peft = ModuleType("peft")
            fake_peft.LoraConfig = lambda **kw: SimpleNamespace(**kw)
            fake_peft.get_peft_model = lambda model, cfg: model
            fake_peft.prepare_model_for_kbit_training = lambda model, **kw: model
            fake_peft.PeftModel = SimpleNamespace(from_pretrained=lambda model, path, is_trainable=False: model)

            fake_liger = ModuleType("liger_kernel")
            fake_liger_tr = ModuleType("liger_kernel.transformers")

            def _apply_liger():
                records["liger_calls"] += 1

            fake_liger_tr.apply_liger_kernel_to_qwen3 = _apply_liger
            fake_liger.transformers = fake_liger_tr

            fake_mods = {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "peft": fake_peft,
                "liger_kernel": fake_liger,
                "liger_kernel.transformers": fake_liger_tr,
            }

            cfg = TrainConfig(
                student="1.7b",
                method="rslora",
                corpus_dir=corpus_dir,
                local_work_dir=work_dir,
                drive_dir=drive_root,
                search_roots=[tmp_path / "cache"],
                eval_dev_limit=8,
                run_throughput_calibration=True,
                allow_sealed_test=False,
            )

            with patch.dict(sys.modules, fake_mods):
                report = run_experiment(cfg)

            self.assertEqual(report["hardware_profile"]["precision"], "bf16")
            self.assertEqual(report["model_source"]["source"], "drive_cache")
            self.assertTrue(report["run8_audit"]["exists"])
            self.assertEqual(report["run8_audit"]["latest_complete_checkpoint"], "checkpoint-50")
            self.assertEqual(records["liger_calls"], 1)
            self.assertTrue(report["reload_parity"]["passed"])
            self.assertEqual(report["reload_parity"]["checked"], 8)
            self.assertEqual(report["dev_metrics"]["n"], 8)
            self.assertEqual(report["challenge_metrics"]["n"], 24)
            self.assertIn("semantic_pass", report["challenge_semantic"])
            self.assertEqual(report["interactive_latency_ms"]["n"], 8)
            self.assertIsNone(report["test_metrics"])
            self.assertIsNotNone(report["wall_time_estimate"])
            self.assertGreater(report["drive_sync"]["copied_files"], 0)
            self.assertTrue((drive_root / "1.7b-bf16-rslora-v3-e2-s42" / "eval_summary.json").is_file())
            self.assertTrue((drive_root / "1.7b-bf16-rslora-v3-e2-s42" / "run_config.json").is_file())
            # Run 8 directory stays untouched.
            self.assertEqual((run8_dir / "checkpoint-50" / "adapter_model.safetensors").read_bytes(), b"w8")

    def test_training_args_kwargs_handles_transformers_457_and_5x_warmup(self):
        from dataclasses import dataclass
        from train_specialist import TrainConfig, _build_training_args_kwargs, select_hardware_profile

        @dataclass
        class _TrainingArgs457:
            output_dir: str
            per_device_train_batch_size: int = 4
            gradient_accumulation_steps: int = 8
            per_device_eval_batch_size: int = 32
            num_train_epochs: float = 2.0
            learning_rate: float = 1.5e-4
            lr_scheduler_type: str = "cosine"
            warmup_ratio: float = 0.0
            warmup_steps: int = 0
            weight_decay: float = 0.01
            optim: str = "adamw_torch_fused"
            max_grad_norm: float = 1.0
            bf16: bool = True
            fp16: bool = False
            tf32: bool = True
            gradient_checkpointing: bool = False
            group_by_length: bool = True
            eval_strategy: str = "steps"
            eval_steps: int = 10
            save_strategy: str = "steps"
            save_steps: int = 10
            save_total_limit: int = 3
            load_best_model_at_end: bool = True
            metric_for_best_model: str = "eval_loss"
            greater_is_better: bool = False
            prediction_loss_only: bool = True
            logging_steps: int = 10
            logging_nan_inf_filter: bool = False
            dataloader_num_workers: int = 0
            report_to: str = "none"
            push_to_hub: bool = False
            save_safetensors: bool = True
            remove_unused_columns: bool = False
            seed: int = 42
            data_seed: int = 42
            neftune_noise_alpha: float | None = None

        @dataclass
        class _TrainingArgs5x:
            output_dir: str
            per_device_train_batch_size: int = 4
            gradient_accumulation_steps: int = 8
            per_device_eval_batch_size: int = 32
            num_train_epochs: float = 2.0
            learning_rate: float = 1.5e-4
            lr_scheduler_type: str = "cosine"
            warmup_steps: float = 0.0
            weight_decay: float = 0.01
            optim: str = "adamw_torch_fused"
            max_grad_norm: float = 1.0
            bf16: bool = True
            fp16: bool = False
            tf32: bool = True
            gradient_checkpointing: bool = False
            group_by_length: bool = True
            eval_strategy: str = "steps"
            eval_steps: int = 10
            save_strategy: str = "steps"
            save_steps: int = 10
            save_total_limit: int = 3
            load_best_model_at_end: bool = True
            metric_for_best_model: str = "eval_loss"
            greater_is_better: bool = False
            prediction_loss_only: bool = True
            logging_steps: int = 10
            logging_nan_inf_filter: bool = False
            dataloader_num_workers: int = 0
            report_to: str = "none"
            push_to_hub: bool = False
            save_safetensors: bool = True
            remove_unused_columns: bool = False
            seed: int = 42
            data_seed: int = 42
            neftune_noise_alpha: float | None = None

        cfg = TrainConfig()
        profile = select_hardware_profile("NVIDIA L4", 22.5, True, "1.7b", "rslora")

        kw_457 = _build_training_args_kwargs(
            _TrainingArgs457,
            local_run_dir=Path("/tmp/run"),
            cfg=cfg,
            profile=profile,
            eval_save_step=10,
        )
        self.assertEqual(kw_457["warmup_ratio"], 0.04)
        self.assertNotIn("warmup_steps", kw_457)
        inst_457 = _TrainingArgs457(**kw_457)
        self.assertEqual(inst_457.warmup_ratio, 0.04)

        kw_5x = _build_training_args_kwargs(
            _TrainingArgs5x,
            local_run_dir=Path("/tmp/run"),
            cfg=cfg,
            profile=profile,
            eval_save_step=10,
        )
        self.assertEqual(kw_5x["warmup_steps"], 0.04)
        self.assertNotIn("warmup_ratio", kw_5x)
        inst_5x = _TrainingArgs5x(**kw_5x)
        self.assertEqual(inst_5x.warmup_steps, 0.04)

    def test_dtype_kwarg_prefers_dtype_on_modern_transformers_and_falls_back_to_torch_dtype(self):
        from train_specialist import _dtype_kwarg, _load_canonical_eval_model, _load_trainable_model, TrainConfig, select_hardware_profile

        def _fp_modern(model_id, *, dtype=None, **kw):
            return None

        def _fp_legacy(model_id, *, torch_dtype=None, **kw):
            return None

        def _fp_var_kw(model_id, **kw):
            return None

        self.assertEqual(_dtype_kwarg(_fp_modern, "bfloat16"), {"dtype": "bfloat16"})
        self.assertEqual(_dtype_kwarg(_fp_legacy, "bfloat16"), {"torch_dtype": "bfloat16"})
        self.assertEqual(
            _dtype_kwarg(_fp_var_kw, "bfloat16", transformers_version="5.24.1"),
            {"dtype": "bfloat16"},
        )
        self.assertEqual(
            _dtype_kwarg(_fp_var_kw, "bfloat16", transformers_version="4.57.3"),
            {"dtype": "bfloat16"},
        )
        self.assertEqual(
            _dtype_kwarg(_fp_var_kw, "bfloat16", transformers_version="4.55.2"),
            {"torch_dtype": "bfloat16"},
        )

        recorded_calls: list[dict] = []

        class _FakeModel:
            def __init__(self):
                self.config = SimpleNamespace(use_cache=None)

            def eval(self):
                return self

        def _from_pretrained_5x(path, **kwargs):
            recorded_calls.append(kwargs)
            return _FakeModel()

        fake_torch = ModuleType("torch")
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float16 = "float16"
        fake_transformers = ModuleType("transformers")
        fake_transformers.__version__ = "5.24.1"
        fake_transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=_from_pretrained_5x)

        cfg = TrainConfig(method="full")
        profile = select_hardware_profile("NVIDIA A100-SXM4-80GB", 80.0, True, "1.7b", "full")
        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            _load_trainable_model("/fake/model", cfg, profile)
            _load_canonical_eval_model("/fake/model", "bfloat16", None, Path("/fake/out"), "full")

        self.assertEqual(len(recorded_calls), 2)
        for call_kwargs in recorded_calls:
            self.assertEqual(call_kwargs["dtype"], "bfloat16")
            self.assertNotIn("torch_dtype", call_kwargs)

    def test_non_reentrant_gradient_checkpointing_and_input_require_grads(self):
        from dataclasses import dataclass
        from train_specialist import (
            TrainConfig,
            _build_training_args_kwargs,
            _load_trainable_model,
            select_hardware_profile,
        )

        @dataclass
        class _TrainingArgsWithGC:
            output_dir: str
            per_device_train_batch_size: int = 4
            gradient_accumulation_steps: int = 8
            per_device_eval_batch_size: int = 32
            num_train_epochs: float = 2.0
            learning_rate: float = 3e-5
            lr_scheduler_type: str = "cosine"
            warmup_steps: float = 0.04
            weight_decay: float = 0.01
            optim: str = "paged_adamw_8bit"
            max_grad_norm: float = 1.0
            bf16: bool = True
            fp16: bool = False
            tf32: bool = True
            gradient_checkpointing: bool = False
            gradient_checkpointing_kwargs: dict | None = None
            group_by_length: bool = True
            eval_strategy: str = "steps"
            eval_steps: int = 10
            save_strategy: str = "steps"
            save_steps: int = 10
            save_total_limit: int = 3
            load_best_model_at_end: bool = True
            metric_for_best_model: str = "eval_loss"
            greater_is_better: bool = False
            prediction_loss_only: bool = True
            logging_steps: int = 10
            logging_nan_inf_filter: bool = False
            dataloader_num_workers: int = 0
            report_to: str = "none"
            push_to_hub: bool = False
            save_safetensors: bool = True
            remove_unused_columns: bool = False
            seed: int = 42
            data_seed: int = 42
            neftune_noise_alpha: float | None = None

        cfg_full = TrainConfig(method="full")
        profile_gc_on = select_hardware_profile("NVIDIA L4", 22.5, True, "1.7b", "full")
        profile_gc_off = select_hardware_profile("NVIDIA L4", 22.5, True, "1.7b", "rslora")

        kw_gc_on = _build_training_args_kwargs(
            _TrainingArgsWithGC,
            local_run_dir=Path("/tmp/run"),
            cfg=cfg_full,
            profile=profile_gc_on,
            eval_save_step=10,
        )
        self.assertTrue(kw_gc_on["gradient_checkpointing"])
        self.assertEqual(kw_gc_on["gradient_checkpointing_kwargs"], {"use_reentrant": False})

        kw_gc_off = _build_training_args_kwargs(
            _TrainingArgsWithGC,
            local_run_dir=Path("/tmp/run"),
            cfg=TrainConfig(method="rslora"),
            profile=profile_gc_off,
            eval_save_step=10,
        )
        self.assertFalse(kw_gc_off["gradient_checkpointing"])
        self.assertNotIn("gradient_checkpointing_kwargs", kw_gc_off)

        events: list = []

        class _FakeModel:
            def __init__(self):
                self.config = SimpleNamespace(use_cache=None)

            def gradient_checkpointing_enable(self, **kwargs):
                events.append(("gc_enable", kwargs))

            def enable_input_require_grads(self):
                events.append(("input_require_grads", None))

        fake_torch = ModuleType("torch")
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float16 = "float16"
        fake_transformers = ModuleType("transformers")
        fake_transformers.__version__ = "5.24.1"
        fake_transformers.AutoModelForCausalLM = SimpleNamespace(
            from_pretrained=lambda *a, **kw: _FakeModel()
        )
        fake_transformers.BitsAndBytesConfig = lambda **kw: SimpleNamespace(**kw)
        fake_peft = ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: SimpleNamespace(**kw)
        fake_peft.get_peft_model = lambda model, lora_cfg: model

        def _fake_prep_kbit(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=None):
            events.append(("prep_kbit", use_gradient_checkpointing, gradient_checkpointing_kwargs))
            return model

        fake_peft.prepare_model_for_kbit_training = _fake_prep_kbit

        with patch.dict(
            sys.modules,
            {"torch": fake_torch, "transformers": fake_transformers, "peft": fake_peft},
        ):
            # Non-quantized bf16 + rslora with gradient checkpointing enabled
            events.clear()
            profile_bf16_gc = dict(profile_gc_off, gradient_checkpointing=True)
            _load_trainable_model("/fake/model", TrainConfig(method="rslora"), profile_bf16_gc)
            self.assertIn(
                ("gc_enable", {"gradient_checkpointing_kwargs": {"use_reentrant": False}}),
                events,
            )
            self.assertIn(("input_require_grads", None), events)

            # Non-quantized bf16 + full with gradient checkpointing enabled
            events.clear()
            _load_trainable_model("/fake/model", cfg_full, profile_gc_on)
            self.assertEqual(
                events,
                [("gc_enable", {"gradient_checkpointing_kwargs": {"use_reentrant": False}})],
            )

            # Quantized nf4 + rslora with gradient checkpointing enabled
            events.clear()
            profile_t4 = select_hardware_profile("Tesla T4", 15.0, False, "1.7b", "rslora")
            _load_trainable_model("/fake/model", TrainConfig(method="rslora"), profile_t4)
            self.assertEqual(
                events,
                [("prep_kbit", True, {"use_reentrant": False})],
            )

    def test_train_eval_batch_size_separated_from_generation_eval_batch_size(self):
        from train_specialist import TrainConfig, _build_training_args_kwargs, select_hardware_profile

        class _DummyArgs:
            def __init__(self, **kw):
                self.kw = kw

        l4_rslora = select_hardware_profile("NVIDIA L4", 22.5, True, "1.7b", "rslora")
        l4_06 = select_hardware_profile("NVIDIA L4", 22.5, True, "0.6b", "rslora")
        t4_17 = select_hardware_profile("Tesla T4", 15.0, False, "1.7b", "rslora")
        t4_06 = select_hardware_profile("Tesla T4", 15.0, False, "0.6b", "rslora")
        a100_40 = select_hardware_profile("NVIDIA A100-SXM4-40GB", 40.0, True, "1.7b", "rslora")
        a100_80 = select_hardware_profile("NVIDIA A100-SXM4-80GB", 80.0, True, "1.7b", "full")

        for prof in (l4_rslora, l4_06, t4_17, t4_06):
            self.assertLessEqual(prof["train_eval_batch_size"], 4)
        self.assertEqual(l4_rslora["eval_batch_size"], 32)
        self.assertEqual(l4_06["eval_batch_size"], 32)
        self.assertEqual(t4_17["eval_batch_size"], 16)
        self.assertEqual(t4_06["eval_batch_size"], 32)

        for prof in (a100_40, a100_80):
            self.assertLessEqual(prof["train_eval_batch_size"], 8)
            self.assertEqual(prof["eval_batch_size"], 64)

        for prof in (l4_rslora, l4_06, t4_17, a100_40, a100_80):
            kw = _build_training_args_kwargs(
                _DummyArgs,
                local_run_dir=Path("/tmp/run"),
                cfg=TrainConfig(),
                profile=prof,
                eval_save_step=10,
            )
            self.assertEqual(kw["per_device_eval_batch_size"], prof["train_eval_batch_size"])
            self.assertNotEqual(kw["per_device_eval_batch_size"], prof["eval_batch_size"])

    def test_sync_dir_atomic_skips_unchanged_and_midtraining_callback_syncs_and_prunes(self):
        from train_specialist import (
            _make_drive_checkpoint_sync_callback,
            sync_dir_atomic,
        )

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "local"
            dst = tmp_path / "drive"
            src.mkdir()
            (src / "a.bin").write_bytes(b"payload-a")
            (src / "b.bin").write_bytes(b"payload-b")

            first = sync_dir_atomic(src, dst)
            self.assertEqual(first["copied_files"], 2)
            self.assertEqual(first["skipped_files"], 0)
            self.assertEqual(first["copied_bytes"], len(b"payload-a") + len(b"payload-b"))

            second = sync_dir_atomic(src, dst)
            self.assertEqual(second["copied_files"], 0)
            self.assertEqual(second["skipped_files"], 2)
            self.assertEqual(second["copied_bytes"], 0)
            self.assertEqual(second["sha256_manifest"], first["sha256_manifest"])

            # Mutate one file -> only mutated file is copied.
            (src / "b.bin").write_bytes(b"payload-b-updated")
            third = sync_dir_atomic(src, dst)
            self.assertEqual(third["copied_files"], 1)
            self.assertEqual(third["skipped_files"], 1)
            self.assertEqual((dst / "b.bin").read_bytes(), b"payload-b-updated")

            # Mid-training callback syncs each checkpoint-* and prunes beyond save_total_limit=2, keeping best.
            local_run = tmp_path / "local_run"
            drive_run = tmp_path / "drive_run"
            local_run.mkdir()

            def _write_ckpt(step: int) -> Path:
                ckpt = local_run / f"checkpoint-{step}"
                ckpt.mkdir(parents=True)
                (ckpt / "trainer_state.json").write_text(f'{{"global_step":{step}}}', encoding="utf-8")
                (ckpt / "optimizer.pt").write_bytes(f"opt-{step}".encode())
                (ckpt / "scheduler.pt").write_bytes(f"sched-{step}".encode())
                (ckpt / "adapter_model.safetensors").write_bytes(f"w-{step}".encode())
                return ckpt

            cb = _make_drive_checkpoint_sync_callback(object, local_run, drive_run, save_total_limit=2)

            _write_ckpt(10)
            cb.on_save(None, SimpleNamespace(global_step=10, best_model_checkpoint=str(local_run / "checkpoint-10")), "ctrl")
            self.assertTrue((drive_run / "checkpoint-10" / "adapter_model.safetensors").is_file())

            _write_ckpt(20)
            cb.on_save(None, SimpleNamespace(global_step=20, best_model_checkpoint=str(local_run / "checkpoint-10")), "ctrl")
            self.assertTrue((drive_run / "checkpoint-10").is_dir())
            self.assertTrue((drive_run / "checkpoint-20").is_dir())

            # Third checkpoint triggers pruning: checkpoint-20 pruned because checkpoint-10 is best and checkpoint-30 is latest.
            _write_ckpt(30)
            cb.on_save(None, SimpleNamespace(global_step=30, best_model_checkpoint=str(local_run / "checkpoint-10")), "ctrl")
            self.assertTrue((drive_run / "checkpoint-10").is_dir())
            self.assertFalse((drive_run / "checkpoint-20").exists())
            self.assertTrue((drive_run / "checkpoint-30").is_dir())
            self.assertEqual(cb.sync_events[-1]["pruned"], ["checkpoint-20"])

    def test_deferred_flags_raise_not_implemented_after_preflight_gates(self):
        from train_specialist import TrainConfig, run_experiment

        # Unaligned GKD teacher still hits chat template mismatch first.
        with self.assertRaisesRegex(ValueError, "chat template mismatch"):
            run_experiment(TrainConfig(student="1.7b", gkd_teacher="teacher_4b", enable_gkd=True))

        # Aligned GKD teacher passes preflight, then fails fast with NotImplementedError.
        with self.assertRaises(NotImplementedError):
            run_experiment(TrainConfig(student="1.7b", gkd_teacher="teacher_8b", enable_gkd=True))

        # GRPO runs check_grpo_gate first (blocks on failing gate, then NotImplementedError on passing gate).
        with patch("train_specialist.run_corruption_gate", return_value={"passed": False, "gold_failed": 1}):
            with self.assertRaisesRegex(ValueError, "GRPO blocked"):
                run_experiment(TrainConfig(eval_dev_limit=8, enable_grpo=True))

        with patch("train_specialist.check_grpo_gate", return_value={"passed": True}) as grpo_spy:
            with self.assertRaises(NotImplementedError):
                run_experiment(TrainConfig(eval_dev_limit=8, enable_grpo=True))
            grpo_spy.assert_called_once()

        # QAT fails fast with NotImplementedError.
        with self.assertRaises(NotImplementedError):
            run_experiment(TrainConfig(eval_dev_limit=8, enable_qat=True))

    def test_reload_parity_bf16_strict_vs_nf4_diagnostic_and_pre_parity_drive_sync(self):
        from contextlib import nullcontext
        import json
        from drive_cache import MODEL_SPECS
        from train_specialist import TrainConfig, run_experiment

        def _run_mocked(gpu_name: str, vram_gib: float, bf16_ok: bool, gen_outputs: list[bytes]):
            with TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                cache_root = tmp_path / "cache" / "Qwen3-1.7B"
                cache_root.mkdir(parents=True)
                spec = MODEL_SPECS["1.7b"]
                (cache_root / "config.json").write_text(
                    encode(
                        {
                            "architectures": list(spec["architectures"]),
                            "model_type": spec["model_type"],
                            "hidden_size": spec["hidden_size"],
                            "num_hidden_layers": spec["num_hidden_layers"],
                            "vocab_size": spec["vocab_size"],
                            "tie_word_embeddings": spec["tie_word_embeddings"],
                        }
                    ),
                    encoding="utf-8",
                )
                (cache_root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
                (cache_root / "tokenizer.json").write_text("{}", encoding="utf-8")
                (cache_root / "model.safetensors").write_bytes(b"fake-weights")

                work_dir = tmp_path / "local_work"
                drive_root = tmp_path / "drive_runs"
                corpus_dir = tmp_path / "corpus_v3"
                corpus_dir.mkdir()
                sample_train = read_split("train", ROOT / "data")[:8]
                raw_v3 = "".join(encode(r) + "\n" for r in sample_train).encode("utf-8")
                (corpus_dir / "train_v3.jsonl").write_bytes(raw_v3)
                from contract import SYSTEM, sha

                (corpus_dir / "DATA_MANIFEST.json").write_text(
                    encode(
                        {
                            "system_sha256": sha(SYSTEM),
                            "files": {"train_v3.jsonl": {"rows": len(sample_train), "sha256": sha(raw_v3)}},
                        }
                    ),
                    encoding="utf-8",
                )

                events: dict = {
                    "gc_disable_calls": 0,
                    "reset_peak_calls": 0,
                    "gen_call_idx": 0,
                    "bnb_opt_used": False,
                    "autocast_calls": 0,
                }

                class _FakeTensor:
                    def __init__(self, data, payload=None):
                        self.data = data
                        self.payload = payload

                    def __getitem__(self, item):
                        reply = list(self.payload) + [256]
                        return _FakeTensor([reply for _ in self.data], self.payload)

                    def tolist(self):
                        return self.data

                class _FakeParam:
                    def __init__(self):
                        self.requires_grad = True

                class _FakeModel:
                    def __init__(self):
                        self.config = SimpleNamespace(use_cache=None)

                    def eval(self):
                        return self

                    def train(self):
                        return self

                    def gradient_checkpointing_disable(self):
                        events["gc_disable_calls"] += 1

                    def gradient_checkpointing_enable(self, **kwargs):
                        pass

                    def parameters(self):
                        return [_FakeParam()]

                    def __call__(self, **kwargs):
                        return SimpleNamespace(loss=SimpleNamespace(backward=lambda: None))

                    def generate(self, input_ids=None, **kwargs):
                        idx = events["gen_call_idx"]
                        events["gen_call_idx"] += 1
                        payload = gen_outputs[min(idx, len(gen_outputs) - 1)]
                        return _FakeTensor(input_ids.data, payload=payload)

                    def save_pretrained(self, path, safe_serialization=True):
                        p = Path(path)
                        p.mkdir(parents=True, exist_ok=True)
                        (p / "adapter_model.safetensors").write_bytes(b"adapter-weights")
                        (p / "adapter_config.json").write_text("{}", encoding="utf-8")

                class _FakeTokenizer:
                    eos_token_id = 256
                    pad_token_id = 257

                    def apply_chat_template(self, items, **kw):
                        return [b for b in encode(items).encode()[::3]]

                    def encode(self, s, **kw):
                        return list(s.encode())

                    def decode(self, ids, **kw):
                        return bytes(ids).decode("utf-8", errors="replace")

                    def save_pretrained(self, path):
                        p = Path(path)
                        p.mkdir(parents=True, exist_ok=True)
                        (p / "tokenizer_config.json").write_text("{}", encoding="utf-8")

                fake_torch = ModuleType("torch")
                fake_torch.bfloat16 = "bfloat16"
                fake_torch.float16 = "float16"
                fake_torch.long = "long"
                fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
                fake_torch.inference_mode = lambda: nullcontext()

                def _fake_autocast(device_type, dtype=None):
                    events["autocast_calls"] += 1
                    return nullcontext()

                fake_torch.amp = SimpleNamespace(autocast=_fake_autocast)
                fake_torch.backends = SimpleNamespace(
                    cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                    cudnn=SimpleNamespace(allow_tf32=False),
                )
                fake_torch.cuda = SimpleNamespace(
                    is_available=lambda: True,
                    device_count=lambda: 1,
                    get_device_name=lambda idx=0: gpu_name,
                    get_device_properties=lambda idx=0: SimpleNamespace(total_memory=int(vram_gib * (1024**3))),
                    is_bf16_supported=lambda: bf16_ok,
                    synchronize=lambda: None,
                    max_memory_allocated=lambda: 4096,
                    reset_peak_memory_stats=lambda: events.__setitem__("reset_peak_calls", events["reset_peak_calls"] + 1),
                    empty_cache=lambda: None,
                )
                fake_torch.optim = SimpleNamespace(
                    AdamW=lambda params, lr=1e-4: SimpleNamespace(
                        zero_grad=lambda set_to_none=True: None,
                        step=lambda: None,
                    )
                )

                class _FakePagedAdamW8bit:
                    def __init__(self, params, lr=1e-4):
                        events["bnb_opt_used"] = True

                    def zero_grad(self, set_to_none=True):
                        pass

                    def step(self):
                        pass

                fake_bnb = ModuleType("bitsandbytes")
                fake_bnb.optim = SimpleNamespace(PagedAdamW8bit=_FakePagedAdamW8bit)

                fake_transformers = ModuleType("transformers")
                fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTokenizer())
                fake_transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel())
                fake_transformers.BitsAndBytesConfig = lambda **kw: SimpleNamespace(**kw)
                fake_transformers.TrainerCallback = object
                fake_transformers.TrainingArguments = lambda **kw: SimpleNamespace(**kw)

                class _FakeTrainer:
                    def __init__(self, model=None, callbacks=None, **kw):
                        self.model = model
                        self.callbacks = callbacks or []
                        self.state = SimpleNamespace(best_model_checkpoint="checkpoint-4", best_metric=0.42)

                    def train(self, resume_from_checkpoint=None):
                        return SimpleNamespace(training_loss=0.35, global_step=4, metrics={"train_loss": 0.35})

                fake_transformers.Trainer = _FakeTrainer
                fake_transformers.set_seed = lambda seed: None

                fake_peft = ModuleType("peft")
                fake_peft.LoraConfig = lambda **kw: SimpleNamespace(**kw)
                fake_peft.get_peft_model = lambda model, cfg: model
                fake_peft.prepare_model_for_kbit_training = lambda model, **kw: model
                fake_peft.PeftModel = SimpleNamespace(from_pretrained=lambda model, path, is_trainable=False: model)

                fake_mods = {
                    "torch": fake_torch,
                    "bitsandbytes": fake_bnb,
                    "transformers": fake_transformers,
                    "peft": fake_peft,
                }
                pre_resolved = {
                    "spec_key": "1.7b",
                    "repo": spec["repo"],
                    "revision": spec["revision"],
                    "local_path": str(cache_root),
                    "source": "drive_cache",
                }
                cfg = TrainConfig(
                    student="1.7b",
                    method="rslora",
                    corpus_dir=corpus_dir,
                    local_work_dir=work_dir,
                    drive_dir=drive_root,
                    pre_resolved_source=pre_resolved,
                    eval_dev_limit=8,
                    run_throughput_calibration=True,
                )

                with patch.dict(sys.modules, fake_mods), patch(
                    "train_specialist.resolve_model_source",
                    side_effect=AssertionError("should not re-scan Drive when pre_resolved_source is set"),
                ):
                    try:
                        rep = run_experiment(cfg)
                        drive_run_name = rep["run_name"]
                        fit_on_disk = json.loads((work_dir / drive_run_name / "fit.json").read_text(encoding="utf-8"))
                        drive_adapter_exists = (drive_root / drive_run_name / "adapter" / "adapter_model.safetensors").is_file()
                        return rep, None, events, fit_on_disk, drive_adapter_exists
                    except Exception as exc:
                        # Check Drive artifacts were already synced BEFORE parity failed.
                        synced_adapters = list(drive_root.glob("*/adapter/adapter_model.safetensors"))
                        return None, exc, events, None, bool(synced_adapters)

        ok_a = b'{"action":"chat","text":"ok-a"}'
        ok_b = b'{"action":"chat","text":"ok-b"}'

        # 1. bf16 strict parity: in-memory != reloaded MUST fail, AND Drive already received weights before crash!
        rep_bf16, err_bf16, ev_bf16, _, drive_had_adapter = _run_mocked("NVIDIA L4", 22.5, True, [ok_a, ok_b])
        self.assertIsNone(rep_bf16)
        self.assertIsInstance(err_bf16, ValueError)
        self.assertIn("reload mismatch", str(err_bf16))
        self.assertEqual(ev_bf16["gc_disable_calls"], 1)
        self.assertEqual(ev_bf16["reset_peak_calls"], 1)
        self.assertGreater(ev_bf16["autocast_calls"], 1)
        self.assertTrue(drive_had_adapter, "adapter must be synced to Drive BEFORE parity check")

        # 2. nf4 non-fatal in-memory diff + strict canonical reload determinism passes when reloaded_1 == reloaded_2.
        rep_nf4, err_nf4, ev_nf4, fit_nf4, drive_had_nf4 = _run_mocked("Tesla T4", 15.0, False, [ok_a, ok_b, ok_b, ok_b])
        self.assertIsNone(err_nf4)
        self.assertIsNotNone(rep_nf4)
        self.assertTrue(drive_had_nf4)
        self.assertTrue(ev_nf4["bnb_opt_used"])
        self.assertEqual(ev_nf4["gc_disable_calls"], 1)
        self.assertEqual(ev_nf4["reset_peak_calls"], 1)
        self.assertEqual(rep_nf4["reload_parity"]["mode"], "nf4_canonical_reload_determinism")
        self.assertTrue(rep_nf4["reload_parity"]["passed"])
        self.assertEqual(rep_nf4["reload_parity"]["in_memory_vs_reloaded_diffs"], 8)
        self.assertEqual(fit_nf4["in_memory_vs_reloaded_diffs"], 8)
        self.assertEqual(rep_nf4["throughput_calibration"]["warmup_steps"], 1)

        # 3. nf4 STILL fails if two canonical disk reloads disagree with each other (reloaded_1 != reloaded_2).
        rep_nf4_bad, err_nf4_bad, _, _, _ = _run_mocked("Tesla T4", 15.0, False, [ok_a, ok_a, ok_b])
        self.assertIsNone(rep_nf4_bad)
        self.assertIsInstance(err_nf4_bad, ValueError)
        self.assertIn("reload mismatch", str(err_nf4_bad))

    def test_run_name_collision_resistance_and_resume_fingerprint_guard(self):
        from train_specialist import (
            TrainConfig,
            _save_json_atomic,
            _verify_resume_fingerprint,
            build_run_fingerprint,
            build_run_name,
            find_latest_complete_checkpoint,
        )

        cfg_v21 = TrainConfig(student="1.7b", method="rslora", epochs=2.0, seed=42)
        self.assertEqual(build_run_name(cfg_v21, "bf16"), "1.7b-bf16-rslora-v21-e2-s42")

        cfg_v3_tag = TrainConfig(
            student="1.7b",
            method="full",
            epochs=3.5,
            seed=7,
            corpus_dir=Path("/tmp/data_v3"),
            run_tag="ablation1",
        )
        self.assertEqual(build_run_name(cfg_v3_tag, "bf16"), "1.7b-bf16-full-v3-e3.5-s7-ablation1")

        fp1 = build_run_fingerprint(cfg_v21, "bf16", "sha-aaa")
        fp2_lr = build_run_fingerprint(TrainConfig(student="1.7b", method="rslora", epochs=2.0, seed=42, lr=5e-5), "bf16", "sha-aaa")
        fp3_corpus = build_run_fingerprint(cfg_v21, "bf16", "sha-bbb")

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _save_json_atomic(run_dir / "run_config.json", {"run_fingerprint": fp1})
            _verify_resume_fingerprint(run_dir, fp1, "local_run_dir")

            with self.assertRaisesRegex(ValueError, "config mismatch on resume"):
                _verify_resume_fingerprint(run_dir, fp2_lr, "local_run_dir")
            with self.assertRaisesRegex(ValueError, "config mismatch on resume"):
                _verify_resume_fingerprint(run_dir, fp3_corpus, "drive_run_dir")

            # Sharded checkpoint completeness check in train_specialist.find_latest_complete_checkpoint
            c_ok = run_dir / "checkpoint-10"
            c_ok.mkdir(parents=True)
            (c_ok / "trainer_state.json").write_text('{"global_step":10}', encoding="utf-8")
            (c_ok / "optimizer.pt").write_bytes(b"opt")
            (c_ok / "scheduler.pt").write_bytes(b"sched")
            (c_ok / "model.safetensors.index.json").write_text(
                encode({"weight_map": {"w": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            (c_ok / "model-00001-of-00001.safetensors").write_bytes(b"shard-bytes")

            c_bad = run_dir / "checkpoint-20"
            c_bad.mkdir(parents=True)
            (c_bad / "trainer_state.json").write_text('{"global_step":20}', encoding="utf-8")
            (c_bad / "optimizer.pt").write_bytes(b"opt")
            (c_bad / "scheduler.pt").write_bytes(b"sched")
            (c_bad / "model.safetensors.index.json").write_text(
                encode({"weight_map": {"w": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
                encoding="utf-8",
            )
            (c_bad / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
            # Missing shard 2 -> must reject checkpoint-20 and return checkpoint-10!
            self.assertEqual(find_latest_complete_checkpoint(run_dir), c_ok)

    def test_transformers_5x_batch_encoding_save_pretrained_and_optional_training_args(self):
        from collections import UserDict
        from dataclasses import dataclass
        from contract import encode, packet, prefix, training_example
        from train_specialist import (
            TrainConfig,
            _build_training_args_kwargs,
            _configure_greedy_generation,
            _save_pretrained_compat,
            select_hardware_profile,
        )

        class _FakeBatchEncoding(UserDict):
            @property
            def input_ids(self):
                return self["input_ids"]

        class _FakeTensor1D:
            def __init__(self, vals):
                self._vals = vals
            def tolist(self):
                return list(self._vals)

        class _FakeTensor2D:
            def __init__(self, vals):
                self._vals = vals
            def tolist(self):
                return [list(self._vals)]

        class _Transformers5xTokenizer:
            eos_token_id = 256
            pad_token_id = 257

            def __init__(self, mode: str):
                self.mode = mode

            def apply_chat_template(self, items, **kw):
                ids = list(encode(items).encode())
                if self.mode == "batch_encoding_1d":
                    return _FakeBatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})
                if self.mode == "batch_encoding_2d":
                    return _FakeBatchEncoding({"input_ids": [ids], "attention_mask": [[1] * len(ids)]})
                if self.mode == "batch_encoding_tensor":
                    return _FakeBatchEncoding({"input_ids": _FakeTensor2D(ids), "attention_mask": _FakeTensor2D([1] * len(ids))})
                if self.mode == "tensor_1d":
                    return _FakeTensor1D(ids)
                return ids

            def encode(self, s, **kw):
                return list(s.encode())

            def decode(self, ids, **kw):
                return bytes(ids).decode()

        row = {"id": "t5x-01", "x": packet("Use a table."), "y": {"action": "draft", "text": "Use a table."}}
        for mode in ("batch_encoding_1d", "batch_encoding_2d", "batch_encoding_tensor", "tensor_1d", "list"):
            tok = _Transformers5xTokenizer(mode)
            ctx = prefix(tok, row["x"])
            self.assertIsInstance(ctx, list)
            self.assertTrue(all(isinstance(i, int) for i in ctx))
            ex = training_example(tok, row, 2048)
            self.assertEqual(ex["input_ids"][: len(ctx)], ctx)
            self.assertEqual(ex["labels"][: len(ctx)], [-100] * len(ctx))

        # Strict Transformers 5.x save_pretrained without safe_serialization parameter
        calls = []

        class _V5Model:
            def save_pretrained(self, save_directory):
                calls.append(("v5", str(save_directory)))

        class _V4Model:
            def save_pretrained(self, save_directory, safe_serialization=True):
                calls.append(("v4", str(save_directory), safe_serialization))

        with TemporaryDirectory() as tmp:
            _save_pretrained_compat(_V5Model(), Path(tmp) / "m5")
            _save_pretrained_compat(_V4Model(), Path(tmp) / "m4")
        self.assertEqual(calls[0][0], "v5")
        self.assertEqual(calls[1][0], "v4")
        self.assertIs(calls[1][2], True)

        # Greedy generation_config sanitization clears Qwen3 default sampling knobs
        class _GenCfg:
            do_sample = True
            temperature = 0.6
            top_p = 0.95
            top_k = 20
            min_p = 0.0

        class _GenModel:
            generation_config = _GenCfg()

        gm = _GenModel()
        _configure_greedy_generation(gm)
        self.assertFalse(gm.generation_config.do_sample)
        self.assertIsNone(gm.generation_config.temperature)
        self.assertIsNone(gm.generation_config.top_p)
        self.assertIsNone(gm.generation_config.top_k)
        self.assertIsNone(gm.generation_config.min_p)

        # TrainingArguments filtering when a future Transformers 5.x removes optional args
        @dataclass
        class _StrictV5TrainingArgs:
            output_dir: str
            per_device_train_batch_size: int = 4
            gradient_accumulation_steps: int = 8
            per_device_eval_batch_size: int = 4
            num_train_epochs: float = 2.0
            learning_rate: float = 1.5e-4
            lr_scheduler_type: str = "cosine"
            warmup_steps: float = 0.0
            weight_decay: float = 0.01
            optim: str = "adamw_torch_fused"
            max_grad_norm: float = 1.0
            bf16: bool = True
            fp16: bool = False
            gradient_checkpointing: bool = False
            eval_strategy: str = "steps"
            eval_steps: int = 10
            save_strategy: str = "steps"
            save_steps: int = 10
            save_total_limit: int = 2
            load_best_model_at_end: bool = True
            metric_for_best_model: str = "eval_loss"
            greater_is_better: bool = False
            logging_steps: int = 10
            dataloader_num_workers: int = 0
            report_to: str = "none"
            push_to_hub: bool = False
            remove_unused_columns: bool = False
            seed: int = 42

        cfg = TrainConfig(student="1.7b", method="rslora")
        profile = select_hardware_profile("NVIDIA L4", 24.0, True, "1.7b", "rslora")
        kw = _build_training_args_kwargs(
            _StrictV5TrainingArgs,
            local_run_dir=Path("/tmp/r"),
            cfg=cfg,
            profile=profile,
            eval_save_step=10,
        )
        # Must instantiate cleanly with zero unexpected keyword argument errors.
        inst = _StrictV5TrainingArgs(**kw)
        self.assertEqual(inst.warmup_steps, 0.04)

    def test_liger_runtime_error_reverts_qwen3_monkeypatch_and_retries_sdpa(self):
        from types import ModuleType
        from unittest.mock import patch
        from train_specialist import _revert_liger_qwen3, _try_apply_liger

        fake_qwen3 = ModuleType("transformers.models.qwen3.modeling_qwen3")

        def _orig_rope(*a, **kw):
            return "orig_rope"

        class _OrigNorm:
            pass

        class _OrigMLP:
            pass

        class _OrigQwen3ForCausalLM:
            def forward(self):
                return "orig_forward"

        fake_qwen3.apply_rotary_pos_emb = _orig_rope
        fake_qwen3.Qwen3RMSNorm = _OrigNorm
        fake_qwen3.Qwen3MLP = _OrigMLP
        fake_qwen3.Qwen3ForCausalLM = _OrigQwen3ForCausalLM

        fake_tr = ModuleType("transformers")
        fake_tr_models = ModuleType("transformers.models")
        fake_tr_qwen3_pkg = ModuleType("transformers.models.qwen3")
        fake_tr_qwen3_pkg.modeling_qwen3 = fake_qwen3

        fake_liger = ModuleType("liger_kernel")
        fake_liger_tr = ModuleType("liger_kernel.transformers")

        def _patched_apply():
            fake_qwen3.apply_rotary_pos_emb = lambda *a, **kw: "liger_rope"
            fake_qwen3.Qwen3RMSNorm = type("LigerRMSNorm", (), {})
            fake_qwen3.Qwen3MLP = type("LigerMLP", (), {})
            fake_qwen3.Qwen3ForCausalLM.forward = lambda self: "liger_forward"

        fake_liger_tr.apply_liger_kernel_to_qwen3 = _patched_apply
        fake_liger.transformers = fake_liger_tr

        fake_mods = {
            "transformers": fake_tr,
            "transformers.models": fake_tr_models,
            "transformers.models.qwen3": fake_tr_qwen3_pkg,
            "transformers.models.qwen3.modeling_qwen3": fake_qwen3,
            "liger_kernel": fake_liger,
            "liger_kernel.transformers": fake_liger_tr,
        }
        with patch.dict(sys.modules, fake_mods):
            status, snapshot = _try_apply_liger(True)
            self.assertTrue(status["applied"])
            self.assertNotEqual(fake_qwen3.apply_rotary_pos_emb, _orig_rope)
            self.assertEqual(fake_qwen3.Qwen3ForCausalLM().forward(), "liger_forward")

            reverted = _revert_liger_qwen3(snapshot)
            self.assertTrue(reverted)
            self.assertIs(fake_qwen3.apply_rotary_pos_emb, _orig_rope)
            self.assertIs(fake_qwen3.Qwen3RMSNorm, _OrigNorm)
            self.assertIs(fake_qwen3.Qwen3MLP, _OrigMLP)
            self.assertEqual(fake_qwen3.Qwen3ForCausalLM().forward(), "orig_forward")

    def test_run_experiment_survives_transformers_5x_batch_encoding_v5_save_and_liger_crash(self):
        from collections import UserDict
        from contextlib import nullcontext
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        from contract import SYSTEM, encode, read_split, sha
        from drive_cache import MODEL_SPECS
        from train_specialist import TrainConfig, run_experiment

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "cached_17b"
            model_dir.mkdir()
            spec = MODEL_SPECS["1.7b"]
            (model_dir / "config.json").write_text(
                encode({
                    "model_type": "qwen3",
                    "architectures": ["Qwen3ForCausalLM"],
                    "num_hidden_layers": spec["num_hidden_layers"],
                    "hidden_size": spec["hidden_size"],
                    "vocab_size": spec["vocab_size"],
                    "tie_word_embeddings": spec["tie_word_embeddings"],
                }),
                encoding="utf-8",
            )
            (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_bytes(b"weights")

            corpus_dir = tmp_path / "data_v3"
            corpus_dir.mkdir()
            mini_rows = read_split("train")[:12]
            raw_v3 = ("".join(encode(r) + "\n" for r in mini_rows)).encode("utf-8")
            (corpus_dir / "train_v3.jsonl").write_bytes(raw_v3)
            (corpus_dir / "DATA_MANIFEST.json").write_text(
                encode({
                    "system_sha256": sha(SYSTEM),
                    "files": {"train_v3.jsonl": {"rows": len(mini_rows), "sha256": sha(raw_v3)}},
                }),
                encoding="utf-8",
            )

            events = {"liger_patched": False, "v5_saves": 0}
            fake_qwen3 = ModuleType("transformers.models.qwen3.modeling_qwen3")

            def _orig_rope(*a, **kw):
                return "orig"

            class _OrigQwen3ForCausalLM:
                def forward(self):
                    return "orig"

            fake_qwen3.apply_rotary_pos_emb = _orig_rope
            fake_qwen3.Qwen3RMSNorm = object
            fake_qwen3.Qwen3MLP = object
            fake_qwen3.Qwen3ForCausalLM = _OrigQwen3ForCausalLM

            class _FakeTensor:
                def __init__(self, data):
                    self.data = data

                def __getitem__(self, slc):
                    _, col = slc
                    return _FakeTensor([row[col] for row in self.data])

                def tolist(self):
                    return self.data

                def backward(self):
                    return None

            class _FakeBatchEncoding(UserDict):
                @property
                def input_ids(self):
                    return self["input_ids"]

            class _FakeModel:
                def __init__(self):
                    self.config = SimpleNamespace(use_cache=False)
                    self.generation_config = SimpleNamespace(
                        do_sample=True, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0
                    )

                def train(self):
                    return self

                def eval(self):
                    return self

                def parameters(self):
                    return [SimpleNamespace(requires_grad=True)]

                def __call__(self, **kwargs):
                    if fake_qwen3.apply_rotary_pos_emb is not _orig_rope:
                        raise AttributeError("simulated transformers 5.x Liger forward incompatibility")
                    return SimpleNamespace(loss=_FakeTensor([[1.0]]))

                def generate(self, input_ids=None, **kwargs):
                    out_tokens = list(encode({"action": "chat", "text": "Got it."}).encode()) + [256]
                    return _FakeTensor([row + out_tokens for row in input_ids.data])

                # Strict Transformers 5.x signature: NO safe_serialization kwarg!
                def save_pretrained(self, save_directory):
                    events["v5_saves"] += 1
                    p = Path(save_directory)
                    p.mkdir(parents=True, exist_ok=True)
                    (p / "adapter_model.safetensors").write_bytes(b"v5weights")
                    (p / "adapter_config.json").write_text("{}", encoding="utf-8")

            class _FakeTokenizer:
                eos_token_id = 256
                pad_token_id = 257

                @classmethod
                def from_pretrained(cls, *a, **kw):
                    return cls()

                def apply_chat_template(self, items, **kw):
                    ids = list(encode(items).encode())
                    return _FakeBatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})

                def encode(self, s, **kw):
                    return list(s.encode())

                def decode(self, ids, **kw):
                    return bytes(ids).decode()

                def save_pretrained(self, path):
                    p = Path(path)
                    p.mkdir(parents=True, exist_ok=True)
                    (p / "tokenizer_config.json").write_text("{}", encoding="utf-8")

            fake_torch = ModuleType("torch")
            fake_torch.bfloat16 = "bf16"
            fake_torch.float16 = "fp16"
            fake_torch.long = "long"
            fake_torch.cuda = SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_name=lambda idx=0: "NVIDIA L4",
                get_device_properties=lambda idx=0: SimpleNamespace(total_memory=int(24 * (1024**3))),
                is_bf16_supported=lambda: True,
                synchronize=lambda: None,
                empty_cache=lambda: None,
                max_memory_allocated=lambda: 4096,
                reset_peak_memory_stats=lambda: None,
            )
            fake_torch.backends = SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                cudnn=SimpleNamespace(allow_tf32=False),
            )
            fake_torch.amp = SimpleNamespace(autocast=lambda *a, **kw: nullcontext())
            fake_torch.inference_mode = lambda: nullcontext()
            fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
            fake_torch.optim = SimpleNamespace(
                AdamW=lambda params, lr=1e-4: SimpleNamespace(
                    zero_grad=lambda set_to_none=True: None, step=lambda: None
                )
            )

            class _FakeTrainer:
                def __init__(self, model, args, train_dataset, eval_dataset, data_collator, callbacks):
                    self.model = model
                    self.state = SimpleNamespace(best_model_checkpoint="ckpt-1", best_metric=0.2)

                def train(self, resume_from_checkpoint=None):
                    return SimpleNamespace(training_loss=0.3, global_step=2, metrics={"train_loss": 0.3})

            fake_tr = ModuleType("transformers")
            fake_tr.__version__ = "5.24.1"
            fake_tr.AutoTokenizer = _FakeTokenizer
            fake_tr.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel())
            fake_tr.Trainer = _FakeTrainer
            fake_tr.TrainerCallback = object
            fake_tr.TrainingArguments = lambda **kw: SimpleNamespace(**kw)
            fake_tr.set_seed = lambda seed: None

            fake_peft = ModuleType("peft")
            fake_peft.LoraConfig = lambda **kw: SimpleNamespace(**kw)
            fake_peft.get_peft_model = lambda model, cfg: model
            fake_peft.PeftModel = SimpleNamespace(from_pretrained=lambda model, path, is_trainable=False: model)

            fake_liger = ModuleType("liger_kernel")
            fake_liger_tr = ModuleType("liger_kernel.transformers")

            def _apply_bad_liger():
                events["liger_patched"] = True
                fake_qwen3.apply_rotary_pos_emb = lambda *a, **kw: "broken_liger"

            fake_liger_tr.apply_liger_kernel_to_qwen3 = _apply_bad_liger
            fake_liger.transformers = fake_liger_tr

            fake_tr_models = ModuleType("transformers.models")
            fake_tr_qwen3_pkg = ModuleType("transformers.models.qwen3")
            fake_tr_qwen3_pkg.modeling_qwen3 = fake_qwen3

            cfg = TrainConfig(
                student="1.7b",
                method="rslora",
                precision="auto",
                max_length=4096,
                corpus_dir=corpus_dir,
                local_work_dir=tmp_path / "work",
                drive_dir=tmp_path / "drive",
                search_roots=[tmp_path],
                eval_dev_limit=8,
            )

            with patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "transformers": fake_tr,
                    "transformers.models": fake_tr_models,
                    "transformers.models.qwen3": fake_tr_qwen3_pkg,
                    "transformers.models.qwen3.modeling_qwen3": fake_qwen3,
                    "peft": fake_peft,
                    "liger_kernel": fake_liger,
                    "liger_kernel.transformers": fake_liger_tr,
                },
            ):
                report = run_experiment(cfg)

            self.assertTrue(events["liger_patched"])
            self.assertIs(fake_qwen3.apply_rotary_pos_emb, _orig_rope)
            self.assertFalse(report["liger"]["applied"])
            self.assertIn("reverted_after_runtime_error", report["liger"]["reason"])
            self.assertEqual(events["v5_saves"], 1)
            self.assertTrue(report["reload_parity"]["passed"])
            self.assertEqual(report["dev_metrics"]["n"], 8)


if __name__ == "__main__":
    unittest.main()
