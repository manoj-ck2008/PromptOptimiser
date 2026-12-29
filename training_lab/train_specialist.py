"""Shared resumable training, hardware profiling, and benchmarking engine for PromptOptimiser."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from artifacts_audit import _is_complete_checkpoint, inspect_drive_run
from contract import (
    ROOT,
    SYSTEM,
    collate,
    encode,
    parse,
    prefix,
    pretty,
    read_split,
    require,
    sha,
    training_example,
)
from drive_cache import MODEL_SPECS, discover_cached_model, resolve_model_source, validate_model_dir
from experiment import assert_reload_parity
from metrics import choose, paired, percentile, scores
from verifier import run_corruption_gate, score_semantic_suite, verify_semantic

TEMP_SUFFIXES = (".part", ".tmp")
REQUIRED_CKPT_STATE = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
REQUIRED_CKPT_WEIGHTS = (
    "adapter_model.safetensors",
    "model.safetensors",
    "model.safetensors.index.json",
)
VALID_STUDENTS = ("1.7b", "0.6b")
VALID_METHODS = ("rslora", "full")
VALID_PRECISIONS = ("auto", "bf16", "nf4")


@dataclass
class TrainConfig:
    """Configuration for a resumable PromptOptimiser specialist training run."""

    student: str = "1.7b"
    method: str = "rslora"
    precision: str = "auto"
    seed: int = 42
    epochs: float = 2.0
    lr: float | None = None
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    neftune_noise_alpha: float | None = 5.0
    max_length: int = 1536
    corpus_dir: Path | None = None
    local_work_dir: Path = Path("/content/work")
    drive_dir: Path | None = None
    search_roots: list[Path] = field(default_factory=list)
    resume: bool = True
    run_throughput_calibration: bool = True
    eval_dev_limit: int = 512
    enable_gkd: bool = False
    gkd_teacher: str = "teacher_8b"
    gkd_explicit_template_align: bool = False
    enable_grpo: bool = False
    enable_qat: bool = False
    allow_sealed_test: bool = False
    run_tag: str = ""
    pre_resolved_source: dict[str, Any] | None = None


def build_run_name(cfg: TrainConfig, precision: str) -> str:
    """Build collision-resistant run directory name encoding corpus, epochs, seed, and optional tag."""
    corpus_tag = "v3" if cfg.corpus_dir is not None else "v21"
    base = f"{cfg.student}-{precision}-{cfg.method}-{corpus_tag}-e{cfg.epochs:g}-s{cfg.seed}"
    return f"{base}-{cfg.run_tag}" if cfg.run_tag else base


def build_run_fingerprint(cfg: TrainConfig, precision: str, corpus_sha256: str) -> dict[str, Any]:
    """Build deterministic config fingerprint stored in run_config.json to guard against resume drift."""
    return {
        "student": cfg.student,
        "method": cfg.method,
        "precision": precision,
        "seed": int(cfg.seed),
        "epochs": float(cfg.epochs),
        "lr": resolve_learning_rate(cfg),
        "corpus_sha256": corpus_sha256,
    }


def resolve_learning_rate(cfg: TrainConfig) -> float:
    """Return configured learning rate or method-specific default."""
    if cfg.method not in VALID_METHODS:
        raise ValueError(f"unsupported method {cfg.method!r}; expected one of {VALID_METHODS}")
    if cfg.lr is not None:
        if not math.isfinite(cfg.lr) or cfg.lr <= 0:
            raise ValueError(f"learning rate must be positive and finite, got {cfg.lr!r}")
        return float(cfg.lr)
    return 1.5e-4 if cfg.method == "rslora" else 3e-5


def validate_train_config(cfg: TrainConfig) -> None:
    """Validate static TrainConfig invariants before touching GPU or datasets."""
    if cfg.student not in VALID_STUDENTS:
        raise ValueError(f"unsupported student {cfg.student!r}; expected one of {VALID_STUDENTS}")
    if cfg.method not in VALID_METHODS:
        raise ValueError(f"unsupported method {cfg.method!r}; expected one of {VALID_METHODS}")
    if cfg.precision not in VALID_PRECISIONS:
        raise ValueError(f"unsupported precision {cfg.precision!r}; expected one of {VALID_PRECISIONS}")
    if not math.isfinite(cfg.epochs) or cfg.epochs <= 0:
        raise ValueError(f"epochs must be positive and finite, got {cfg.epochs!r}")
    if cfg.max_length <= 0:
        raise ValueError(f"max_length must be positive, got {cfg.max_length!r}")
    if cfg.eval_dev_limit < 0:
        raise ValueError(f"eval_dev_limit must be non-negative, got {cfg.eval_dev_limit!r}")
    if cfg.run_tag:
        if (
            cfg.run_tag != cfg.run_tag.strip()
            or "/" in cfg.run_tag
            or "\\" in cfg.run_tag
            or ".." in cfg.run_tag
            or ":" in cfg.run_tag
        ):
            raise ValueError(f"unsafe run_tag: {cfg.run_tag!r}")
    resolve_learning_rate(cfg)


def select_hardware_profile(
    gpu_name: str,
    vram_gib: float,
    bf16_supported: bool,
    student: str,
    method: str,
    requested_precision: str = "auto",
) -> dict:
    """Select GPU-specific batching, precision, optimizer, and kernel settings targeting effective batch 32."""
    if student not in VALID_STUDENTS:
        raise ValueError(f"unsupported student {student!r}; expected one of {VALID_STUDENTS}")
    if method not in VALID_METHODS:
        raise ValueError(f"unsupported method {method!r}; expected one of {VALID_METHODS}")
    if requested_precision not in ("auto", "bf16", "nf4", "fp16"):
        raise ValueError(f"unsupported requested_precision {requested_precision!r}")
    if not math.isfinite(vram_gib) or vram_gib <= 0:
        raise ValueError(f"vram_gib must be positive, got {vram_gib!r}")

    if method == "full" and requested_precision == "nf4":
        raise ValueError("full-parameter fine-tuning does not support nf4 precision")

    if student == "1.7b" and method == "full" and (not bf16_supported or vram_gib < 20.0):
        raise ValueError(
            "1.7b full-parameter fine-tuning requires a >=20 GiB bf16 GPU such as L4 or A100"
        )

    if not bf16_supported:
        if requested_precision == "bf16":
            raise ValueError(f"bf16 precision requested on GPU {gpu_name!r} without bf16 support")
        amp_dtype = "float16"
        use_liger = False
        gradient_checkpointing = True
        optimizer = "paged_adamw_8bit"
        if student == "1.7b":
            precision = "fp16" if requested_precision == "fp16" else "nf4"
            microbatch = 2
            grad_accum = 16
            eval_batch_size = 16
        elif method == "rslora":
            precision = "fp16" if requested_precision == "fp16" else "nf4"
            microbatch = 4
            grad_accum = 8
            eval_batch_size = 32
        else:
            if vram_gib < 14.0:
                raise ValueError(
                    f"0.6b full-parameter fp16 fine-tuning requires >=14 GiB VRAM, got {vram_gib:.1f}"
                )
            precision = "fp16"
            microbatch = 2
            grad_accum = 16
            eval_batch_size = 32
    elif vram_gib >= 36.0:
        amp_dtype = "bfloat16"
        precision = "nf4" if requested_precision == "nf4" else "bf16"
        microbatch = 16 if (student == "0.6b" or vram_gib >= 70.0) else 8
        grad_accum = max(1, 32 // microbatch)
        eval_batch_size = 64
        gradient_checkpointing = method == "full" and vram_gib < 70.0 and student == "1.7b"
        optimizer = "adamw_torch_fused"
        use_liger = True
    elif vram_gib >= 20.0:
        amp_dtype = "bfloat16"
        precision = "nf4" if requested_precision == "nf4" else "bf16"
        eval_batch_size = 32
        use_liger = True
        if student == "1.7b" and method == "rslora":
            microbatch = 4
            grad_accum = 8
            gradient_checkpointing = False
            optimizer = "adamw_torch_fused"
        elif student == "1.7b" and method == "full":
            microbatch = 4
            grad_accum = 8
            gradient_checkpointing = True
            optimizer = "paged_adamw_8bit"
        else:
            microbatch = 8
            grad_accum = 4
            gradient_checkpointing = False
            optimizer = "adamw_torch_fused"
    else:
        amp_dtype = "bfloat16"
        precision = "nf4" if (method == "rslora" and requested_precision in ("auto", "nf4")) else "bf16"
        microbatch = 4 if student == "0.6b" else 2
        grad_accum = max(1, 32 // microbatch)
        eval_batch_size = 32 if student == "0.6b" else 16
        gradient_checkpointing = True
        optimizer = "paged_adamw_8bit"
        use_liger = False

    train_eval_batch_size = min(microbatch, 8) if (bf16_supported and vram_gib >= 36.0) else min(microbatch, 4)

    return {
        "gpu_name": gpu_name,
        "vram_gib": float(vram_gib),
        "precision": precision,
        "amp_dtype": amp_dtype,
        "microbatch": microbatch,
        "grad_accum": grad_accum,
        "effective_batch": microbatch * grad_accum,
        "train_eval_batch_size": train_eval_batch_size,
        "eval_batch_size": eval_batch_size,
        "gradient_checkpointing": gradient_checkpointing,
        "optimizer": optimizer,
        "use_liger": use_liger,
        "group_by_length": True,
        "tf32": bool(bf16_supported),
    }


def estimate_wall_time(
    total_tokens: int,
    measured_tok_per_sec: float,
    epochs: float = 1.0,
) -> dict:
    """Estimate wall-clock training duration strictly from measured token throughput."""
    if not isinstance(total_tokens, int) or isinstance(total_tokens, bool) or total_tokens <= 0:
        raise ValueError(f"total_tokens must be a positive integer, got {total_tokens!r}")
    if not math.isfinite(measured_tok_per_sec) or measured_tok_per_sec <= 0:
        raise ValueError(
            f"measured_tok_per_sec must be positive and finite, got {measured_tok_per_sec!r}"
        )
    if not math.isfinite(epochs) or epochs <= 0:
        raise ValueError(f"epochs must be positive and finite, got {epochs!r}")

    raw_processed = float(total_tokens) * float(epochs)
    processed_tokens: int | float = (
        int(round(raw_processed)) if raw_processed.is_integer() else raw_processed
    )
    seconds = raw_processed / float(measured_tok_per_sec)
    return {
        "total_tokens": total_tokens,
        "epochs": float(epochs),
        "processed_tokens": processed_tokens,
        "measured_tok_per_sec": float(measured_tok_per_sec),
        "seconds": seconds,
        "minutes": seconds / 60.0,
        "hours": seconds / 3600.0,
    }


def check_gkd_template_alignment(
    student_key: str,
    teacher_key: str,
    explicit_align: bool = False,
) -> dict:
    """Verify student and teacher chat templates match before token-level GKD distillation."""
    if student_key not in MODEL_SPECS:
        raise ValueError(f"unknown student spec {student_key!r}")
    if teacher_key not in MODEL_SPECS:
        raise ValueError(f"unknown teacher spec {teacher_key!r}")

    student_sha = MODEL_SPECS[student_key]["chat_template_sha256_prefix"]
    teacher_sha = MODEL_SPECS[teacher_key]["chat_template_sha256_prefix"]

    if student_sha == teacher_sha:
        return {
            "aligned": True,
            "mode": "identical_template",
            "student_sha": student_sha,
            "teacher_sha": teacher_sha,
        }
    if not explicit_align:
        raise ValueError(
            f"chat template mismatch between {student_key} ({student_sha}) and {teacher_key} ({teacher_sha}); "
            "pass explicit_align=True only with explicit prefix alignment"
        )
    return {
        "aligned": True,
        "mode": "explicit_prefix_alignment",
        "student_sha": student_sha,
        "teacher_sha": teacher_sha,
    }


def check_grpo_gate(rows: list[dict], nli_scorer=None) -> dict:
    """Block GRPO unless the adversarial corruption gate passes 100% of attacks."""
    gate = run_corruption_gate(rows, nli_scorer=nli_scorer)
    if not gate["passed"]:
        raise ValueError(f"GRPO blocked: corruption gate failed: {encode(gate)}")
    return gate


def _is_temp_name(name: str) -> bool:
    return name.endswith(TEMP_SUFFIXES)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file_atomic(src_file: Path, dst_file: Path) -> tuple[bool, str, int]:
    """Atomically copy src_file to dst_file, skipping if dst already matches size and SHA-256."""
    src_sha = _sha256_file(src_file)
    file_bytes = src_file.stat().st_size

    try:
        if (
            not dst_file.is_symlink()
            and dst_file.is_file()
            and dst_file.stat().st_size == file_bytes
            and _sha256_file(dst_file) == src_sha
        ):
            return False, src_sha, file_bytes
    except OSError:
        pass

    dst_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = dst_file.parent / f".{dst_file.name}.{os.getpid()}.tmp"
    try:
        shutil.copy2(src_file, tmp_file)
        if _sha256_file(tmp_file) != src_sha:
            raise RuntimeError(f"SHA-256 verification failed while staging {dst_file.name}")
        tmp_file.replace(dst_file)
    finally:
        if tmp_file.exists():
            tmp_file.unlink()

    return True, src_sha, file_bytes


def find_latest_complete_checkpoint(run_dir: Path) -> Path | None:
    """Return the highest-step complete checkpoint-* directory in run_dir, or None."""
    root = Path(run_dir)
    if not root.exists() or not root.is_dir() or root.is_symlink():
        return None

    complete: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        if _is_temp_name(entry.name) or not entry.name.startswith("checkpoint-"):
            continue
        suffix = entry.name.split("-", 1)[1]
        if not (suffix.isascii() and suffix.isdigit()):
            continue
        if _is_complete_checkpoint(entry):
            complete.append((int(suffix), entry))

    if not complete:
        return None
    complete.sort(key=lambda pair: pair[0])
    return complete[-1][1]


def sync_dir_atomic(src_dir: Path, dst_dir: Path) -> dict:
    """Copy non-symlink regular files atomically (.tmp -> replace), skipping unchanged files."""
    src_root = Path(src_dir)
    dst_root = Path(dst_dir)
    if not src_root.exists() or not src_root.is_dir() or src_root.is_symlink():
        raise ValueError(f"source directory does not exist or is invalid: {src_root}")

    dst_root.mkdir(parents=True, exist_ok=True)
    sha256_manifest: dict[str, str] = {}
    copied_files = 0
    skipped_files = 0
    copied_bytes = 0
    total_bytes = 0

    for current, dirnames, filenames in os.walk(src_root, followlinks=False):
        current_path = Path(current)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not _is_temp_name(d) and not (current_path / d).is_symlink()
        )
        for fname in sorted(filenames):
            if _is_temp_name(fname):
                continue
            src_file = current_path / fname
            if src_file.is_symlink() or not src_file.is_file():
                continue

            rel = src_file.relative_to(src_root).as_posix()
            dst_file = dst_root / rel
            copied, src_sha, file_bytes = _copy_file_atomic(src_file, dst_file)
            sha256_manifest[rel] = src_sha
            total_bytes += file_bytes
            if copied:
                copied_files += 1
                copied_bytes += file_bytes
            else:
                skipped_files += 1

    return {
        "copied_files": copied_files,
        "skipped_files": skipped_files,
        "copied_bytes": copied_bytes,
        "total_bytes": total_bytes,
        "sha256_manifest": sha256_manifest,
    }


def _sync_latest_checkpoint_to_drive(
    local_run_dir: Path,
    drive_run_dir: Path,
    *,
    step: int | None = None,
    best_model_checkpoint: str | None = None,
    save_total_limit: int = 2,
) -> dict[str, Any]:
    """Atomically sync the newly saved local checkpoint to Drive and prune old Drive checkpoints."""
    ckpt_dir: Path | None = None
    if isinstance(step, int) and step > 0:
        candidate = Path(local_run_dir) / f"checkpoint-{step}"
        if _is_complete_checkpoint(candidate):
            ckpt_dir = candidate
    if ckpt_dir is None:
        ckpt_dir = find_latest_complete_checkpoint(local_run_dir)
    if ckpt_dir is None:
        return {"synced_checkpoint": None, "sync_report": None, "pruned": []}

    drive_root = Path(drive_run_dir)
    drive_root.mkdir(parents=True, exist_ok=True)
    sync_report = sync_dir_atomic(ckpt_dir, drive_root / ckpt_dir.name)

    drive_ckpts: list[tuple[int, Path]] = []
    for entry in drive_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        if _is_temp_name(entry.name) or not entry.name.startswith("checkpoint-"):
            continue
        suffix = entry.name.split("-", 1)[1]
        if suffix.isascii() and suffix.isdigit():
            drive_ckpts.append((int(suffix), entry))
    drive_ckpts.sort(key=lambda pair: pair[0])

    keep_names: set[str] = {ckpt_dir.name}
    if best_model_checkpoint:
        best_name = Path(str(best_model_checkpoint)).name
        if any(entry.name == best_name for _, entry in drive_ckpts):
            keep_names.add(best_name)

    limit = max(1, int(save_total_limit))
    for _, entry in reversed(drive_ckpts):
        if len(keep_names) >= limit:
            break
        keep_names.add(entry.name)

    pruned: list[str] = []
    for _, entry in drive_ckpts:
        if entry.name not in keep_names:
            shutil.rmtree(entry)
            pruned.append(entry.name)

    return {
        "synced_checkpoint": ckpt_dir.name,
        "sync_report": sync_report,
        "pruned": pruned,
    }


def _make_drive_checkpoint_sync_callback(
    trainer_callback_cls,
    local_run_dir: Path,
    drive_run_dir: Path,
    save_total_limit: int = 2,
):
    """Build a TrainerCallback subclass that syncs and prunes Drive checkpoints on every save."""

    class _DriveCheckpointSyncCallback(trainer_callback_cls):
        def __init__(self) -> None:
            self.sync_events: list[dict[str, Any]] = []

        def on_save(self, args, state, control, **kwargs):
            event = _sync_latest_checkpoint_to_drive(
                local_run_dir,
                drive_run_dir,
                step=getattr(state, "global_step", None),
                best_model_checkpoint=getattr(state, "best_model_checkpoint", None),
                save_total_limit=save_total_limit,
            )
            self.sync_events.append(event)
            return control

    return _DriveCheckpointSyncCallback()


def _verify_resume_fingerprint(
    run_dir: Path,
    expected_fingerprint: dict[str, Any],
    label: str,
) -> None:
    """Verify existing run_config.json fingerprint matches before resuming."""
    cfg_path = Path(run_dir) / "run_config.json"
    if not cfg_path.is_file() or cfg_path.is_symlink():
        return
    try:
        existing = parse(cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"config mismatch on resume: unreadable {label} run_config.json: {exc}") from exc
    if not isinstance(existing, dict) or existing.get("run_fingerprint") != expected_fingerprint:
        raise ValueError(
            f"config mismatch on resume in {label} ({run_dir}): "
            f"existing={existing.get('run_fingerprint') if isinstance(existing, dict) else None!r} "
            f"!= current={expected_fingerprint!r}"
        )


def _save_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_bytes(pretty(obj).encode("utf-8"))
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _load_train_rows(cfg: TrainConfig) -> tuple[list[dict], dict]:
    if cfg.corpus_dir is None:
        rows = read_split("train", ROOT / "data")
        train_sha = sha((ROOT / "data" / "train.jsonl").read_bytes())
        return rows, {"corpus": "v2.1", "rows": len(rows), "sha256": train_sha}

    corpus_path = Path(cfg.corpus_dir)
    manifest_path = corpus_path / "DATA_MANIFEST.json"
    train_path = corpus_path / "train_v3.jsonl"
    require(manifest_path.is_file(), f"missing corpus manifest: {manifest_path}")
    require(train_path.is_file(), f"missing v3 training file: {train_path}")

    manifest = parse(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("system_sha256") == sha(SYSTEM), "v3 corpus system prompt drift")
    file_info = manifest.get("files", {}).get("train_v3.jsonl")
    require(isinstance(file_info, dict), "DATA_MANIFEST.json missing files.train_v3.jsonl")

    raw = train_path.read_bytes()
    require(sha(raw) == file_info["sha256"], "train_v3.jsonl digest mismatch")
    rows = [parse(line) for line in raw.splitlines() if line.strip()]
    require(len(rows) == file_info["rows"], "train_v3.jsonl row count mismatch")
    return rows, {
        "corpus": "v3",
        "corpus_dir": str(corpus_path),
        "rows": len(rows),
        "sha256": file_info["sha256"],
    }


def _read_eval_split(split: str, *, allow_sealed_test: bool, data_root: Path = ROOT / "data") -> list[dict]:
    if split == "test" and not allow_sealed_test:
        raise ValueError("sealed test split requires allow_sealed_test=True")
    return read_split(split, data_root)


def _inspect_run8_if_present(drive_dir: Path | None) -> dict | None:
    if drive_dir is None:
        return None
    drive_path = Path(drive_dir)
    if drive_path.name == "small-nf4-full-s42-b2":
        return inspect_drive_run(drive_path)
    candidate = drive_path / "small-nf4-full-s42-b2"
    if candidate.exists():
        return inspect_drive_run(candidate)
    return None


def _resolve_drive_run_dir(drive_dir: Path | None, run_name: str) -> Path | None:
    if drive_dir is None:
        return None
    drive_path = Path(drive_dir)
    if drive_path.name == "small-nf4-full-s42-b2":
        return drive_path.parent / run_name
    if drive_path.name == run_name:
        return drive_path
    return drive_path / run_name


def _resolve_tokenizer_and_weights_source(model_source: dict) -> str:
    if model_source["source"] == "drive_cache" and model_source["local_path"]:
        return model_source["local_path"]
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_source["repo"],
        revision=model_source["revision"],
        token=False,
    )


def _snapshot_qwen3_module() -> dict[str, Any]:
    """Capture original Qwen3 modeling attributes before Liger monkey-patching."""
    try:
        from transformers.models.qwen3 import modeling_qwen3
    except Exception:
        return {}
    snap: dict[str, Any] = {"module": modeling_qwen3, "attrs": {}, "cls_forward": None}
    for name in ("apply_rotary_pos_emb", "Qwen3RMSNorm", "Qwen3MLP"):
        if hasattr(modeling_qwen3, name):
            snap["attrs"][name] = getattr(modeling_qwen3, name)
    qwen3_lm = getattr(modeling_qwen3, "Qwen3ForCausalLM", None)
    if qwen3_lm is not None and hasattr(qwen3_lm, "forward"):
        snap["cls_forward"] = (qwen3_lm, qwen3_lm.forward)
    return snap


def _revert_liger_qwen3(snapshot: dict[str, Any] | None) -> bool:
    """Restore original Qwen3 modeling attributes if Liger fails at runtime."""
    if not snapshot or "module" not in snapshot:
        return False
    mod = snapshot["module"]
    for name, orig in snapshot.get("attrs", {}).items():
        setattr(mod, name, orig)
    cls_fwd = snapshot.get("cls_forward")
    if cls_fwd is not None:
        cls_obj, orig_fwd = cls_fwd
        cls_obj.forward = orig_fwd
    return True


def _try_apply_liger(use_liger: bool) -> tuple[dict, dict[str, Any]]:
    if not use_liger:
        return {"requested": False, "applied": False, "reason": "disabled_for_hardware"}, {}
    snapshot = _snapshot_qwen3_module()
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3

        apply_liger_kernel_to_qwen3()
        return {"requested": True, "applied": True, "reason": "ok"}, snapshot
    except Exception as exc:
        _revert_liger_qwen3(snapshot)
        return {"requested": True, "applied": False, "reason": f"fallback_sdpa: {exc}"}, {}


def _save_pretrained_compat(model, target_dir: Path) -> None:
    """Save weights cleanly across Transformers v4 (safe_serialization) and v5 (removed)."""
    try:
        params = inspect.signature(model.save_pretrained).parameters
    except (TypeError, ValueError):
        params = {}
    if "safe_serialization" in params:
        model.save_pretrained(target_dir, safe_serialization=True)
    else:
        model.save_pretrained(target_dir)


def _configure_greedy_generation(model) -> None:
    """Clear conflicting default sampling fields (e.g., Qwen3 generation_config) for greedy decode."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return
    if hasattr(gen_cfg, "do_sample"):
        gen_cfg.do_sample = False
    for attr in ("temperature", "top_p", "top_k", "min_p"):
        if hasattr(gen_cfg, attr):
            setattr(gen_cfg, attr, None)


def _build_quantization_config(precision: str, amp_dtype: str):
    if precision != "nf4":
        return None
    import torch
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def _parse_version_tuple(version_str: str | None) -> tuple[int, int] | None:
    if not isinstance(version_str, str) or not version_str.strip():
        return None
    parts = version_str.strip().split(".")
    if len(parts) < 2:
        return None
    digits = []
    for part in parts[:2]:
        prefix_num = ""
        for ch in part:
            if ch.isdigit():
                prefix_num += ch
            else:
                break
        if not prefix_num:
            return None
        digits.append(int(prefix_num))
    return (digits[0], digits[1])


def _dtype_kwarg(
    from_pretrained_fn,
    dtype,
    transformers_version: str | None = None,
) -> dict[str, Any]:
    """Return {'dtype': dtype} on Transformers >=4.56 / 5.x or {'torch_dtype': dtype} on older builds."""
    try:
        params = inspect.signature(from_pretrained_fn).parameters
    except (TypeError, ValueError):
        params = {}

    if "dtype" in params:
        return {"dtype": dtype}
    if "torch_dtype" in params and transformers_version is None:
        return {"torch_dtype": dtype}

    version_str = transformers_version
    if version_str is None:
        transformers_mod = sys.modules.get("transformers")
        version_str = getattr(transformers_mod, "__version__", None)
    ver = _parse_version_tuple(version_str)
    if ver is not None:
        return {"dtype": dtype} if ver >= (4, 56) else {"torch_dtype": dtype}
    if "torch_dtype" in params:
        return {"torch_dtype": dtype}
    return {"dtype": dtype}


def _build_training_args_kwargs(
    training_args_cls,
    *,
    local_run_dir: Path,
    cfg: TrainConfig,
    profile: dict,
    eval_save_step: int,
    warmup_fraction: float = 0.04,
) -> dict[str, Any]:
    """Build TrainingArguments kwargs compatible with both Transformers 4.57 (warmup_ratio) and 5.x (warmup_steps)."""
    if is_dataclass(training_args_cls):
        accepted = {f.name for f in fields(training_args_cls)}
        has_var_kw = False
    else:
        try:
            sig = inspect.signature(training_args_cls)
        except (TypeError, ValueError):
            sig = None
        accepted = set(sig.parameters.keys()) if sig is not None else set()
        has_var_kw = bool(
            sig is not None
            and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )

    tr_kwargs: dict[str, Any] = {
        "output_dir": str(local_run_dir),
        "per_device_train_batch_size": profile["microbatch"],
        "gradient_accumulation_steps": profile["grad_accum"],
        "per_device_eval_batch_size": profile["train_eval_batch_size"],
        "num_train_epochs": cfg.epochs,
        "learning_rate": resolve_learning_rate(cfg),
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "optim": profile["optimizer"],
        "max_grad_norm": 1.0,
        "bf16": profile["amp_dtype"] == "bfloat16",
        "fp16": profile["amp_dtype"] == "float16",
        "tf32": profile["tf32"],
        "gradient_checkpointing": profile["gradient_checkpointing"],
        "group_by_length": profile["group_by_length"],
        "eval_strategy": "steps",
        "eval_steps": eval_save_step,
        "save_strategy": "steps",
        "save_steps": eval_save_step,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "prediction_loss_only": True,
        "logging_steps": min(10, eval_save_step),
        "logging_nan_inf_filter": False,
        "dataloader_num_workers": 0,
        "report_to": "none",
        "push_to_hub": False,
        "save_safetensors": True,
        "remove_unused_columns": False,
        "seed": cfg.seed,
        "data_seed": cfg.seed,
    }
    if "warmup_ratio" in accepted:
        tr_kwargs["warmup_ratio"] = warmup_fraction
    elif "warmup_steps" in accepted or has_var_kw:
        tr_kwargs["warmup_steps"] = warmup_fraction
    else:
        tr_kwargs["warmup_steps"] = warmup_fraction

    if profile["gradient_checkpointing"]:
        tr_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if cfg.neftune_noise_alpha is not None:
        tr_kwargs["neftune_noise_alpha"] = cfg.neftune_noise_alpha

    if accepted and not has_var_kw:
        if "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
            tr_kwargs["evaluation_strategy"] = tr_kwargs.pop("eval_strategy")
        optional_keys = (
            "save_safetensors",
            "logging_nan_inf_filter",
            "prediction_loss_only",
            "neftune_noise_alpha",
            "tf32",
            "gradient_checkpointing_kwargs",
            "group_by_length",
            "data_seed",
        )
        for opt_key in optional_keys:
            if opt_key in tr_kwargs and opt_key not in accepted:
                tr_kwargs.pop(opt_key)
    return tr_kwargs


def _load_trainable_model(
    model_path: str,
    cfg: TrainConfig,
    profile: dict,
):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if profile["amp_dtype"] == "bfloat16" else torch.float16
    quant = _build_quantization_config(profile["precision"], profile["amp_dtype"])
    dtype_kw = _dtype_kwarg(AutoModelForCausalLM.from_pretrained, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant,
        device_map={"": 0},
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="sdpa",
        **dtype_kw,
    )
    model.config.use_cache = False

    if quant is not None:
        from peft import prepare_model_for_kbit_training

        prep_kwargs: dict[str, Any] = {
            "use_gradient_checkpointing": profile["gradient_checkpointing"]
        }
        try:
            prep_params = inspect.signature(prepare_model_for_kbit_training).parameters
        except (TypeError, ValueError):
            prep_params = {}
        if profile["gradient_checkpointing"] and "gradient_checkpointing_kwargs" in prep_params:
            prep_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        model = prepare_model_for_kbit_training(model, **prep_kwargs)
    elif profile["gradient_checkpointing"]:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if cfg.method == "rslora" and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if cfg.method == "rslora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            use_rslora=True,
            bias="none",
            target_modules="all-linear",
        )
        model = get_peft_model(model, lora_cfg)
    return model, dtype, quant


def _load_canonical_eval_model(
    model_path: str,
    dtype,
    quant,
    artifact_dir: Path,
    method: str,
):
    from transformers import AutoModelForCausalLM

    base_or_full = str(artifact_dir) if method == "full" else model_path
    dtype_kw = _dtype_kwarg(AutoModelForCausalLM.from_pretrained, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        base_or_full,
        quantization_config=quant,
        device_map={"": 0},
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="sdpa",
        **dtype_kw,
    )
    if method == "rslora":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(artifact_dir), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    _configure_greedy_generation(model)
    return model


def _generate_predictions(model, tok, rows: list[dict], batch_size: int, target: Path | None = None) -> list[dict]:
    import torch

    model.eval()
    model.config.use_cache = True
    _configure_greedy_generation(model)
    results: list[dict] = []
    if tok.pad_token_id is None:
        raise ValueError("tokenizer missing pad_token_id")

    handle = None
    tmp = None
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
        handle = tmp.open("w", encoding="utf-8", newline="\n")

    try:
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                seqs = [prefix(tok, r["x"]) for r in batch]
                width = max(len(s) for s in seqs)
                ids = torch.tensor(
                    [[tok.pad_token_id] * (width - len(s)) + s for s in seqs],
                    device="cuda",
                )
                mask = torch.tensor(
                    [[0] * (width - len(s)) + [1] * len(s) for s in seqs],
                    device="cuda",
                )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                tokens = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                torch.cuda.synchronize()
                ms = round(1000.0 * (time.perf_counter() - t0), 3)
                generated = tokens[:, width:].tolist()
                for row, seq, output in zip(batch, seqs, generated):
                    end = output.index(tok.eos_token_id) if tok.eos_token_id in output else len(output)
                    raw = tok.decode(
                        output[:end],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    item = {
                        "id": row["id"],
                        "raw": raw,
                        "ms": ms,
                        "concurrent_rows": len(batch),
                        "input_tokens": len(seq),
                        "output_tokens": end,
                        "hit_cap": end == 256,
                    }
                    results.append(item)
                    if handle is not None:
                        handle.write(encode(item) + "\n")
        if handle is not None:
            handle.flush()
            handle.close()
            handle = None
            assert tmp is not None and target is not None
            tmp.replace(target)
    finally:
        if handle is not None:
            handle.close()
        if tmp is not None and tmp.exists():
            tmp.unlink()

    return results


def _run_throughput_microbenchmark(
    model_path: str,
    cfg: TrainConfig,
    profile: dict,
    train_examples: list[dict],
    pad_token_id: int,
    total_train_tokens: int,
    max_duration_s: float = 120.0,
    max_steps: int = 8,
    verify_generate: bool = False,
    eos_token_id: int | None = None,
) -> tuple[dict, dict]:
    """Run a bounded live forward+backward micro-benchmark on disposable weights."""
    import torch

    bench_model, _, _ = _load_trainable_model(model_path, cfg, profile)
    bench_model.train()
    trainable_params = [p for p in bench_model.parameters() if p.requires_grad]
    lr = resolve_learning_rate(cfg)

    optimizer = None
    if profile["optimizer"] == "paged_adamw_8bit":
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr)
        except Exception:
            optimizer = None
    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    amp_dtype = torch.bfloat16 if profile["amp_dtype"] == "bfloat16" else torch.float16

    def _autocast_ctx():
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    sample_count = min(len(train_examples), profile["microbatch"] * (max_steps + 1))
    sample_batches = [
        train_examples[i : i + profile["microbatch"]]
        for i in range(0, sample_count, profile["microbatch"])
    ]
    if not sample_batches:
        raise ValueError("train_examples is empty; cannot run throughput microbenchmark")

    warmup_batch = sample_batches[0]
    measured_batches = sample_batches[1:] if len(sample_batches) > 1 else [sample_batches[0]]

    measured_tokens = 0
    steps_run = 0
    batch_tensors = None
    outputs = None
    loss = None
    gen_ids = None
    gen_mask = None
    optimizer_name = type(optimizer).__name__
    try:
        # 1 unmeasured warmup step so Triton/Liger JIT compilation does not skew tok/sec.
        batch_tensors = {
            k: torch.tensor(v, dtype=torch.long, device="cuda")
            for k, v in collate(warmup_batch, pad_token_id).items()
        }
        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx():
            outputs = bench_model(**batch_tensors)
            loss = outputs.loss
        loss.backward()
        optimizer.step()
        batch_tensors = None
        outputs = None
        loss = None
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for batch_items in measured_batches:
            if steps_run > 0 and (time.perf_counter() - t0) >= max_duration_s:
                break
            batch_tensors = {
                k: torch.tensor(v, dtype=torch.long, device="cuda")
                for k, v in collate(batch_items, pad_token_id).items()
            }
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx():
                outputs = bench_model(**batch_tensors)
                loss = outputs.loss
            loss.backward()
            optimizer.step()
            measured_tokens += sum(len(item["input_ids"]) for item in batch_items)
            steps_run += 1
            batch_tensors = None
            outputs = None
            loss = None
        torch.cuda.synchronize()
        elapsed = max(1e-6, time.perf_counter() - t0)
        if verify_generate and hasattr(bench_model, "generate"):
            # Verify generate(use_cache=True) compatibility (e.g. under Liger monkey-patch) up front.
            if hasattr(bench_model, "gradient_checkpointing_disable"):
                bench_model.gradient_checkpointing_disable()
            bench_model.eval()
            bench_model.config.use_cache = True
            _configure_greedy_generation(bench_model)
            probe_ids = warmup_batch[0]["input_ids"][: min(32, len(warmup_batch[0]["input_ids"]))]
            gen_ids = torch.tensor([probe_ids], dtype=torch.long, device="cuda")
            gen_mask = torch.tensor([[1] * len(probe_ids)], dtype=torch.long, device="cuda")
            with torch.inference_mode():
                bench_model.generate(
                    input_ids=gen_ids,
                    attention_mask=gen_mask,
                    max_new_tokens=2,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id if eos_token_id is not None else pad_token_id,
                )
            gen_ids = None
            gen_mask = None
            torch.cuda.synchronize()
    finally:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        del batch_tensors
        del outputs
        del loss
        del gen_ids
        del gen_mask
        del trainable_params
        del optimizer
        del bench_model
        gc.collect()
        torch.cuda.empty_cache()

    tok_per_sec = measured_tokens / elapsed
    wall_est = estimate_wall_time(total_train_tokens, tok_per_sec, epochs=cfg.epochs)
    calib = {
        "warmup_steps": 1,
        "steps": steps_run,
        "optimizer": optimizer_name,
        "measured_tokens": measured_tokens,
        "elapsed_seconds": round(elapsed, 4),
        "measured_tok_per_sec": round(tok_per_sec, 2),
    }
    return calib, wall_est


def run_experiment(cfg: TrainConfig) -> dict:
    """Execute gated, resumable training, parity verification, evaluation, and atomic Drive sync."""
    validate_train_config(cfg)

    gkd_alignment = None
    if cfg.enable_gkd:
        gkd_alignment = check_gkd_template_alignment(
            cfg.student,
            cfg.gkd_teacher,
            explicit_align=cfg.gkd_explicit_template_align,
        )

    dev_all = _read_eval_split("dev", allow_sealed_test=cfg.allow_sealed_test)
    challenge_rows = _read_eval_split("challenge", allow_sealed_test=cfg.allow_sealed_test)
    dev_eval_rows = choose(dev_all, cfg.eval_dev_limit) if cfg.eval_dev_limit > 0 else dev_all

    grpo_gate = None
    if cfg.enable_grpo:
        grpo_gate = check_grpo_gate(dev_eval_rows + challenge_rows)

    deferred_flags = [
        name
        for name, enabled in (
            ("enable_gkd", cfg.enable_gkd),
            ("enable_grpo", cfg.enable_grpo),
            ("enable_qat", cfg.enable_qat),
        )
        if enabled
    ]
    if deferred_flags:
        raise NotImplementedError(
            f"Deferred stage(s) {', '.join(deferred_flags)} are intentionally gated off in the current "
            "SFT-only release and will not silently fall back to plain SFT."
        )

    train_rows, corpus_meta = _load_train_rows(cfg)
    run8_audit = _inspect_run8_if_present(cfg.drive_dir)

    search_roots = list(cfg.search_roots) if cfg.search_roots else None
    if cfg.pre_resolved_source is not None:
        spec = MODEL_SPECS[cfg.student]
        src = dict(cfg.pre_resolved_source)
        if (
            src.get("spec_key") != cfg.student
            or src.get("repo") != spec["repo"]
            or src.get("revision") != spec["revision"]
            or src.get("source") not in ("drive_cache", "huggingface_hub")
        ):
            raise ValueError(f"pre_resolved_source does not match student {cfg.student!r}: {src!r}")
        model_source = src
    else:
        model_source = resolve_model_source(cfg.student, search_roots=search_roots)
    teacher_source = (
        resolve_model_source(cfg.gkd_teacher, search_roots=search_roots) if cfg.enable_gkd else None
    )

    import torch
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA GPU required for run_experiment")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_supported = bool(torch.cuda.is_bf16_supported())
    profile = select_hardware_profile(
        gpu_name=gpu_name,
        vram_gib=vram_gib,
        bf16_supported=bf16_supported,
        student=cfg.student,
        method=cfg.method,
        requested_precision=cfg.precision,
    )

    if profile["tf32"] and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if profile["tf32"] and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True

    liger_status, liger_snapshot = _try_apply_liger(profile["use_liger"])

    run_name = build_run_name(cfg, profile["precision"])
    run_fingerprint = build_run_fingerprint(cfg, profile["precision"], corpus_meta["sha256"])
    local_run_dir = Path(cfg.local_work_dir) / run_name
    local_run_dir.mkdir(parents=True, exist_ok=True)
    drive_run_dir = _resolve_drive_run_dir(cfg.drive_dir, run_name)

    if cfg.resume:
        _verify_resume_fingerprint(local_run_dir, run_fingerprint, "local_run_dir")
        if drive_run_dir is not None and drive_run_dir.exists():
            _verify_resume_fingerprint(drive_run_dir, run_fingerprint, "drive_run_dir")
            if find_latest_complete_checkpoint(local_run_dir) is None and find_latest_complete_checkpoint(drive_run_dir) is not None:
                sync_dir_atomic(drive_run_dir, local_run_dir)

    cfg_serializable = {
        k: (str(v) if isinstance(v, Path) else [str(p) for p in v] if k == "search_roots" else v)
        for k, v in asdict(cfg).items()
    }
    run_config_payload = {
        "run_name": run_name,
        "run_fingerprint": run_fingerprint,
        "config": cfg_serializable,
        "corpus": corpus_meta,
        "hardware_profile": profile,
        "model_source": model_source,
    }
    _save_json_atomic(local_run_dir / "run_config.json", run_config_payload)
    if drive_run_dir is not None:
        _copy_file_atomic(local_run_dir / "run_config.json", drive_run_dir / "run_config.json")

    model_path = _resolve_tokenizer_and_weights_source(model_source)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    require(tok.eos_token_id is not None and tok.pad_token_id is not None, "tokenizer missing EOS or pad token")

    train_examples = [training_example(tok, r, cfg.max_length) for r in train_rows]
    dev_loss_examples = [training_example(tok, r, cfg.max_length) for r in dev_eval_rows]
    total_train_tokens = sum(len(ex["input_ids"]) for ex in train_examples)

    throughput_calib = None
    wall_time_est = None
    if cfg.run_throughput_calibration:
        try:
            throughput_calib, wall_time_est = _run_throughput_microbenchmark(
                model_path=model_path,
                cfg=cfg,
                profile=profile,
                train_examples=train_examples,
                pad_token_id=tok.pad_token_id,
                total_train_tokens=total_train_tokens,
                verify_generate=bool(liger_status.get("applied")),
                eos_token_id=tok.eos_token_id,
            )
        except Exception as exc:
            if liger_status.get("applied") and "out of memory" not in str(exc).lower():
                _revert_liger_qwen3(liger_snapshot)
                liger_status = {
                    "requested": True,
                    "applied": False,
                    "reason": f"reverted_after_runtime_error: {type(exc).__name__}: {exc}",
                }
                throughput_calib, wall_time_est = _run_throughput_microbenchmark(
                    model_path=model_path,
                    cfg=cfg,
                    profile=profile,
                    train_examples=train_examples,
                    pad_token_id=tok.pad_token_id,
                    total_train_tokens=total_train_tokens,
                    verify_generate=False,
                    eos_token_id=tok.eos_token_id,
                )
            else:
                raise
        _save_json_atomic(
            local_run_dir / "throughput_calibration.json",
            {"calibration": throughput_calib, "wall_time_estimate": wall_time_est},
        )

    set_seed(cfg.seed)
    model, dtype, quant = _load_trainable_model(model_path, cfg, profile)
    resume_ckpt = find_latest_complete_checkpoint(local_run_dir) if cfg.resume else None

    class _NaNMonitor(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            for key in ("loss", "eval_loss"):
                if key in logs and not math.isfinite(logs[key]):
                    raise FloatingPointError(f"Non-finite {key}: {logs[key]}")

    callbacks: list[Any] = [_NaNMonitor()]
    if drive_run_dir is not None:
        callbacks.append(
            _make_drive_checkpoint_sync_callback(
                TrainerCallback,
                local_run_dir=local_run_dir,
                drive_run_dir=drive_run_dir,
                save_total_limit=2,
            )
        )

    eval_save_step = max(1, math.ceil(len(train_examples) / profile["effective_batch"]) // 4)
    tr_kwargs = _build_training_args_kwargs(
        TrainingArguments,
        local_run_dir=local_run_dir,
        cfg=cfg,
        profile=profile,
        eval_save_step=eval_save_step,
    )

    def _data_collator(items: list[dict]) -> dict:
        return {k: torch.tensor(v, dtype=torch.long) for k, v in collate(items, tok.pad_token_id).items()}

    if hasattr(torch.cuda, "reset_peak_memory_stats"):
        torch.cuda.reset_peak_memory_stats()

    training_args = TrainingArguments(**tr_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_examples,
        eval_dataset=dev_loss_examples,
        data_collator=_data_collator,
        callbacks=callbacks,
    )
    train_result = trainer.train(
        resume_from_checkpoint=str(resume_ckpt) if resume_ckpt is not None else None
    )
    require(
        math.isfinite(train_result.training_loss) and train_result.global_step > 0,
        "invalid training fit",
    )

    artifact_dir = local_run_dir / ("adapter" if cfg.method == "rslora" else "model")
    if hasattr(trainer, "_deactivate_neftune"):
        try:
            trainer._deactivate_neftune(model)
        except Exception:
            pass
    _save_pretrained_compat(model, artifact_dir)
    tok.save_pretrained(artifact_dir)

    fit_summary: dict[str, Any] = {
        "metrics": train_result.metrics,
        "steps": train_result.global_step,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "resume_checkpoint": str(resume_ckpt) if resume_ckpt is not None else None,
        "reload_path": "canonical_disk_reload",
    }
    _save_json_atomic(local_run_dir / "fit.json", fit_summary)

    # Immediately persist trained weights, fit.json, and run_config.json to Drive BEFORE parity/evals.
    if drive_run_dir is not None:
        sync_dir_atomic(artifact_dir, drive_run_dir / artifact_dir.name)
        _copy_file_atomic(local_run_dir / "fit.json", drive_run_dir / "fit.json")
        _copy_file_atomic(local_run_dir / "run_config.json", drive_run_dir / "run_config.json")

    # 8-row reload parity canary before and after fresh eval-mode disk reload.
    canary_rows = choose(dev_eval_rows, min(8, len(dev_eval_rows)))
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    in_memory_canary = _generate_predictions(model, tok, canary_rows, batch_size=profile["eval_batch_size"])

    del trainer
    del model
    gc.collect()
    torch.cuda.empty_cache()

    eval_model = _load_canonical_eval_model(
        model_path=model_path,
        dtype=dtype,
        quant=quant,
        artifact_dir=artifact_dir,
        method=cfg.method,
    )
    reloaded_canary = _generate_predictions(eval_model, tok, canary_rows, batch_size=profile["eval_batch_size"])

    if profile["precision"] == "nf4":
        in_mem_diffs = [
            {
                "id": expected.get("id"),
                "in_memory_raw": expected.get("raw"),
                "reloaded_raw": actual.get("raw"),
            }
            for expected, actual in zip(in_memory_canary, reloaded_canary)
            if expected.get("id") != actual.get("id") or expected.get("raw") != actual.get("raw")
        ]
        del eval_model
        gc.collect()
        torch.cuda.empty_cache()
        eval_model = _load_canonical_eval_model(
            model_path=model_path,
            dtype=dtype,
            quant=quant,
            artifact_dir=artifact_dir,
            method=cfg.method,
        )
        reloaded_canary_2 = _generate_predictions(
            eval_model, tok, canary_rows, batch_size=profile["eval_batch_size"]
        )
        canonical_parity = assert_reload_parity(reloaded_canary, reloaded_canary_2)
        reload_parity: dict[str, Any] = {
            **canonical_parity,
            "mode": "nf4_canonical_reload_determinism",
            "in_memory_vs_reloaded_diffs": len(in_mem_diffs),
            "in_memory_vs_reloaded_diff_examples": in_mem_diffs,
        }
        fit_summary["in_memory_vs_reloaded_diffs"] = len(in_mem_diffs)
        fit_summary["reload_parity_mode"] = reload_parity["mode"]
        _save_json_atomic(local_run_dir / "fit.json", fit_summary)
    else:
        reload_parity = assert_reload_parity(in_memory_canary, reloaded_canary)
        reload_parity["mode"] = "strict_in_memory_vs_reloaded"
        reload_parity["in_memory_vs_reloaded_diffs"] = 0
        fit_summary["in_memory_vs_reloaded_diffs"] = 0
        fit_summary["reload_parity_mode"] = reload_parity["mode"]
        _save_json_atomic(local_run_dir / "fit.json", fit_summary)

    dev_preds = _generate_predictions(
        eval_model,
        tok,
        dev_eval_rows,
        batch_size=profile["eval_batch_size"],
        target=local_run_dir / f"dev-{len(dev_eval_rows)}.jsonl",
    )
    dev_metrics = scores(dev_eval_rows, dev_preds)
    dev_semantic = score_semantic_suite(dev_eval_rows, dev_preds)

    challenge_preds = _generate_predictions(
        eval_model,
        tok,
        challenge_rows,
        batch_size=profile["eval_batch_size"],
        target=local_run_dir / f"challenge-{len(challenge_rows)}.jsonl",
    )
    challenge_metrics = scores(challenge_rows, challenge_preds)
    challenge_semantic = score_semantic_suite(challenge_rows, challenge_preds)

    latency_rows = choose(dev_eval_rows, min(24, len(dev_eval_rows)))
    latency_preds = _generate_predictions(eval_model, tok, latency_rows, batch_size=1)
    latency_values = [row["ms"] for row in latency_preds]
    interactive_latency_ms = {
        "n": len(latency_values),
        "p50": percentile(latency_values, 0.50),
        "p95": percentile(latency_values, 0.95),
        "p99": percentile(latency_values, 0.99),
    }

    test_metrics = None
    test_semantic = None
    if cfg.allow_sealed_test:
        test_rows = _read_eval_split("test", allow_sealed_test=True)
        test_preds = _generate_predictions(
            eval_model,
            tok,
            test_rows,
            batch_size=profile["eval_batch_size"],
            target=local_run_dir / f"test-{len(test_rows)}.jsonl",
        )
        test_metrics = scores(test_rows, test_preds)
        test_semantic = score_semantic_suite(test_rows, test_preds)

    del eval_model
    gc.collect()
    torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "run_name": run_name,
        "run_fingerprint": run_fingerprint,
        "config": cfg_serializable,
        "corpus": corpus_meta,
        "hardware_profile": profile,
        "liger": liger_status,
        "model_source": model_source,
        "teacher_source": teacher_source,
        "run8_audit": run8_audit,
        "gkd_alignment": gkd_alignment,
        "grpo_gate": grpo_gate,
        "throughput_calibration": throughput_calib,
        "wall_time_estimate": wall_time_est,
        "fit": fit_summary,
        "reload_parity": reload_parity,
        "dev_metrics": dev_metrics,
        "dev_semantic": dev_semantic,
        "challenge_metrics": challenge_metrics,
        "challenge_semantic": challenge_semantic,
        "interactive_latency_ms": interactive_latency_ms,
        "test_metrics": test_metrics,
        "test_semantic": test_semantic,
        "drive_sync": None,
    }
    _save_json_atomic(local_run_dir / "eval_summary.json", report)

    if drive_run_dir is not None:
        sync_report = sync_dir_atomic(local_run_dir, drive_run_dir)
        report["drive_sync"] = sync_report
        _save_json_atomic(local_run_dir / "eval_summary.json", report)
        # Update only eval_summary.json on Drive without re-copying multi-GB checkpoints.
        _copy_file_atomic(local_run_dir / "eval_summary.json", drive_run_dir / "eval_summary.json")

    return report


def _parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="PromptOptimiser specialist training engine.")
    parser.add_argument("--student", choices=VALID_STUDENTS, default="1.7b")
    parser.add_argument("--method", choices=VALID_METHODS, default="rslora")
    parser.add_argument("--precision", choices=VALID_PRECISIONS, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--local-work-dir", type=Path, default=Path("/content/work"))
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--eval-dev-limit", type=int, default=512)
    parser.add_argument("--enable-gkd", action="store_true")
    parser.add_argument("--gkd-teacher", default="teacher_8b")
    parser.add_argument("--gkd-explicit-template-align", action="store_true")
    parser.add_argument("--enable-grpo", action="store_true")
    parser.add_argument("--enable-qat", action="store_true")
    parser.add_argument("--allow-sealed-test", action="store_true")
    args = parser.parse_args(argv)
    return TrainConfig(
        student=args.student,
        method=args.method,
        precision=args.precision,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        max_length=args.max_length,
        corpus_dir=args.corpus_dir,
        local_work_dir=args.local_work_dir,
        drive_dir=args.drive_dir,
        run_tag=args.run_tag,
        resume=not args.no_resume,
        run_throughput_calibration=not args.no_calibration,
        eval_dev_limit=args.eval_dev_limit,
        enable_gkd=args.enable_gkd,
        gkd_teacher=args.gkd_teacher,
        gkd_explicit_template_align=args.gkd_explicit_template_align,
        enable_grpo=args.enable_grpo,
        enable_qat=args.enable_qat,
        allow_sealed_test=args.allow_sealed_test,
    )


def main(argv: list[str] | None = None) -> int:
    cfg = _parse_args(argv)
    report = run_experiment(cfg)
    sys.stdout.write(pretty(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
