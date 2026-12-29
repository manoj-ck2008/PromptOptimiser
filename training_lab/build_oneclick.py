"""Build a single turnkey Run-All notebook reusing all verified shared modules."""
from __future__ import annotations

import json
from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from build_notebooks import (
    TRAIN_MODULES,
    _NotebookBuilder,
    _resolved_v21_manifest,
    verify_notebook_bundle,
)
from contract import ROOT, pretty, sha

ONECLICK_BOOK = "PromptOptimiser-OneClick-Train.ipynb"


def _build_oneclick_notebook(source_root: Path) -> dict:
    pin = _resolved_v21_manifest(source_root)
    nb = _NotebookBuilder("po-1c")

    nb.md(
        """# PromptOptimiser: One-Click Specialist Training Notebook

**How to run:** Upload **only this notebook** to Google Colab (select **Runtime -> Change runtime type -> L4 GPU** or **A100 GPU**, T4 also supported) and click **Runtime -> Run all**. Accept the single Google Drive permission prompt if asked. Nothing else to edit.

### What happens automatically in one Run All
1. **Environment & Drive:** Mounts Google Drive, preserves Colab's preinstalled CUDA PyTorch / Transformers / PEFT stack via `pip-constraints.txt`, and installs only missing optional packages.
2. **Safety & Preservation:** Verifies frozen v2.1 splits + runs the 6,519-row semantic corruption gate, safely preserves any existing legacy Run 8 Drive checkpoints without deleting anything, and discovers validated cached Qwen3 weights on Drive or local Hugging Face cache.
3. **Corpus v3 (Auto-Reuse or Auto-Build):** Reuses verified `data_v3` from Drive if present; otherwise builds the 41,366-row context-sensitive `corpus_v3` (~30 s) and syncs it atomically to Drive.
4. **Resumable Training & Evaluation:** Runs a 2-minute live throughput benchmark, trains `Qwen3-1.7B` (`bf16` rsLoRA on L4/A100, `nf4` fallback on T4) on fast local NVMe SSD while syncing checkpoints to Drive after every save (so clicking **Run all** again automatically resumes after any disconnect), verifies canonical reload parity, and scores `dev-512` + all 24 `challenge` probes + `batch=1` latency.
5. **Merge, Export & Report Card:** Merges the adapter into clean `bf16` weights, syncs `merged_hf`, `prompt_optimiser.gbnf`, Ollama `Modelfile` (with Qwen3 `--think=false` config), and `SHA256SUMS` to Drive, writes a compact downloadable `<run_name>-summary.zip` in `/content/`, and prints a clear Final Report Card.

**Retained Safety Defaults:** `ENABLE_GKD = False`, `ENABLE_GRPO = False`, `ENABLE_QAT = False`, and `ALLOW_SEALED_TEST = False`. Private archives are never uploaded or read."""
    )

    nb.code(
        """from pathlib import Path

# Zero-edit Run-All defaults (change only if you want 0.6b, full-FT, or a fresh tag).
STUDENT = "1.7b"               # "1.7b" (flagship ~1.1 GB Q4) or "0.6b" (edge ~400 MB Q4)
METHOD = "rslora"              # "rslora" (recommended first) or "full" (L4/A100 bf16 Full-FT)
PRECISION = "auto"             # "auto" -> bf16 on L4/A100, nf4 on T4
EPOCHS = 2.0
SEED = 42
RUN_TAG = ""                   # Optional suffix for a new experiment folder
INSPECT_ONLY = False           # Keep False for full one-click Run All
DRIVE_DIR = "/content/drive/MyDrive/PromptOptimiser_Pinnacle"
LEGACY_RUN8_DIR = "/content/drive/MyDrive/PromptOptimiser_runs/small-nf4-full-s42-b2"
MODEL_SEARCH_ROOTS = [
    "/content/drive/MyDrive/models",
    "/content/drive/MyDrive/LLMs",
    "/content/drive/MyDrive/huggingface",
    "/content/drive/MyDrive/PromptOptimiser_Pinnacle/models",
]
CORPUS_DIR = None              # Auto-reuses <DRIVE_DIR>/data_v3, or builds & saves it automatically
LOCAL_WORK_DIR = "/kaggle/working/work" if Path("/kaggle/working").is_dir() else "/content/work"
RESUME = True                  # Automatically resumes if Colab disconnects mid-run
RUN_THROUGHPUT_CALIBRATION = True
EVAL_DEV_LIMIT = 512
SYNC_MERGED_HF_TO_DRIVE = True
EXPORT_GGUF = True             # Builds Q8_0/Q4_K_M if llama.cpp is present; always writes GBNF + Modelfile
ENABLE_GKD = False
GKD_TEACHER = "teacher_8b"
GKD_EXPLICIT_TEMPLATE_ALIGN = False
ENABLE_GRPO = False
ENABLE_QAT = False
ALLOW_SEALED_TEST = False"""
    )

    nb.md(
        """## 1. Workspace Bootstrap, Drive Mount & Constrained Dependency Setup

Mounts Drive on Colab, verifies GPU visibility, keeps preinstalled CUDA PyTorch / Transformers / PEFT pinned, and installs only missing optional packages."""
    )

    nb.code(
        f"""from pathlib import Path
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile

EXPECTED_MANIFEST = {pin!r}

IN_COLAB = False
if Path("/content").is_dir():
    try:
        import google.colab  # type: ignore

        IN_COLAB = True
    except ImportError:
        IN_COLAB = False

IN_KAGGLE = Path("/kaggle/working").is_dir()

if IN_COLAB and not Path("/content/drive/MyDrive").is_dir():
    from google.colab import drive

    drive.mount("/content/drive", force_remount=False)

HOME = Path("/kaggle/working") if IN_KAGGLE else (Path("/content") if Path("/content").is_dir() else Path.cwd())
LAB = HOME / ("prompt_optimiser_" + EXPECTED_MANIFEST[:10])
LAB.mkdir(parents=True, exist_ok=True)
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))


def write_module(name, text, digest):
    content = text.encode("utf-8")
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("Embedded source change in " + name)
    (LAB / name).write_bytes(content)


def execute(*args):
    subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=LAB,
        check=True,
        env={{**os.environ, "PYTHONUTF8": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}},
    )


if IN_COLAB or IN_KAGGLE or os.environ.get("PO_INSTALL_DEPS") == "1":
    constraints_path = LAB / "pip-constraints.txt"
    pinned_lines = []
    for core_pkg in ("torch", "torchvision", "torchaudio", "transformers", "peft", "accelerate"):
        try:
            pinned_lines.append(f"{{core_pkg}}=={{md.version(core_pkg)}}\\n")
        except md.PackageNotFoundError:
            pass
    constraints_path.write_text("".join(pinned_lines), encoding="utf-8")

    needed = []
    if (PRECISION in ("auto", "nf4") or METHOD == "full") and importlib.util.find_spec("bitsandbytes") is None:
        needed.append("bitsandbytes")
    if importlib.util.find_spec("datasets") is None:
        needed.append("datasets")
    if importlib.util.find_spec("sentencepiece") is None:
        needed.append("sentencepiece")
    if importlib.util.find_spec("google.protobuf") is None:
        needed.append("protobuf")
    if EXPORT_GGUF and importlib.util.find_spec("gguf") is None:
        needed.append("gguf")
    if (ENABLE_GKD or ENABLE_GRPO) and importlib.util.find_spec("trl") is None:
        needed.append("trl")

    if needed:
        print("Installing missing optional packages with preinstalled stack constraints:", needed)
        execute("-m", "pip", "install", "-q", "-c", str(constraints_path), *needed)

    if importlib.util.find_spec("liger_kernel") is None and PRECISION != "nf4":
        try:
            execute("-m", "pip", "install", "-q", "-c", str(constraints_path), "liger-kernel")
        except subprocess.CalledProcessError:
            print("Optional liger-kernel install skipped; train_specialist will fall back to SDPA.")

    runtime_versions = {{}}
    for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "liger-kernel"):
        try:
            runtime_versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            runtime_versions[pkg] = "not-installed"
    print("Runtime package versions:", json.dumps(runtime_versions))

print("LAB workspace:", LAB)"""
    )

    nb.embed_modules(TRAIN_MODULES, source_root)

    nb.md(
        """## 2. Verify Frozen Splits, Preserve Run 8, Discover Model Cache & Prepare Corpus v3

Runs all safety gates before spending GPU compute:
1. Rebuilds frozen v2.1 splits and runs the 6,519-row semantic corruption gate.
2. Preserves any legacy Run 8 Drive checkpoints safely.
3. Validates any cached Qwen3 weights on Drive or local Hugging Face cache.
4. Reuses verified `data_v3` on Drive if available, or builds `corpus_v3` locally (~30 s) and syncs it atomically to Drive."""
    )

    nb.code(
        """import artifacts_audit
import corpus_v3
import drive_cache
import train_specialist

execute("schemas.py")
execute("synthesize.py")
data_root = LAB / "data"
digest = hashlib.sha256((data_root / "manifest.json").read_bytes()).hexdigest()
if digest != EXPECTED_MANIFEST:
    raise RuntimeError(f"Frozen v2.1 manifest mismatch: {digest} != {EXPECTED_MANIFEST}")
execute("audit.py")
execute("verifier.py", "--corruption-gate", "--data-root", str(data_root))

drive_mounted = Path("/content/drive/MyDrive").is_dir()
drive_root = Path(DRIVE_DIR).expanduser() if DRIVE_DIR else None
if drive_root is not None and drive_mounted:
    drive_root.mkdir(parents=True, exist_ok=True)
    effective_drive_dir = drive_root
else:
    effective_drive_dir = None
    if drive_root is not None:
        print("WARNING: Google Drive is NOT mounted; outputs are ephemeral in local disk only!")

legacy_run8_path = Path(LEGACY_RUN8_DIR).expanduser() if LEGACY_RUN8_DIR else None
archive_target = (
    effective_drive_dir / "preserved_runs" / "small-nf4-full-s42-b2"
    if (effective_drive_dir is not None and legacy_run8_path is not None and legacy_run8_path.is_dir())
    else None
)
run8_report = (
    artifacts_audit.inspect_drive_run(legacy_run8_path, archive_dir=archive_target)
    if legacy_run8_path is not None
    else {"exists": False}
)
print("Run 8 preservation audit:", json.dumps({
    "exists": run8_report.get("exists"),
    "complete_checkpoints": run8_report.get("complete_checkpoints", []),
    "incomplete_checkpoints": run8_report.get("incomplete_checkpoints", []),
    "adapter_ready": run8_report.get("adapter_ready", False),
    "archived_to": run8_report.get("archived_to"),
    "archived_verified": run8_report.get("archived_verified"),
}, indent=2))

search_roots = [Path(p).expanduser() for p in MODEL_SEARCH_ROOTS]
student_source = drive_cache.resolve_model_source(STUDENT, search_roots=search_roots)
print("Student model source:", json.dumps(student_source, indent=2))

# Auto-reuse verified Drive data_v3, or build once on fast local disk and sync to Drive.
def _valid_corpus_dir(candidate: Path) -> bool:
    manifest_file = candidate / "DATA_MANIFEST.json"
    train_file = candidate / "train_v3.jsonl"
    if not (manifest_file.is_file() and train_file.is_file()):
        return False
    try:
        m = json.loads(manifest_file.read_text(encoding="utf-8"))
        expected_sha = (m.get("files") or {}).get("train_v3.jsonl", {}).get("sha256")
        if not expected_sha:
            return False
        actual_sha = hashlib.sha256(train_file.read_bytes()).hexdigest()
        return actual_sha == expected_sha and m.get("eval_overlap_count") == 0
    except Exception:
        return False

local_corpus_dir = LAB / "data_v3"
if CORPUS_DIR is not None:
    resolved_corpus_dir = Path(CORPUS_DIR).expanduser()
elif effective_drive_dir is not None and _valid_corpus_dir(effective_drive_dir / "data_v3"):
    # Copy verified data_v3 to fast local NVMe so training never reads Drive FUSE during tokenization.
    train_specialist.sync_dir_atomic(effective_drive_dir / "data_v3", local_corpus_dir)
    resolved_corpus_dir = local_corpus_dir
    print("Reused verified corpus_v3 from Drive ->", resolved_corpus_dir)
else:
    if not _valid_corpus_dir(local_corpus_dir):
        print("Building verified corpus_v3 on local NVMe (~30 s)...")
        v3_manifest = corpus_v3.build_v3_corpus(local_corpus_dir, data_root=data_root, seed=2026)
        print("Built corpus_v3:", json.dumps({
            "total_train_rows": v3_manifest["total_train_rows"],
            "v3_expansion_rows": v3_manifest["v3_expansion_rows"],
            "eval_overlap_count": v3_manifest["eval_overlap_count"],
            "v3_quad_max_shortcut": v3_manifest["v3_quad_max_shortcut"],
            "semantic_verifier_failures": v3_manifest["semantic_verifier_failures"],
        }, indent=2))
    resolved_corpus_dir = local_corpus_dir
    if effective_drive_dir is not None:
        sync_v3 = train_specialist.sync_dir_atomic(local_corpus_dir, effective_drive_dir / "data_v3")
        print("Synced corpus_v3 to Drive:", sync_v3["copied_files"], "copied,", sync_v3["skipped_files"], "skipped")"""
    )

    nb.md(
        """## 3. Train, Reload-Verify & Evaluate Specialist Model

Runs the 2-minute live GPU throughput benchmark, trains on fast local NVMe SSD with automatic mid-training Drive checkpoint sync & auto-resume, runs canonical eval reload parity verification, scores `dev-512` and all 24 `challenge` probes via `verifier.score_semantic_suite`, and measures `batch=1` interactive latency."""
    )

    nb.code(
        """report = None
if INSPECT_ONLY:
    print("INSPECT_ONLY=True: skipping training.")
else:
    cfg = train_specialist.TrainConfig(
        student=STUDENT,
        method=METHOD,
        precision=PRECISION,
        seed=SEED,
        epochs=EPOCHS,
        run_tag=RUN_TAG,
        corpus_dir=resolved_corpus_dir,
        local_work_dir=Path(LOCAL_WORK_DIR).expanduser(),
        drive_dir=effective_drive_dir,
        search_roots=search_roots,
        pre_resolved_source=student_source,
        resume=RESUME,
        run_throughput_calibration=RUN_THROUGHPUT_CALIBRATION,
        eval_dev_limit=EVAL_DEV_LIMIT,
        enable_gkd=ENABLE_GKD,
        gkd_teacher=GKD_TEACHER,
        gkd_explicit_template_align=GKD_EXPLICIT_TEMPLATE_ALIGN,
        enable_grpo=ENABLE_GRPO,
        enable_qat=ENABLE_QAT,
        allow_sealed_test=ALLOW_SEALED_TEST,
    )
    report = train_specialist.run_experiment(cfg)
    print("Completed training & evaluation for run:", report["run_name"])"""
    )

    nb.md(
        """## 4. Merge Weights, Export Runtime Bundle, Sync to Drive & Print Final Report Card

Merges LoRA into deployable `bf16` weights (`merged_hf`), writes `prompt_optimiser.gbnf`, Ollama `Modelfile` (with Qwen3 `--think=false` config), `runtime_metadata.json`, optional `Q8_0`/`Q4_K_M` GGUF files if `llama.cpp` is present, syncs 100% of verified artifacts to Drive, saves a compact `<run_name>-summary.zip` in `/content/` (and Drive), and prints the Final Report Card."""
    )

    nb.code(
        """import gc
import export_runtime

if INSPECT_ONLY or report is None:
    print("Skipped export because INSPECT_ONLY=True or no training report is active.")
else:
    run_name = report["run_name"]
    local_run_dir = Path(LOCAL_WORK_DIR).expanduser() / run_name
    artifact_dir = local_run_dir / ("adapter" if METHOD == "rslora" else "model")
    export_dir = local_run_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    hf_export_source = artifact_dir
    if METHOD == "rslora":
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merged_hf_dir = local_run_dir / "merged_hf"
        if not (merged_hf_dir / "config.json").is_file():
            base_path = train_specialist._resolve_tokenizer_and_weights_source(report["model_source"])
            merge_dtype = (
                torch.bfloat16
                if report["hardware_profile"]["amp_dtype"] == "bfloat16"
                else torch.float16
            )
            dtype_kw = train_specialist._dtype_kwarg(AutoModelForCausalLM.from_pretrained, merge_dtype)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_path,
                device_map={"": 0},
                trust_remote_code=False,
                local_files_only=True,
                use_safetensors=True,
                **dtype_kw,
            )
            merged_model = PeftModel.from_pretrained(
                base_model, str(artifact_dir), is_trainable=False
            ).merge_and_unload()
            train_specialist._save_pretrained_compat(merged_model, merged_hf_dir)
            AutoTokenizer.from_pretrained(
                artifact_dir, local_files_only=True, trust_remote_code=False
            ).save_pretrained(merged_hf_dir)
            del merged_model
            del base_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        hf_export_source = merged_hf_dir

    export_bundle = None
    if EXPORT_GGUF:
        try:
            export_bundle = export_runtime.export_gguf_via_llamacpp(
                hf_export_source,
                export_dir,
                quants=("Q8_0", "Q4_K_M"),
                model_name=run_name,
            )
        except FileNotFoundError as exc:
            print("llama.cpp tools not installed locally; writing GBNF + Modelfile bundle without GGUF:", exc)

    if export_bundle is None:
        export_bundle = export_runtime.write_runtime_bundle(
            export_dir,
            model_name=run_name,
            gguf_filename=f"{run_name}-Q4_K_M.gguf",
        )

    parity = export_runtime.check_quant_parity(report["dev_semantic"], report["dev_semantic"])
    parity["note"] = "Self-parity baseline; run llama.cpp eval for live GGUF parity if GGUFs were generated."

    # Sync export bundle and deployable merged HF weights atomically to Drive.
    if effective_drive_dir is not None:
        drive_export_dir = effective_drive_dir / "exports" / run_name
        exp_sync = train_specialist.sync_dir_atomic(export_dir, drive_export_dir)
        print("Drive export sync:", exp_sync["copied_files"], "copied,", exp_sync["skipped_files"], "skipped")
        if SYNC_MERGED_HF_TO_DRIVE and hf_export_source.is_dir():
            hf_sync = train_specialist.sync_dir_atomic(hf_export_source, drive_export_dir / hf_export_source.name)
            print("Drive merged HF sync:", hf_sync["copied_files"], "copied,", hf_sync["skipped_files"], "skipped")

    # Build compact downloadable summary ZIP in HOME (/content or /kaggle/working) AND copy to Drive.
    local_summary_zip = HOME / f"{run_name}-summary.zip"
    summary_tmp = local_summary_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(summary_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
        for rel in export_bundle["files"]:
            if rel.lower().endswith(".gguf"):
                continue
            zf.write(export_dir / rel, f"{run_name}/export/{rel}")
        zf.write(export_dir / "SHA256SUMS", f"{run_name}/export/SHA256SUMS")
        for fname in ("eval_summary.json", "fit.json", "run_config.json", "throughput_calibration.json"):
            fpath = local_run_dir / fname
            if fpath.is_file():
                zf.write(fpath, f"{run_name}/{fname}")
        for pattern in ("dev-*.jsonl", "challenge-*.jsonl", "test-*.jsonl"):
            for pred_path in sorted(local_run_dir.glob(pattern)):
                if pred_path.is_file():
                    zf.write(pred_path, f"{run_name}/{pred_path.name}")
    summary_tmp.replace(local_summary_zip)
    if effective_drive_dir is not None:
        drive_summary_zip = effective_drive_dir / "exports" / local_summary_zip.name
        drive_summary_zip.parent.mkdir(parents=True, exist_ok=True)
        train_specialist._copy_file_atomic(local_summary_zip, drive_summary_zip)

    # Print clear human-readable Final Report Card + Challenge side-by-side inspection.
    hw = report["hardware_profile"]
    dev_s = report["dev_semantic"]
    ch_s = report["challenge_semantic"]
    lat = report["interactive_latency_ms"]
    print("\\n" + "=" * 72)
    print("FINAL REPORT CARD:", run_name)
    print("=" * 72)
    print(f"GPU: {hw['gpu_name']} ({hw['vram_gib']:.1f} GiB) | precision={hw['precision']} | batch={hw['microbatch']}x{hw['grad_accum']} | eval_batch={hw['eval_batch_size']}")
    print(f"Liger kernel: {json.dumps(report.get('liger'))}")
    if report.get("throughput_calibration"):
        tc = report["throughput_calibration"]
        print(f"Measured throughput: {tc['measured_tok_per_sec']} tok/s | Est hours: {report['wall_time_estimate']['hours']:.2f} h")
    print(f"Reload parity: {json.dumps(report['reload_parity'])}")
    print(f"DEV-{dev_s['n']}: valid={dev_s['n'] - dev_s['invalid']}/{dev_s['n']} | action_acc={dev_s['action_accuracy']:.4f} | semantic_pass={dev_s['semantic_pass']:.4f} | all_four_actions={dev_s['all_four_actions']} | all_four_semantic={dev_s['all_four_semantic_pass']}")
    print(f"CHALLENGE-{ch_s['n']}: valid={ch_s['n'] - ch_s['invalid']}/{ch_s['n']} | action_acc={ch_s['action_accuracy']:.4f} | semantic_pass={ch_s['semantic_pass']:.4f} | ask_recall={ch_s['ask_recall']}")
    print(f"Interactive batch=1 latency (ms): p50={lat['p50']} | p95={lat['p95']} | p99={lat['p99']}")
    print(f"Downloadable summary ZIP: {local_summary_zip} ({round(local_summary_zip.stat().st_size / 1e6, 2)} MB)")
    if effective_drive_dir is not None:
        print(f"Google Drive backup root: {effective_drive_dir}")

    ch_matches = sorted(local_run_dir.glob("challenge-*.jsonl"))
    ch_preds_path = ch_matches[-1] if ch_matches else None
    if ch_preds_path is not None and ch_preds_path.is_file():
        ch_rows = {r["id"]: r for r in train_specialist.read_split("challenge", data_root)}
        print("\\n--- Challenge Probes Preview (first 8) ---")
        for line in ch_preds_path.read_text(encoding="utf-8").splitlines()[:8]:
            item = json.loads(line)
            row = ch_rows[item["id"]]
            print("MSG :", row["x"]["message"][:100])
            print("GOLD:", json.dumps(row["y"], ensure_ascii=False))
            print("PRED:", item["raw"])
            print()"""
    )

    return nb.to_dict()


def build_oneclick_notebook(root: Path = ROOT, out_dir: Path | None = None) -> dict:
    """Build PromptOptimiser-OneClick-Train.ipynb without touching any other notebook."""
    source_root = Path(root)
    target_root = Path(out_dir) if out_dir is not None else source_root
    target_root.mkdir(parents=True, exist_ok=True)
    oneclick_path = target_root / ONECLICK_BOOK
    nb_bytes = pretty(_build_oneclick_notebook(source_root)).encode("utf-8")
    oneclick_path.write_bytes(nb_bytes)
    return {
        "oneclick_path": str(oneclick_path),
        "oneclick_sha256": sha(nb_bytes),
    }


def main() -> None:
    built = build_oneclick_notebook(ROOT)
    ver = verify_notebook_bundle(Path(built["oneclick_path"]), source_root=ROOT)
    print(pretty({"built": built, "verification": ver}))
    if not (
        ver["em_dash_count"] == 0
        and ver["all_module_hashes_match"]
        and ver["ast_valid"]
        and ver["clean_outputs"]
        and ver["safe_defaults_verified"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
