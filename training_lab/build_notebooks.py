"""Build separate reproducible DataPrep and resumable Train notebooks."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import ROOT, parse, pretty, sha

DATAPREP_BOOK = "PromptOptimiser-DataPrep.ipynb"
TRAIN_BOOK = "PromptOptimiser-Train.ipynb"
FROZEN_V21_MANIFEST = "973b596db3ef6aa6f23e51be4cffdc6938f8446ecc8d1e44af6885de1cfabd3a"

DATAPREP_MODULES: tuple[str, ...] = (
    "contract.py",
    "probes.py",
    "synthesize.py",
    "schemas.py",
    "audit.py",
    "metrics.py",
    "verifier.py",
    "corpus_v3.py",
)

TRAIN_MODULES: tuple[str, ...] = (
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
)


def _encode_clean_chunk(chunk: str) -> list[str]:
    """Encode a chunk without em-dash or triple single quotes into safe Python string tokens."""
    if not chunk:
        return []
    parts: list[str] = []
    lead_count = len(chunk) - len(chunk.lstrip("'"))
    if lead_count:
        parts.append(repr(chunk[:lead_count]))
        chunk = chunk[lead_count:]
    if not chunk:
        return parts

    trail_chars = []
    while chunk and chunk[-1] in ("'", "\\"):
        trail_chars.append(chunk[-1])
        chunk = chunk[:-1]
    if chunk:
        parts.append(f"r'''{chunk}'''")
    if trail_chars:
        parts.append(repr("".join(reversed(trail_chars))))
    return parts


def _encode_python_str_expr(text: str) -> str:
    """Serialize module source with zero literal em-dashes and exact AST round-trip parity."""
    if (
        "\u2014" not in text
        and "'''" not in text
        and not text.startswith("'")
        and not text.endswith(("'", "\\"))
    ):
        expr = f"r'''{text}'''"
    else:
        parts: list[str] = []
        idx = 0
        n = len(text)
        while idx < n:
            next_em = text.find("\u2014", idx)
            next_sq = text.find("'''", idx)
            candidates = [pos for pos in (next_em, next_sq) if pos != -1]
            if not candidates:
                parts.extend(_encode_clean_chunk(text[idx:]))
                break
            pos = min(candidates)
            if pos > idx:
                parts.extend(_encode_clean_chunk(text[idx:pos]))
            if pos == next_em:
                parts.append(r'"\u2014"')
                idx = pos + 1
            else:
                parts.append('"\'\'\'"')
                idx = pos + 3
        expr = parts[0] if len(parts) == 1 else "(" + " ".join(parts) + ")"

    if "\u2014" in expr:
        raise ValueError("encoded expression still contains literal em-dash")
    if ast.literal_eval(expr) != text:
        raise ValueError("encoded expression failed exact literal_eval round-trip")
    return expr


class _NotebookBuilder:
    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._cells: list[dict] = []

    def md(self, text: str) -> None:
        cleaned = text.strip()
        if "\u2014" in cleaned:
            raise ValueError("markdown cell contains literal em-dash")
        self._cells.append(
            {
                "cell_type": "markdown",
                "id": f"{self._prefix}-{len(self._cells):02d}",
                "metadata": {},
                "source": cleaned.splitlines(keepends=True),
            }
        )

    def code(self, text: str, *, hidden: bool = False) -> None:
        cleaned = text.strip()
        if "\u2014" in cleaned:
            raise ValueError("code cell contains literal em-dash")
        ast.parse(cleaned)
        metadata = {"jupyter": {"source_hidden": True}, "cellView": "form"} if hidden else {}
        self._cells.append(
            {
                "cell_type": "code",
                "id": f"{self._prefix}-{len(self._cells):02d}",
                "execution_count": None,
                "metadata": metadata,
                "outputs": [],
                "source": cleaned.splitlines(keepends=True),
            }
        )

    def embed_modules(self, modules: tuple[str, ...], source_root: Path) -> None:
        for name in modules:
            raw = (source_root / name).read_bytes()
            text = raw.decode("utf-8")
            digest = sha(raw)
            expr = _encode_python_str_expr(text)
            cell_src = f"#@title {name}\nwrite_module({name!r}, {expr}, {digest!r})"
            self.code(cell_src, hidden=True)

    def to_dict(self) -> dict:
        return {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                    "version": "3.12",
                },
            },
            "cells": self._cells,
        }


def _resolved_v21_manifest(source_root: Path) -> str:
    manifest_path = source_root / "data" / "manifest.json"
    if manifest_path.is_file():
        digest = sha(manifest_path.read_bytes())
        if digest != FROZEN_V21_MANIFEST:
            raise ValueError(
                f"frozen v2.1 manifest digest mismatch: {digest} != {FROZEN_V21_MANIFEST}"
            )
        return digest
    return FROZEN_V21_MANIFEST


def _build_dataprep_notebook(source_root: Path) -> dict:
    pin = _resolved_v21_manifest(source_root)
    nb = _NotebookBuilder("po-dp")

    nb.md(
        """# PromptOptimiser v3 Data Factory (Colab / Kaggle)

This notebook builds and verifies the frozen v2.1 synthetic benchmark splits and the context-sensitive v3 specialist training corpus (`train_v3.jsonl`, `rl_pool_v3.jsonl`, `DATA_MANIFEST.json`, and a SHA-256-verified archive `PromptOptimiser-DataPrep-v3.zip`).

**Isolation & Provenance Guarantees:**
- Every training and evaluation example is generated deterministically from the SHA-256-verified embedded modules below.
- Zero private user data, zero evaluation leakage (`dev`, `test`, and `challenge` are strictly isolated from `train_v3.jsonl` and `rl_pool_v3.jsonl`), and `ENABLE_EXTERNAL_SEEDS = False` by default.
- Frozen v2.1 splits are verified against `EXPECTED_MANIFEST` and checked through `verifier.py --corruption-gate` across all 6,519 `dev` + `challenge` rows."""
    )

    nb.code(
        """from pathlib import Path

OUT_DIR = (
    "/content/drive/MyDrive/PromptOptimiser_Pinnacle/data_v3"
    if Path("/content").is_dir()
    else (
        "/kaggle/working/data_v3"
        if Path("/kaggle/working").is_dir()
        else str(Path.cwd() / "data_v3")
    )
)
INCLUDE_V21_TRAIN = True
ENABLE_EXTERNAL_SEEDS = False  # Optional opt-in for allowlisted Apache-2.0 / CC-BY-4.0 subsets only
SEED = 2026"""
    )

    nb.md(
        """## 1. Workspace Bootstrap & Embedded Module Verification

Each folded module cell writes one plain-text Python file and checks its SHA-256 digest before saving. On Colab, Google Drive is mounted automatically when available."""
    )

    nb.code(
        f"""from pathlib import Path
import hashlib
import json
import os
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

if IN_COLAB and not Path("/content/drive/MyDrive").is_dir():
    from google.colab import drive

    drive.mount("/content/drive", force_remount=False)

HOME = (
    Path("/kaggle/working")
    if Path("/kaggle/working").is_dir()
    else (Path("/content") if Path("/content").is_dir() else Path.cwd())
)
LAB = HOME / ("prompt_optimiser_" + EXPECTED_MANIFEST[:10])
LAB.mkdir(parents=True, exist_ok=True)
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

OUT_PATH = Path(OUT_DIR).expanduser().resolve()
if IN_COLAB and str(OUT_PATH).startswith("/content/drive/MyDrive") and not Path("/content/drive/MyDrive").is_dir():
    OUT_PATH = LAB / "data_v3"
    print("Google Drive not mounted; falling back to local OUT_PATH:", OUT_PATH)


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


print("LAB workspace:", LAB)
print("OUT_PATH:", OUT_PATH)"""
    )

    nb.embed_modules(DATAPREP_MODULES, source_root)

    nb.md(
        """## 2. Rebuild Frozen v2.1 Splits & Run Corruption Gate

Rebuilds `train`, `dev`, `test`, and `challenge` under `LAB/data`, verifies `manifest.json` equals `EXPECTED_MANIFEST`, runs `audit.py` (shortcut <= 0.60), and runs `verifier.py --corruption-gate` across all 6,519 `dev` + `challenge` rows."""
    )

    nb.code(
        """execute("schemas.py")
execute("synthesize.py")
data_root = LAB / "data"
digest = hashlib.sha256((data_root / "manifest.json").read_bytes()).hexdigest()
if digest != EXPECTED_MANIFEST:
    raise RuntimeError(f"Frozen v2.1 manifest mismatch: {digest} != {EXPECTED_MANIFEST}")
execute("audit.py")
execute("verifier.py", "--corruption-gate", "--data-root", str(data_root))
print("Verified frozen v2.1 manifest:", digest)"""
    )

    nb.md(
        """## 3. Build Context-Sensitive v3 Corpus & Verified Archive

Generates `train_v3.jsonl`, `rl_pool_v3.jsonl`, and `DATA_MANIFEST.json`, enforces zero eval overlap, shortcut <= 0.60, and 0 semantic verifier failures, then writes a SHA-256-verified archive `PromptOptimiser-DataPrep-v3.zip`."""
    )

    nb.code(
        """import corpus_v3

if ENABLE_EXTERNAL_SEEDS:
    raise NotImplementedError(
        "ENABLE_EXTERNAL_SEEDS=True is not wired in CLI/notebook yet; "
        "pass external_rows explicitly to corpus_v3.build_v3_corpus() or set ENABLE_EXTERNAL_SEEDS=False."
    )

cmd = [
    "corpus_v3.py",
    "--out-dir",
    str(OUT_PATH),
    "--data-root",
    str(data_root),
    "--seed",
    str(SEED),
]
if not INCLUDE_V21_TRAIN:
    cmd.append("--no-v21-train")
execute(*cmd)

data_manifest = json.loads((OUT_PATH / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
if data_manifest["eval_overlap_count"] != 0:
    raise RuntimeError(f"Eval leakage detected: {data_manifest['eval_overlap_count']}")
if data_manifest["v3_quad_max_shortcut"] > 0.60:
    raise RuntimeError(f"Shortcut cap exceeded: {data_manifest['v3_quad_max_shortcut']}")
if data_manifest["semantic_verifier_failures"] != 0:
    raise RuntimeError(
        f"Semantic verifier failures detected: {data_manifest['semantic_verifier_failures']}"
    )

archive_path = OUT_PATH.parent / "PromptOptimiser-DataPrep-v3.zip"
archive_tmp = archive_path.with_suffix(".zip.tmp")
bundled_names = ["train_v3.jsonl", "rl_pool_v3.jsonl", "DATA_MANIFEST.json"]
if (OUT_PATH / "anchor_v3.jsonl").is_file():
    bundled_names.append("anchor_v3.jsonl")

sums_lines = []
with zipfile.ZipFile(archive_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
    for fname in sorted(bundled_names):
        fpath = OUT_PATH / fname
        f_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        sums_lines.append(f"{f_sha}  data_v3/{fname}\\n")
        zf.write(fpath, f"data_v3/{fname}")
    zf.writestr("data_v3/SHA256SUMS", "".join(sums_lines))
archive_tmp.replace(archive_path)

summary = {
    k: data_manifest[k]
    for k in (
        "total_train_rows",
        "v3_expansion_rows",
        "rl_pool_rows",
        "eval_overlap_count",
        "v3_quad_max_shortcut",
        "semantic_verifier_failures",
    )
}
print("Corpus v3 verified:", json.dumps(summary, indent=2))
print("Saved verified archive:", archive_path, round(archive_path.stat().st_size / 1e6, 2), "MB")"""
    )

    return nb.to_dict()


def _build_train_notebook(source_root: Path) -> dict:
    pin = _resolved_v21_manifest(source_root)
    nb = _NotebookBuilder("po-tr")

    nb.md(
        """# PromptOptimiser Specialist Training, Benchmarking & Export (Colab Pro)

Resumable specialist training across an 8-phase gated progression on Colab Pro L4, A100, or T4 (or Kaggle GPU):
1. Inspect and safely preserve any existing legacy Run 8 Drive checkpoints (`artifacts_audit.py`), discover validated Drive model caches (`drive_cache.py`), and verify frozen v2.1 splits plus the 6,519-row corruption gate (`verifier.py`).
2. Run a bounded 2-minute live throughput micro-benchmark, train on local NVMe (`LOCAL_WORK_DIR`) with atomic Drive checkpoint syncing (`train_specialist.py`), verify 8-row greedy reload parity, score `dev` and all 24 `challenge` probes, and measure `batch=1` interactive latency.
3. Export `prompt_optimiser.gbnf`, Ollama `Modelfile`, optional `Q8_0` / `Q4_K_M` GGUF artifacts, and a SHA-256-verified Drive bundle (`export_runtime.py`).

**Safety Defaults:** `ENABLE_GKD = False`, `ENABLE_GRPO = False`, `ENABLE_QAT = False`, and `ALLOW_SEALED_TEST = False`. Keep `ALLOW_SEALED_TEST = False` until a single frozen final model is selected."""
    )

    nb.code(
        """from pathlib import Path

STUDENT = "1.7b"       # "1.7b" or "0.6b"
METHOD = "rslora"      # "rslora" or "full"
PRECISION = "auto"     # "auto", "bf16", or "nf4"
EPOCHS = 2.0
SEED = 42
RUN_TAG = ""           # Optional suffix to distinguish runs with the same hyperparameters
INSPECT_ONLY = False   # Set True first to inspect/preserve Run 8 and list Drive caches without training
DRIVE_DIR = "/content/drive/MyDrive/PromptOptimiser_Pinnacle"
LEGACY_RUN8_DIR = "/content/drive/MyDrive/PromptOptimiser_runs/small-nf4-full-s42-b2"
MODEL_SEARCH_ROOTS = [
    "/content/drive/MyDrive/models",
    "/content/drive/MyDrive/LLMs",
    "/content/drive/MyDrive/huggingface",
    "/content/drive/MyDrive/PromptOptimiser_Pinnacle/models",
]
CORPUS_DIR = None      # Auto-uses <DRIVE_DIR>/data_v3 if present, else builds corpus_v3 locally
LOCAL_WORK_DIR = "/kaggle/working/work" if Path("/kaggle/working").is_dir() else "/content/work"
RESUME = True
RUN_THROUGHPUT_CALIBRATION = True
EVAL_DEV_LIMIT = 512
ENABLE_GKD = False
GKD_TEACHER = "teacher_8b"
GKD_EXPLICIT_TEMPLATE_ALIGN = False
ENABLE_GRPO = False
ENABLE_QAT = False
ALLOW_SEALED_TEST = False
EXPORT_GGUF = True"""
    )

    nb.md(
        """## 1. Workspace Bootstrap, Drive Mount & Optional Dependencies

Preserves Colab's preinstalled CUDA PyTorch, Transformers 5.x, and PEFT 0.22 without downgrading CUDA wheels. Installs only missing optional packages (`bitsandbytes`, `liger-kernel`, `datasets`, `gguf`, and `trl` only when `ENABLE_GKD` or `ENABLE_GRPO` is `True`)."""
    )

    nb.code(
        f"""from pathlib import Path
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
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
    for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
        try:
            runtime_versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            runtime_versions[pkg] = "not-installed"
    print("Runtime package versions:", json.dumps(runtime_versions))

print("LAB workspace:", LAB)"""
    )

    nb.embed_modules(TRAIN_MODULES, source_root)

    nb.md(
        """## 2. Phase 1: Run 8 Preservation, Drive Cache Discovery & Split Verification

1. Rebuilds frozen v2.1 splits and verifies `manifest.json` == `EXPECTED_MANIFEST`, `audit.py`, and `verifier.py --corruption-gate`.
2. Inspects `LEGACY_RUN8_DIR` and preserves any existing Run 8 Drive checkpoints into `<DRIVE_DIR>/preserved_runs/small-nf4-full-s42-b2` with SHA-256 verification.
3. Scans `MODEL_SEARCH_ROOTS` via `drive_cache.resolve_model_source` to validate cached weights before falling back to Hugging Face Hub."""
    )

    nb.code(
        """import artifacts_audit
import drive_cache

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

search_roots = [Path(p).expanduser() for p in MODEL_SEARCH_ROOTS]
student_source = drive_cache.resolve_model_source(STUDENT, search_roots=search_roots)
teacher_source = (
    drive_cache.resolve_model_source(GKD_TEACHER, search_roots=search_roots)
    if ENABLE_GKD
    else None
)

print("Run 8 preservation audit:", json.dumps({
    "exists": run8_report.get("exists"),
    "complete_checkpoints": run8_report.get("complete_checkpoints", []),
    "incomplete_checkpoints": run8_report.get("incomplete_checkpoints", []),
    "adapter_ready": run8_report.get("adapter_ready", False),
    "archived_to": run8_report.get("archived_to"),
    "archived_verified": run8_report.get("archived_verified"),
}, indent=2))
print("Student model source:", json.dumps(student_source, indent=2))
if teacher_source is not None:
    print("GKD teacher source:", json.dumps(teacher_source, indent=2))
if INSPECT_ONLY:
    print("INSPECT_ONLY=True: Phase 1 inspection complete; skipping training and export.")"""
    )

    nb.md(
        """## 3. Phases 3-7: Resumable Training, Reload Parity & Benchmarking

Skipped automatically when `INSPECT_ONLY = True`. Auto-uses `<DRIVE_DIR>/data_v3` when present (or builds `corpus_v3` locally), runs the 2-minute live throughput micro-benchmark, trains on `LOCAL_WORK_DIR`, checks 8-row greedy reload parity, scores `dev` + all 24 `challenge` probes via `verifier.score_semantic_suite`, measures `batch=1` interactive latency, and syncs atomically to `DRIVE_DIR`."""
    )

    nb.code(
        """import corpus_v3
import train_specialist

report = None
if INSPECT_ONLY:
    print("Skipped training because INSPECT_ONLY=True.")
else:
    if CORPUS_DIR is not None:
        resolved_corpus_dir = Path(CORPUS_DIR).expanduser()
    elif effective_drive_dir is not None and (effective_drive_dir / "data_v3" / "DATA_MANIFEST.json").is_file():
        resolved_corpus_dir = effective_drive_dir / "data_v3"
    else:
        resolved_corpus_dir = LAB / "data_v3"
        if not (resolved_corpus_dir / "DATA_MANIFEST.json").is_file():
            corpus_v3.build_v3_corpus(resolved_corpus_dir, data_root=data_root, seed=2026)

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
    compact_report = {
        "run_name": report["run_name"],
        "hardware_profile": report["hardware_profile"],
        "wall_time_estimate": report["wall_time_estimate"],
        "reload_parity": report["reload_parity"],
        "dev_semantic": report["dev_semantic"],
        "challenge_semantic": report["challenge_semantic"],
        "interactive_latency_ms": report["interactive_latency_ms"],
        "test_semantic": report["test_semantic"],
    }
    print("Training & evaluation summary:", json.dumps(compact_report, indent=2))"""
    )

    nb.md(
        """## 4. Phase 8: Runtime Export (GBNF, Modelfile, GGUF) & Verified Drive Bundle

Skipped automatically when `INSPECT_ONLY = True`. Generates `prompt_optimiser.gbnf`, Ollama `Modelfile`, `runtime_metadata.json`, optional `Q8_0` and `Q4_K_M` GGUF files via `export_runtime` (when `llama.cpp` tools are available), runs a quantization parity check when quantized outputs are supplied, and syncs the SHA-256-verified export bundle to `DRIVE_DIR`."""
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
            print("llama.cpp tools not detected locally; writing GBNF + Modelfile bundle without GGUF:", exc)

    if export_bundle is None:
        export_bundle = export_runtime.write_runtime_bundle(
            export_dir,
            model_name=run_name,
            gguf_filename=f"{run_name}-Q4_K_M.gguf",
        )

    quant_preds_path = local_run_dir / "quant_dev_preds.jsonl"
    if quant_preds_path.is_file():
        dev_all = train_specialist._read_eval_split("dev", allow_sealed_test=ALLOW_SEALED_TEST)
        dev_rows = (
            train_specialist.choose(dev_all, EVAL_DEV_LIMIT)
            if EVAL_DEV_LIMIT > 0
            else dev_all
        )
        quant_preds = [
            json.loads(line)
            for line in quant_preds_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        quant_summary = export_runtime.score_semantic_suite(dev_rows, quant_preds)
        parity = export_runtime.check_quant_parity(report["dev_semantic"], quant_summary)
    else:
        parity = export_runtime.check_quant_parity(report["dev_semantic"], report["dev_semantic"])
        parity["note"] = "Baseline self-check only; supply quant_dev_preds.jsonl after llama.cpp eval for live GGUF parity."

    drive_export_sync = None
    if effective_drive_dir is not None:
        drive_export_sync = train_specialist.sync_dir_atomic(
            export_dir, effective_drive_dir / "exports" / run_name
        )

    summary_zip = (
        (effective_drive_dir / "exports" / f"{run_name}-summary.zip")
        if effective_drive_dir is not None
        else (LAB / f"{run_name}-summary.zip")
    )
    summary_zip.parent.mkdir(parents=True, exist_ok=True)
    summary_tmp = summary_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(summary_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
        for rel in export_bundle["files"]:
            if rel.lower().endswith(".gguf"):
                continue
            zf.write(export_dir / rel, f"{run_name}/export/{rel}")
        zf.write(export_dir / "SHA256SUMS", f"{run_name}/export/SHA256SUMS")
        zf.write(local_run_dir / "eval_summary.json", f"{run_name}/eval_summary.json")
        for fname in ("fit.json", "run_config.json", "throughput_calibration.json"):
            fpath = local_run_dir / fname
            if fpath.is_file():
                zf.write(fpath, f"{run_name}/{fname}")
        for pattern in ("dev-*.jsonl", "challenge-*.jsonl", "test-*.jsonl"):
            for pred_path in sorted(local_run_dir.glob(pattern)):
                if pred_path.is_file():
                    zf.write(pred_path, f"{run_name}/{pred_path.name}")
    summary_tmp.replace(summary_zip)

    print("Export bundle files:", export_bundle["files"])
    print("Quant parity:", json.dumps(parity, indent=2))
    print("Summary ZIP (metadata/reports only, no duplicate GGUFs):", summary_zip, round(summary_zip.stat().st_size / 1e6, 2), "MB")
    if drive_export_sync is not None:
        print("Drive export sync files:", drive_export_sync["copied_files"], "skipped:", drive_export_sync["skipped_files"])"""
    )

    return nb.to_dict()


def build_all_notebooks(root: Path = ROOT, out_dir: Path | None = None) -> dict:
    """Build both DataPrep and Train notebooks and return paths and SHA-256 digests."""
    source_root = Path(root)
    target_root = Path(out_dir) if out_dir is not None else source_root
    target_root.mkdir(parents=True, exist_ok=True)
    dataprep_path = target_root / DATAPREP_BOOK
    train_path = target_root / TRAIN_BOOK

    dataprep_bytes = pretty(_build_dataprep_notebook(source_root)).encode("utf-8")
    train_bytes = pretty(_build_train_notebook(source_root)).encode("utf-8")

    dataprep_path.write_bytes(dataprep_bytes)
    train_path.write_bytes(train_bytes)

    return {
        "dataprep_path": str(dataprep_path),
        "dataprep_sha256": sha(dataprep_bytes),
        "train_path": str(train_path),
        "train_sha256": sha(train_bytes),
    }


def _eval_string_ast(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _eval_string_ast(node.left) + _eval_string_ast(node.right)
    raise ValueError(f"unsupported string AST node: {ast.dump(node)}")


def _extract_write_module_calls(tree: ast.Module) -> list[tuple[str, str, str]]:
    calls: list[tuple[str, str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "write_module":
            if len(node.args) != 3 or node.keywords:
                raise ValueError("write_module call must take exactly 3 positional arguments")
            name = ast.literal_eval(node.args[0])
            text = _eval_string_ast(node.args[1])
            digest = ast.literal_eval(node.args[2])
            if not isinstance(name, str) or not isinstance(digest, str):
                raise ValueError("write_module name and digest must be strings")
            calls.append((name, text, digest))
    return calls


def _extract_top_level_assigns(tree: ast.Module) -> dict[str, object]:
    values: dict[str, object] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            try:
                values[stmt.targets[0].id] = ast.literal_eval(stmt.value)
            except (ValueError, TypeError):
                pass
    return values


def verify_notebook_bundle(nb_path: Path, source_root: Path = ROOT) -> dict:
    """Validate nbformat 4 structure, ASTs, zero em-dashes, module hashes, and safe defaults."""
    notebook_path = Path(nb_path)
    src_root = Path(source_root)
    raw_text = notebook_path.read_bytes().decode("utf-8")
    em_dash_count = raw_text.count("\u2014")

    nb = parse(raw_text)
    if not isinstance(nb, dict) or nb.get("nbformat") != 4:
        raise ValueError(f"{notebook_path.name}: expected nbformat == 4")
    if not isinstance(nb.get("nbformat_minor"), int):
        raise ValueError(f"{notebook_path.name}: missing integer nbformat_minor")
    if not isinstance(nb.get("metadata"), dict):
        raise ValueError(f"{notebook_path.name}: missing metadata object")
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError(f"{notebook_path.name}: missing cells list")

    ast_valid = True
    clean_outputs = True
    embedded_modules: list[str] = []
    all_module_hashes_match = True
    first_code_assigns: dict[str, object] | None = None

    for cell in cells:
        if not isinstance(cell, dict):
            raise ValueError("invalid cell entry")
        ctype = cell.get("cell_type")
        if ctype not in ("markdown", "code", "raw"):
            raise ValueError(f"unsupported cell_type: {ctype!r}")
        if not isinstance(cell.get("metadata"), dict):
            raise ValueError("cell missing metadata dict")
        source_field = cell.get("source")
        if isinstance(source_field, list):
            src = "".join(source_field)
        elif isinstance(source_field, str):
            src = source_field
        else:
            raise ValueError("cell source must be list[str] or str")

        if ctype == "code":
            if cell.get("outputs") != [] or cell.get("execution_count") is not None:
                clean_outputs = False
            try:
                tree = ast.parse(src)
            except SyntaxError:
                ast_valid = False
                continue

            if first_code_assigns is None:
                first_code_assigns = _extract_top_level_assigns(tree)

            for mod_name, mod_text, mod_digest in _extract_write_module_calls(tree):
                embedded_modules.append(mod_name)
                mod_bytes = mod_text.encode("utf-8")
                if sha(mod_bytes) != mod_digest:
                    all_module_hashes_match = False
                disk_path = src_root / mod_name
                if not disk_path.is_file() or disk_path.read_bytes() != mod_bytes:
                    all_module_hashes_match = False

    if not embedded_modules:
        all_module_hashes_match = False

    is_train = notebook_path.name == TRAIN_BOOK or (
        first_code_assigns is not None and "STUDENT" in first_code_assigns
    )
    is_dataprep = notebook_path.name == DATAPREP_BOOK or (
        not is_train and first_code_assigns is not None and "INCLUDE_V21_TRAIN" in first_code_assigns
    )

    if is_train:
        if tuple(embedded_modules) != TRAIN_MODULES:
            all_module_hashes_match = False
        expected_train_defaults = {
            "STUDENT": "1.7b",
            "METHOD": "rslora",
            "PRECISION": "auto",
            "ENABLE_GKD": False,
            "ENABLE_GRPO": False,
            "ENABLE_QAT": False,
            "ALLOW_SEALED_TEST": False,
        }
        safe_defaults_verified = bool(
            first_code_assigns is not None
            and all(
                k in first_code_assigns
                and type(first_code_assigns[k]) is type(v)
                and first_code_assigns[k] == v
                for k, v in expected_train_defaults.items()
            )
        )
    elif is_dataprep:
        if tuple(embedded_modules) != DATAPREP_MODULES:
            all_module_hashes_match = False
        expected_dp_defaults = {
            "INCLUDE_V21_TRAIN": True,
            "ENABLE_EXTERNAL_SEEDS": False,
            "SEED": 2026,
        }
        safe_defaults_verified = bool(
            first_code_assigns is not None
            and all(
                k in first_code_assigns
                and type(first_code_assigns[k]) is type(v)
                and first_code_assigns[k] == v
                for k, v in expected_dp_defaults.items()
            )
        )
    else:
        safe_defaults_verified = False

    return {
        "path": str(notebook_path),
        "cell_count": len(cells),
        "em_dash_count": em_dash_count,
        "embedded_modules": embedded_modules,
        "all_module_hashes_match": all_module_hashes_match,
        "ast_valid": ast_valid,
        "clean_outputs": clean_outputs,
        "safe_defaults_verified": safe_defaults_verified,
    }


def main() -> int:
    built = build_all_notebooks(ROOT)
    dataprep_report = verify_notebook_bundle(Path(built["dataprep_path"]), source_root=ROOT)
    train_report = verify_notebook_bundle(Path(built["train_path"]), source_root=ROOT)
    for rep in (dataprep_report, train_report):
        if (
            rep["em_dash_count"] != 0
            or not rep["all_module_hashes_match"]
            or not rep["ast_valid"]
            or not rep["clean_outputs"]
            or not rep["safe_defaults_verified"]
        ):
            raise RuntimeError(f"Notebook verification failed: {rep}")
    sys.stdout.write(
        pretty(
            {
                "built": built,
                "dataprep_verification": dataprep_report,
                "train_verification": train_report,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
