"""Build the zero-GPU 1-click Colab notebook to convert Drive merged_hf weights to GGUF."""
from __future__ import annotations

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from build_notebooks import _NotebookBuilder, verify_notebook_bundle
from contract import ROOT, pretty, sha

EXPORT_BOOK = "PromptOptimiser-Export-GGUF.ipynb"
EXPORT_MODULES: tuple[str, ...] = (
    "contract.py",
    "metrics.py",
    "verifier.py",
    "export_runtime.py",
)


def _build_export_notebook(source_root: Path) -> dict:
    nb = _NotebookBuilder("po-gguf")

    nb.md(
        """# PromptOptimiser: One-Click GGUF Export (CPU-Only, Zero Compute Units)

Converts your already-trained `merged_hf` weights on Google Drive into ready-to-run **`Q4_K_M` (~1.1 GB)** and **`Q8_0` (~1.8 GB)** GGUF files plus `Modelfile`, `prompt_optimiser.gbnf`, `runtime_metadata.json`, and verified `SHA256SUMS`.

**How to run:**
1. Upload this notebook to Google Colab on a standard **CPU runtime** (no GPU needed).
2. Click **Runtime -> Run all** and accept the Google Drive mount prompt.
3. Wait ~5 minutes. Your quantized GGUFs and verified `SHA256SUMS` are synced atomically back to `/content/drive/MyDrive/PromptOptimiser_Pinnacle/exports/1.7b-bf16-rslora-v3-e2-s42/`.
4. Download the `.gguf`, `Modelfile`, `prompt_optimiser.gbnf`, and `SHA256SUMS` to your machine and run `scripts/setup_ollama.ps1` (or `.sh`)."""
    )

    nb.code(
        """RUN_NAME = "1.7b-bf16-rslora-v3-e2-s42"
DRIVE_ROOT = "/content/drive/MyDrive/PromptOptimiser_Pinnacle"
MERGED_HF_OVERRIDE = None      # Optional explicit path to a local or Drive merged_hf directory
QUANTS = ("Q8_0", "Q4_K_M")    # Q4_K_M (~1.1 GB default) and Q8_0 (~1.8 GB near-lossless)
LLAMACPP_DIR = "/content/llama.cpp"
LOCAL_WORK_DIR = "/content/gguf_work"
RUN_SMOKE_TEST = True          # Runs 5 live greedy probes with GBNF grammar via llama-cli
SYNC_TO_DRIVE = True"""
    )

    nb.md(
        """## 1. Mount Drive & Extract Verified Export Modules

Mounts Google Drive on Colab and writes SHA-256-verified copies of `contract.py`, `metrics.py`, `verifier.py`, and `export_runtime.py`."""
    )

    nb.code(
        """from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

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

HOME = Path("/content") if Path("/content").is_dir() else Path.cwd()
LAB = HOME / "prompt_optimiser_export_lab"
LAB.mkdir(parents=True, exist_ok=True)
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))


def write_module(name, text, digest):
    content = text.encode("utf-8")
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("Embedded source change in " + name)
    (LAB / name).write_bytes(content)


def run_cmd(cmd, cwd=None):
    print("+", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


print("Export workspace:", LAB)"""
    )

    nb.embed_modules(EXPORT_MODULES, source_root)

    nb.md(
        """## 2. Build `llama.cpp` Converter & Quantizer (CPU)

Installs lightweight Python conversion packages (`gguf`, `sentencepiece`, `protobuf`) without touching preinstalled PyTorch, clones `ggml-org/llama.cpp`, and compiles only `llama-quantize` and `llama-cli`."""
    )

    nb.code(
        """import importlib.util

needed = []
for mod, pkg in (("gguf", "gguf"), ("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf")):
    if importlib.util.find_spec(mod) is None:
        needed.append(pkg)
if needed:
    run_cmd([sys.executable, "-m", "pip", "install", "-q", *needed])

llama_dir = Path(LLAMACPP_DIR)
if not (llama_dir / "convert_hf_to_gguf.py").is_file():
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])

quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
cli_bin = llama_dir / "build" / "bin" / "llama-cli"
if not (quant_bin.is_file() and cli_bin.is_file()):
    run_cmd(["cmake", "-B", str(llama_dir / "build"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"], cwd=llama_dir)
    jobs = str(max(2, os.cpu_count() or 2))
    run_cmd(
        ["cmake", "--build", str(llama_dir / "build"), "--config", "Release", "--target", "llama-quantize", "llama-cli", "-j", jobs],
        cwd=llama_dir,
    )

print("llama-quantize:", quant_bin)
print("llama-cli     :", cli_bin)"""
    )

    nb.md(
        """## 3. Copy `merged_hf` to Local SSD, Convert to GGUF & Write Verified Bundle

Copies `merged_hf` off Google Drive FUSE onto fast local disk, converts `F16` -> `Q8_0` and `Q4_K_M`, deletes the temporary `F16` file, and writes `Modelfile`, `prompt_optimiser.gbnf`, `runtime_metadata.json`, and `SHA256SUMS`."""
    )

    nb.code(
        """import export_runtime

drive_root = Path(DRIVE_ROOT).expanduser()
drive_export_dir = drive_root / "exports" / RUN_NAME
if MERGED_HF_OVERRIDE:
    src_hf = Path(MERGED_HF_OVERRIDE).expanduser()
else:
    candidates = [
        drive_export_dir / "merged_hf",
        drive_root / RUN_NAME / "merged_hf",
        drive_root / RUN_NAME / "model",
    ]
    src_hf = next((c for c in candidates if (c / "config.json").is_file()), None)
    if src_hf is None:
        raise FileNotFoundError(
            "Could not locate merged_hf with config.json under: " + ", ".join(map(str, candidates))
        )

work_dir = Path(LOCAL_WORK_DIR)
local_hf = work_dir / "merged_hf"
local_out = work_dir / "export"
local_hf.mkdir(parents=True, exist_ok=True)
local_out.mkdir(parents=True, exist_ok=True)

print("Staging merged_hf from:", src_hf)
for item in sorted(src_hf.iterdir()):
    if item.is_file() and not item.name.endswith((".tmp", ".part")):
        dest = local_hf / item.name
        if not dest.is_file() or dest.stat().st_size != item.stat().st_size:
            shutil.copy2(item, dest)

bundle = export_runtime.export_gguf_via_llamacpp(
    hf_dir=local_hf,
    out_dir=local_out,
    quants=tuple(QUANTS),
    llamacpp_dir=llama_dir,
    model_name=RUN_NAME,
)
print("Generated GGUF bundle:")
for rel, sz in bundle["file_sizes"].items():
    print(f"  {rel:45s} {sz / 1e6:8.2f} MB  sha256={bundle['sha256'][rel][:16]}...")"""
    )

    nb.md(
        """## 4. Live 5-Probe GBNF Smoke Test (`llama-cli`) & Atomic Drive Sync

Runs 5 real non-thinking Qwen3 probes against the quantized `Q4_K_M` GGUF with `prompt_optimiser.gbnf` enforced, verifies every response passes `contract.check_response()`, and syncs all artifacts atomically back to Google Drive."""
    )

    nb.code(
        """import contract

def _format_qwen3_nonthinking(x: dict) -> str:
    msgs = contract.messages(x)
    return (
        "<|im_start|>system\\n"
        + msgs[0]["content"]
        + "<|im_end|>\\n<|im_start|>user\\n"
        + msgs[1]["content"]
        + "<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
    )

if RUN_SMOKE_TEST:
    default_gguf = local_out / bundle["default_gguf"]
    gbnf_path = local_out / "prompt_optimiser.gbnf"
    probes = [
        ("scope", contract.packet("unchanged except under `src/ui`", history=[{"role": "user", "text": "Please standardize naming across the whole tree."}])),
        ("optionality", contract.packet("a diagram is fine too", history=[{"role": "user", "text": "Compare streaming and batch in a table."}])),
        ("unavailable_file", contract.packet("copy the red rows from the screenshot into a table", attachments=[{"name": "chart.png", "state": "local"}])),
        ("option_b", contract.packet("yes, B. don't touch the API", history=[{"role": "user", "text": "Choose a way to split the report."}, {"role": "assistant", "text": "A. by customer. B. by region. Also change the API."}])),
        ("chat", contract.packet("looks good")),
    ]
    print(f"Running 5 live GBNF smoke probes on {default_gguf.name}...")
    for label, pkt in probes:
        prompt_text = _format_qwen3_nonthinking(pkt)
        proc = subprocess.run(
            [
                str(cli_bin),
                "-m", str(default_gguf),
                "--grammar-file", str(gbnf_path),
                "--temp", "0",
                "--top-k", "1",
                "-n", "192",
                "-c", "2048",
                "-ngl", "0",
                "--no-display-prompt",
                "--simple-io",
                "-p", prompt_text,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        raw = proc.stdout.strip()
        start_idx = raw.find("{")
        end_idx = raw.rfind("}")
        json_raw = raw[start_idx : end_idx + 1] if (start_idx >= 0 and end_idx > start_idx) else raw
        parsed = contract.check_response(contract.parse(json_raw))
        print(f"  [{label:16s}] PASS -> {json.dumps(parsed, ensure_ascii=False)}")

if SYNC_TO_DRIVE and Path("/content/drive/MyDrive").is_dir():
    drive_export_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for rel in list(bundle["files"]) + ["SHA256SUMS"]:
        src = local_out / rel
        dst = drive_export_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / (dst.name + ".part")
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        copied += 1
    print(f"Synced {copied} verified export files to Drive: {drive_export_dir}")
    print("\\nNext step on your laptop:")
    print(f"  1. Download {bundle['default_gguf']}, Modelfile, prompt_optimiser.gbnf, and SHA256SUMS from Drive.")
    print("  2. Run: .\\\\scripts\\\\setup_ollama.ps1 -BundleDir <download-folder>")"""
    )

    return nb.to_dict()


def build_export_notebook(root: Path = ROOT, out_dir: Path | None = None) -> dict:
    source_root = Path(root)
    target_root = Path(out_dir) if out_dir is not None else source_root
    target_root.mkdir(parents=True, exist_ok=True)
    export_path = target_root / EXPORT_BOOK
    nb_bytes = pretty(_build_export_notebook(source_root)).encode("utf-8")
    export_path.write_bytes(nb_bytes)
    return {
        "export_path": str(export_path),
        "export_sha256": sha(nb_bytes),
    }


def main() -> None:
    built = build_export_notebook(ROOT)
    ver = verify_notebook_bundle(Path(built["export_path"]), source_root=ROOT)
    print(pretty({"built": built, "verification": ver}))
    if not (
        ver["em_dash_count"] == 0
        and ver["all_module_hashes_match"]
        and ver["ast_valid"]
        and ver["clean_outputs"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
