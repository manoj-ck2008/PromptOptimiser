"""Quantized GGUF export, GBNF grammar, Ollama Modelfile, and parity check."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import ACTIONS, SYSTEM, pretty, require, sha
from verifier import score_semantic_suite

_TEMP_SUFFIXES = (".tmp", ".part")
_ACTION_ALTERNATIVES = " | ".join(rf'"\"{act}\""' for act in ACTIONS)

# Strict llama.cpp GBNF grammar matching {"action":"draft|ask|chat|mode_exit","text":"..."}
# with exact double-quoted keys, proper JSON string escaping, no unescaped control chars,
# no extra keys, and no markdown wrappers.
GBNF_GRAMMAR: str = (
    r'root ::= "{\"action\":" action ",\"text\":" json-string "}"' + "\n"
    f"action ::= {_ACTION_ALTERNATIVES}\n"
    r'json-string ::= "\"" json-char+ "\""' + "\n"
    r'json-char ::= [^"\\\x00-\x1f\x7f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex)' + "\n"
    r"hex ::= [0-9a-fA-F]" + "\n"
)

_REQUIRED_PARITY_METRICS = ("semantic_pass", "action_accuracy")
_OPTIONAL_QUAD_METRICS = ("all_four_actions", "all_four_semantic_pass")


def _validate_gguf_filename(gguf_filename: str) -> str:
    if not isinstance(gguf_filename, str) or not gguf_filename:
        raise ValueError("gguf_filename must be a non-empty string")
    if gguf_filename != gguf_filename.strip():
        raise ValueError(f"gguf_filename must not have leading/trailing whitespace: {gguf_filename!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in gguf_filename):
        raise ValueError(f"gguf_filename contains control characters: {gguf_filename!r}")
    if "/" in gguf_filename or "\\" in gguf_filename or ".." in gguf_filename or ":" in gguf_filename:
        raise ValueError(f"unsafe gguf_filename (path traversal rejected): {gguf_filename!r}")
    if gguf_filename in (".", "..") or Path(gguf_filename).name != gguf_filename:
        raise ValueError(f"unsafe gguf_filename: {gguf_filename!r}")
    return gguf_filename


def _validate_quant_name(quant: str) -> str:
    if not isinstance(quant, str) or not quant or quant != quant.strip():
        raise ValueError(f"invalid quant name: {quant!r}")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in quant):
        raise ValueError(f"invalid quant name: {quant!r}")
    if "/" in quant or "\\" in quant or ".." in quant or ":" in quant:
        raise ValueError(f"unsafe quant name: {quant!r}")
    return quant


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_temp_name(name: str) -> bool:
    return name.endswith(_TEMP_SUFFIXES)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def render_modelfile(
    gguf_filename: str,
    system_prompt: str = SYSTEM,
    num_ctx: int = 2048,
    num_predict: int = 256,
) -> str:
    """Render an Ollama Modelfile with greedy decoding and an escaped SYSTEM prompt."""
    safe_gguf = _validate_gguf_filename(gguf_filename)
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt must be a non-empty string")
    if not isinstance(num_ctx, int) or isinstance(num_ctx, bool) or num_ctx <= 0:
        raise ValueError(f"num_ctx must be a positive integer, got {num_ctx!r}")
    if not isinstance(num_predict, int) or isinstance(num_predict, bool) or num_predict <= 0:
        raise ValueError(f"num_predict must be a positive integer, got {num_predict!r}")

    safe_system = system_prompt.replace('"""', r'\"\"\"')
    if safe_system.endswith('"'):
        safe_system = safe_system[:-1] + r'\"'

    return (
        "# Qwen3 non-thinking invocation: run with `ollama run <model> --think=false` "
        'or pass `"think": false` in Ollama API requests.\n'
        f"FROM ./{safe_gguf}\n"
        "PARAMETER temperature 0\n"
        "PARAMETER top_k 1\n"
        'PARAMETER stop "<|im_end|>"\n'
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER num_predict {num_predict}\n"
        f'SYSTEM """{safe_system}"""\n'
    )


def write_runtime_bundle(
    out_dir: Path,
    model_name: str,
    gguf_filename: str,
    extra_files: list[Path] | None = None,
) -> dict:
    """Write GBNF grammar, Ollama Modelfile, runtime metadata, and SHA256SUMS atomically."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    safe_gguf = _validate_gguf_filename(gguf_filename)
    modelfile_text = render_modelfile(safe_gguf)

    out_root = Path(out_dir)
    if out_root.is_symlink():
        raise ValueError(f"out_dir must not be a symlink: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)
    resolved_out = out_root.resolve()
    sums_resolved = (resolved_out / "SHA256SUMS")

    validated_extras: list[Path] = []
    if extra_files is not None:
        for raw_extra in extra_files:
            extra_path = Path(raw_extra)
            if not extra_path.is_absolute() and not extra_path.exists() and (out_root / extra_path).exists():
                candidate = out_root / extra_path
            else:
                candidate = extra_path
            if candidate.is_symlink():
                raise ValueError(f"extra_files entry must not be a symlink: {raw_extra}")
            if not candidate.exists():
                raise FileNotFoundError(f"extra_files entry does not exist: {raw_extra}")
            if not candidate.is_file():
                raise ValueError(f"extra_files entry is not a regular file: {raw_extra}")
            resolved_cand = candidate.resolve()
            if not resolved_cand.is_relative_to(resolved_out) or resolved_cand == resolved_out:
                raise ValueError(f"extra_files entry must reside inside out_dir: {raw_extra}")
            if resolved_cand == sums_resolved:
                raise ValueError("SHA256SUMS cannot be listed in extra_files")
            validated_extras.append(resolved_cand)

    metadata = {
        "model_name": model_name,
        "gguf_filename": safe_gguf,
        "system_sha256": sha(SYSTEM),
        "gbnf_sha256": sha(GBNF_GRAMMAR),
        "recommended_decode": "greedy/256",
        "enable_thinking": False,
        "ollama_cli_flags": ["--think=false"],
    }

    _write_bytes_atomic(out_root / "prompt_optimiser.gbnf", GBNF_GRAMMAR.encode("utf-8"))
    _write_bytes_atomic(out_root / "Modelfile", modelfile_text.encode("utf-8"))
    _write_bytes_atomic(out_root / "runtime_metadata.json", pretty(metadata).encode("utf-8"))

    discovered: dict[str, Path] = {}
    for current, dirnames, filenames in os.walk(out_root, followlinks=False):
        current_path = Path(current)
        dirnames[:] = sorted(
            d for d in dirnames if not _is_temp_name(d) and not (current_path / d).is_symlink()
        )
        for fname in sorted(filenames):
            if _is_temp_name(fname):
                continue
            fpath = current_path / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            if fpath.resolve() == sums_resolved:
                continue
            rel = fpath.relative_to(out_root).as_posix()
            discovered[rel] = fpath

    for resolved_extra in validated_extras:
        rel = resolved_extra.relative_to(resolved_out).as_posix()
        discovered.setdefault(rel, resolved_extra)

    sha256_map = {rel: _sha256_file(fpath) for rel, fpath in sorted(discovered.items())}
    sums_body = "".join(f"{digest}  {rel}\n" for rel, digest in sorted(sha256_map.items()))
    _write_bytes_atomic(out_root / "SHA256SUMS", sums_body.encode("utf-8"))

    sorted_files = sorted(sha256_map.keys())
    return {
        "out_dir": str(out_root),
        "files": sorted_files,
        "sha256": {rel: sha256_map[rel] for rel in sorted_files},
    }


def check_quant_parity(
    bf16_summary: dict,
    quant_summary: dict,
    max_drop: float = 0.005,
) -> dict:
    """Compare quantized evaluation metrics against bf16 baseline and flag QAT only above max_drop."""
    require(isinstance(bf16_summary, dict), "bf16_summary must be a dict")
    require(isinstance(quant_summary, dict), "quant_summary must be a dict")
    require(_is_finite_number(max_drop) and float(max_drop) >= 0.0, f"invalid max_drop: {max_drop!r}")
    max_drop_f = float(max_drop)

    deltas: dict[str, float] = {}
    for metric in _REQUIRED_PARITY_METRICS:
        bf16_val = bf16_summary.get(metric)
        quant_val = quant_summary.get(metric)
        require(_is_finite_number(bf16_val), f"bf16_summary missing numeric {metric}")
        require(_is_finite_number(quant_val), f"quant_summary missing numeric {metric}")
        deltas[metric] = round(float(quant_val) - float(bf16_val), 6)

    for metric in _OPTIONAL_QUAD_METRICS:
        bf16_val = bf16_summary.get(metric)
        quant_val = quant_summary.get(metric)
        if bf16_val is not None and quant_val is not None:
            require(_is_finite_number(bf16_val), f"bf16_summary invalid {metric}")
            require(_is_finite_number(quant_val), f"quant_summary invalid {metric}")
            deltas[metric] = round(float(quant_val) - float(bf16_val), 6)

    worst_drop = min(deltas.values())
    recommend_qat = bool(worst_drop < -max_drop_f)
    return {
        "deltas": deltas,
        "worst_drop": worst_drop,
        "max_drop": max_drop_f,
        "parity_passed": not recommend_qat,
        "recommend_qat": recommend_qat,
    }


def check_quant_parity_from_rows(
    rows: list[dict],
    bf16_outputs: list[dict],
    quant_outputs: list[dict],
    max_drop: float = 0.005,
    nli_scorer=None,
) -> dict:
    """Score aligned bf16/quantized outputs via verifier.score_semantic_suite and check parity."""
    bf16_summary = score_semantic_suite(rows, bf16_outputs, nli_scorer=nli_scorer)
    quant_summary = score_semantic_suite(rows, quant_outputs, nli_scorer=nli_scorer)
    parity = check_quant_parity(bf16_summary, quant_summary, max_drop=max_drop)
    return {
        "bf16_summary": bf16_summary,
        "quant_summary": quant_summary,
        **parity,
    }


def _locate_llamacpp_tools(llamacpp_dir: Path | None) -> tuple[Path, Path]:
    if llamacpp_dir is not None:
        base_dir = Path(llamacpp_dir)
        if not base_dir.is_dir():
            raise FileNotFoundError(f"llamacpp_dir does not exist: {base_dir}")
        converter = base_dir / "convert_hf_to_gguf.py"
        if not converter.is_file():
            raise FileNotFoundError(f"convert_hf_to_gguf.py not found in {base_dir}")

        quant_candidates = (
            base_dir / "llama-quantize",
            base_dir / "llama-quantize.exe",
            base_dir / "build" / "bin" / "llama-quantize",
            base_dir / "build" / "bin" / "llama-quantize.exe",
            base_dir / "build" / "llama-quantize",
            base_dir / "build" / "llama-quantize.exe",
            base_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        )
        for cand in quant_candidates:
            if cand.is_file():
                return converter, cand
        raise FileNotFoundError(f"llama-quantize binary not found under {base_dir}")

    env_dir = os.environ.get("LLAMACPP_DIR")
    search_dirs = [Path(env_dir)] if env_dir else []
    search_dirs.extend([Path("/content/llama.cpp"), Path.cwd() / "llama.cpp"])
    for cand_dir in search_dirs:
        if cand_dir.is_dir():
            try:
                return _locate_llamacpp_tools(cand_dir)
            except FileNotFoundError:
                pass

    which_conv = shutil.which("convert_hf_to_gguf.py")
    which_quant = shutil.which("llama-quantize")
    if which_conv and which_quant:
        return Path(which_conv), Path(which_quant)

    raise FileNotFoundError(
        "llama.cpp tools not found; pass llamacpp_dir containing convert_hf_to_gguf.py and llama-quantize"
    )


def export_gguf_via_llamacpp(
    hf_dir: Path,
    out_dir: Path,
    quants: tuple[str, ...] = ("Q8_0", "Q4_K_M"),
    llamacpp_dir: Path | None = None,
    model_name: str | None = None,
) -> dict:
    """Convert a merged HF model to f16 GGUF, quantize requested targets, and bundle runtime files."""
    hf_root = Path(hf_dir)
    if not hf_root.is_dir() or not (hf_root / "config.json").is_file():
        raise FileNotFoundError(f"Hugging Face model config.json not found in {hf_root}")

    quants_list = [_validate_quant_name(q) for q in quants]
    if not quants_list:
        raise ValueError("quants must contain at least one quantization target")

    if model_name is not None:
        model_slug = _validate_gguf_filename(model_name)
    else:
        model_slug = hf_root.resolve().name or "prompt-optimiser"

    converter_path, quantize_path = _locate_llamacpp_tools(llamacpp_dir)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    f16_quants = [q for q in quants_list if q.lower() == "f16"]
    keep_f16 = bool(f16_quants)
    f16_label = f16_quants[0] if f16_quants else "F16"
    f16_path = out_root / f"{model_slug}-{f16_label}.gguf"

    executed_commands: list[list[str]] = []
    exported_by_quant: dict[str, Path] = {}

    convert_cmd = [
        sys.executable,
        str(converter_path),
        str(hf_root),
        "--outfile",
        str(f16_path),
        "--outtype",
        "f16",
    ]
    executed_commands.append(convert_cmd)
    subprocess.run(convert_cmd, check=True)
    if not f16_path.is_file() or f16_path.stat().st_size <= 0:
        raise FileNotFoundError(f"convert_hf_to_gguf.py did not produce {f16_path}")

    try:
        for quant in quants_list:
            if quant.lower() == "f16":
                exported_by_quant[quant] = f16_path
                continue
            quant_path = out_root / f"{model_slug}-{quant}.gguf"
            quant_cmd = [str(quantize_path), str(f16_path), str(quant_path), quant]
            executed_commands.append(quant_cmd)
            subprocess.run(quant_cmd, check=True)
            if not quant_path.is_file() or quant_path.stat().st_size <= 0:
                raise FileNotFoundError(f"llama-quantize did not produce {quant_path}")
            exported_by_quant[quant] = quant_path
    finally:
        if not keep_f16 and f16_path.exists():
            f16_path.unlink()

    exported_paths = list(exported_by_quant.values())
    if "Q4_K_M" in exported_by_quant:
        default_gguf = exported_by_quant["Q4_K_M"].name
    elif "Q8_0" in exported_by_quant:
        default_gguf = exported_by_quant["Q8_0"].name
    else:
        default_gguf = exported_paths[-1].name

    bundle = write_runtime_bundle(
        out_root,
        model_name=model_slug,
        gguf_filename=default_gguf,
        extra_files=exported_paths,
    )

    artifacts = {
        path.name: {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": bundle["sha256"][path.name],
        }
        for path in exported_paths
    }
    file_sizes = {rel: (out_root / rel).stat().st_size for rel in bundle["files"]}

    return {
        "out_dir": bundle["out_dir"],
        "model_name": model_slug,
        "default_gguf": default_gguf,
        "artifacts": artifacts,
        "file_sizes": file_sizes,
        "sha256": bundle["sha256"],
        "files": bundle["files"],
        "commands": executed_commands,
    }
