"""Google Drive and local Hugging Face model cache discovery and validation."""
from collections import deque
import json
import os
from pathlib import Path, PurePosixPath

from contract import parse, sha

MODEL_SPECS: dict[str, dict] = {
    "0.6b": {
        "repo": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 1024,
        "num_hidden_layers": 28,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "total_params_b": 0.596,
        "non_emb_params_b": 0.440,
        "chat_template_sha256_prefix": "a55ee1b16601",
    },
    "1.7b": {
        "repo": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 2048,
        "num_hidden_layers": 28,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "total_params_b": 1.721,
        "non_emb_params_b": 1.409,
        "chat_template_sha256_prefix": "a55ee1b16601",
    },
    "teacher_4b": {
        "repo": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 2560,
        "num_hidden_layers": 36,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "total_params_b": 4.022,
        "non_emb_params_b": 3.634,
        "chat_template_sha256_prefix": "64f85b198065",
    },
    "teacher_8b": {
        "repo": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 4096,
        "num_hidden_layers": 36,
        "vocab_size": 151936,
        "tie_word_embeddings": False,
        "total_params_b": 8.191,
        "non_emb_params_b": 6.946,
        "chat_template_sha256_prefix": "a55ee1b16601",
    },
}

_CONFIG_FIELDS = (
    "architectures",
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "tie_word_embeddings",
)

_SKIP_DIR_NAMES = frozenset({".git", "__pycache__", "node_modules", ".venv"})


def _is_valid_hf_blob_symlink(file_path: Path, model_dir: Path) -> bool:
    """Allow standard HF Hub symlinks `models--*/snapshots/<rev>/* -> ../../blobs/<hash>` only."""
    try:
        if not file_path.is_symlink() or model_dir.is_symlink():
            return False
        snapshots_dir = model_dir.parent
        repo_cache_dir = snapshots_dir.parent
        if snapshots_dir.name != "snapshots" or not repo_cache_dir.name.startswith("models--"):
            return False
        if snapshots_dir.is_symlink() or repo_cache_dir.is_symlink():
            return False
        blobs_dir = repo_cache_dir / "blobs"
        if blobs_dir.is_symlink() or not blobs_dir.exists() or not blobs_dir.is_dir():
            return False
        resolved_model = model_dir.resolve(strict=True)
        resolved_parent = file_path.parent.resolve(strict=True)
        if resolved_parent != resolved_model and not resolved_parent.is_relative_to(resolved_model):
            return False
        resolved_blobs = blobs_dir.resolve(strict=True)
        resolved_target = file_path.resolve(strict=True)
        if resolved_target == resolved_blobs or not resolved_target.is_relative_to(resolved_blobs):
            return False
        return resolved_target.is_file()
    except OSError:
        return False


def _is_regular_file(path: Path, model_dir: Path | None = None) -> bool:
    try:
        if path.is_symlink():
            base_dir = model_dir if model_dir is not None else path.parent
            return _is_valid_hf_blob_symlink(path, base_dir)
        return path.exists() and path.is_file()
    except OSError:
        return False


def _safe_file_size(path: Path) -> tuple[int | None, str | None]:
    try:
        return path.stat().st_size, None
    except OSError as exc:
        return None, f"cannot stat {path.name}: {exc}"


def _resolve_safe_shard(model_dir: Path, shard_name: object) -> tuple[Path | None, str | None]:
    if not isinstance(shard_name, str) or not shard_name.strip():
        return None, f"invalid shard filename: {shard_name!r}"
    if "\\" in shard_name or shard_name.startswith(("/", "\\")):
        return None, f"unsafe shard path (path traversal rejected): {shard_name!r}"
    if len(shard_name) >= 2 and shard_name[1] == ":":
        return None, f"unsafe shard path (path traversal rejected): {shard_name!r}"
    posix_path = PurePosixPath(shard_name)
    if posix_path.is_absolute() or Path(shard_name).is_absolute():
        return None, f"unsafe shard path (path traversal rejected): {shard_name!r}"
    parts = posix_path.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None, f"unsafe shard path (path traversal rejected): {shard_name!r}"

    current = model_dir
    for idx, part in enumerate(parts):
        current = current / part
        is_leaf = idx == len(parts) - 1
        try:
            is_link = current.is_symlink()
        except OSError as exc:
            return None, f"cannot inspect shard path {shard_name!r}: {exc}"
        if is_link:
            if is_leaf and _is_valid_hf_blob_symlink(current, model_dir):
                return current, None
            return None, f"shard path contains symlink: {shard_name!r}"

    try:
        resolved_root = model_dir.resolve()
        resolved_shard = current.resolve()
    except OSError as exc:
        return None, f"cannot resolve shard path {shard_name!r}: {exc}"
    if resolved_shard == resolved_root or not resolved_shard.is_relative_to(resolved_root):
        return None, f"unsafe shard path (path traversal rejected): {shard_name!r}"
    return current, None


def _validate_config(model_dir: Path, spec: dict) -> list[str]:
    config_path = model_dir / "config.json"
    try:
        if config_path.is_symlink() and not _is_valid_hf_blob_symlink(config_path, model_dir):
            return ["config.json is a symlink"]
    except OSError as exc:
        return [f"cannot inspect config.json: {exc}"]
    if not _is_regular_file(config_path, model_dir):
        return ["missing config.json"]

    try:
        cfg = parse(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        return [f"invalid config.json: {exc}"]

    if not isinstance(cfg, dict):
        return ["invalid config.json: expected JSON object"]

    errors: list[str] = []
    for field in _CONFIG_FIELDS:
        expected = spec[field]
        actual = cfg.get(field)
        if type(actual) is not type(expected) or actual != expected:
            errors.append(f"{field} mismatch: expected {expected!r}, got {actual!r}")
    return errors


def _validate_tokenizer(model_dir: Path, spec: dict) -> list[str]:
    errors: list[str] = []
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if not _is_regular_file(tok_cfg_path, model_dir):
        errors.append("missing tokenizer_config.json")
    else:
        try:
            tok_cfg = parse(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"invalid tokenizer_config.json: {exc}")
            tok_cfg = None

        if tok_cfg is not None and not isinstance(tok_cfg, dict):
            errors.append("invalid tokenizer_config.json: expected JSON object")
            tok_cfg = None

        expected_tpl = spec.get("chat_template_sha256_prefix")
        jinja_path = model_dir / "chat_template.jinja"
        jinja_is_bad_link = False
        try:
            if jinja_path.is_symlink() and not _is_valid_hf_blob_symlink(jinja_path, model_dir):
                jinja_is_bad_link = True
                errors.append("chat_template.jinja is a symlink")
        except OSError as exc:
            jinja_is_bad_link = True
            errors.append(f"cannot inspect chat_template.jinja: {exc}")

        if not jinja_is_bad_link and _is_regular_file(jinja_path, model_dir):
            actual_tpl = chat_template_sha_prefix(model_dir)
            if actual_tpl != expected_tpl:
                errors.append(
                    f"chat_template mismatch: expected {expected_tpl!r}, got {actual_tpl!r}"
                )
        elif isinstance(tok_cfg, dict) and "chat_template" in tok_cfg:
            tpl_val = tok_cfg.get("chat_template")
            actual_tpl = sha(tpl_val)[:12] if isinstance(tpl_val, str) else None
            if actual_tpl != expected_tpl:
                errors.append(
                    f"chat_template mismatch: expected {expected_tpl!r}, got {actual_tpl!r}"
                )

    has_fast_tok = _is_regular_file(model_dir / "tokenizer.json", model_dir)
    has_bpe_pair = _is_regular_file(model_dir / "vocab.json", model_dir) and _is_regular_file(
        model_dir / "merges.txt", model_dir
    )
    if not (has_fast_tok or has_bpe_pair):
        errors.append("missing tokenizer files (expected tokenizer.json or vocab.json and merges.txt)")
    return errors


def _validate_weights(model_dir: Path) -> list[str]:
    index_path = model_dir / "model.safetensors.index.json"
    try:
        index_is_symlink = index_path.is_symlink()
        index_exists = index_path.exists()
    except OSError as exc:
        return [f"cannot inspect model.safetensors.index.json: {exc}"]

    if index_is_symlink and not _is_valid_hf_blob_symlink(index_path, model_dir):
        return ["model.safetensors.index.json is a symlink"]
    if index_exists:
        if not _is_regular_file(index_path, model_dir):
            return ["invalid model.safetensors.index.json: not a file"]
        try:
            index_data = parse(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
            return [f"invalid model.safetensors.index.json: {exc}"]

        if not isinstance(index_data, dict) or not isinstance(index_data.get("weight_map"), dict):
            return ["invalid model.safetensors.index.json: missing weight_map"]
        weight_map = index_data["weight_map"]
        if not weight_map:
            return ["invalid model.safetensors.index.json: empty weight_map"]

        errors: list[str] = []
        seen_shards: set[str] = set()
        for tensor_name, shard_val in sorted(weight_map.items(), key=lambda kv: str(kv[0])):
            if not isinstance(shard_val, str):
                errors.append(f"invalid shard filename for {tensor_name!r}: {shard_val!r}")
                continue
            seen_shards.add(shard_val)

        for shard_name in sorted(seen_shards):
            shard_path, path_err = _resolve_safe_shard(model_dir, shard_name)
            if path_err is not None:
                errors.append(path_err)
                continue
            assert shard_path is not None
            if not _is_regular_file(shard_path, model_dir):
                errors.append(f"missing shard: {shard_name}")
                continue
            size, stat_err = _safe_file_size(shard_path)
            if stat_err is not None:
                errors.append(f"unreadable shard {shard_name}: {stat_err}")
            elif size is None or size <= 0:
                errors.append(f"empty shard (0 bytes): {shard_name}")
        return errors

    single_weights = model_dir / "model.safetensors"
    try:
        single_is_symlink = single_weights.is_symlink()
    except OSError as exc:
        return [f"cannot inspect model.safetensors: {exc}"]
    if single_is_symlink and not _is_valid_hf_blob_symlink(single_weights, model_dir):
        return ["model.safetensors is a symlink"]
    if not _is_regular_file(single_weights, model_dir):
        return ["missing weight file: model.safetensors"]
    size, stat_err = _safe_file_size(single_weights)
    if stat_err is not None:
        return [f"unreadable weight file: {stat_err}"]
    if size is None or size <= 0:
        return ["empty weight file (0 bytes): model.safetensors"]
    return []


def chat_template_sha_prefix(path: Path) -> str | None:
    """Return the 12-char SHA-256 prefix of a model's chat template if present."""
    model_dir = Path(path)
    jinja_path = model_dir / "chat_template.jinja"
    if _is_regular_file(jinja_path, model_dir):
        try:
            return sha(jinja_path.read_text(encoding="utf-8"))[:12]
        except (OSError, UnicodeDecodeError):
            return None

    tok_cfg_path = model_dir / "tokenizer_config.json"
    if _is_regular_file(tok_cfg_path, model_dir):
        try:
            tok_cfg = parse(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
            return None
        if isinstance(tok_cfg, dict) and isinstance(tok_cfg.get("chat_template"), str):
            return sha(tok_cfg["chat_template"])[:12]
    return None


def validate_model_dir(path: Path, spec_key: str) -> tuple[bool, list[str]]:
    """Validate that a cached model directory matches the pinned MODEL_SPECS entry."""
    if spec_key not in MODEL_SPECS:
        return False, [f"unknown model spec: {spec_key!r}"]

    model_dir = Path(path)
    try:
        if model_dir.is_symlink():
            return False, [f"model directory is a symlink: {model_dir}"]
        if not model_dir.exists() or not model_dir.is_dir():
            return False, [f"model directory does not exist: {model_dir}"]
    except OSError as exc:
        return False, [f"cannot inspect model directory {model_dir}: {exc}"]

    spec = MODEL_SPECS[spec_key]
    errors: list[str] = []
    errors.extend(_validate_config(model_dir, spec))
    errors.extend(_validate_tokenizer(model_dir, spec))
    errors.extend(_validate_weights(model_dir))
    return len(errors) == 0, errors


def _should_skip_dir(dir_path: Path) -> bool:
    if dir_path.is_symlink():
        return True
    name = dir_path.name
    return name in _SKIP_DIR_NAMES or name.startswith("checkpoint-")


def discover_cached_model(search_roots: list[Path], spec_key: str, max_depth: int = 5) -> Path | None:
    """Scan search_roots up to max_depth and return the first valid cached model directory."""
    if spec_key not in MODEL_SPECS or max_depth < 0:
        return None

    pinned_revision = MODEL_SPECS[spec_key]["revision"]
    candidates: list[Path] = []

    for raw_root in search_roots:
        root = Path(raw_root)
        if _should_skip_dir(root) or not root.exists() or not root.is_dir():
            continue

        queue: deque[tuple[Path, int]] = deque([(root, 0)])
        while queue:
            current, depth = queue.popleft()
            if _is_regular_file(current / "config.json", current):
                candidates.append(current)
            if depth >= max_depth:
                continue
            try:
                children = sorted(current.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for entry in children:
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    continue
                if is_dir and not _should_skip_dir(entry):
                    queue.append((entry, depth + 1))

    candidates.sort(key=lambda d: (0 if d.name == pinned_revision else 1, d.as_posix()))

    seen_resolved: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        ok, _ = validate_model_dir(candidate, spec_key)
        if ok:
            return candidate
    return None


def _default_search_roots() -> list[Path]:
    roots: list[Path] = [
        Path("/content/drive/MyDrive/models"),
        Path("/content/drive/MyDrive/LLMs"),
        Path("/content/drive/MyDrive/huggingface"),
        Path("/content/drive/MyDrive/PromptOptimiser_Pinnacle/models"),
        Path("/content/models"),
        Path("/kaggle/input"),
        Path("/kaggle/working/models"),
    ]
    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    if hf_hub_cache:
        roots.append(Path(hf_hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
        roots.append(Path(hf_home))
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def resolve_model_source(spec_key: str, search_roots: list[Path] | None = None) -> dict:
    """Resolve whether a pinned model spec is served from Drive/local cache or Hugging Face Hub."""
    if spec_key not in MODEL_SPECS:
        raise ValueError(f"unknown model spec: {spec_key!r}")

    spec = MODEL_SPECS[spec_key]
    combined: list[Path] = []
    seen_keys: set[str] = set()
    for raw_root in (list(search_roots) if search_roots is not None else []) + _default_search_roots():
        root = Path(raw_root)
        key = str(root)
        if key not in seen_keys:
            seen_keys.add(key)
            combined.append(root)
    cached_dir = discover_cached_model(combined, spec_key)
    return {
        "spec_key": spec_key,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "local_path": str(cached_dir) if cached_dir is not None else None,
        "source": "drive_cache" if cached_dir is not None else "huggingface_hub",
    }
