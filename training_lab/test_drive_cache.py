"""Unit tests for training_lab.drive_cache."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from drive_cache import (
    MODEL_SPECS,
    _default_search_roots,
    _is_valid_hf_blob_symlink,
    chat_template_sha_prefix,
    discover_cached_model,
    resolve_model_source,
    validate_model_dir,
)


def _write_fake_model(
    model_dir: Path,
    spec_key: str,
    *,
    sharded: bool = True,
    use_vocab_merges: bool = False,
    missing_shard: bool = False,
    empty_shard: bool = False,
    wrong_arch: bool = False,
    truncated_config: bool = False,
    missing_tokenizer: bool = False,
    traversal_shard: str | None = None,
) -> None:
    spec = MODEL_SPECS[spec_key]
    model_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "architectures": ["LlamaForCausalLM"] if wrong_arch else list(spec["architectures"]),
        "model_type": spec["model_type"],
        "hidden_size": spec["hidden_size"],
        "num_hidden_layers": spec["num_hidden_layers"],
        "vocab_size": spec["vocab_size"],
        "tie_word_embeddings": spec["tie_word_embeddings"],
    }
    if truncated_config:
        (model_dir / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"', encoding="utf-8")
    else:
        (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    if not missing_tokenizer:
        (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        if use_vocab_merges:
            (model_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (model_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        else:
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    if sharded:
        shard1 = "model-00001-of-00002.safetensors"
        shard2 = traversal_shard if traversal_shard is not None else "model-00002-of-00002.safetensors"
        index_obj = {"weight_map": {"model.embed_tokens.weight": shard1, "lm_head.weight": shard2}}
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj), encoding="utf-8")
        (model_dir / shard1).write_bytes(b"weights1")
        if traversal_shard is None and not missing_shard:
            (model_dir / shard2).write_bytes(b"" if empty_shard else b"weights2")
    else:
        if not missing_shard:
            (model_dir / "model.safetensors").write_bytes(b"" if empty_shard else b"single-weights")


class DriveCacheTests(unittest.TestCase):
    def test_model_specs_pin_exact_verified_qwen3_configs(self):
        self.assertEqual(set(MODEL_SPECS.keys()), {"0.6b", "1.7b", "teacher_4b", "teacher_8b"})
        self.assertEqual(MODEL_SPECS["0.6b"]["revision"], "c1899de289a04d12100db370d81485cdf75e47ca")
        self.assertEqual(MODEL_SPECS["1.7b"]["revision"], "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        self.assertEqual(MODEL_SPECS["teacher_4b"]["revision"], "cdbee75f17c01a7cc42f958dc650907174af0554")
        self.assertEqual(MODEL_SPECS["teacher_8b"]["revision"], "b968826d9c46dd6066d109eabc6255188de91218")
        self.assertTrue(MODEL_SPECS["0.6b"]["tie_word_embeddings"])
        self.assertTrue(MODEL_SPECS["1.7b"]["tie_word_embeddings"])
        self.assertTrue(MODEL_SPECS["teacher_4b"]["tie_word_embeddings"])
        self.assertFalse(MODEL_SPECS["teacher_8b"]["tie_word_embeddings"])
        self.assertEqual(MODEL_SPECS["teacher_4b"]["chat_template_sha256_prefix"], "64f85b198065")
        self.assertEqual(MODEL_SPECS["1.7b"]["chat_template_sha256_prefix"], "a55ee1b16601")

    def test_discovers_valid_hf_snapshot_and_flat_dir(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = (
                root
                / "hf_cache"
                / "models--Qwen--Qwen3-1.7B"
                / "snapshots"
                / MODEL_SPECS["1.7b"]["revision"]
            )
            _write_fake_model(snap, "1.7b", sharded=True)

            found_snap = discover_cached_model([root], "1.7b")
            self.assertEqual(found_snap, snap)

            resolved = resolve_model_source("1.7b", search_roots=[root])
            self.assertEqual(
                resolved,
                {
                    "spec_key": "1.7b",
                    "repo": "Qwen/Qwen3-1.7B",
                    "revision": MODEL_SPECS["1.7b"]["revision"],
                    "local_path": str(snap),
                    "source": "drive_cache",
                },
            )

            flat_root = Path(tmp) / "flat_models"
            flat_06 = flat_root / "qwen3-0.6b-local"
            _write_fake_model(flat_06, "0.6b", sharded=False, use_vocab_merges=True)
            found_flat = discover_cached_model([flat_root], "0.6b")
            self.assertEqual(found_flat, flat_06)

    def test_rejects_partial_or_wrong_arch_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            missing_shard_dir = root / "missing_shard"
            _write_fake_model(missing_shard_dir, "1.7b", missing_shard=True)
            ok, errs = validate_model_dir(missing_shard_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("missing shard" in e for e in errs), errs)

            empty_shard_dir = root / "empty_shard"
            _write_fake_model(empty_shard_dir, "1.7b", empty_shard=True)
            ok, errs = validate_model_dir(empty_shard_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("empty shard" in e for e in errs), errs)

            wrong_arch_dir = root / "wrong_arch"
            _write_fake_model(wrong_arch_dir, "1.7b", wrong_arch=True)
            ok, errs = validate_model_dir(wrong_arch_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("architecture" in e for e in errs), errs)

            truncated_dir = root / "truncated_cfg"
            _write_fake_model(truncated_dir, "1.7b", truncated_config=True)
            ok, errs = validate_model_dir(truncated_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("invalid config.json" in e for e in errs), errs)

            no_tok_dir = root / "missing_tok"
            _write_fake_model(no_tok_dir, "1.7b", missing_tokenizer=True)
            ok, errs = validate_model_dir(no_tok_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("tokenizer" in e for e in errs), errs)

            traversal_dir = root / "traversal_shard"
            (root / "outside.safetensors").write_bytes(b"escaped")
            _write_fake_model(traversal_dir, "1.7b", traversal_shard="../outside.safetensors")
            ok, errs = validate_model_dir(traversal_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("path traversal" in e for e in errs), errs)

            symlink_dir = root / "symlink_model"
            _write_fake_model(symlink_dir, "1.7b")
            orig_is_symlink = Path.is_symlink

            def fake_is_symlink(self_path: Path) -> bool:
                if self_path == symlink_dir:
                    return True
                return orig_is_symlink(self_path)

            with patch.object(Path, "is_symlink", fake_is_symlink):
                ok, errs = validate_model_dir(symlink_dir, "1.7b")
                self.assertFalse(ok)
                self.assertTrue(any("symlink" in e for e in errs), errs)
                self.assertIsNone(discover_cached_model([root], "1.7b"))

            empty_single_dir = root / "empty_single"
            _write_fake_model(empty_single_dir, "1.7b", sharded=False, empty_shard=True)
            ok, errs = validate_model_dir(empty_single_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("empty weight file" in e for e in errs), errs)

            wrong_spec_dir = root / "actually_06b"
            _write_fake_model(wrong_spec_dir, "0.6b", sharded=False)
            ok, errs = validate_model_dir(wrong_spec_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("hidden_size" in e for e in errs), errs)

            self.assertIsNone(discover_cached_model([empty_single_dir, wrong_spec_dir], "1.7b"))

    def test_rejects_unknown_spec_and_respects_max_depth(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            deep_dir = root / "a" / "b" / "c"
            _write_fake_model(deep_dir, "1.7b", sharded=False)

            self.assertIsNone(discover_cached_model([root], "1.7b", max_depth=2))
            self.assertEqual(discover_cached_model([root], "1.7b", max_depth=3), deep_dir)

            ok, errs = validate_model_dir(deep_dir, "unknown_model")
            self.assertFalse(ok)
            self.assertTrue(any("unknown model spec" in e for e in errs), errs)
            with self.assertRaises(ValueError):
                resolve_model_source("unknown_model", search_roots=[root])

    def test_prefers_exact_revision_snapshot_over_unpinned_dir(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Alphabetically earlier unpinned flat folder
            flat_dir = root / "aaa_unpinned_1.7b"
            _write_fake_model(flat_dir, "1.7b", sharded=False)

            pinned_dir = (
                root
                / "zzz_hf_cache"
                / "models--Qwen--Qwen3-1.7B"
                / "snapshots"
                / MODEL_SPECS["1.7b"]["revision"]
            )
            _write_fake_model(pinned_dir, "1.7b", sharded=True)

            found = discover_cached_model([root], "1.7b")
            self.assertEqual(found, pinned_dir)

    def test_skips_checkpoint_directories_and_resolves_fallback_to_hub(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for skipped_name in ("checkpoint-100", ".git", "__pycache__", "node_modules", ".venv"):
                _write_fake_model(root / skipped_name, "1.7b", sharded=False)

            self.assertIsNone(discover_cached_model([root], "1.7b"))
            with patch("drive_cache._default_search_roots", return_value=[]):
                resolved = resolve_model_source("1.7b", search_roots=[root])
            self.assertEqual(
                resolved,
                {
                    "spec_key": "1.7b",
                    "repo": "Qwen/Qwen3-1.7B",
                    "revision": MODEL_SPECS["1.7b"]["revision"],
                    "local_path": None,
                    "source": "huggingface_hub",
                },
            )

    def test_hf_hub_blob_symlinks_accepted_and_escaping_symlinks_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_dir = root / "hf_hub" / "models--Qwen--Qwen3-1.7B"
            blobs_dir = repo_dir / "blobs"
            snap_dir = repo_dir / "snapshots" / MODEL_SPECS["1.7b"]["revision"]
            blobs_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)

            spec = MODEL_SPECS["1.7b"]
            cfg_payload = json.dumps(
                {
                    "architectures": list(spec["architectures"]),
                    "model_type": spec["model_type"],
                    "hidden_size": spec["hidden_size"],
                    "num_hidden_layers": spec["num_hidden_layers"],
                    "vocab_size": spec["vocab_size"],
                    "tie_word_embeddings": spec["tie_word_embeddings"],
                }
            ).encode("utf-8")
            index_payload = json.dumps(
                {"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}
            ).encode("utf-8")

            blob_files = {
                "config.json": (blobs_dir / "blob_cfg", cfg_payload),
                "tokenizer_config.json": (blobs_dir / "blob_tokcfg", b"{}"),
                "tokenizer.json": (blobs_dir / "blob_tok", b"{}"),
                "model.safetensors.index.json": (blobs_dir / "blob_idx", index_payload),
                "model-00001-of-00001.safetensors": (blobs_dir / "blob_w1", b"weights-blob"),
            }
            for blob_path, data in blob_files.values():
                blob_path.write_bytes(data)

            outside_blob = root / "outside_secret.bin"
            outside_blob.write_bytes(b"outside")

            # Attempt real OS symlinks; fall back to mocked Path.is_symlink / Path.resolve on restricted Windows.
            symlinks_supported = True
            try:
                for fname, (blob_path, _) in blob_files.items():
                    (snap_dir / fname).symlink_to(Path("..") / ".." / "blobs" / blob_path.name)
            except (OSError, NotImplementedError):
                symlinks_supported = False

            if symlinks_supported:
                for fname in blob_files:
                    self.assertTrue(_is_valid_hf_blob_symlink(snap_dir / fname, snap_dir))
                ok, errs = validate_model_dir(snap_dir, "1.7b")
                self.assertTrue(ok, errs)
                self.assertEqual(discover_cached_model([root], "1.7b"), snap_dir)

                # Symlink escaping outside blobs/ must be strictly rejected.
                escape_snap = repo_dir / "snapshots" / "escaped-rev"
                escape_snap.mkdir(parents=True)
                for fname, (blob_path, _) in blob_files.items():
                    if fname == "model-00001-of-00001.safetensors":
                        (escape_snap / fname).symlink_to(outside_blob)
                    else:
                        (escape_snap / fname).symlink_to(Path("..") / ".." / "blobs" / blob_path.name)
                self.assertFalse(
                    _is_valid_hf_blob_symlink(escape_snap / "model-00001-of-00001.safetensors", escape_snap)
                )
                ok_esc, errs_esc = validate_model_dir(escape_snap, "1.7b")
                self.assertFalse(ok_esc)
                self.assertTrue(any("symlink" in e for e in errs_esc), errs_esc)
            else:
                # Fallback mock test when Windows lacks SeCreateSymbolicLinkPrivilege.
                link_targets: dict[Path, Path] = {}
                for fname, (blob_path, data) in blob_files.items():
                    fp = snap_dir / fname
                    fp.write_bytes(data)
                    link_targets[fp] = blob_path

                orig_is_symlink = Path.is_symlink
                orig_resolve = Path.resolve

                def fake_is_symlink(self_path: Path) -> bool:
                    if self_path in link_targets:
                        return True
                    return orig_is_symlink(self_path)

                def fake_resolve(self_path: Path, strict: bool = False) -> Path:
                    if self_path in link_targets:
                        return orig_resolve(link_targets[self_path], strict=strict)
                    return orig_resolve(self_path, strict=strict)

                with patch.object(Path, "is_symlink", fake_is_symlink), patch.object(Path, "resolve", fake_resolve):
                    for fname in blob_files:
                        self.assertTrue(_is_valid_hf_blob_symlink(snap_dir / fname, snap_dir))
                    ok, errs = validate_model_dir(snap_dir, "1.7b")
                    self.assertTrue(ok, errs)
                    self.assertEqual(discover_cached_model([root], "1.7b"), snap_dir)

                    # Pointing one symlink outside blobs/ must be rejected.
                    link_targets[snap_dir / "model-00001-of-00001.safetensors"] = outside_blob
                    self.assertFalse(
                        _is_valid_hf_blob_symlink(snap_dir / "model-00001-of-00001.safetensors", snap_dir)
                    )
                    ok_esc, errs_esc = validate_model_dir(snap_dir, "1.7b")
                    self.assertFalse(ok_esc)
                    self.assertTrue(any("symlink" in e for e in errs_esc), errs_esc)

    def test_chat_template_mismatch_and_stat_oserror_handled_gracefully(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Wrong chat_template in tokenizer_config.json (e.g., Base or wrong model variant) must fail.
            wrong_tpl_dir = root / "wrong_tpl"
            _write_fake_model(wrong_tpl_dir, "1.7b", sharded=False)
            (wrong_tpl_dir / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
                encoding="utf-8",
            )
            self.assertIsNotNone(chat_template_sha_prefix(wrong_tpl_dir))
            ok, errs = validate_model_dir(wrong_tpl_dir, "1.7b")
            self.assertFalse(ok)
            self.assertTrue(any("chat_template mismatch" in e for e in errs), errs)

            # Explicit null chat_template (as in base models) must also fail.
            null_tpl_dir = root / "null_tpl"
            _write_fake_model(null_tpl_dir, "1.7b", sharded=False)
            (null_tpl_dir / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": None}),
                encoding="utf-8",
            )
            ok_null, errs_null = validate_model_dir(null_tpl_dir, "1.7b")
            self.assertFalse(ok_null)
            self.assertTrue(any("chat_template mismatch" in e for e in errs_null), errs_null)

            # OSError during stat() on weight file must return (False, [...]) instead of raising.
            stat_err_dir = root / "stat_err"
            _write_fake_model(stat_err_dir, "1.7b", sharded=False)
            target_weights = stat_err_dir / "model.safetensors"
            orig_stat = Path.stat

            def failing_stat(self_path: Path, *args, **kwargs):
                if self_path == target_weights:
                    raise OSError("simulated Drive FUSE timeout")
                return orig_stat(self_path, *args, **kwargs)

            with patch.object(Path, "stat", failing_stat):
                ok_stat, errs_stat = validate_model_dir(stat_err_dir, "1.7b")
            self.assertFalse(ok_stat)
            self.assertTrue(
                any("cannot inspect" in e or "cannot stat" in e or "unreadable" in e for e in errs_stat),
                errs_stat,
            )

            # Also verify OSError specifically on size stat() (after is_symlink/is_file succeed).
            def failing_size_stat(self_path: Path, *args, **kwargs):
                if self_path == target_weights and kwargs.get("follow_symlinks", True):
                    # Let exists/is_file pass once? Patch _safe_file_size directly via stat call count.
                    failing_size_stat.calls += 1
                    if failing_size_stat.calls >= 3:
                        raise OSError("simulated size stat error")
                return orig_stat(self_path, *args, **kwargs)

            failing_size_stat.calls = 0
            with patch.object(Path, "stat", failing_size_stat):
                ok_sz, errs_sz = validate_model_dir(stat_err_dir, "1.7b")
            self.assertFalse(ok_sz)
            self.assertTrue(any("cannot stat" in e or "unreadable" in e for e in errs_sz), errs_sz)

    def test_default_roots_narrowed_and_always_appended_in_resolve_model_source(self):
        defaults = _default_search_roots()
        default_posix = [p.as_posix() for p in defaults]
        self.assertNotIn("/content/drive/MyDrive", default_posix)
        self.assertNotIn("/content/drive/Shareddrives", default_posix)
        self.assertIn("/content/drive/MyDrive/models", default_posix)
        self.assertIn("/kaggle/input", default_posix)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_drive = root / "empty_drive"
            empty_drive.mkdir()
            hf_home = root / "hf_home"
            cached = hf_home / "hub" / "models--Qwen--Qwen3-1.7B" / "snapshots" / MODEL_SPECS["1.7b"]["revision"]
            _write_fake_model(cached, "1.7b", sharded=False)

            with patch.dict(os.environ, {"HF_HOME": str(hf_home)}, clear=False):
                resolved = resolve_model_source("1.7b", search_roots=[empty_drive])
            self.assertEqual(resolved["source"], "drive_cache")
            self.assertEqual(resolved["local_path"], str(cached))


if __name__ == "__main__":
    unittest.main()
