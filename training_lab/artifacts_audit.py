"""Audit local training artifact ZIPs and Colab Drive run directories."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import zipfile

from contract import ROOT, parse, pretty, read_split, sha
from metrics import grade, scores

ZIP_GLOB = "PromptOptimiser-*-s*-b*-*.zip"
REQUIRED_CKPT_STATE = ("optimizer.pt", "trainer_state.json", "scheduler.pt")
REQUIRED_CKPT_WEIGHTS = (
    "adapter_model.safetensors",
    "model.safetensors",
    "model.safetensors.index.json",
)
TEMP_SUFFIXES = (".part", ".tmp")


def _is_temp_name(name: str) -> bool:
    return name.endswith(TEMP_SUFFIXES)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_sort_key(name: str) -> tuple[int, int, str]:
    suffix = name.split("-", 1)[1] if "-" in name else ""
    if suffix.isdigit():
        return (0, int(suffix), name)
    return (1, 0, name)


def _is_nonempty_regular_file(path: Path) -> bool:
    try:
        return not path.is_symlink() and path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _validate_sharded_checkpoint_index(ckpt_dir: Path, index_path: Path) -> bool:
    if not _is_nonempty_regular_file(index_path):
        return False
    try:
        index_data = parse(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(index_data, dict):
        return False
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return False

    try:
        resolved_ckpt = ckpt_dir.resolve()
    except OSError:
        return False

    seen_shards: set[str] = set()
    for shard_val in weight_map.values():
        if not isinstance(shard_val, str) or not shard_val.strip():
            return False
        seen_shards.add(shard_val)

    for shard_name in sorted(seen_shards):
        if _is_temp_name(shard_name):
            return False
        if "\\" in shard_name or shard_name.startswith(("/", "\\")):
            return False
        if len(shard_name) >= 2 and shard_name[1] == ":":
            return False
        posix_path = PurePosixPath(shard_name)
        if posix_path.is_absolute() or Path(shard_name).is_absolute():
            return False
        parts = posix_path.parts
        if not parts or any(part in ("", ".", "..") or _is_temp_name(part) for part in parts):
            return False
        current = ckpt_dir
        for part in parts:
            current = current / part
            try:
                if current.is_symlink():
                    return False
            except OSError:
                return False
        try:
            resolved_shard = current.resolve()
        except OSError:
            return False
        if resolved_shard == resolved_ckpt or not resolved_shard.is_relative_to(resolved_ckpt):
            return False
        if not _is_nonempty_regular_file(current):
            return False
    return True


def _is_complete_checkpoint(ckpt_dir: Path) -> bool:
    try:
        if ckpt_dir.is_symlink() or not ckpt_dir.is_dir():
            return False
    except OSError:
        return False

    for name in REQUIRED_CKPT_STATE:
        if not _is_nonempty_regular_file(ckpt_dir / name):
            return False

    try:
        state_obj = parse((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(state_obj, dict):
        return False

    if _is_nonempty_regular_file(ckpt_dir / "adapter_model.safetensors"):
        return True
    if _is_nonempty_regular_file(ckpt_dir / "model.safetensors"):
        return True
    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.exists():
        return _validate_sharded_checkpoint_index(ckpt_dir, index_path)
    return False


def _iter_regular_files(run_dir: Path) -> list[Path]:
    collected: list[Path] = []
    for current, dirnames, filenames in os.walk(run_dir, followlinks=False):
        current_path = Path(current)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not _is_temp_name(d) and not (current_path / d).is_symlink()
        )
        for fname in sorted(filenames):
            if _is_temp_name(fname):
                continue
            candidate = current_path / fname
            if not candidate.is_symlink() and candidate.is_file():
                collected.append(candidate)
    collected.sort(key=lambda p: p.relative_to(run_dir).as_posix())
    return collected


def _adapter_is_ready(run_dir: Path) -> bool:
    adapter_dir = run_dir / "adapter"
    if not adapter_dir.is_dir() or adapter_dir.is_symlink():
        return False
    config = adapter_dir / "adapter_config.json"
    if not config.is_file() or config.is_symlink():
        return False
    for weight_name in ("adapter_model.safetensors", "adapter_model.bin"):
        weight_path = adapter_dir / weight_name
        if weight_path.is_file() and not weight_path.is_symlink():
            return True
    return False


def inspect_drive_run(run_dir: Path, archive_dir: Path | None = None) -> dict:
    """Inspect a Colab Drive run directory and optionally verify a read-only copy."""
    run_path = Path(run_dir)
    archive_path = Path(archive_dir) if archive_dir is not None else None
    if not run_path.exists() or not run_path.is_dir() or run_path.is_symlink():
        return {
            "exists": False,
            "run_dir": str(run_path),
            "files": [],
            "complete_checkpoints": [],
            "incomplete_checkpoints": [],
            "latest_complete_checkpoint": None,
            "adapter_ready": False,
            "archived_to": None,
            "archived_verified": False,
        }

    files: list[dict] = []
    for file_path in _iter_regular_files(run_path):
        rel = file_path.relative_to(run_path).as_posix()
        files.append(
            {
                "path": rel,
                "bytes": file_path.stat().st_size,
                "sha256": _sha256_file(file_path),
            }
        )

    checkpoint_dirs = sorted(
        (
            entry
            for entry in run_path.iterdir()
            if entry.is_dir()
            and not entry.is_symlink()
            and entry.name.startswith("checkpoint-")
        ),
        key=lambda p: _checkpoint_sort_key(p.name),
    )

    complete_checkpoints: list[str] = []
    incomplete_checkpoints: list[str] = []
    for ckpt in checkpoint_dirs:
        if _is_complete_checkpoint(ckpt):
            complete_checkpoints.append(ckpt.name)
        else:
            incomplete_checkpoints.append(ckpt.name)

    archived_to: str | None = None
    archived_verified = False
    if archive_path is not None:
        archive_path.mkdir(parents=True, exist_ok=True)
        all_verified = True
        for entry in files:
            src = run_path / entry["path"]
            dst = archive_path / entry["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            if _sha256_file(dst) != entry["sha256"]:
                all_verified = False
        archived_to = str(archive_path)
        archived_verified = all_verified

    return {
        "exists": True,
        "run_dir": str(run_path),
        "files": files,
        "complete_checkpoints": complete_checkpoints,
        "incomplete_checkpoints": incomplete_checkpoints,
        "latest_complete_checkpoint": complete_checkpoints[-1] if complete_checkpoints else None,
        "adapter_ready": _adapter_is_ready(run_path),
        "archived_to": archived_to,
        "archived_verified": archived_verified,
    }


def _find_zip_member(zf: zipfile.ZipFile, filename: str) -> str | None:
    suffix = "/" + filename
    for name in zf.namelist():
        if name == filename or name.endswith(suffix):
            return name
    return None


def _read_zip_json(zf: zipfile.ZipFile, filename: str) -> dict | None:
    member = _find_zip_member(zf, filename)
    if member is None:
        return None
    return parse(zf.read(member).decode("utf-8"))


def _read_zip_jsonl(zf: zipfile.ZipFile, filename: str) -> list[dict] | None:
    member = _find_zip_member(zf, filename)
    if member is None:
        return None
    lines = zf.read(member).decode("utf-8").splitlines()
    return [parse(line) for line in lines if line.strip()]


def _find_zip_by_suffix(zip_paths: list[Path], suffix: str) -> Path | None:
    for zp in zip_paths:
        if zp.name.endswith(suffix):
            return zp
    return None


def _audit_smoke_parity(zip_paths: list[Path]) -> dict | None:
    train_zip = _find_zip_by_suffix(zip_paths, "smoke-s42-b2-train-dev.zip")
    compare_zip = _find_zip_by_suffix(zip_paths, "smoke-s42-b2-compare-dev.zip")
    if train_zip is None or compare_zip is None:
        return None

    with zipfile.ZipFile(train_zip, "r") as z_train, zipfile.ZipFile(compare_zip, "r") as z_cmp:
        train_rows = _read_zip_jsonl(z_train, "adapter-dev-16.jsonl")
        compare_rows = _read_zip_jsonl(z_cmp, "adapter-dev-16.jsonl")
        train_summary = _read_zip_json(z_train, "adapter-dev-16.json")
        compare_summary = _read_zip_json(z_cmp, "adapter-dev-16.json")

    if train_rows is None or compare_rows is None:
        return None

    compare_by_id = {row["id"]: row for row in compare_rows}
    diffs = sum(
        1
        for row in train_rows
        if row["id"] not in compare_by_id or row["raw"] != compare_by_id[row["id"]]["raw"]
    )
    return {
        "total": len(train_rows),
        "diffs": diffs,
        "train_summary": train_summary,
        "compare_summary": compare_summary,
    }


def _audit_pilot_dev_128(zip_paths: list[Path], data_root: Path) -> dict | None:
    pilot_zip = _find_zip_by_suffix(zip_paths, "pilot-s42-b2-train-dev.zip") or _find_zip_by_suffix(
        zip_paths, "pilot-s42-b2-compare-challenge.zip"
    )
    if pilot_zip is None:
        return None

    with zipfile.ZipFile(pilot_zip, "r") as zp:
        outputs = _read_zip_jsonl(zp, "adapter-dev-128.jsonl")
        fit_json = _read_zip_json(zp, "fit.json") or {}
        run_json = _read_zip_json(zp, "run.json") or {}

    if outputs is None:
        return None

    dev_by_id = {row["id"]: row for row in read_split("dev", data_root)}
    aligned_rows = [dev_by_id[out["id"]] for out in outputs]
    reproduced = scores(aligned_rows, outputs)

    quads: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for row, out in zip(aligned_rows, outputs):
        if row.get("quad"):
            quads[row["quad"]].append((row, grade(row, out["raw"])))

    complete_quads_map = {qid: items for qid, items in quads.items() if len(items) == 4}
    by_kind: dict[str, list[dict]] = defaultdict(list)
    quad_individual_correct = 0
    quad_individual_total = 0
    for items in complete_quads_map.values():
        for row, graded in items:
            quad_individual_total += 1
            if graded["action_ok"]:
                quad_individual_correct += 1
            by_kind[row["kind"]].append(graded)

    by_kind_quads = {
        kind: {
            "n": len(items),
            "correct": sum(1 for g in items if g["action_ok"]),
            "accuracy": round(sum(1 for g in items if g["action_ok"]) / len(items), 5),
        }
        for kind, items in sorted(by_kind.items())
    }

    fit_metrics = {
        "train_runtime": fit_json.get("metrics", {}).get("train_runtime"),
        "peak_allocated_bytes": fit_json.get("peak_allocated_bytes"),
        "gpu": run_json.get("gpu"),
        "steps": fit_json.get("steps"),
        "best_eval_loss": fit_json.get("best_eval_loss"),
        "train_loss": fit_json.get("metrics", {}).get("train_loss"),
    }

    return {
        "source_zip": pilot_zip.name,
        "n": reproduced["n"],
        "action_accuracy": reproduced["action_accuracy"],
        "macro_f1": reproduced["macro_f1"],
        "checklist_proxy": reproduced["checklist_proxy"],
        "draft_lock_recall": reproduced["draft_lock_recall"],
        "forbidden_hits": reproduced["forbidden_hits"],
        "new_literal_warnings": reproduced["new_literal_warnings"],
        "complete_quads": reproduced["complete_quads"],
        "all_four_actions": reproduced["all_four_actions"],
        "all_four_proxy": reproduced["all_four_proxy"],
        "quad_individual_correct": quad_individual_correct,
        "quad_individual_total": quad_individual_total,
        "quad_individual_accuracy": (
            round(quad_individual_correct / quad_individual_total, 5)
            if quad_individual_total
            else None
        ),
        "by_kind_quads": by_kind_quads,
        "per_action": reproduced["per_action"],
        "confusion": reproduced["confusion"],
        "fit_metrics": fit_metrics,
    }


def _audit_pilot_challenge_24(zip_paths: list[Path], data_root: Path) -> dict | None:
    challenge_zip = _find_zip_by_suffix(zip_paths, "pilot-s42-b2-compare-challenge.zip")
    if challenge_zip is None:
        return None

    with zipfile.ZipFile(challenge_zip, "r") as zp:
        outputs = _read_zip_jsonl(zp, "adapter-challenge-24.jsonl")

    if outputs is None:
        return None

    challenge_by_id = {row["id"]: row for row in read_split("challenge", data_root)}
    aligned_rows = [challenge_by_id[out["id"]] for out in outputs]
    reproduced = scores(aligned_rows, outputs)

    ask_stats = reproduced["per_action"]["ask"]
    ask_correct = reproduced["confusion"].get("ask", {}).get("ask", 0)
    ask_total = ask_stats["n"]

    failures = []
    for row, out in zip(aligned_rows, outputs):
        graded = grade(row, out["raw"])
        if not graded["action_ok"]:
            failures.append(
                {
                    "id": row["id"],
                    "expected_action": row["y"]["action"],
                    "predicted_action": graded["pred"],
                    "message": row["x"]["message"],
                    "gold_text": row["y"]["text"],
                    "pred_raw": out["raw"],
                }
            )

    return {
        "source_zip": challenge_zip.name,
        "n": reproduced["n"],
        "action_accuracy": reproduced["action_accuracy"],
        "macro_f1": reproduced["macro_f1"],
        "checklist_proxy": reproduced["checklist_proxy"],
        "draft_lock_recall": reproduced["draft_lock_recall"],
        "forbidden_hits": reproduced["forbidden_hits"],
        "new_literal_warnings": reproduced["new_literal_warnings"],
        "ask_correct": ask_correct,
        "ask_total": ask_total,
        "ask_recall": ask_stats["recall"],
        "per_action": reproduced["per_action"],
        "confusion": reproduced["confusion"],
        "failures": failures,
    }


def audit_local_zips(root: Path, data_dir: Path | None = None) -> dict:
    """Audit run ZIP archives in root and reproduce baseline smoke/pilot metrics."""
    root_path = Path(root)
    if data_dir is not None:
        data_root = Path(data_dir)
    elif (root_path / "training_lab" / "data").is_dir():
        data_root = root_path / "training_lab" / "data"
    else:
        data_root = ROOT / "data"

    zip_paths = sorted(root_path.glob(ZIP_GLOB), key=lambda p: p.name)
    zips = []
    for zp in zip_paths:
        with zipfile.ZipFile(zp, "r") as zf:
            member_count = len(zf.namelist())
        zips.append(
            {
                "name": zp.name,
                "bytes": zp.stat().st_size,
                "sha256": _sha256_file(zp),
                "member_count": member_count,
            }
        )

    return {
        "zips": zips,
        "smoke_reload_parity": _audit_smoke_parity(zip_paths),
        "pilot_dev_128": _audit_pilot_dev_128(zip_paths, data_root),
        "pilot_challenge_24": _audit_pilot_challenge_24(zip_paths, data_root),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit local PromptOptimiser ZIP artifacts and optional Colab Drive run."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT.parent,
        help="Workspace root directory containing PromptOptimiser-*.zip archives.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JSON manifest path.",
    )
    parser.add_argument(
        "--drive-run",
        type=Path,
        default=None,
        help="Optional Colab Drive run directory to inspect.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Optional local archive directory to copy Drive run artifacts into.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional override for frozen v2.1 data directory.",
    )
    args = parser.parse_args(argv)

    manifest = {
        "root": str(Path(args.root).resolve()),
        "manifest_schema": "colab_baseline_manifest.v1",
        "local_audit": audit_local_zips(args.root, data_dir=args.data_dir),
        "drive_run": (
            inspect_drive_run(args.drive_run, archive_dir=args.archive_dir)
            if args.drive_run is not None
            else None
        ),
    }
    manifest["manifest_sha256"] = sha(pretty({k: v for k, v in manifest.items() if k != "manifest_sha256"}))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pretty(manifest), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
