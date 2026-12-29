"""Pre-push privacy, secret, file-size, and hygiene audit for the public Git tree."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

BANNED_PATH_FRAGMENTS = (
    "private-corpus",
    "prompt_optimiser_dataset_gem1",
    "prompt-sample-arc7",
    "agent7_prompt_optimizer_dataset",
    "local_review/",
    ".private/",
    "gemini_review.md",
    "training_lab/runs/",
    "training_lab/staging/",
    "promptoptimiser-small-",
    "promptoptimiser-kit.zip",
)

SECRET_RE = re.compile(
    r"(?:sk[-_](?:live_|test_|proj-)[A-Za-z0-9_-]{16,}"
    r"|AIza[0-9A-Za-z_-]{30,}"
    r"|ghp_[A-Za-z0-9]{25,}"
    r"|github_pat_[A-Za-z0-9_]{30,}"
    r"|glpat-[A-Za-z0-9_-]{18,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)

MAX_FILE_BYTES = 45 * 1024 * 1024  # Keep well below GitHub's 50 MB warning / 100 MB hard limit
WIN_USER_PATH_RE = re.compile(r"C:[/\\]+Users[/\\]+[A-Za-z0-9._-]+", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@(?!example\.invalid|example\.com)[\w.-]+\.[a-z]{2,}\b", re.I)


def _candidate_files() -> list[Path]:
    git_dir = ROOT / ".git"
    if git_dir.is_dir():
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            capture_output=True,
            check=True,
        )
        rels = [p for p in proc.stdout.decode("utf-8").split("\x00") if p]
        return [ROOT / r for r in rels if (ROOT / r).is_file()]
    return [p for p in sorted(ROOT.rglob("*")) if p.is_file()]


def audit_tree(paths: list[Path] | None = None) -> dict:
    files = paths if paths is not None else _candidate_files()
    violations: list[str] = []
    warnings: list[str] = []
    checked = 0
    for fpath in files:
        rel = fpath.relative_to(ROOT).as_posix()
        rel_low = rel.lower()
        checked += 1

        for frag in BANNED_PATH_FRAGMENTS:
            if frag in rel_low:
                violations.append(f"BANNED_PATH: {rel} (matched {frag!r})")

        size = fpath.stat().st_size
        if size > MAX_FILE_BYTES:
            violations.append(f"OVERSIZED: {rel} ({size} bytes > {MAX_FILE_BYTES})")

        if fpath.suffix.lower() in (".py", ".md", ".json", ".jsonl", ".txt", ".ps1", ".sh", ".ipynb", ".gbnf"):
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            for m in SECRET_RE.finditer(text):
                token = m.group(0)
                if set(token[-12:]) == {"A"} or "ABCDEFGHIJ" in token or "REDACTED" in token:
                    continue
                violations.append(f"POSSIBLE_SECRET: {rel} ({token[:16]}...)")
            if rel != "scripts/verify_public_tree.py":
                for m in WIN_USER_PATH_RE.finditer(text):
                    warnings.append(f"LOCAL_USER_PATH: {rel} ({m.group(0)})")
                for m in EMAIL_RE.finditer(text):
                    warnings.append(f"EMAIL: {rel} ({m.group(0)})")

    return {"checked_files": checked, "violations": violations, "warnings": warnings, "passed": len(violations) == 0}


def main() -> int:
    report = audit_tree()
    print(f"Audited {report['checked_files']} public files -> passed={report['passed']} (warnings={len(report['warnings'])})")
    for w in report["warnings"][:25]:
        print("  WARN:", w)
    for v in report["violations"]:
        print("  FAIL:", v)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
