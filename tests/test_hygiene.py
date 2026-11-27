"""Repository hygiene and clean-room guard tests."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("local-mac-home-path", re.compile(r"/Users/[A-Za-z0-9_.-]+/")),
    ("private-money-repo-ref", re.compile(r"\b(?:money/lab|savings/simulate|ai_internet_analog)\b")),
    ("private-tax-wrapper", re.compile(r"\b(?:VUAG\.L|SMGB\.L|DEXUSUK|Trading\s*212)\b")),
    (
        "api-key-literal",
        re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|ghp_[A-Za-z0-9]{30,})\b"),
    ),
]

TEXT_EXTENSIONS = {".py", ".md", ".toml", ".sh", ".json", ".jsonl", ".csv", ".txt", ".yml", ".yaml"}


def _repo_files() -> list[Path]:
    """Return tracked + untracked non-ignored text files (excluding corpus raw LLM text)."""
    git_dir = ROOT / ".git"
    if git_dir.exists():
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        rels = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        candidates = [ROOT / r for r in rels]
    else:
        candidates = [p for p in ROOT.rglob("*") if p.is_file()]

    out: list[Path] = []
    for p in candidates:
        if not p.exists() or p.is_symlink():
            continue
        rel = p.relative_to(ROOT)
        if any(
            part in {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", "data"}
            for part in rel.parts
        ):
            continue
        if p.name == "test_hygiene.py":
            continue
        if p.suffix in TEXT_EXTENSIONS or p.name in {"pre-commit", "LICENSE"}:
            out.append(p)
    return sorted(out)


def test_clean_room_english_and_no_private_leaks() -> None:
    violations: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8", errors="ignore")
        if CJK_RE.search(text):
            violations.append(f"{rel}: contains CJK characters")
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(text):
                violations.append(f"{rel}: matched forbidden pattern '{label}'")
    assert not violations, "Repository hygiene violations:\n" + "\n".join(violations)
