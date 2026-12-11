#!/usr/bin/env python3
"""Privacy check for commits, CI and the history (stdlib only, Python 3.9+).

Rejects: image and video files (except approved assets under ``docs/assets/``,
which are still limited to 1 MB), ``.env`` files, macOS ``.DS_Store``, files over
1 MB, strings that look like credentials or tokens, private IP addresses and
home-directory paths. Optional extra terms (regex, one per line) are read from
``private/denylist.local.txt`` if that file exists; it is gitignored on purpose.

    python3 tools/privacy_check.py            # staged files (pre-commit hook)
    python3 tools/privacy_check.py --all      # every tracked file (CI)
    python3 tools/privacy_check.py --history  # every file in every commit
    python3 tools/privacy_check.py --worktree # tracked + untracked, not ignored

A line that contains the marker ``privacy-check: allow`` is skipped by the
content patterns (for clearly fake test credentials). Exit code 1 on findings.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1024 * 1024
ALLOW_MARKER = "privacy-check: " + "allow"
BLOCKED_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif", ".raw",
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".h264", ".h265",
}
BLOCKED_NAMES = {".DS_Store"}
ASSET_DIR = "docs/assets/"  # README images; each one is added deliberately, after review
ASSET_SUFFIXES = {".gif", ".png", ".jpg", ".jpeg", ".webp", ".svg"}

_HOME = "/" + "Users" + "/"
CONTENT_PATTERNS = [
    ("home directory path", re.compile(re.escape(_HOME) + r"|[A-Za-z]:\\\\?Users\\\\?|/home/[a-z][a-z0-9_-]*/")),
    ("private IPv4 address", re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168|169\.254)\.\d{1,3}\.\d{1,3}(?![\d.])")),
    ("credentials in a URL", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@'\"]+:[^\s/@'\"]+@", re.I)),
    ("credential assignment", re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)\b['\"]?\s*[:=]\s*['\"][^'\"\s]{6,}['\"]")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("API key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("private key", re.compile("-----BEGIN [A-Z ]*" + "PRIVATE KEY-----")),
]


def git(*args: str, binary: bool = False):
    out = subprocess.run(["git", *args], check=True, capture_output=True)
    return out.stdout if binary else out.stdout.decode("utf-8", "replace")


def repo_root() -> Path:
    return Path(git("rev-parse", "--show-toplevel").strip())


def load_denylist(root: Path) -> list[re.Pattern[str]]:
    path = root / "private" / "denylist.local.txt"
    if not path.exists():
        return []
    pats = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            pats.append(re.compile(line, re.I))
    return pats


def is_asset(path: str) -> bool:
    return path.startswith(ASSET_DIR) and Path(path).suffix.lower() in ASSET_SUFFIXES


def check_name(path: str) -> list[str]:
    p = Path(path)
    problems = []
    if p.suffix.lower() in BLOCKED_SUFFIXES and not is_asset(path):
        problems.append("image or video file")
    if p.name in BLOCKED_NAMES:
        problems.append("macOS metadata file")
    if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
        problems.append("environment file (secrets)")
    return problems


def check_content(data: bytes, deny: list[re.Pattern[str]], asset: bool = False) -> list[str]:
    problems = []
    if len(data) > MAX_BYTES:
        problems.append(f"larger than 1 MB ({len(data)} bytes)")
    if asset and not data.lstrip().startswith(b"<"):
        return problems  # binary image in docs/assets/ (size checked above)
    if b"\0" in data[:8192]:
        return problems + ["binary file"]
    text = data.decode("utf-8", "replace")
    for no, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARKER in line:
            continue
        for label, pat in CONTENT_PATTERNS:
            if pat.search(line):
                problems.append(f"line {no}: {label}")
        for pat in deny:
            if pat.search(line):
                problems.append(f"line {no}: private term /{pat.pattern}/")
    return problems


def staged_files() -> list[tuple[str, bytes]]:
    names = [n for n in git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0") if n]
    return [(n, git("show", f":{n}", binary=True)) for n in names]


def tracked_files() -> list[tuple[str, bytes]]:
    names = [n for n in git("ls-files", "-z").split("\0") if n]
    return [(n, git("show", f":{n}", binary=True)) for n in names]


def worktree_files(root: Path) -> list[tuple[str, bytes]]:
    names = [n for n in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0") if n]
    return [(n, (root / n).read_bytes()) for n in names if (root / n).is_file()]


def history_files() -> list[tuple[str, bytes]]:
    seen: set[str] = set()
    result = []
    for line in git("rev-list", "--all", "--objects").splitlines():
        sha, _, name = line.partition(" ")
        if not name or sha in seen:
            continue
        if git("cat-file", "-t", sha).strip() != "blob":
            continue
        seen.add(sha)
        result.append((f"{name} ({sha[:10]})", git("cat-file", "blob", sha, binary=True)))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="every tracked file")
    mode.add_argument("--history", action="store_true", help="every file in every commit")
    mode.add_argument("--worktree", action="store_true", help="tracked and untracked (not ignored) files")
    args = ap.parse_args(argv)
    root = repo_root()
    deny = load_denylist(root)
    if args.history:
        files = history_files()
    elif args.all:
        files = tracked_files()
    elif args.worktree:
        files = worktree_files(root)
    else:
        files = staged_files()
    findings = 0
    for name, data in files:
        path = name.split(" (")[0]
        problems = check_name(path) + check_content(data, deny, asset=is_asset(path))
        for p in problems:
            findings += 1
            print(f"{name}: {p}")
    scope = "history" if args.history else "tracked" if args.all else "worktree" if args.worktree else "staged"
    extra = f", {len(deny)} private terms" if deny else ""
    print(f"privacy check ({scope}): {len(files)} file(s){extra}, {findings} finding(s)", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
