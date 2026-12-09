#!/usr/bin/env python3
"""Check that the tracked files of this repository are fit for a public release.

Runs on a plain Python 3 without third-party packages and without cluster access. Exit status 0 means
every check passed; 1 means at least one finding (printed one per line).

    python3 scripts/ci/check_public_tree.py [--root DIR]

The checks are an explicit allowlist of top-level paths, a size limit, names of files that must never be
tracked, credential patterns, personal e-mail addresses and home-directory paths, and a tripwire for
unpublished campaign names on the website pages.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

TOP_LEVEL = {
    ".github", ".gitignore", "AUDIT_STATUS.md", "HANDOVER.md", "README.md", "audit", "checkpoints", "configs",
    "datasets", "docs", "networks", "published", "requirements-lock.txt", "requirements.txt", "scripts", "tests",
    "weaver-core",
}
MAX_BYTES = 8 * 1024 * 1024
SIZE_EXEMPT = ("checkpoints/pretrained/",)  # the supervising group's pretrained starting checkpoint
FORBIDDEN_NAME = re.compile(r"(^|/)(\.env(\..*)?|id_rsa.*|id_ed25519.*|.*\.pem|.*\.key|.*\.p12|credentials.*\.json)$")
FORBIDDEN_SUFFIX = (".root", ".onnx", ".h5", ".parquet", ".safetensors", ".npy", ".npz", ".zip", ".tar", ".tar.gz", ".zst")
CREDENTIALS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bghp_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"),
]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
EMAIL_OK = re.compile(r"(@users\.noreply\.github\.com$|@example\.(com|org)$|^git@github\.com$|\.service$)")
HOME_PATH = re.compile(r"/home/[a-z][a-z0-9_-]*/")
# Names of unpublished campaigns. They must not appear on the website pages or in the README.
UNPUBLISHED = re.compile(r"\b(E3|E3X|E3Q|e3branch|tailcmp|TailCmp)\b")
PAGE_FILES = re.compile(r"^(README\.md|docs/[^/]+\.(rst|inc|md)|docs/_extra/[^/]+\.html)$")


def tracked(root):
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=Path(__file__).resolve().parents[2])
    root = Path(ap.parse_args().root)
    findings = []
    files = tracked(root)
    for rel in files:
        top = rel.split("/")[0]
        if top not in TOP_LEVEL:
            findings.append(f"{rel}: top-level path '{top}' is not on the public allowlist")
        if FORBIDDEN_NAME.search(rel):
            findings.append(f"{rel}: file name looks like a credential or key")
        if rel.endswith(FORBIDDEN_SUFFIX) and not rel.startswith(("published/", "docs/_static/", "weaver-core/")):
            findings.append(f"{rel}: data or archive file type")
        path = root / rel
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > MAX_BYTES and not rel.startswith(SIZE_EXEMPT):
            findings.append(f"{rel}: {size} bytes exceeds the {MAX_BYTES} byte limit")
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pat in CREDENTIALS:
            if pat.search(text):
                findings.append(f"{rel}: credential pattern {pat.pattern[:28]}")
        for m in EMAIL.finditer(text):
            if not EMAIL_OK.search(m.group(0)) and not rel.startswith("weaver-core/"):
                findings.append(f"{rel}: e-mail address {m.group(0)}")
        if HOME_PATH.search(text) and not rel.startswith("weaver-core/"):
            findings.append(f"{rel}: home-directory path")
        if PAGE_FILES.match(rel):
            m = UNPUBLISHED.search(text)
            if m:
                findings.append(f"{rel}: unpublished campaign name '{m.group(0)}'")
    for f in sorted(set(findings)):
        print(f)
    print(f"checked {len(files)} tracked files: {len(set(findings))} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
