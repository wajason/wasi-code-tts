"""Automated privacy, anonymization, and release-hygiene audit for WASI-Code-TTS.

Generic identity & secret patterns only. Pass WASI_TTS_DENYLIST=/path/to/denylist.txt
to audit against an external private denylist kept outside this repository.
"""
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN = [
    re.compile(r"/" + r"(?:home|Users)/[A-Za-z0-9_.-]+/"),
    re.compile(r"[A-Za-z]:" + r"\\Users\\"),
    re.compile(r"\b140\.116\.\d+\.\d+\b"),
    re.compile(r"\b(?:ghp|gho|hf)_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\b[\w.+-]+@(?:[\w-]+\.)+edu(?:\.[a-z]{2})?\b", re.I),
]
_deny = os.environ.get("WASI_TTS_DENYLIST")
if _deny and Path(_deny).is_file():
    FORBIDDEN += [
        re.compile(ln.strip(), re.I)
        for ln in Path(_deny).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


class TestReleaseHygiene(unittest.TestCase):
    def test_no_forbidden_strings_in_tree(self):
        hits = []
        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv"}
        binary_exts = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".pyc"}
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file() or any(d in skip_dirs for d in p.parts):
                continue
            if p.suffix.lower() in binary_exts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN:
                m = pat.search(txt)
                if m:
                    hits.append((str(p.relative_to(ROOT)), pat.pattern, m.group(0)))
        self.assertEqual(hits, [], f"Privacy/hygiene audit FAILED: {hits[:10]}")

    def test_no_course_notebooks_or_competition_data(self):
        forbidden_exts = {".ipynb", ".csv", ".pt", ".pth", ".pkl", ".db", ".zip"}
        found = [
            str(p.relative_to(ROOT))
            for p in ROOT.rglob("*")
            if p.is_file() and ".git" not in p.parts and p.suffix.lower() in forbidden_exts
        ]
        # Allow code_sources.csv manifest only
        found = [f for f in found if f != "code_sources.csv"]
        self.assertEqual(found, [], f"Disallowed notebook/competition files found: {found}")


if __name__ == "__main__":
    unittest.main()
