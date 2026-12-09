#!/usr/bin/env python3
"""Run the unit tests of a clean clone: everything except the ids listed in tests/ci_excluded.txt.

    python scripts/ci/run_tests.py

Prints the excluded ids with their reasons, then the usual unittest summary. Exit status is that of the run;
a listed id that no longer exists is reported as an error, so the list cannot go stale unnoticed.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def excluded():
    ids = {}
    for line in (ROOT / "tests/ci_excluded.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            test_id, _, reason = line.partition(" # ")
            ids[test_id.strip()] = reason.strip()
    return ids


def main():
    sys.path.insert(0, str(ROOT))
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    skip = excluded()
    tests = list(flatten(suite))
    present = {t.id() for t in tests}
    stale = sorted(set(skip) - present)
    for test_id in stale:
        print(f"ERROR: excluded test no longer exists: {test_id}")
    kept = unittest.TestSuite(t for t in tests if t.id() not in skip)
    print(f"excluded {len(present & set(skip))} of {len(tests)} tests (see tests/ci_excluded.txt):")
    for test_id in sorted(present & set(skip)):
        print(f"  - {test_id}  [{skip[test_id]}]")
    result = unittest.TextTestRunner(verbosity=1).run(kept)
    return 0 if result.wasSuccessful() and not stale else 1


if __name__ == "__main__":
    sys.exit(main())
