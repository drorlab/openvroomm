#!/usr/bin/env python3
"""Max GLIBC / GLIBCXX / CXXABI symbol versions required by every .so in the given wheels (from objdump -p).

usage: python check_symbols.py WHEEL...   exits non-zero if any library needs GLIBC > 2.17 or GLIBCXX > 3.4.19
"""
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

LIMITS = {"GLIBC": (2, 17), "GLIBCXX": (3, 4, 19), "CXXABI": (1, 3, 7)}


def required(path):
    out = subprocess.run(["objdump", "-p", str(path)], capture_output=True, text=True, check=True).stdout
    found = {}
    for kind, ver in re.findall(r"\b(GLIBC|GLIBCXX|CXXABI)_([0-9.]+)\b", out.split("Version References:")[-1]):
        v = tuple(int(x) for x in ver.split("."))
        found[kind] = max(found.get(kind, v), v)
    return found


bad = False
for wheel in sys.argv[1:]:
    print(f"== {Path(wheel).name}")
    overall = {}
    with TemporaryDirectory() as tmp:
        ZipFile(wheel).extractall(tmp)
        for so in sorted(Path(tmp).rglob("*.so*")):
            req = required(so)
            for k, v in req.items():
                overall[k] = max(overall.get(k, v), v)
                if v > LIMITS[k]:
                    bad = True
            print(f"  {so.relative_to(tmp)}: " + ", ".join(f"{k}_{'.'.join(map(str, v))}" for k, v in sorted(req.items())))
    print("  MAX: " + ", ".join(f"{k}_{'.'.join(map(str, v))}" for k, v in sorted(overall.items())))
print("FAIL: a library exceeds GLIBC 2.17 / GLIBCXX 3.4.19 / CXXABI 1.3.7" if bad else
      "OK: all libraries within GLIBC 2.17, GLIBCXX 3.4.19, CXXABI 1.3.7")
sys.exit(1 if bad else 0)
