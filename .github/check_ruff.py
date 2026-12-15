"""Lint the entire checkout. Only identical diagnostics on identical archived
research scripts from 859c9da and the byte-pinned 72308a7 kernel are known.
Changing any source or finding invalidates its entry.
"""

import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def fingerprint(path, results):
    canonical = path.read_bytes().replace(b"\r\n", b"\n")
    findings = sorted((r["code"], r["location"]["row"], r["location"]["column"]) for r in results)
    return hashlib.sha256(canonical + json.dumps(findings).encode()).hexdigest()


def main():
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", ".", "--output-format=json"],
        stdout=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 1:
        return result.returncode
    known = json.loads(Path(__file__).with_name("archived-ruff.json").read_text("utf8"))
    issues = defaultdict(list)
    for r in json.loads(result.stdout):
        path = Path(r["filename"]).relative_to(Path.cwd())
        issues[path].append(r)
    errors = archived = 0
    for path, records in issues.items():
        if (path.parts[0] == "research" or path.as_posix() == "runtime/qtt_runtime/core.py") and fingerprint(
            path, records
        ) in known.get(path.as_posix(), []):
            archived += len(records)
            continue
        for r in records:
            pos = r["location"]
            print(f"{path}:{pos['row']}:{pos['column']} {r['code']} {r['message']}")
            errors += 1
    print(f"{archived} pre-existing diagnostics on unchanged pinned files, {errors} new or modified.")
    return int(bool(errors) or not issues)


if __name__ == "__main__":
    sys.exit(main())
