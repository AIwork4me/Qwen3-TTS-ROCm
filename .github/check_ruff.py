"""Lint the entire checkout. Only identical diagnostics on identical archived
research scripts from 859c9da are grandfathered. Runtime code is always checked.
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
        if path.parts[0] == "research" and known.get(path.as_posix()) == fingerprint(path, records):
            archived += len(records)
            continue
        for r in records:
            pos = r["location"]
            print(f"{path}:{pos['row']}:{pos['column']} {r['code']} {r['message']}")
            errors += 1
    print(f"{archived} pre-existing diagnostics on unchanged archived scripts, {errors} new or modified.")
    return int(bool(errors) or not issues)


if __name__ == "__main__":
    sys.exit(main())
