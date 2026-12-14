"""Compare the two failed CI logs, preserving duplicate diagnostics and mapping unchanged lines."""

import collections
import difflib
import hashlib
import json
import re
import subprocess
import sys
from functools import cache
from pathlib import Path

MAIN = "a735a3b694c43640d3587aa1ac55ee4674da2cce"
PR = "f67b844914ed731b867a3084403ebbbac6b91dff"


@cache
def source(rev, name):
    text = subprocess.check_output(["git", "show", f"{rev}:{name}"]).decode("utf8")
    return text.splitlines()


@cache
def line_map(name):
    old, new = (source(r, name) for r in (MAIN, PR))
    blocks = difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
    return {j + n + 1: i + n + 1 for i, j, size in blocks for n in range(size)}


def parse(path, rev):
    lines = [
        re.sub(r"^.*?\d{2}:\d{2}:\d{2}\.\d+Z ", "", line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
    ]
    assert any("Downloading ruff-0.17.7-" in line for line in lines)
    diagnostics = []
    for i, line in enumerate(lines):
        match = re.fullmatch(r"\s*--> (.*\.py):(\d+):(\d+)", line)
        if not match:
            continue
        name, row, column = match.groups()
        row = int(row)
        code, notice = lines[i - 1].split(" ", 1)
        assert re.fullmatch(r"[A-Z]+\d+", code), code
        text = source(rev, name)[row - 1]
        base = row if rev == MAIN else line_map(name).get(row)
        assert base and source(MAIN, name)[base - 1] == text, (name, row)
        diagnostics.append(
            (name, code, notice, base, int(column), hashlib.sha256(text.encode()).hexdigest(), row)
        )
    assert len(diagnostics) == 422 and "Found 422 errors." in lines
    return diagnostics


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if len(sys.argv) == 5:
        PR = sys.argv[3]
    left, right = parse(sys.argv[1], MAIN), parse(sys.argv[2], PR)
    a, b = (collections.Counter(r[:-1] for r in data) for data in (left, right))
    assert a == b, (a - b, b - a)
    print(
        json.dumps(
            {
                "main": MAIN,
                "head_reviewed": PR,
                "runs": [49185928341, int(sys.argv[4]) if len(sys.argv) == 5 else 49233095593],
                "ruff": "0.17.7",
                "added": sum((b - a).values()),
                "removed": sum((a - b).values()),
                "matched": len(right),
                "moved": sum(r[3] != r[-1] for r in right),
                "rule_counts": collections.Counter(r[1] for r in right),
                "columns": ["file", "code", "notice", "main_line", "column", "line_sha256", "pr_line"],
                "rows": sorted(right),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
