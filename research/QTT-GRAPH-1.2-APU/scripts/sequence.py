"""Run sequentially to avoid timing concurrent jobs on the same GPU."""

import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

D = Path(os.environ.get("QTT_DATA", Path.home() / "QTT-data12"))
D.mkdir(exist_ok=True)
here = Path(__file__).resolve().parent


def worker(tag, script, *args):
    cmd = [sys.executable, "-u", str(here / (script + ".py")), *args]
    log = D / (tag + ".log")
    if log.exists():
        raise FileExistsError(log)
    print(datetime.datetime.now(datetime.timezone.utc), tag, flush=True)
    with log.open("wb") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(tag, "exit", rc, flush=True)
    if script in ("formal", "run", "measure", "verify") and tag != "trajectory":
        dest = D / (tag + ".json")
        if not dest.exists() or not json.loads(dest.read_bytes()).get("done"):
            print(tag, "INCOMPLETE; see", log, flush=True)
            return False
    return True


if __name__ == "__main__":
    stages = sys.argv[1:]
    if "baseline" in stages:
        for tag, kind, mode in (
            ("math1", "vd", "B1"),
            ("vdB2", "vd", "B2"),
            ("vdB0", "vd", "B0"),
            ("vdB3", "vd", "B3"),
            ("vdB4", "vd", "B4"),
            ("vdablation", "vd", "ablation"),
            ("baseablation", "base", "ablation"),
            ("baseB0", "base", "B0"),
            ("baseB2", "base", "B2"),
            ("vdlong", "vd", "long"),
        ):
            worker(tag, "run", tag, kind, mode)
    if "profile" in stages:
        worker("width", "width")
        for b in ("B1", "F1", "F2", "F4"):
            worker("prof" + b, "measure", b)
        for b in ("B0", "B1", "B2", "B3", "B4"):
            worker("dispatch" + b, "dispatch", b)
    if "verify" in stages:
        for mode in ("trajectory", "fallback", "sampling", "boundary"):
            worker(mode, "verify", mode)
    if "formal" in stages:
        for kind in ("vd", "base"):
            for q in range(5):
                if not worker(f"formal-{kind}-{q}", "formal", kind, str(q)):
                    break
    if "narrow" in stages:
        for kind in ("vd", "base"):
            for q in range(5):
                tag = f"narrow-{kind}-{q}"
                if not worker(tag, "formal", kind, str(q), "--narrow"):
                    break
                doc = json.loads((D / (tag + ".json")).read_bytes())
                if "DIVERGENCE" in (D / (tag + ".log")).read_text(encoding="utf8", errors="ignore"):
                    print("narrow F4 failed; stop this model", flush=True)
                    break
