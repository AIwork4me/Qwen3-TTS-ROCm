#!/usr/bin/env python
"""r3_capture_driver.py - QTT-GRAPH-1.2 / R3-02 one capture attempt (real model or probe).

Modes
  barrier   start CLI -> start target -> wait MODEL_READY -> interactive "c" -> release GO
            (the corrected synchronization: the capture is requested while the target is
            provably parked at the launch barrier, then generation starts)
  auto      start CLI (auto-capture, --rgp-auto-capture-delay D) -> start target after
            --target-start-delay-s -> no barrier (the ORIGINAL style: delay counted from an
            assumed anchor)
  auto-miss negative control: auto-capture whose delay lands after the target has finished
            (window can never be satisfied)

Every attempt appends one JSON line to capture/capture_attempts.jsonl and one CSV row to
capture/capture_attempts.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rgp_capture_controller import RdpCapture, survivors, log  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PY = os.path.join(REPO, ".venv", "Scripts", "python.exe")
CAP = os.path.abspath(os.path.join(HERE, "..", "capture"))
RAW = os.path.join(CAP, "raw")
TMP = os.path.join(CAP, "barrier")
CSV_FIELDS = ["attempt", "variant", "mode", "backend", "tag", "window", "sqtt", "delay_ms",
              "auto_start", "target_start_ms", "model_ready_ms", "capture_requested_ms",
              "arm_ms", "arm_from_target_ms", "gen_start_ms", "gen_end_ms", "verdict",
              "trace_bytes", "trace_sha256", "target_frames", "target_codes_sha256",
              "target_exit", "cli_exit", "result_code", "log"]


def run_target(tag, backend, args, env_extra=None):
    ready = os.path.join(TMP, f"{tag}.ready")
    go = os.path.join(TMP, f"{tag}.go")
    for p in (ready, go):
        if os.path.exists(p):
            os.remove(p)
    cmd = [PY, os.path.join(HERE, "r3_capture_target.py"), "--backend", backend, "--tag", tag,
           "--ready-file", ready, "--go-file", go, "--dump"]
    if args.max_new_tokens:
        cmd += ["--max-new-tokens", str(args.max_new_tokens)]
    if getattr(args, "go_timeout_s", None):
        cmd += ["--go-timeout-s", str(args.go_timeout_s)]
    if getattr(args, "exit_on_barrier_timeout", False):
        cmd += ["--exit-on-barrier-timeout"]
    logf = os.path.join(CAP, f"target_{backend}_{tag}.log")
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    target_log = open(logf, "w", encoding="utf-8", errors="replace")
    import subprocess
    p = subprocess.Popen(cmd, stdout=target_log, stderr=subprocess.STDOUT, env=env, text=True)
    return p, ready, go, logf, target_log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", required=True, help="A|B|C|D1|D2|D3 or free text")
    ap.add_argument("--backend", default="full_graph")
    ap.add_argument("--mode", choices=["barrier", "auto", "auto-miss"], default="barrier")
    ap.add_argument("--window", type=int, default=3000)
    ap.add_argument("--sqtt", default="high")
    ap.add_argument("--delay-ms", type=int, default=0)
    ap.add_argument("--auto-start", type=int, default=None)
    ap.add_argument("--target-start-delay-s", type=float, default=3.0)
    ap.add_argument("--arm-wait-timeout", type=float, default=120.0)
    ap.add_argument("--capture-timeout", type=float, default=240.0)
    ap.add_argument("--go-before-trigger", action="store_true",
                    help="release the barrier BEFORE requesting the capture (negative control)")
    ap.add_argument("--post-arm-wait-s", type=float, default=0.0,
                    help="negative control: wait this long after arming before releasing GO")
    ap.add_argument("--arm-at-s", type=float, default=0.0,
                    help="barrier mode: release GO, then request the capture this many seconds "
                         "into the generation (mid/late steady-state ROI)")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--hard-timeout-s", type=float, default=240.0)
    ap.add_argument("--never-release-go", action="store_true")
    ap.add_argument("--go-timeout-s", type=float, default=None)
    ap.add_argument("--exit-on-barrier-timeout", action="store_true")
    ap.add_argument("--no-mode-cmd", action="store_true",
                    help="do not send the documented interactive 'mode dispatch:N' before 'c'")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    out_rgp = os.path.join(RAW, f"{a.tag}.rgp")
    rec = {"attempt": a.tag, "variant": a.variant, "mode": a.mode, "backend": a.backend,
           "tag": a.tag, "window": a.window, "sqtt": a.sqtt, "delay_ms": a.delay_ms,
           "auto_start": a.auto_start, "note": a.note,
           "started_at": datetime.now().isoformat(timespec="seconds")}
    t_start = time.perf_counter()

    def watchdog():
        time.sleep(a.hard_timeout_s)
        log(f"WATCHDOG fired after {a.hard_timeout_s}s for {a.tag} -> killing CLI/target")
        try:
            cap.proc.kill()
        except Exception:
            pass
        try:
            if tgt is not None:
                tgt.kill()
        except Exception:
            pass

    import threading
    threading.Thread(target=watchdog, daemon=True).start()

    auto = a.mode in ("auto", "auto-miss")
    cap = RdpCapture(out_rgp, window=a.window, sqtt=a.sqtt,
                     auto_delay_ms=(a.delay_ms if auto else None),
                     auto_start=(a.auto_start if auto else None))
    tgt = None
    target_log = None
    try:
        log(f"driver: starting CLI for {a.tag}")
        cap.start(clean=True)
        if "CLI_START_STALLED" in cap.marks:
            rec["verdict"] = "CLI_START_STALLED"
            rec["elapsed_s"] = round(time.perf_counter() - t_start, 1)
            with open(os.path.join(CAP, "capture_attempts.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            log(f"VERDICT {a.tag} = CLI_START_STALLED (no capture attempted)")
            cap.close(timeout=10)
            return 2
        rec["survivors_before"] = cap.marks.get("killed", [])
        rec["cli_argv"] = cap.argv
        if a.mode == "barrier":
            cap.wait_ready(timeout=30)
            tgt, ready, go, logf, target_log = run_target(a.tag, a.backend, a)
            rec["target_log"] = os.path.relpath(logf, REPO)
            # wait for the target's MODEL_READY file
            end = time.monotonic() + 180.0
            while not os.path.exists(ready):
                if time.monotonic() > end or tgt.poll() is not None:
                    break
                time.sleep(0.01)
            rec["model_ready_ms"] = round((time.perf_counter() - t_start) * 1e3, 1)
            log(f"MODEL_READY observed at {rec['model_ready_ms']:.0f} ms (from driver start)")
            if not a.no_mode_cmd:
                cap.set_mode("dispatch", a.window)
                rec["mode_cmd"] = f"dispatch:{a.window}"
                time.sleep(0.3)

            def release_go():
                with open(go, "w") as f:
                    f.write("go")
                rec["go_ms"] = round((time.perf_counter() - t_start) * 1e3, 1)

            if a.arm_at_s > 0:
                # mid/late steady-state ROI: start generating first, request the capture
                # --arm-at-s seconds into the generation (no barrier wait inside the ROI)
                release_go()
                time.sleep(a.arm_at_s)
                cap.trigger()
                rec["capture_requested_ms"] = round((time.perf_counter() - t_start) * 1e3, 1)
                hit = cap.wait_armed(timeout=a.arm_wait_timeout)
                rec["arm_ms"] = cap.marks.get("RGP_CAPTURE_ARMED", {}).get("arm_from_cli_start_ms")
                log(f"ARM observed={bool(hit)} arm_from_cli_start_ms={rec['arm_ms']} (mid/late)")
            elif a.never_release_go:
                # negative control: the window is requested while the client is parked and the
                # target then exits without dispatching -> the window can never be satisfied
                cap.trigger()
                rec["capture_requested_ms"] = round((time.perf_counter() - t_start) * 1e3, 1)
                hit = cap.wait_armed(timeout=a.arm_wait_timeout)
                rec["arm_ms"] = cap.marks.get("RGP_CAPTURE_ARMED", {}).get("arm_from_cli_start_ms")
                log(f"ARM observed={bool(hit)} arm_from_cli_start_ms={rec['arm_ms']} (no GO)")
            else:
                if a.go_before_trigger:
                    release_go()
                    time.sleep(0.2)
                cap.trigger()
                rec["capture_requested_ms"] = round((time.perf_counter() - t_start) * 1e3, 1)
                hit = cap.wait_armed(timeout=a.arm_wait_timeout)
                rec["arm_ms"] = cap.marks.get("RGP_CAPTURE_ARMED", {}).get("arm_from_cli_start_ms")
                log(f"ARM observed={bool(hit)} arm_from_cli_start_ms={rec['arm_ms']}")
                if a.post_arm_wait_s:
                    time.sleep(a.post_arm_wait_s)
                if not a.go_before_trigger:
                    release_go()
        else:
            if not a.no_mode_cmd:
                cap.set_mode("dispatch", a.window)
                rec["mode_cmd"] = f"dispatch:{a.window}"
                time.sleep(0.3)
            time.sleep(a.target_start_delay_s)
            tgt, ready, go, logf, target_log = run_target(a.tag, a.backend, a)
            rec["target_log"] = os.path.relpath(logf, REPO)
            rec["target_start_ms"] = round((time.perf_counter() - t_start) * 1e3, 1)
            with open(go, "w") as f:
                f.write("go")
            # auto mode: the CLI arms on its own schedule
            hit = cap.wait_armed(timeout=a.arm_wait_timeout)
            rec["arm_ms"] = cap.marks.get("RGP_CAPTURE_ARMED", {}).get("arm_from_cli_start_ms")
            log(f"ARM observed={bool(hit)} arm_from_cli_start_ms={rec['arm_ms']}")
            rec["capture_requested_ms"] = rec["arm_ms"]
            rec["model_ready_ms"] = None

        # wait for a terminal CLI state
        t_end = time.monotonic() + a.capture_timeout
        while time.monotonic() < t_end:
            if cap.find(r"Profiling \(RGP\) trace completed successfully"):
                cap.wait_complete(10)
                break
            if cap.find(r"Profiling \(RGP\) trace failed with result"):
                cap.wait_failure(10)
                break
            if tgt is not None and tgt.poll() is not None and cap.proc.poll() is not None:
                break
            time.sleep(0.2)
        if tgt is not None:
            try:
                tgt.wait(timeout=120)
            except Exception:
                tgt.kill()
        rec["target_exit"] = None if tgt is None else tgt.returncode
        # give the CLI a moment to flush the file, then quit it
        time.sleep(1.0)
        rec["cli_exit"] = cap.close(timeout=45)
        cap.marks["CLI_EXIT"] = {"code": rec["cli_exit"]}
    except Exception as e:  # noqa: BLE001
        rec["driver_error"] = f"{type(e).__name__}: {e}"
        log("DRIVER ERROR " + rec["driver_error"])
        try:
            rec["cli_exit"] = cap.close(timeout=10)
        except Exception:
            pass
        if tgt is not None and tgt.poll() is None:
            tgt.kill()
    finally:
        if target_log is not None:
            target_log.close()

    res = cap.result()
    rec.update({k: res.get(k) for k in ("trace_exists", "trace_bytes", "trace_sha256")})
    rec["out_path"] = out_rgp
    rec["marks"] = res["marks"]
    rec["client_error"] = res.get("client_error")
    rec["clocks_to_peak"] = res.get("clocks_to_peak")
    rec["log_tail"] = res.get("log_tail")
    rec["log"] = os.path.relpath(cap.log_path, REPO)
    rec["cli_log_full"] = os.path.relpath(cap.log_path, REPO)

    # target side
    tj = os.path.join(CAP, f"target_{a.backend}_{a.tag}.json")
    if os.path.exists(tj):
        with open(tj, encoding="utf-8") as f:
            t = json.load(f)
        rec["target_frames"] = t.get("record", {}).get("frames")
        rec["target_codes_sha256"] = t.get("record", {}).get("codes_sha256")
        rec["target_pcm_sha256"] = t.get("record", {}).get("pcm_sha256")
        rec["target_eos"] = t.get("record", {}).get("eos_in_codes")
        rec["target_wall_s"] = t.get("record", {}).get("wall_s")
        rec["target_frames_host"] = len(t.get("frames_host", []))
        rec["target_gen_start_ms"] = t.get("generation_start_local_ms")
        rec["target_gen_end_ms"] = t.get("generation_end_local_ms")
        rec["target_json"] = os.path.relpath(tj, REPO)
        if rec.get("arm_ms") is not None and t.get("generation_start_local_ms") is not None:
            rec["arm_from_target_ms"] = round(rec["arm_ms"] - t["generation_start_local_ms"], 1)
    # verdict
    fail = (cap.marks.get("CAPTURE_FAILED") or {}).get("result_code")
    if rec.get("trace_exists") and rec.get("trace_bytes"):
        rec["verdict"] = "CAPTURED"
    elif fail is not None:
        rec["verdict"] = f"FAILED_{fail}"
    elif rec.get("driver_error"):
        rec["verdict"] = "DRIVER_ERROR"
    else:
        rec["verdict"] = "NO_TRACE"
    rec["result_code"] = fail
    rec["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    rec["survivors_after"] = survivors()

    with open(os.path.join(CAP, "capture_attempts.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    csvp = os.path.join(CAP, "capture_attempts.csv")
    new = not os.path.exists(csvp)
    with open(csvp, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: rec.get(k) for k in CSV_FIELDS})
    log(f"VERDICT {a.tag} = {rec['verdict']} bytes={rec.get('trace_bytes')} "
        f"sha={str(rec.get('trace_sha256'))[:16]} elapsed={rec['elapsed_s']}s")
    print(json.dumps({k: rec.get(k) for k in
                      ("attempt", "variant", "verdict", "trace_bytes", "arm_ms",
                       "arm_from_target_ms", "target_frames", "target_codes_sha256",
                       "target_wall_s", "cli_exit", "result_code")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
