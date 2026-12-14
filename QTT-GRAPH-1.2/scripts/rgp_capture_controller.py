#!/usr/bin/env python
"""rgp_capture_controller.py - QTT-GRAPH-1.2 / R3-02 capture controller.

Drives the real AMD toolchain (RadeonDeveloperPanelCLI 1.0.0 / RGP 2.7.1.13) and records the
timeline the mission asks for, separating DIRECTLY OBSERVED instants from INFERRED ones.

Timeline vocabulary (mark names used everywhere in R3):
  CLI_PROCESS_START      observed  Popen() of RadeonDeveloperPanelCLI returned
  GPU_PROCESS_CONNECTED  observed  CLI log: "Client connected"
  RGP_READY              observed  CLI log: "[Status] Ready for capture" / "Waiting to begin capture"
  RGP_CAPTURE_REQUESTED  observed  our own write of the interactive "c" command (or the delay timer)
  RGP_CAPTURE_ARMED      observed  CLI log: "Successfully requested trace"
  RGP_CAPTURE_ACCEPTED   observed  CLI log: "Successfully collected and dumped trace"
  CAPTURE_COMPLETE       observed  CLI log: "Profiling (RGP) trace completed successfully"
  MODEL_READY            observed  target writes its ready file
  GENERATION_START/END   observed  target log/json
  FRAME_*                observed  target per-frame host timestamps (json)

Nothing here invents a tool feature: the only interactions used are (a) the documented
interactive "c"/"q" commands (RadeonDeveloperPanelCLI --help=profiling) and (b) the
documented --rgp-auto-capture / --rgp-auto-capture-delay / --rgp-render-op-count flags.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from datetime import datetime

SUITE = r"C:\Users\Rocm\Desktop\Qwen-TTS\rgp-suite-dl\extracted\RadeonDeveloperToolSuite-2026-10-02-1872"
CLI = os.path.join(SUITE, "RadeonDeveloperPanelCLI.exe")
SURVIVORS = ("RadeonDeveloperService", "RadeonGPUProfiler", "RadeonDeveloperPanelCLI",
             "RadeonDeveloperPanel")

RE_ARM = re.compile(r"Successfully requested trace")
RE_CONNECTED = re.compile(r"Client connected")
RE_READY = re.compile(r"\[Status\] (Ready for capture|Waiting to begin capture)")
RE_DUMPED = re.compile(r"Successfully collected and dumped trace")
RE_CHUNKS = re.compile(r"Successfully wrote additional chunks")
RE_DONE = re.compile(r"Profiling \(RGP\) trace completed successfully")
RE_SAVED = re.compile(r"Trace saved to:\s*(.+?)\s*$")
RE_FAIL = re.compile(r"Profiling \(RGP\) trace failed with result:\s*(-?\d+)")
RE_CLIENT_ERR = re.compile(r"There was an error trying to collect a trace")
RE_CLOCKS_PEAK = re.compile(r"Successfully set clocks to peak")
RE_DISCONNECT = re.compile(r"Client disconnected")


def log(msg):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {msg}", flush=True)


def kill_survivors():
    killed = []
    for name in SURVIVORS:
        try:
            r = subprocess.run(["taskkill", "/F", "/IM", name + ".exe"], capture_output=True,
                               text=True, timeout=20)
            if r.returncode == 0:
                killed.append(name)
        except Exception:
            pass
    time.sleep(0.8)
    return killed


def survivors():
    n = 0
    for name in SURVIVORS:
        try:
            r = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}.exe", "/NH"],
                               capture_output=True, text=True, timeout=20)
            n += len([ln for ln in r.stdout.splitlines() if name.lower() in ln.lower()])
        except Exception:
            pass
    return n


class RdpCapture:
    """One RDP CLI session. Use as a context manager, or start()/quit() explicitly."""

    def __init__(self, out_path, window=3000, sqtt="high", process_filter="python",
                 auto_delay_ms=None, auto_start=None, verbose=True, log_path=None,
                 capture_mode="dispatch", instruction_tracing=False, counters=False):
        self.out_path = os.path.abspath(out_path)
        self.window = int(window)
        self.sqtt = sqtt
        self.process_filter = process_filter
        self.auto_delay_ms = auto_delay_ms
        self.auto_start = auto_start          # None -> interactive "c"; int -> auto-capture start
        self.verbose = verbose
        self.log_path = log_path or (os.path.splitext(self.out_path)[0] + "_cli.log")
        self.capture_mode = capture_mode
        self.instruction_tracing = instruction_tracing
        self.counters = counters
        self.proc = None
        self.lines = []          # (t_monotonic, t_wall, line)
        self._lock = threading.Lock()
        self._t0 = None
        self._reader = None
        self.marks = {}
        self.argv = []

    # ---- process ---------------------------------------------------------- #
    def build_argv(self):
        a = [CLI, "--mode", "profiling", "--process", self.process_filter,
             "--rgp-capture-mode", self.capture_mode,
             "--rgp-render-op-count", str(self.window),
             "--rgp-sqtt-buffer-size", self.sqtt]
        if self.auto_start is not None or self.auto_delay_ms is not None:
            start = 1 if self.auto_start is None else int(self.auto_start)
            a += ["--rgp-auto-capture", f"dispatch:{start}:{self.window}"]
            if self.auto_delay_ms is not None:
                a += ["--rgp-auto-capture-delay", str(int(self.auto_delay_ms))]
        if self.instruction_tracing:
            a.append("--rgp-instruction-tracing")
        if self.counters:
            a.append("--rgp-counter-collection")
        if self.verbose:
            a.append("--verbose")
        a += ["-o", self.out_path]
        return a

    def start(self, clean=True):
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        if clean:
            self.killed = kill_survivors()
        if os.path.exists(self.out_path):
            os.remove(self.out_path)                      # never reuse a stale trace
        self.argv = self.build_argv()
        self._t0 = time.monotonic()
        self.mark("CLI_PROCESS_START")
        with open(self.log_path, "w", encoding="utf-8", errors="replace") as lf:
            lf.write("ARGV: " + " ".join(self.argv) + "\n")
            lf.flush()
            self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=lf,
                                         stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._reader = threading.Thread(target=self._read_log, daemon=True)
        self._reader.start()
        if not self.wait_for(r"Profiling (RGP) feature enabled", timeout=90):
            self.mark("CLI_START_STALLED")
            log("WARNING: CLI stalled before 'feature enabled' (leftover DevDriver state?)")
        return self

    def _read_log(self):
        pos = 0
        while True:
            if self.proc is not None and self.proc.poll() is not None:
                # drain whatever is left once more
                pass
            try:
                with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
            except FileNotFoundError:
                chunk = ""
            if chunk:
                for ln in chunk.splitlines():
                    with self._lock:
                        self.lines.append((time.monotonic(), time.time(), ln))
            if self.proc is None or self.proc.poll() is not None:
                time.sleep(0.05)
                with self._lock:
                    alive = self.proc.poll() is None if self.proc else False
                if not alive:
                    return
            time.sleep(0.02)

    # ---- observation ------------------------------------------------------ #
    def mark(self, name, extra=None):
        with self._lock:
            t_rel = None if self._t0 is None else round((time.monotonic() - self._t0) * 1e3, 1)
            self.marks.setdefault(name, {"t_rel_ms": t_rel, "t_wall": time.time(),
                                         "t_iso": datetime.now().isoformat(timespec="milliseconds")})
            if extra:
                self.marks[name].update(extra)
        return self.marks[name]

    def lines_snapshot(self):
        with self._lock:
            return list(self.lines)

    def find(self, pattern, start_idx=0):
        """First (t_mono, wall, line, idx) matching a compiled pattern."""
        rx = pattern if hasattr(pattern, "search") else re.compile(pattern)
        ls = self.lines_snapshot()
        for i in range(start_idx, len(ls)):
            t_mono, t_wall, ln = ls[i]
            if rx.search(ln):
                return t_mono, t_wall, ln, i
        return None

    def wait_for(self, pattern, timeout=60.0, poll=0.05, start_idx=0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            hit = self.find(pattern, start_idx)
            if hit:
                return hit
            if self.proc is not None and self.proc.poll() is not None:
                hit = self.find(pattern, start_idx)
                return hit
            time.sleep(poll)
        return None

    def wait_connected(self, timeout=60.0):
        hit = self.wait_for(RE_CONNECTED, timeout)
        if hit:
            self.mark("GPU_PROCESS_CONNECTED", {"line": hit[2]})
        return hit

    def wait_ready(self, timeout=60.0):
        hit = self.wait_for(RE_READY, timeout)
        if hit:
            self.mark("RGP_READY", {"line": hit[2]})
        return hit

    # ---- control ---------------------------------------------------------- #
    def send(self, cmd):
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("CLI is not running")
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def trigger(self, label="RGP_CAPTURE_REQUESTED"):
        t = time.monotonic()
        self.mark(label)
        self.send("c")
        return t

    def set_mode(self, mode, count):
        self.send(f"mode {mode}:{int(count)}")

    def wait_armed(self, timeout=60.0, start_idx=0):
        hit = self.wait_for(RE_ARM, timeout, start_idx=start_idx)
        if hit:
            self.mark("RGP_CAPTURE_ARMED", {"line": hit[2],
                                            "arm_from_cli_start_ms": round((hit[0] - self._t0) * 1e3, 1)})
        return hit

    def wait_complete(self, timeout=180.0):
        """Success: 'trace completed successfully' (+ 'Trace saved to:')."""
        hit = self.wait_for(RE_DONE, timeout)
        if hit:
            self.mark("CAPTURE_COMPLETE", {"line": hit[2]})
            sh = self.find(RE_SAVED, hit[3])
            if sh:
                self.marks["CAPTURE_COMPLETE"]["saved_path"] = sh[2].split("Trace saved to:")[-1].strip()
        return hit

    def wait_failure(self, timeout=120.0):
        hit = self.wait_for(RE_FAIL, timeout)
        if hit:
            m = RE_FAIL.search(hit[2])
            self.mark("CAPTURE_FAILED", {"line": hit[2], "result_code": int(m.group(1)) if m else None})
        return hit

    def watch(self, timeout=180.0, want_complete=True):
        """Wait until either the success line or the failure line shows up."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if want_complete and self.find(RE_DONE):
                return self.wait_complete(5.0)
            if self.find(RE_FAIL):
                return self.wait_failure(5.0)
            if self.proc is not None and self.proc.poll() is not None:
                break
            time.sleep(0.1)
        return None

    def quit(self, timeout=30.0):
        try:
            self.send("q")
        except Exception:
            pass
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                break
            time.sleep(0.1)
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except Exception:
            pass
        return self.proc.returncode

    def close(self, timeout=30.0):
        rc = self.quit(timeout)
        self.marks["CLI_EXIT"] = {"code": rc, "t_rel_ms": round((time.monotonic() - self._t0) * 1e3, 1)}
        return rc

    # ---- evidence --------------------------------------------------------- #
    def result(self):
        import hashlib
        rec = {"schema": "qtt-graph-1.2/capture-attempt/1.0",
               "argv": self.argv, "out_path": self.out_path, "log_path": self.log_path,
               "window": self.window, "sqtt": self.sqtt, "auto_start": self.auto_start,
               "auto_delay_ms": self.auto_delay_ms, "marks": self.marks,
               "started_at": self.marks.get("CLI_PROCESS_START", {}).get("t_iso"),
               "trace_exists": os.path.exists(self.out_path)}
        if rec["trace_exists"]:
            rec["trace_bytes"] = os.path.getsize(self.out_path)
            h = hashlib.sha256()
            with open(self.out_path, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            rec["trace_sha256"] = h.hexdigest()
        ls = self.lines_snapshot()
        rec["log_tail"] = [ln for _, _, ln in ls[-25:]]
        rec["client_error"] = bool(self.find(RE_CLIENT_ERR))
        rec["clocks_to_peak"] = bool(self.find(RE_CLOCKS_PEAK))
        return rec
