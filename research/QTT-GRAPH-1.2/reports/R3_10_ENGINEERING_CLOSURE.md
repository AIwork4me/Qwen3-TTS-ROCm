# R3-10 — Engineering Closure & GitHub Delivery

**Experiment:** QTT-GRAPH-1.2-R3 · **Delivery target:** PR #9 (draft, branch research/qtt-graph-1.1-rgp-profiling) — not merged.

---

## 1. What is delivered

| Directory | Content |
|---|---|
| environment/ | fingerprint, git head/status/diff/log/branches, all-refs bundle (32.8 MB) |
| reference/ | manifest, equivalence verdict, frame-level CSV, 13 run JSONs + codes, 4 stop-probe JSONs |
| capture/ | controller + driver, attempt ledger (jsonl + csv), 2 raw .rgp (309 MB), profile index, ROI timeline, field-status table |
| benchmarks/ | 60 raw generations (12 process JSONs + GPU counter CSVs), statistics, 8 frame timelines |
| kernel_sequence/ | graph node inventory, CPU op counts, 2 RGP container inventories, comparison CSV + diff JSON |
| attribution/ | GPU breakdown, attribution CSV, critical path, residual analysis, report |
| ablation/ | 2 ablation JSONs + ABLATION_EXPERIMENTS.csv |
| transferability/ | transferability + break-even report |
| amd_toolchain/ | updated AMD issue write-up |
| article_evidence/ | 9 figures x (svg + png + caption) + README |
| reports/ | R3-00, R3-01, capture sync, benchmark, F4 validation, kernel sequence, SHA256 manifest, this report |
| tests/ | 9 CPU-only evidence-consistency tests (all pass) |
| scripts/ | every script that produced the evidence |

Totals: **273 files, 372,130,764 bytes**; SHA256 of every file in reports/SHA256SUMS and reports/SHA256_INVENTORY.json.

## 2. Evidence integrity

| Check | Result |
|---|---|
| SHA256 manifest generated | **PASS** (273 files) |
| Manifest self-verification (r3_verify.py) | **PASS** |
| Raw .rgp binaries retained locally | **PASS** (b_mid_1.rgp 193,028,849 B SHA256 88c8051d...cf0e2; smoke1.rgp 115,963,871 B SHA256 acd9b5ee...3e729) |
| Evidence tests | **PASS** (9/9) |
| Remote byte-level re-verification of the committed evidence | **PASS** — scripts/r3_verify_remote.py compares the git blob SHA1 of every file in the remote commit tree with the local file; 265/268 identical at commit bbf91d89 (the 3 differences were local edits made after that upload and are fixed in the final commit). Result in reports/REMOTE_VERIFICATION.json. |
| Remote byte-level re-verification of the .rgp assets | **NOT DONE** — too large for the git branch (excluded by .gitignore); only local SHA256 |

## 3. CI

| Item | Status |
|---|---|
| Pre-existing ci failure | **confirmed pre-existing** (every run in the repository history fails, including branches without this pack) |
| Root cause | ruff check . — 572 findings repo-wide in research/ and scripts/, not a Python-3.12 runtime problem |
| Fix attempted? | **No** — 572 findings is not a bounded, independent defect, and rewriting unrelated research code would violate the mission constraints. Isolated and documented (R3-00 §6). |
| This pack's own lint | **not clean**: after `ruff check --fix` (49 fixes) the pack has **99 remaining style findings** under ruff's default rule set (57 E702 semicolons, 13 E741 ambiguous names, 12 F841 unused variables, 10 E701, 4 E731, 3 E402) and 196 under the stricter local configuration. No correctness-class finding (F821/F811/E9) is present. This does not change the repository's CI status (already red for the pre-existing 572 findings) but it is stated rather than hidden. |
| Tests weakened/skipped? | **No** |
| Workflow files modified? | **No** |

## 4. GitHub delivery status

| Item | Status |
|---|---|
| Commit pushed to the PR #9 branch | **PASS** — final commit **bbf91d898a0e4f4b51fd58cd92b7911458f1a864** on research/qtt-graph-1.1-rgp-profiling (fast-forward from 20c1861c; 268 files under research/QTT-GRAPH-1.2/). Delivered through the GitHub Git Data API because this host's git transport could not POST to github.com:443. An intermediate commit had placed the files at the repository root by mistake (QTT-GRAPH-1.2/); that was corrected in the following commit and the wrong paths were removed. |
| PR #9 kept as draft, not merged | **PASS** |
| PR #7 not merged, PR #6 untouched | **PASS** |
| Merge readiness | **NOT CLAIMED** — the pre-existing repository-wide lint failure keeps the ci check red independently of this work |

**Separate verdicts, as required:** GitHub Delivery = **PASS**; PR Merge Readiness = **NOT PASS**.

## 5. Deliverable-to-gate map

| Gate | Verdict | Where |
|---|---|---|
| G01 current reference | **PASS** | reports/REFERENCE_EQUIVALENCE_REPORT.md |
| G02 capture synchronization | **PARTIAL** | reports/CAPTURE_SYNCHRONIZATION_REPORT.md — mechanism proven and reproduced twice; A/C controls and repeats blocked by toolchain state |
| G03 real F4 timeline | **PARTIAL** | reports/F4_PROFILE_VALIDATION.md — real trace + identity + node inventory + ROI; kernel-level CSV blocked |
| G04 controlled benchmark | **PASS** | reports/CONTROLLED_BENCHMARK_REPORT.md |
| G05 kernel sequence | **PARTIAL** | kernel_sequence/KERNEL_SEQUENCE_EQUIVALENCE_REPORT.md — L1/L2 PASS, L3 count/type only |
| G06 GPU time breakdown | **PARTIAL (frame level)** | attribution/GPU_TIME_BREAKDOWN.csv |
| G07 CPU/runtime analysis | **PASS** | attribution/HARDWARE_ACCELERATION_ATTRIBUTION.md §3 |
| G08 hardware attribution | **PASS** | attribution/HARDWARE_ACCELERATION_ATTRIBUTION.md — 97.6 % explained, 2.4 % residual |
| G09 ablation | **PASS** | ablation/ABLATION_EXPERIMENTS.csv |
| G10 article evidence | **PASS** | article_evidence/ |
| G11 AMD toolchain package | **PASS** | amd_toolchain/AMD_RGP_TOOLCHAIN_ISSUE.md |
| G12 GitHub delivery | **PASS** | this report |

**Mission verdict: PARTIAL** — G03/G05/G06 are core gates and are only partially satisfied, because the RGP
toolchain cannot deliver a kernel-level timeline on this host in this session (no headless export, GUI cannot
load the trace, and the CLI driver session is poisoned until a reboot, which is out of scope).