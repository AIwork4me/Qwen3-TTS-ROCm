# QTT-GRAPH-1.2-R3 — Acceptance Matrix

| Gate | Requirement | Verdict | Evidence |
|---|---|---|---|
| G01 Current Reference | current trajectory reproducible | **PASS** | 13 cold processes x 4 backends, 227 frames, single codes hash 7de7a0ea…4690f, EOS is talker token 228 (natural stop); reports/REFERENCE_EQUIVALENCE_REPORT.md |
| G02 Capture Synchronization | timing problem verified and corrected | **PARTIAL** | interactive trigger measured (0.302 s to arm, 2.406 s to complete) and used for 2 real captures; negative controls A/C and repeats blocked by CLI driver-session stall (6 attempts CLI_START_STALLED) |
| G03 Real F4 Timeline | real Qwen3-TTS F4 GPU kernel timeline | **PARTIAL** | real trace b_mid_1.rgp (193 MB, SHA256 88c8051d…), reference-exact output, 8,308-node replay, ROI ≈ frame 131; kernel-level dispatch timeline NOT_AVAILABLE (no headless export, GUI cannot load trace) |
| G04 Controlled Benchmark | fair B1/F1/F2/F4 comparison | **PASS** | 12 cold processes x 5 reps, interleaved, identical boundary; B1 22.646 / F1 19.642 / F2 12.343 / F4 10.210 s; F4 = 2.218x (CI 10.12-10.31 vs 22.38-23.19) |
| G05 Kernel Sequence | physical kernel sequence analysis | **PARTIAL** | L1 PASS, L2 PASS, L3 count/type measured (8,205 kernel + 103 memcpy per replay); order/timing NOT_AVAILABLE |
| G06 GPU Time Breakdown | active/idle/gap decomposition | **PARTIAL (frame level)** | B1 span 96.67 ms = 41.54 kernel + 55.13 stall; F4 span 40.93 ms; gap 2.15 / 3.40 ms; kernel-level union NOT_AVAILABLE |
| G07 CPU Runtime Analysis | submission + sync evidence | **PASS** | ATen calls/frame 31,367 -> 1,497; host interval 98.9 -> 44.6 ms; sync ablation no effect |
| G08 Hardware Attribution | quantitative causation | **PASS** | 12.653 s of 12.673 s explained (99.8 %) by intra-frame stall removal; kernel time unchanged; 2.4 % residual reported |
| G09 Scientific Ablation | single-factor causal validation | **PASS** | F3 talker-only graph 1.097x; sync1/sync10 no effect; dose-response; all bit-exact |
| G10 Article Evidence | figures + captions | **PASS** | 9 figures x (SVG+PNG+caption JSON) + README |
| G11 AMD Toolchain Package | deliverable to AMD | **PASS** | amd_toolchain/AMD_RGP_TOOLCHAIN_ISSUE.md (7 findings, reproducer, requests) |
| G12 GitHub Delivery | code, reports, evidence delivered | **PASS** | commit on PR #9 branch via API (see reports/GITHUB_DELIVERY.json); draft, not merged |

## Mission verdict

**PARTIAL**

Core gates G03, G05 and G06 are only partially satisfied. The single blocking cause is the RGP
toolchain on this host: no headless kernel-timeline export, the GUI cannot complete loading the 193 MB
HIP trace, and after the GUI was force-killed the RDP CLI hangs at feature-enable until a reboot
(out of the authorised scope). Everything that the hardware and the runtime can measure directly was
measured and delivered.