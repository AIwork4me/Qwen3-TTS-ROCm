# PR_RECONCILIATION.md — FINAL03 (QTT-GRAPH-1.1-S-FINAL, 2026-12-14)

Actual states re-read via GitHub API on 2026-12-14 (raw lists in
`benchmark/pr_changed_files.json` / `pr_files.json`):

| PR | branch | head | state | changed files |
|---|---|---|---|---|
| #4 | research/qtt-graph-1.1 | 6c04714 | OPEN draft | 96 |
| #5 | runtime/qtt-runtime-1.1.0 | 72308a7 | OPEN draft | 26 |
| #6 | research/qtt-graph-1.1-bit-exact-native-pytorch | 09159ab | OPEN draft | 126 |

## Overlap audit

* **#4 ∩ #6: 69 shared paths with byte-identical blobs; 0 same-path-different-blob.**
  All scientific fixes of the QGC line (core.py gates + RNG restore + QGC15 probe fix,
  select.py platform gate, statistics v2, evidence governance) are identical in both —
  co-developed on one working tree. No content divergence to reconcile.
* **#5 ∩ #6: 0 files.** (Historical note: mission briefing said "no direct overlap" — confirmed.)

## PR #4-only changed files (27) — classification

| Group | Files | Disposition |
|---|---|---|
| Production runtime package | `runtime/{PR_BODY.md, README.md, qtt_runtime/*}` (7) | Belongs to **PR #5** (production engineering delivery); #4's branch carries a snapshot. NOT absorbed into #6 (mission: no unrelated product work). |
| Pre-research repo tooling | `scripts/{benchmark*, quality_eval*, vllm_*, install.sh, run_demo.sh, soak_test, streaming_probe, docker_gpu_e2e, download_models, make_ref_wav, make_finetune_dataset, longtext_ladder, validate_languages, verify_gpu, check_upstream_drift}` (18) | Auxiliary tooling of the R0–R1 era; no bearing on the 1.1-S scientific claims. Stays with #4. |
| Housekeeping | `.gitignore` (root; +6 ignore entries) | No conflict with #6 (which does not touch the root .gitignore). Stays with #4. |

**No absorption into #6 required**: every scientific fix is already present in #6 identically.

## PR #6 content brought in by the concurrent session (marked as historical)

`reports/QTT-GRAPH-1.1/` (RVL_INTEGRATION_REPORT, USER_ACCEPTANCE_GUIDE, USER_LISTENING_GUIDE,
EVALUATOR_SPEC/MANIFEST, PRODUCTION_BACKEND_CONTRACT, ARTIFACT_MANIFEST, RUNTIME_STABILITY,
GFX1100/GFX1151_QUALIFICATION, FINAL_REPORT_CN, S06 listening manifests) entered PR #6 via the
shared working-tree commits (`53f7640`/`e61fa09`/`2c78593`) inside the published prefixes.
These are the concurrent QGC13–16 line's deliverables, carried for completeness and
cross-reference. **They are NOT acceptance requirements of QTT-GRAPH-1.1-S**: the 1.1-S
acceptance matrix lives in `research/QTT-GRAPH-1.1-S/ACCEPTANCE_MATRIX.md` and references only
1.1-S evidence.

## Disposition

* **PR #6** = the primary scientific delivery of this phase (bit-exact ≈3×/2.95× result);
  marked Ready for Review at FINAL closure.
* **PR #4** remains open as the QGC00–16 session's delivery (governance, evaluators, gfx
  requalification, repo tooling). Not auto-closed (holds unique content: the 18 repo scripts +
  its PR-body/report narrative). Merging #6 first does not conflict with #4 (identical shared
  blobs; #4's remaining diff is its unique files).
* **PR #5** remains the production runtime engineering track; zero overlap with #6.
* No PR is auto-merged; `main` untouched by this mission.
