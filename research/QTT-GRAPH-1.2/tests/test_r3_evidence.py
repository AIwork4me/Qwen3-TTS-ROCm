"""QTT-GRAPH-1.2 evidence integrity tests (CPU only, no GPU, no model).

These tests do not re-run science; they assert that the delivered evidence is internally
consistent and that every claim in the reports is backed by a file:

  * the current reference manifest has one codes hash, 227 frames, no EOS
  * every benchmark row has the same codes hash and a positive wall time
  * every CAPTURED profile in the index exists, matches its SHA256, has the AMD_RDF magic,
    and (for reference runs) its target codes hash equals the reference hash
  * the F4 timeline artefacts and the figures exist
"""
from __future__ import annotations
import csv
import hashlib
import json
import os

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REF_HASH = "7de7a0ea73da5dc788471d24f2b2410eb66c92f99c1410078476f3f9f6a4690f"


def jload(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        pytest.skip(f"missing {rel}")
    return json.load(open(p, encoding="utf-8"))


def test_reference_manifest_is_single_trajectory():
    m = jload("reference/CURRENT_REFERENCE_MANIFEST.json")
    assert len(m["distinct_codes_hashes"]) == 1
    assert list(m["distinct_codes_hashes"])[0] == REF_HASH
    assert m["frames"] == [227]
    assert m["eos_total"] == 0
    assert all(not r["frames_eq_cap_minus_1"] for r in m["runs"])


def test_reference_equivalence_verdict():
    e = jload("reference/REFERENCE_EQUIVALENCE.json")
    assert e["verdict_B1_F1_F2_F4_equivalent"] is True
    assert e["single_codes_sha256_all_runs"] is True
    assert e["processes_per_backend"]["official"] >= 3


def test_benchmark_rows_are_one_trajectory():
    p = os.path.join(ROOT, "benchmarks", "B1_F1_F2_F4_RAW_BENCHMARK.csv")
    if not os.path.exists(p):
        pytest.skip("no benchmark csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    assert rows
    assert {r["codes_sha256"] for r in rows} == {REF_HASH}
    assert all(float(r["wall_s"]) > 0 for r in rows)
    assert {r["frames"] for r in rows} == {"227"}
    assert all(r["eos_in_codes"] == "0" for r in rows)


def test_benchmark_statistics_present():
    s = jload("benchmarks/B1_F1_F2_F4_STATISTICS.json")
    for lab in ("B1", "F1", "F2", "F4"):
        assert lab in s["per_mode"], lab
        assert s["per_mode"][lab]["n_generations"] >= 3
        assert s["per_mode"][lab]["wall_s"]["ci95"][0] is not None


def test_captured_profiles_are_intact_and_real():
    idx = jload("capture/F4_PROFILE_INDEX.json")
    assert idx["profiles"], "no captured profile"
    for p in idx["profiles"]:
        path = p["path"]
        assert os.path.exists(path)
        assert os.path.getsize(path) == p["bytes"]
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        assert h.hexdigest() == p["sha256"]
        assert p["magic"] == "AMD_RDF "


def test_reference_capture_kept_its_identity():
    idx = jload("capture/F4_PROFILE_INDEX.json")
    ref = [p for p in idx["profiles"] if p["target"]["frames"] == 227]
    assert ref, "no full-length captured run"
    for p in ref:
        assert p["target"]["codes_sha256"] == REF_HASH
        assert p["target"]["codes_match_reference"] is True
        assert p["target"]["eos"] == 0


def test_f4_timeline_artefacts():
    for rel in ("capture/F4_REAL_MODEL_TIMELINE.csv", "capture/F4_KERNEL_TIMELINE_STATUS.csv"):
        assert os.path.exists(os.path.join(ROOT, rel)), rel
    rows = list(csv.DictReader(open(os.path.join(ROOT, "capture/F4_KERNEL_TIMELINE_STATUS.csv"),
                                  encoding="utf-8")))
    assert {r["field"] for r in rows} >= {"kernel_name", "kernel_duration", "inter_kernel_gap"}


def test_figures_exist():
    d = os.path.join(ROOT, "article_evidence")
    if not os.path.isdir(d):
        pytest.skip("no figures yet")
    names = {f.split(".")[0] for f in os.listdir(d)}
    assert any(n.startswith("fig1") for n in names)


def test_no_secret_material_in_pack():
    bad = []
    for dp, _dn, fn in os.walk(ROOT):
        for f in fn:
            if f.endswith((".pem", ".key", ".pfx")):
                bad.append(os.path.join(dp, f))
    assert not bad
