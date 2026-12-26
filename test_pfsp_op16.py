"""Zero-trust OP-16 verification suite for BW-PFSP-PRISM across all 120 official Taillard (1993) PFSP benchmarks."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RES_DIR = ROOT / "results"
CERT_DIR = RES_DIR / "certs"

sys.path.insert(0, str(ROOT))
from verify_pfsp import parse_raw_taillard_instance, verify_pfsp_certificate, verify_pfsp_in_memory


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_taillard_sha256_and_manifest_integrity():
    mpath = DATA_DIR / "manifest_pfsp_sha256.json"
    assert mpath.exists(), "manifest_pfsp_sha256.json missing"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["num_files"] == 12
    assert manifest["num_instances"] == 120
    assert len(manifest["instances"]) == 120
    assert len(manifest["files"]) == 13  # 12 tai*.txt + taillard_makespan.csv
    for fname, meta in manifest["files"].items():
        fpath = DATA_DIR / fname
        assert fpath.exists(), f"Missing official file: {fname}"
        assert fpath.stat().st_size == meta["bytes"], f"Size mismatch on {fname}"
        assert sha256_file(fpath) == meta["sha256"], f"SHA-256 mismatch on {fname}"
    # Verify all 12 size classes have exactly 10 instances
    classes = {}
    for inst in manifest["instances"]:
        classes[inst["size_class"]] = classes.get(inst["size_class"], 0) + 1
    assert len(classes) == 12
    assert all(v == 10 for v in classes.values())


def test_2_hostile_negative_controls_10_of_10_rejected():
    manifest = json.loads((DATA_DIR / "manifest_pfsp_sha256.json").read_text(encoding="utf-8"))
    inst0 = manifest["instances"][0]
    fpath = DATA_DIR / inst0["file"]
    n, m, proc = parse_raw_taillard_instance(fpath, inst0["local_idx"])
    cert_path = CERT_DIR / f"{inst0['id']}.pfsp.json"
    assert cert_path.exists(), f"Missing cert {cert_path}"
    good = json.loads(cert_path.read_text(encoding="utf-8"))
    ok, msg, rec = verify_pfsp_in_memory(n, m, proc, good)
    assert ok and rec == good["cmax"], f"Good cert failed: {msg}"

    base_perm = list(good["perm"])
    base_cmax = int(good["cmax"])

    hostiles = [
        ("missing_perm", {"cmax": base_cmax}),
        ("missing_cmax", {"perm": base_perm}),
        ("drift_minus_1", {"perm": base_perm, "cmax": base_cmax - 1}),
        ("drift_plus_1", {"perm": base_perm, "cmax": base_cmax + 1}),
        ("truncated_perm", {"perm": base_perm[:-1], "cmax": base_cmax}),
        ("extra_job", {"perm": base_perm + [0], "cmax": base_cmax}),
        ("duplicate_job", {"perm": [base_perm[0]] + base_perm[:-1], "cmax": base_cmax}),
        ("negative_job", {"perm": [-1] + base_perm[1:], "cmax": base_cmax}),
        ("oob_job", {"perm": [n] + base_perm[1:], "cmax": base_cmax}),
        ("bool_cmax_or_float", {"perm": base_perm, "cmax": float(base_cmax)}),
    ]
    assert len(hostiles) == 10
    for name, bad in hostiles:
        ok_b, msg_b, _ = verify_pfsp_in_memory(n, m, proc, bad)
        assert not ok_b, f"Hostile control '{name}' was unexpectedly accepted!"


def test_3_live_werror_compile_self_test_and_4mode_smoke():
    exe = ROOT / ("bw_pfsp_prism_test.exe" if sys.platform.startswith("win") else "bw_pfsp_prism_test")
    cpp = ROOT / "bw_pfsp_prism.cpp"
    try:
        comp = subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
            capture_output=True, text=True, check=True,
        )
        assert comp.stderr.strip() == "", f"Unexpected compiler output: {comp.stderr}"
        st = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True, check=True)
        assert "SELF-TEST PASS:" in st.stdout
        assert "perms=40320" in st.stdout
        assert "drift=0" in st.stdout

        manifest = json.loads((DATA_DIR / "manifest_pfsp_sha256.json").read_text(encoding="utf-8"))
        inst = manifest["instances"][0]
        fpath = DATA_DIR / inst["file"]
        for mode in ("neh_classic", "swap_ils_notaillard", "ig_noblock_nomemetic", "prism"):
            tmp_cert = RES_DIR / f"_tmp_smoke_{mode}.json"
            res = subprocess.run(
                [str(exe), "--input", str(fpath), "--idx", str(inst["local_idx"]),
                 "--mode", mode, "--time", "0.10", "--seed", "7", "--threads", "1",
                 "--cert-out", str(tmp_cert)],
                capture_output=True, text=True, check=True,
            )
            out = json.loads(res.stdout.strip())
            cert = json.loads(tmp_cert.read_text(encoding="utf-8"))
            ok, msg, rec = verify_pfsp_certificate(fpath, inst["local_idx"], cert)
            tmp_cert.unlink(missing_ok=True)
            assert ok and rec == out["cmax"], f"Smoke verify fail {mode}: {msg}"
    finally:
        exe.unlink(missing_ok=True)


def test_4_all_120_disk_certs_independently_replayed_zero_drift():
    manifest = json.loads((DATA_DIR / "manifest_pfsp_sha256.json").read_text(encoding="utf-8"))
    summary = json.loads((RES_DIR / "pfsp_prism_summary.json").read_text(encoding="utf-8"))
    cert_files = sorted(CERT_DIR.glob("*.pfsp.json"))
    assert len(cert_files) == 120, f"Expected EXACTLY 120 cert files, found {len(cert_files)}"

    total_jobs_scheduled = 0
    total_ops_replayed = 0
    sum_cmax = 0
    sum_ub = 0
    arpds = []
    hits = 0

    for inst in manifest["instances"]:
        cp = CERT_DIR / f"{inst['id']}.pfsp.json"
        assert cp.exists(), f"Missing disk cert for {inst['id']}"
        cert = json.loads(cp.read_text(encoding="utf-8"))
        fpath = DATA_DIR / inst["file"]
        ok, msg, rec = verify_pfsp_certificate(fpath, inst["local_idx"], cert)
        assert ok, f"Cert replay failed for {inst['id']}: {msg}"
        assert rec >= inst["published_lb"], f"Impossible cmax {rec} < published LB {inst['published_lb']} on {inst['id']}"
        total_jobs_scheduled += inst["n"]
        total_ops_replayed += inst["n"] * inst["m"]
        sum_cmax += rec
        sum_ub += inst["published_ub"]
        arpds.append(100.0 * (rec - inst["published_ub"]) / inst["published_ub"])
        if rec <= inst["published_ub"]:
            hits += 1

    recomputed_mean_arpd = sum(arpds) / len(arpds)
    assert total_jobs_scheduled == 14100
    assert total_ops_replayed == 219500
    assert abs(recomputed_mean_arpd - summary["part_b"]["mean_arpd_pct"]) < 1e-4
    assert hits == summary["part_b"]["bks_hits"]
    assert sum_cmax == summary["part_b"]["sum_cmax"]
    assert sum_ub == summary["part_b"]["sum_published_ub"]


def test_5_wilcoxon_parity_zero_em_dashes_and_zero_leaks():
    abl = json.loads((RES_DIR / "pfsp_ablation_120.json").read_text(encoding="utf-8"))
    summary = json.loads((RES_DIR / "pfsp_prism_summary.json").read_text(encoding="utf-8"))
    runs = abl["runs"]
    assert len(runs) == 960

    # Group mean ARPD per (mode, id) across the 2 seeds
    by_mode = {}
    for r in runs:
        by_mode.setdefault(r["mode"], {}).setdefault(r["id"], []).append(r["arpd_pct"])

    ids = sorted(by_mode["prism"].keys())
    assert len(ids) == 120
    prism_v = [sum(by_mode["prism"][i]) / 2.0 for i in ids]

    for base in ("neh_classic", "swap_ils_notaillard", "ig_noblock_nomemetic"):
        base_v = [sum(by_mode[base][i]) / 2.0 for i in ids]
        diffs = [b - p for b, p in zip(base_v, prism_v)]
        wins = sum(1 for d in diffs if d > 1e-12)
        ties = sum(1 for d in diffs if abs(d) <= 1e-12)
        losses = sum(1 for d in diffs if d < -1e-12)
        nz = [d for d in diffs if abs(d) > 1e-12]
        pval = float(wilcoxon(nz, alternative="two-sided").pvalue) if nz else 1.0
        rec = summary["part_a"]["wilcoxon_vs_prism"][base]
        assert rec["wins"] == wins and rec["ties"] == ties and rec["losses"] == losses
        assert abs(rec["p_value"] - pval) < 1e-9

    # Zero em dashes & zero secret/legacy leaks across all source/report files
    forbidden = [
        "\u2014", "API_KEY", "sk-", "ghp_", "persa-colab", "gpu-a100-hm",
        "/tmp/swarm-", "TabPFN-v2.5",
    ]
    scan_files = [
        ROOT / "bw_pfsp_prism.cpp",
        ROOT / "fetch_pfsp.py",
        ROOT / "verify_pfsp.py",
        ROOT / "run_pfsp_suite.py",
        ROOT / "generate_pfsp_report_and_plots.py",
        ROOT / "PFSP_PRISM_REPORT.md",
        RES_DIR / "pfsp_prism_summary.json",
    ]
    for sf in scan_files:
        assert sf.exists(), f"Missing expected artifact: {sf}"
        txt = sf.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token {tok!r} found in {sf.name}"
        assert not re.search(r"\bOpal\b", txt), f"Forbidden token Opal found in {sf.name}"
