"""Run controlled Part A equal-time 1T ablations and Part B deep 8T push on all 120 Taillard PFSP benchmarks."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RES_DIR = ROOT / "results"
CERT_DIR = RES_DIR / "certs"
RES_DIR.mkdir(parents=True, exist_ok=True)
CERT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from verify_pfsp import verify_pfsp_certificate

MODES = ["neh_classic", "swap_ils_notaillard", "ig_noblock_nomemetic", "prism"]
SEEDS = [42, 137]


def get_exe() -> str:
    if os.name == "nt":
        return str(ROOT / "bw_pfsp_prism.exe")
    return str(ROOT / "bw_pfsp_prism")


def ablation_budget(size_class: str) -> float:
    n = int(size_class.split("x")[0])
    if n <= 20:
        return 0.25
    if n <= 50:
        return 0.40
    if n <= 100:
        return 0.60
    if n <= 200:
        return 1.00
    return 1.60


def deep_budget(size_class: str) -> float:
    if size_class in ("20x5", "20x10", "20x20"):
        return 2.0
    if size_class in ("50x5", "50x10"):
        return 3.0
    if size_class == "50x20":
        return 6.0
    if size_class in ("100x5", "100x10"):
        return 4.0
    if size_class == "100x20":
        return 8.0
    if size_class == "200x10":
        return 6.0
    if size_class == "200x20":
        return 12.0
    return 15.0  # 500x20


def run_one(args: tuple) -> dict:
    inst, mode, seed, budget, threads, save_cert = args
    exe = get_exe()
    fpath = DATA_DIR / inst["file"]
    cert_path = CERT_DIR / f"{inst['id']}.pfsp.json" if save_cert else None
    cmd = [
        exe,
        "--input", str(fpath),
        "--idx", str(inst["local_idx"]),
        "--mode", mode,
        "--time", f"{budget:.3f}",
        "--seed", str(seed),
        "--threads", str(threads),
    ]
    if cert_path is not None:
        cmd.extend(["--cert-out", str(cert_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = json.loads(res.stdout.strip())

    if cert_path is not None:
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        ok, msg, rec = verify_pfsp_certificate(fpath, inst["local_idx"], cert)
        if not ok or rec != out["cmax"]:
            raise RuntimeError(f"VERIFY FAIL {inst['id']} {mode}: ok={ok} msg={msg} rec={rec} out={out['cmax']}")
        # Enrich cert with clean provenance metadata (without modifying perm/cmax)
        cert["id"] = inst["id"]
        cert["alias"] = inst["alias"]
        cert["size_class"] = inst["size_class"]
        cert["file"] = inst["file"]
        cert["published_ub"] = inst["published_ub"]
        cert["header_ub"] = inst["header_ub"]
        cert["published_lb"] = inst["published_lb"]
        cert_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")

    ub = inst["published_ub"]
    arpd = 100.0 * (out["cmax"] - ub) / ub
    return {
        "id": inst["id"],
        "alias": inst["alias"],
        "size_class": inst["size_class"],
        "n": inst["n"],
        "m": inst["m"],
        "mode": mode,
        "seed": seed,
        "threads": threads,
        "budget_sec": budget,
        "cmax": out["cmax"],
        "published_ub": ub,
        "header_ub": inst["header_ub"],
        "published_lb": inst["published_lb"],
        "arpd_pct": round(arpd, 6),
        "hit_bks": out["cmax"] <= ub,
        "beat_bks": out["cmax"] < ub,
        "elapsed_sec": out["elapsed_sec"],
        "ls_ops": out["ls_ops"],
        "block_ops": out["block_ops"],
        "pr_ops": out["pr_ops"],
        "ig_iters": out["ig_iters"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["ablation", "push_local", "push_giant", "push_all"], required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    manifest = json.loads((DATA_DIR / "manifest_pfsp_sha256.json").read_text(encoding="utf-8"))
    instances = manifest["instances"]
    t_start = time.time()

    if args.part == "ablation":
        jobs = []
        for inst in instances:
            b = ablation_budget(inst["size_class"])
            for mode in MODES:
                for seed in SEEDS:
                    jobs.append((inst, mode, seed, b, 1, False))
        print(f"Running Part A equal-time 1T ablation: {len(jobs)} runs on {args.workers} workers...")
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, r in enumerate(ex.map(run_one, jobs), 1):
                rows.append(r)
                if idx % 120 == 0 or idx == len(jobs):
                    print(f"  [ablation] {idx}/{len(jobs)} done ({time.time() - t_start:.1f}s)")
        out_path = RES_DIR / "pfsp_ablation_120.json"
        out_path.write_text(json.dumps({"part": "ablation", "runs": rows}, indent=2), encoding="utf-8")
        # Quick summary per mode
        for m in MODES:
            sub = [r for r in rows if r["mode"] == m]
            mean_arpd = sum(r["arpd_pct"] for r in sub) / len(sub)
            hits = sum(1 for r in sub if r["hit_bks"])
            print(f"  ARM {m:22s}: mean_arpd={mean_arpd:.4f}% hits={hits}/{len(sub)}")

    else:
        if args.part == "push_local":
            subset = [x for x in instances if x["n"] <= 100]
            out_name = "pfsp_push_local_90.json"
        elif args.part == "push_giant":
            subset = [x for x in instances if x["n"] >= 200]
            out_name = "pfsp_push_giant_30.json"
        else:
            subset = instances
            out_name = "pfsp_push_all_120.json"

        jobs = [(inst, "prism", 2026, deep_budget(inst["size_class"]), args.threads, True) for inst in subset]
        print(f"Running {args.part}: {len(jobs)} instances x {args.threads}T (workers={args.workers})...")
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, r in enumerate(ex.map(run_one, jobs), 1):
                rows.append(r)
                print(
                    f"  [{args.part} {idx:3d}/{len(jobs)}] {r['id']} ({r['size_class']:6s}) "
                    f"cmax={r['cmax']:6d} ub={r['published_ub']:6d} arpd={r['arpd_pct']:+6.3f}% "
                    f"ig={r['ig_iters']:7d} blk={r['block_ops']:6d} pr={r['pr_ops']:5d}"
                )
        out_path = RES_DIR / out_name
        out_path.write_text(json.dumps({"part": args.part, "threads": args.threads, "runs": rows}, indent=2), encoding="utf-8")
        mean_arpd = sum(r["arpd_pct"] for r in rows) / len(rows)
        hits = sum(1 for r in rows if r["hit_bks"])
        beats = sum(1 for r in rows if r["beat_bks"])
        print(
            f"DONE {args.part} ({time.time() - t_start:.1f}s): "
            f"mean_arpd={mean_arpd:.4f}% hits={hits}/{len(rows)} beats={beats}"
        )


if __name__ == "__main__":
    main()
