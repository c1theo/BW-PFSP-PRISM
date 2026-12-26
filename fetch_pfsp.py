"""Fetch and SHA-256 pin all 120 canonical Taillard (1993) PFSP benchmark instances."""
import csv
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

AOSA_BASE = "https://raw.githubusercontent.com/aosabook/aosabook/main/src/500lines/flow-shop/code/instances"
BKS_URL = "https://raw.githubusercontent.com/librallu/dogs-pfsp/master/insts/taillard_makespan.csv"

CLASSES = [
    ("20_5", 20, 5),
    ("20_10", 20, 10),
    ("20_20", 20, 20),
    ("50_5", 50, 5),
    ("50_10", 50, 10),
    ("50_20", 50, 20),
    ("100_5", 100, 5),
    ("100_10", 100, 10),
    ("100_20", 100, 20),
    ("200_10", 200, 10),
    ("200_20", 200, 20),
    ("500_20", 500, 20),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "BW-PFSP-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dst.write_bytes(data)


def parse_taillard_file(path: Path, expected_n: int, expected_m: int) -> list[dict]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    out = []
    idx = 0
    while idx < len(lines):
        if lines[idx].lower().startswith("number of jobs"):
            idx += 1
            hdr = [int(x) for x in lines[idx].split()]
            n, m, seed, ub, lb = hdr[0], hdr[1], hdr[2], hdr[3], hdr[4]
            assert n == expected_n and m == expected_m, f"Dim mismatch in {path}: {(n, m)} vs {(expected_n, expected_m)}"
            idx += 1
            if lines[idx].lower().startswith("processing"):
                idx += 1
            mat = []
            for _ in range(m):
                row = []
                while len(row) < n:
                    row.extend(int(x) for x in lines[idx].split())
                    idx += 1
                assert len(row) == n, f"Row len mismatch in {path}: {len(row)} != {n}"
                mat.append(row)
            out.append({
                "n": n,
                "m": m,
                "seed": seed,
                "header_ub": ub,
                "header_lb": lb,
                "min_p": min(min(r) for r in mat),
                "max_p": max(max(r) for r in mat),
                "sum_p": sum(sum(r) for r in mat),
            })
        else:
            idx += 1
    assert len(out) == 10, f"Expected 10 instances in {path}, got {len(out)}"
    return out


def parse_modern_bks(path: Path) -> dict[int, int]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bks = {}
    reader = csv.DictReader(lines)
    for row in reader:
        alt = (row.get("alt_name") or "").strip().upper()
        primal = (row.get("bk_primal") or "").strip()
        if alt.startswith("TA") and alt[2:].isdigit() and primal.isdigit():
            bks[int(alt[2:])] = int(primal)
    assert len(bks) == 120, f"Expected 120 modern BKS entries, got {len(bks)}"
    return bks


def main() -> None:
    bks_path = DATA_DIR / "taillard_makespan.csv"
    download(BKS_URL, bks_path)
    modern_bks = parse_modern_bks(bks_path)
    print(f"Parsed {len(modern_bks)} modern BKS entries from taillard_makespan.csv")

    files_meta = {}
    instances = []
    tid = 1
    tighter_count = 0
    for tag, n, m in CLASSES:
        fname = f"tai{tag}.txt"
        fpath = DATA_DIR / fname
        download(f"{AOSA_BASE}/{fname}", fpath)
        files_meta[fname] = {
            "url": f"{AOSA_BASE}/{fname}",
            "bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }
        parsed = parse_taillard_file(fpath, n, m)
        for local_idx, info in enumerate(parsed):
            inst_id = f"ta{tid:03d}"
            inst_alias = f"tai{tag}_{local_idx + 1}"
            h_ub = info["header_ub"]
            h_lb = info["header_lb"]
            m_ub = modern_bks[tid]
            # Use the tightest published UB (modern literature BKS vs 1993 Taillard header)
            pub_ub = min(h_ub, m_ub)
            pub_lb = h_lb
            if pub_ub < h_ub:
                tighter_count += 1
            instances.append({
                "id": inst_id,
                "alias": inst_alias,
                "tid": tid,
                "size_class": f"{n}x{m}",
                "file": fname,
                "local_idx": local_idx,
                "n": n,
                "m": m,
                "taillard_seed": info["seed"],
                "header_ub": h_ub,
                "header_lb": h_lb,
                "published_ub": pub_ub,
                "published_lb": pub_lb,
                "is_proven_opt": pub_ub == pub_lb,
                "sum_p": info["sum_p"],
            })
            tid += 1

    files_meta["taillard_makespan.csv"] = {
        "url": BKS_URL,
        "bytes": bks_path.stat().st_size,
        "sha256": sha256_file(bks_path),
    }

    manifest = {
        "benchmark": "Official Taillard (1993) Permutation Flow Shop Scheduling Problem (PFSP)",
        "num_files": len(CLASSES),
        "num_instances": len(instances),
        "tighter_modern_ubs_vs_1993_header": tighter_count,
        "proven_opt_count": sum(1 for x in instances if x["is_proven_opt"]),
        "files": files_meta,
        "instances": instances,
    }
    mpath = DATA_DIR / "manifest_pfsp_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Manifest written: {len(instances)} instances across {len(CLASSES)} files | "
        f"tighter_modern_ubs={tighter_count} | proven_opt={manifest['proven_opt_count']}/120"
    )
    # Spot check first and last instance
    for x in (instances[0], instances[50], instances[110], instances[119]):
        print(f"  {x['id']} ({x['alias']}): n={x['n']} m={x['m']} hdr_ub={x['header_ub']} pub_ub={x['published_ub']} pub_lb={x['published_lb']}")


if __name__ == "__main__":
    main()
