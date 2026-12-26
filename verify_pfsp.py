"""Independent zero-shared-code exact integer verifier for Taillard (1993) PFSP certificates."""
from pathlib import Path
from typing import Any


def parse_raw_taillard_instance(txt_path: Path, local_idx: int) -> tuple[int, int, list[list[int]]]:
    """Parse strictly (n, m, p[m][n]) directly from a raw Taillard tai*.txt file."""
    lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    blocks = []
    idx = 0
    while idx < len(lines):
        if lines[idx].lower().startswith("number of jobs"):
            idx += 1
            hdr = [int(x) for x in lines[idx].split()]
            n, m = hdr[0], hdr[1]
            idx += 1
            if lines[idx].lower().startswith("processing"):
                idx += 1
            mat = []
            for _ in range(m):
                row = []
                while len(row) < n:
                    row.extend(int(x) for x in lines[idx].split())
                    idx += 1
                if len(row) != n:
                    raise ValueError(f"Malformed row length {len(row)} != {n}")
                mat.append(row)
            blocks.append((n, m, mat))
        else:
            idx += 1
    if not (0 <= local_idx < len(blocks)):
        raise IndexError(f"local_idx {local_idx} out of range for {txt_path} ({len(blocks)} blocks)")
    return blocks[local_idx]


def exact_pfsp_makespan(n: int, m: int, proc: list[list[int]], perm: list[int]) -> int:
    """Exact integer O(n*m) flow-shop makespan DP with zero floating-point arithmetic."""
    prev_row = [0] * n
    for i in range(m):
        p_i = proc[i]
        cur_row = [0] * n
        run = 0
        for k in range(n):
            j = perm[k]
            above = prev_row[k]
            start = run if run >= above else above
            run = start + p_i[j]
            cur_row[k] = run
        prev_row = cur_row
    return prev_row[n - 1]


def verify_pfsp_in_memory(
    n: int,
    m: int,
    proc: list[list[int]],
    cert: dict[str, Any],
) -> tuple[bool, str, int]:
    """Zero-trust verification of a PFSP permutation certificate."""
    if not isinstance(cert, dict):
        return False, "certificate must be a dict", -1
    if "perm" not in cert or "cmax" not in cert:
        return False, "missing required keys 'perm' or 'cmax'", -1

    perm = cert["perm"]
    claimed = cert["cmax"]
    if isinstance(claimed, bool) or not isinstance(claimed, int):
        return False, f"claimed cmax must be strict int, got {type(claimed).__name__}", -1
    if claimed <= 0:
        return False, f"claimed cmax must be positive, got {claimed}", -1
    if not isinstance(perm, list):
        return False, "perm must be a list", -1
    if len(perm) != n:
        return False, f"perm length {len(perm)} != n={n}", -1

    seen = [False] * n
    for idx, j in enumerate(perm):
        if isinstance(j, bool) or not isinstance(j, int):
            return False, f"perm[{idx}] is not strict int: {j!r}", -1
        if j < 0 or j >= n:
            return False, f"perm[{idx}]={j} out of bounds [0, {n - 1}]", -1
        if seen[j]:
            return False, f"duplicate job {j} in perm", -1
        seen[j] = True

    recomputed = exact_pfsp_makespan(n, m, proc, perm)
    if recomputed != claimed:
        return False, f"makespan drift: recomputed={recomputed} != claimed={claimed}", recomputed

    return True, "OK", recomputed


def verify_pfsp_certificate(txt_path: Path, local_idx: int, cert: dict[str, Any]) -> tuple[bool, str, int]:
    n, m, proc = parse_raw_taillard_instance(txt_path, local_idx)
    return verify_pfsp_in_memory(n, m, proc, cert)
