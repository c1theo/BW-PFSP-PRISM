# BW-PFSP-PRISM

**Clean-Room Native C++20/OpenMP Solver for the Permutation Flow Shop Scheduling Problem (`F_m | prmu | C_max`) Across All `120` Official Taillard (1993) Benchmarks (`20x5 .. 500x20`)**

- **Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint:** Paper #76 (CC-BY-4.0) | **Code License:** MIT
- **Zero External Solvers:** Pure C++20 + OpenMP (`g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`, `0` warnings, strictly blind CLI with `0` UB/LB inputs).

## Key Verified Results (`1,080` Exact-Verified Runs, `120/120` Persisted `.pfsp.json` Certificates)

- **Part A Equal-Time 1T 4-Arm Ablation (`960` runs = `120` inst x `4` arms x `2` seeds):**
  - **`BW-PFSP-PRISM`: `0.5875%` Mean ARPD** (`0.5333%` Best-2, `48/120` Best-2 BKS) sweeps ALL `3/3` baselines on BOTH All-120 and Hard-50 (`50x20, 100x20, 200x10, 200x20, 500x20`):
    - vs `IG-RS` (`0.7442%`): **`69W-37T-14L` (`p = 4.18e-10`)** | Hard-50: **`43W-1T-6L` (`p = 1.60e-09`)**
    - vs `NEH-Classic` (`1.5440%`): **`99W-20T-1L` (`p = 1.11e-17`)** | Hard-50: **`50W-0T-0L` (`p = 1.78e-15`)**
    - vs `Swap-ILS` (`2.1938%`): **`111W-9T-0L` (`p = 5.99e-20`)** | Hard-50: **`50W-0T-0L` (`p = 1.78e-15`)**
- **Part B Deep 8-Thread Push (`120/120` Verified Disk Certificates Across `14,100` Jobs & `219,500` DP Operations, `0` Drift):**
  - **`0.2173%` Mean ARPD** against strict modern literature BKS (`0.0000%` median, **`61/120` exact modern BKS**, `10/10` on `20x5, 20x10, 20x20, 50x5, 100x5`, `0.0210%` on `100x10`, `0.0338%` on `200x10`, `0.3642%` on `500x20`).
  - **`-0.0838%` Mean ARPD** against Taillard's original 1993 file-header UBs (`104/120 <= 1993 UB`, `45/120` strictly better).

## Reproduce & Independently Verify

```bash
python fetch_pfsp.py
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_pfsp_prism.cpp -o bw_pfsp_prism
./bw_pfsp_prism --self-test
python -m pytest -v test_pfsp_op16.py
```

![BW-PFSP-PRISM Dashboard](results/pfsp_prism_dashboard.png)
