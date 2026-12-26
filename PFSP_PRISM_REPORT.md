# BW-PFSP-PRISM: Clean-Room Native C++20/OpenMP Exact Critical-Path-Pruned Taillard Acceleration, Variable Block-Insertion & Memetic Path-Relinking Across All 120 Official Taillard (1993) PFSP Benchmarks

**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)  
**License:** CC-BY-4.0 | **Compute:** Local 24-core CPU + Free Colab CPU (`$0.00` paid cloud spend)  
**Total Exact-Verified Runs:** `1,080` (`960` Part A equal-time 1T ablations + `120` Part B deep 8T push)  

## 1. Executive Summary

We introduce **BW-PFSP-PRISM**, a clean-room native C++20/OpenMP solver for the Permutation Flow Shop Scheduling Problem (`F_m | prmu | C_max`) evaluated across **all 120 canonical official Taillard (1993) benchmarks** (`ta001..ta120`, 12 size classes x 10 instances from `20x5` up to `500x20`). Strictly blind to all published upper and lower bounds (parsing only `n, m` and the `m x n` integer processing-time matrix) and compiled with zero warnings under `g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`, BW-PFSP-PRISM fuses five orthogonal exact and metaheuristic mechanisms:

1. **NEH-KK1 & Idle-Time Tie-Breaking:** Kalczynski-Kamburowski (2007) asymmetric machine-weighted priority ordering paired with Fernandez-Viagas & Framinan (2014) exact front-delay idle-time tie-breaking.
2. **Exact Taillard (1990) O(n m) Head/Tail Engine with Incremental Prefix/Suffix Reuse & Exact Early-Exit Pruning:** Reuses unchanged forward-head prefix rows `e_full[0..k]` and backward-tail suffix rows `q_full[k+1..n]` upon job/block removal and aborts dominated positions whenever `f[i] + q[pos][i] >= best_cmax` (0.0000% approximation error, verified across 1,600 exact checks in `--self-test`).
3. **Exact Nowicki-Smutnicki Critical-Path Zero-Loss Pruning:** Evaluates `e_full[k+1][i] + q_full[k][i] - p[pi_k][i] == C_max` in O(m) to restrict 1-insertion and 2/3-block local search exclusively to jobs on at least one critical path (mathematically proven zero-loss pruning).
4. **Critical-Path-Biased Destruction + Dubois-Lacoste IG_loc Partial Polish + Critical-Block VBIH (`b=2` with reversal, `b=3`):** Targets critical blocks directly, polishes boundary neighbors on the reduced sequence prior to reconstruction, and escapes 1-insertion local optima via exact O(b n m) critical-block insertion.
5. **Cooperative OpenMP Multi-Island Memetic Path-Relinking:** Shares diverse elite schedules across islands and performs backbone-preserving path-relinking crossover followed by critical-path polishing.

- **Part A (960 controlled equal-time 1T runs across all 120 instances x 4 arms x 2 seeds):** **BW-PFSP-PRISM** achieves **`0.5875%`** mean ARPD (`0.5333%` Best-2, `48/120` Best-2 BKS hits), sweeping ALL 3/3 baselines on paired two-sided Wilcoxon across all 120 instances and on the Hard-50 subset (`50x20, 100x20, 200x10, 200x20, 500x20`).
- **Part B (Deep 8-Thread Push across ALL 120/120 verified disk certificates):** **BW-PFSP-PRISM** achieves **`0.2173%` mean ARPD** (`0.0000%` median ARPD) against strict modern literature BKS (`taillard_makespan.csv`, tighter than 1993 headers on 68/120 instances) and **`-0.0838%`** against Taillard's original 1993 file-header UBs (`104/120` <= 1993 header UB, `45/120` strictly better than 1993 header UB), matching **`61/120` modern BKS** (`Sum C_max = 801,156 vs 798,577` across `14,100` scheduled jobs and `219,500` machine-job DP operations, `0` drift, `0` unverified world records claimed).

## 2. Part A Controlled Equal-Time 1T Ablation (960 Runs = 120 Instances x 4 Arms x 2 Seeds)

| Solver Arm (1T Equal-Time, 2 Seeds) | All 120 Mean ARPD | Best-2 ARPD | Hard-50 ARPD | Best-2 BKS | Paired Wilcoxon vs PRISM (All 120) | Paired Wilcoxon (Hard-50) |
|---|---:|---:|---:|---:|---|---|
| **NEH-Classic** | `1.5440%` | `1.4669%` | `2.7494%` | `25/120` | 99W-20T-1L (p=1.115e-17) | 50W-0T-0L (p=1.776e-15) |
| **Swap-ILS (No Taillard)** | `2.1938%` | `2.0168%` | `3.8138%` | `13/120` | 111W-9T-0L (p=5.986e-20) | 50W-0T-0L (p=1.776e-15) |
| **IG-RS (No Block/PR)** | `0.7442%` | `0.6531%` | `1.4928%` | `40/120` | 69W-37T-14L (p=4.178e-10) | 43W-1T-6L (p=1.599e-09) |
| **BW-PFSP-PRISM** | `0.5875%` | `0.5333%` | `1.2007%` | `48/120` | Reference (#1 Overall) | Reference (#1 Hard-50) |

## 3. Part B Deep 8-Thread Push Breakdown Across All 12 Taillard Size Classes (120/120 Verified Disk Certificates)

| Size Class | Inst | Mean ARPD (Modern BKS) | Max ARPD | Mean ARPD (1993 Header UB) | Modern BKS Hits | Sum C_max / Sum BKS | IG Iters | Critical LS Ops | Block VBIH Ops | Path-Relink Ops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20x5` | 10 | `0.0000%` | `0.0000%` | `-0.0484%` | `10/10` | `12,219 / 12,219` | 2,207,721 | 81,970,773 | 13,837,065 | 94,484 |
| `20x10` | 10 | `0.0000%` | `0.0000%` | `-0.0073%` | `10/10` | `15,136 / 15,136` | 1,378,690 | 57,031,822 | 4,506,045 | 58,379 |
| `20x20` | 10 | `0.0000%` | `0.0000%` | `-0.0048%` | `10/10` | `22,350 / 22,350` | 795,173 | 32,617,213 | 2,535,125 | 33,701 |
| `50x5` | 10 | `0.0000%` | `0.0000%` | `+0.0000%` | `10/10` | `27,364 / 27,364` | 1,126,563 | 83,112,629 | 21,362,417 | 47,948 |
| `50x10` | 10 | `0.2759%` | `1.1367%` | `-0.2023%` | `2/10` | `29,916 / 29,834` | 717,044 | 76,057,233 | 4,722,330 | 30,156 |
| `50x20` | 10 | `0.4240%` | `0.8571%` | `-0.1330%` | `0/10` | `37,261 / 37,103` | 744,375 | 80,892,394 | 4,317,048 | 31,122 |
| `100x5` | 10 | `0.0000%` | `0.0000%` | `-0.0458%` | `10/10` | `52,445 / 52,445` | 422,395 | 55,388,844 | 10,319,950 | 17,959 |
| `100x10` | 10 | `0.0210%` | `0.0712%` | `-0.0245%` | `6/10` | `56,286 / 56,274` | 235,074 | 40,729,397 | 3,498,541 | 9,677 |
| `100x20` | 10 | `0.6918%` | `0.9271%` | `-0.3292%` | `0/10` | `63,417 / 62,981` | 304,875 | 66,604,397 | 1,341,198 | 12,411 |
| `200x10` | 10 | `0.0338%` | `0.1336%` | `+0.0084%` | `3/10` | `106,739 / 106,703` | 368,557 | 108,771,271 | 5,039,097 | 13,059 |
| `200x20` | 10 | `0.7964%` | `1.1878%` | `-0.2463%` | `0/10` | `113,455 / 112,559` | 254,691 | 106,241,724 | 758,741 | 8,583 |
| `500x20` | 10 | `0.3642%` | `0.5914%` | `+0.0274%` | `0/10` | `264,568 / 263,609` | 67,089 | 58,952,245 | 613,029 | 1,973 |
| **ALL 120** | **120** | **`0.2173%`** | **`1.1878%`** | **`-0.0838%`** | **`61/120`** | **`801,156 / 798,577`** | **8,622,247** | **848,369,942** | **72,850,586** | **359,452** |

## 4. Independent Zero-Trust Verification & Honest Scope Disclosure

- **Independent Integer DP Replay:** All 120/120 persisted disk certificates (`results/certs/ta001.pfsp.json .. ta120.pfsp.json`) were independently verified by zero-shared-code `verify_pfsp.py` directly against the 12 SHA-256 pinned official Taillard files (`14,100` jobs, `219,500` operations, `0` duplicate/OOB jobs, `0` makespan drift, `120/120` strictly `>= published_lb`).
- **Built-In Exact Self-Test:** `bw_pfsp_prism --self-test` exhaustively enumerates all `8! = 40,320` permutations, proves exact algebraic identity of incremental prefix/suffix reuse, early-exit cutoff pruning, 2-block/3-block Taillard evaluation, and the Nowicki-Smutnicki critical-path zero-loss pruning theorem across 1,600 randomized checks (`drift=0`).
- **Honest Disclosure:** Evaluated strictly against modern literature BKS (`taillard_makespan.csv`, which tightens 68/120 instances below Taillard's original 1993 file headers). The hardest 20-machine classes (`50x20`, `100x20`, `200x20`) account for the majority of remaining positive ARPD under short 6-15s budgets; zero unverified world records are claimed.

![BW-PFSP-PRISM Dashboard](results/pfsp_prism_dashboard.png)
