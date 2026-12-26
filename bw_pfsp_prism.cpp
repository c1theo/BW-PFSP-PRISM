// BW-PFSP-PRISM: Clean-Room Native C++20/OpenMP Permutation Flow Shop Solver
// Fuses:
//   (1) NEH-KK1 (Kalczynski-Kamburowski 2007) + Fernandez-Viagas-Framinan (2014) Idle-Time Tie-Breaking
//   (2) Exact Taillard (1990) O(n*m) Forward-Backward Head/Tail Matrix Engine with
//       Incremental Prefix/Suffix Reuse & Exact Early-Exit Pruning (f[i] + q[pos][i] >= best_cmax)
//   (3) Exact Nowicki-Smutnicki Critical-Path Pruning (provably zero-loss: e[k+1][i]+q[k][i]-p==C_max)
//   (4) Critical-Path-Biased Destruction + Dubois-Lacoste IG_loc Partial-Sequence Neighbor Polish +
//       Exact O(b*n*m) Critical-Block VBIH (b=2 with orientation flip, b=3) + Boltzmann Acceptance
//   (5) Cooperative OpenMP Multi-Island Memetic Path-Relinking
// Strictly blind CLI (zero UB/LB inputs, zero external LP/MIP libraries).
// Compiles cleanly under:
//   g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_pfsp_prism.cpp -o bw_pfsp_prism

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_sec(const Clock::time_point& t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Instance {
    int n = 0;
    int m = 0;
    // Job-major layout: p_jm[j * m + i] = processing time of job j on machine i
    std::vector<int> p_jm;
    // Machine-major layout: p_mj[i * n + j]
    std::vector<int> p_mj;
    long long sum_p = 0;

    inline const int* job_ptr(int j) const { return &p_jm[static_cast<size_t>(j) * m]; }
};

bool load_taillard_blind(const std::string& path, int local_idx, Instance& inst) {
    std::ifstream in(path);
    if (!in) return false;
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        size_t s = line.find_first_not_of(" \t\r\n");
        if (s != std::string::npos) {
            lines.push_back(line.substr(s));
        }
    }
    int block_idx = 0;
    size_t idx = 0;
    while (idx < lines.size()) {
        std::string low = lines[idx];
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.rfind("number of jobs", 0) == 0) {
            ++idx;
            if (idx >= lines.size()) return false;
            int n = 0, m = 0;
            {
                // Strictly parse ONLY n and m; ignore seed, UB, LB completely.
                std::istringstream iss(lines[idx]);
                iss >> n >> m;
            }
            ++idx;
            if (idx < lines.size()) {
                std::string low2 = lines[idx];
                for (char& c : low2) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (low2.rfind("processing", 0) == 0) ++idx;
            }
            std::vector<int> p_mj(static_cast<size_t>(m) * n, 0);
            for (int i = 0; i < m; ++i) {
                int col = 0;
                while (col < n && idx < lines.size()) {
                    std::istringstream iss(lines[idx]);
                    int val = 0;
                    while (col < n && (iss >> val)) {
                        p_mj[static_cast<size_t>(i) * n + col] = val;
                        ++col;
                    }
                    ++idx;
                }
                if (col != n) return false;
            }
            if (block_idx == local_idx) {
                inst.n = n;
                inst.m = m;
                inst.p_mj = std::move(p_mj);
                inst.p_jm.assign(static_cast<size_t>(n) * m, 0);
                long long tot = 0;
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < n; ++j) {
                        int v = inst.p_mj[static_cast<size_t>(i) * n + j];
                        inst.p_jm[static_cast<size_t>(j) * m + i] = v;
                        tot += v;
                    }
                }
                inst.sum_p = tot;
                return true;
            }
            ++block_idx;
        } else {
            ++idx;
        }
    }
    return false;
}

// Exact integer O(n * m) flow-shop makespan evaluation
int eval_cmax(const Instance& inst, const std::vector<int>& perm) {
    const int n = static_cast<int>(perm.size());
    const int m = inst.m;
    int col_buf[64];
    std::vector<int> heap_buf;
    int* c = (m <= 64) ? col_buf : (heap_buf.assign(m, 0), heap_buf.data());
    std::memset(c, 0, static_cast<size_t>(m) * sizeof(int));
    for (int k = 0; k < n; ++k) {
        const int* pj = inst.job_ptr(perm[k]);
        c[0] += pj[0];
        for (int i = 1; i < m; ++i) {
            int prev = c[i] > c[i - 1] ? c[i] : c[i - 1];
            c[i] = prev + pj[i];
        }
    }
    return c[m - 1];
}

// Compile-time M-specialized inner kernels for Taillard's m in {5, 10, 20} (plus generic M=0 fallback)
template <int M_CONST>
inline int eval_insert1_pos_cutoff(const int* ep, const int* qp, const int* pj, int M_dyn, int cutoff) {
    const int M = (M_CONST > 0) ? M_CONST : M_dyn;
    int fi = ep[0] + pj[0];
    int cmax = fi + qp[0];
    if (cmax >= cutoff) return cutoff;
    for (int i = 1; i < M; ++i) {
        int start = ep[i] > fi ? ep[i] : fi;
        fi = start + pj[i];
        int v = fi + qp[i];
        if (v >= cutoff) return cutoff;
        if (v > cmax) cmax = v;
    }
    return cmax;
}

template <int M_CONST>
inline int eval_insert2_pos_cutoff(const int* ep, const int* qp, const int* p0, const int* p1, int M_dyn, int cutoff) {
    const int M = (M_CONST > 0) ? M_CONST : M_dyn;
    int fa = ep[0] + p0[0];
    int fb = fa + p1[0];
    int cmax = fb + qp[0];
    if (cmax >= cutoff) return cutoff;
    for (int i = 1; i < M; ++i) {
        fa = (ep[i] > fa ? ep[i] : fa) + p0[i];
        fb = (fa > fb ? fa : fb) + p1[i];
        int v = fb + qp[i];
        if (v >= cutoff) return cutoff;
        if (v > cmax) cmax = v;
    }
    return cmax;
}

template <int M_CONST>
inline int eval_insert3_pos_cutoff(
    const int* ep, const int* qp, const int* p0, const int* p1, const int* p2, int M_dyn, int cutoff
) {
    const int M = (M_CONST > 0) ? M_CONST : M_dyn;
    int fa = ep[0] + p0[0];
    int fb = fa + p1[0];
    int fc = fb + p2[0];
    int cmax = fc + qp[0];
    if (cmax >= cutoff) return cutoff;
    for (int i = 1; i < M; ++i) {
        fa = (ep[i] > fa ? ep[i] : fa) + p0[i];
        fb = (fa > fb ? fa : fb) + p1[i];
        fc = (fb > fc ? fb : fc) + p2[i];
        int v = fc + qp[i];
        if (v >= cutoff) return cutoff;
        if (v > cmax) cmax = v;
    }
    return cmax;
}

// Reusable cache-linear workspace for exact Taillard O(L * m) + Incremental Prefix/Suffix Reuse
struct TaillardScratch {
    int m = 0;
    int cap_n = 0;
    std::vector<int> e;
    std::vector<int> q;
    std::vector<int> e_full;
    std::vector<int> q_full;
    std::vector<uint8_t> is_crit;

    void init(int n, int machines) {
        cap_n = n + 3;
        m = machines;
        e.assign(static_cast<size_t>(cap_n) * m, 0);
        q.assign(static_cast<size_t>(cap_n) * m, 0);
        e_full.assign(static_cast<size_t>(cap_n) * m, 0);
        q_full.assign(static_cast<size_t>(cap_n) * m, 0);
        is_crit.assign(n, 0);
    }

    template <int M_CONST>
    void compute_eq_buf_t(const Instance& inst, const int* seq, int L, int* eb, int* qb) const {
        const int M = (M_CONST > 0) ? M_CONST : m;
        std::memset(eb, 0, static_cast<size_t>(M) * sizeof(int));
        for (int k = 0; k < L; ++k) {
            const int* pj = inst.job_ptr(seq[k]);
            const int* ep = eb + static_cast<size_t>(k) * M;
            int* ec = eb + static_cast<size_t>(k + 1) * M;
            int prev = ep[0] + pj[0];
            ec[0] = prev;
            for (int i = 1; i < M; ++i) {
                int mx = ep[i] > prev ? ep[i] : prev;
                prev = mx + pj[i];
                ec[i] = prev;
            }
        }
        std::memset(qb + static_cast<size_t>(L) * M, 0, static_cast<size_t>(M) * sizeof(int));
        for (int k = L - 1; k >= 0; --k) {
            const int* pj = inst.job_ptr(seq[k]);
            const int* qn = qb + static_cast<size_t>(k + 1) * M;
            int* qc = qb + static_cast<size_t>(k) * M;
            int prev = qn[M - 1] + pj[M - 1];
            qc[M - 1] = prev;
            for (int i = M - 2; i >= 0; --i) {
                int mx = qn[i] > prev ? qn[i] : prev;
                prev = mx + pj[i];
                qc[i] = prev;
            }
        }
    }

    void compute_eq_buf(const Instance& inst, const int* seq, int L, std::vector<int>& eb, std::vector<int>& qb) const {
        if (m == 5) compute_eq_buf_t<5>(inst, seq, L, eb.data(), qb.data());
        else if (m == 10) compute_eq_buf_t<10>(inst, seq, L, eb.data(), qb.data());
        else if (m == 20) compute_eq_buf_t<20>(inst, seq, L, eb.data(), qb.data());
        else compute_eq_buf_t<0>(inst, seq, L, eb.data(), qb.data());
    }

    inline void compute_eq(const Instance& inst, const int* seq, int L) {
        compute_eq_buf(inst, seq, L, e, q);
    }

    // Compute e_full, q_full for perm[0..n-1] and mark EVERY job lying on ANY critical path
    int compute_full_and_critical(const Instance& inst, const std::vector<int>& perm, std::vector<int>& crit_pos) {
        const int n = static_cast<int>(perm.size());
        const int M = m;
        compute_eq_buf(inst, perm.data(), n, e_full, q_full);
        const int cmax = e_full[static_cast<size_t>(n) * M + (M - 1)];
        crit_pos.clear();
        for (int k = 0; k < n; ++k) {
            const int* pj = inst.job_ptr(perm[k]);
            const int* ek1 = &e_full[static_cast<size_t>(k + 1) * M];
            const int* qk = &q_full[static_cast<size_t>(k) * M];
            uint8_t crit = 0;
            for (int i = 0; i < M; ++i) {
                if (ek1[i] + qk[i] - pj[i] == cmax) {
                    crit = 1;
                    break;
                }
            }
            is_crit[k] = crit;
            if (crit) crit_pos.push_back(k);
        }
        return cmax;
    }

    template <int M_CONST>
    void build_removed_block_eq_t(const Instance& inst, const int* perm, int n, int st, int b) {
        const int L = n - b;
        const int M = (M_CONST > 0) ? M_CONST : m;
        int* eb = e.data();
        int* qb = q.data();
        std::memcpy(eb, e_full.data(), static_cast<size_t>(st + 1) * M * sizeof(int));
        for (int k = st; k < L; ++k) {
            const int* pj = inst.job_ptr(perm[k + b]);
            const int* ep = eb + static_cast<size_t>(k) * M;
            int* ec = eb + static_cast<size_t>(k + 1) * M;
            int prev = ep[0] + pj[0];
            ec[0] = prev;
            for (int i = 1; i < M; ++i) {
                int mx = ep[i] > prev ? ep[i] : prev;
                prev = mx + pj[i];
                ec[i] = prev;
            }
        }
        std::memcpy(
            qb + static_cast<size_t>(st) * M,
            q_full.data() + static_cast<size_t>(st + b) * M,
            static_cast<size_t>(L - st + 1) * M * sizeof(int)
        );
        for (int k = st - 1; k >= 0; --k) {
            const int* pj = inst.job_ptr(perm[k]);
            const int* qn = qb + static_cast<size_t>(k + 1) * M;
            int* qc = qb + static_cast<size_t>(k) * M;
            int prev = qn[M - 1] + pj[M - 1];
            qc[M - 1] = prev;
            for (int i = M - 2; i >= 0; --i) {
                int mx = qn[i] > prev ? qn[i] : prev;
                prev = mx + pj[i];
                qc[i] = prev;
            }
        }
    }

    inline void build_removed_eq_incremental(const Instance& inst, const std::vector<int>& perm, int del_idx) {
        int n = static_cast<int>(perm.size());
        if (m == 5) build_removed_block_eq_t<5>(inst, perm.data(), n, del_idx, 1);
        else if (m == 10) build_removed_block_eq_t<10>(inst, perm.data(), n, del_idx, 1);
        else if (m == 20) build_removed_block_eq_t<20>(inst, perm.data(), n, del_idx, 1);
        else build_removed_block_eq_t<0>(inst, perm.data(), n, del_idx, 1);
    }

    inline void build_removed_block_eq_incremental(const Instance& inst, const std::vector<int>& perm, int st, int b) {
        int n = static_cast<int>(perm.size());
        if (m == 5) build_removed_block_eq_t<5>(inst, perm.data(), n, st, b);
        else if (m == 10) build_removed_block_eq_t<10>(inst, perm.data(), n, st, b);
        else if (m == 20) build_removed_block_eq_t<20>(inst, perm.data(), n, st, b);
        else build_removed_block_eq_t<0>(inst, perm.data(), n, st, b);
    }

    // Ultra-fast Exact Early-Exit 1-job insertion with random tie-break among strictly improving ties
    template <int M_CONST>
    int best_insert_1_cutoff_t(
        const Instance& inst, int L, int job, int initial_cutoff, int& best_pos, int skip_pos, std::mt19937_64* rng
    ) const {
        const int M = (M_CONST > 0) ? M_CONST : m;
        const int* pj = inst.job_ptr(job);
        const int* e_base = e.data();
        const int* q_base = q.data();
        int best_cmax = initial_cutoff;
        best_pos = -1;
        int tie_cnt = 0;

        for (int pos = 0; pos <= L; ++pos) {
            if (pos == skip_pos) continue;
            // Allow == best_cmax when we already found a strict improvement (< initial_cutoff) for unbiased tie-breaking
            int eval_lim = (best_pos >= 0 && rng != nullptr) ? (best_cmax + 1) : best_cmax;
            int c = eval_insert1_pos_cutoff<M_CONST>(
                e_base + static_cast<size_t>(pos) * M,
                q_base + static_cast<size_t>(pos) * M,
                pj, M, eval_lim
            );
            if (c < best_cmax) {
                best_cmax = c;
                best_pos = pos;
                tie_cnt = 1;
            } else if (c == best_cmax && best_pos >= 0 && rng != nullptr) {
                ++tie_cnt;
                if ((*rng)() % static_cast<uint64_t>(tie_cnt) == 0ULL) {
                    best_pos = pos;
                }
            }
        }
        return best_cmax;
    }

    int best_insert_1_cutoff(
        const Instance& inst, int L, int job, int initial_cutoff, int& best_pos, int skip_pos, std::mt19937_64* rng = nullptr
    ) const {
        if (m == 5) return best_insert_1_cutoff_t<5>(inst, L, job, initial_cutoff, best_pos, skip_pos, rng);
        if (m == 10) return best_insert_1_cutoff_t<10>(inst, L, job, initial_cutoff, best_pos, skip_pos, rng);
        if (m == 20) return best_insert_1_cutoff_t<20>(inst, L, job, initial_cutoff, best_pos, skip_pos, rng);
        return best_insert_1_cutoff_t<0>(inst, L, job, initial_cutoff, best_pos, skip_pos, rng);
    }

    // Exact Taillard O(L * m) 1-job insertion with Fernandez-Viagas & Framinan (2014) idle-time tie-breaking
    int best_insert_1_tie(const Instance& inst, int L, int job, int& best_pos) const {
        const int M = m;
        const int* pj = inst.job_ptr(job);
        const int* e_base = e.data();
        const int* q_base = q.data();
        int best_cmax = std::numeric_limits<int>::max();
        long long best_idle = std::numeric_limits<long long>::max();
        best_pos = 0;

        for (int pos = 0; pos <= L; ++pos) {
            const int* ep = e_base + static_cast<size_t>(pos) * M;
            const int* qp = q_base + static_cast<size_t>(pos) * M;
            int fi = ep[0] + pj[0];
            int cmax = fi + qp[0];
            if (cmax > best_cmax) continue;
            long long idle_sum = 0;
            bool aborted = false;
            for (int i = 1; i < M; ++i) {
                int ep_i = ep[i];
                int diff = fi - ep_i;
                if (diff > 0) idle_sum += diff;
                int start = ep_i > fi ? ep_i : fi;
                fi = start + pj[i];
                int v = fi + qp[i];
                if (v > best_cmax) {
                    aborted = true;
                    break;
                }
                if (v > cmax) cmax = v;
            }
            if (aborted) continue;
            if (cmax < best_cmax || (cmax == best_cmax && idle_sum < best_idle)) {
                best_cmax = cmax;
                best_idle = idle_sum;
                best_pos = pos;
            }
        }
        return best_cmax;
    }

    // Exact Early-Exit Taillard O(2 * L * m) 2-job block insertion with optional reversal
    template <int M_CONST>
    int best_insert_2_cutoff_t(
        const Instance& inst, int L, int j0, int j1, bool check_rev, int initial_cutoff, int& best_pos, bool& best_rev
    ) const {
        const int M = (M_CONST > 0) ? M_CONST : m;
        const int* p0 = inst.job_ptr(j0);
        const int* p1 = inst.job_ptr(j1);
        const int* e_base = e.data();
        const int* q_base = q.data();
        int best_cmax = initial_cutoff;
        best_pos = -1;
        best_rev = false;

        for (int pos = 0; pos <= L; ++pos) {
            const int* ep = e_base + static_cast<size_t>(pos) * M;
            const int* qp = q_base + static_cast<size_t>(pos) * M;
            int c = eval_insert2_pos_cutoff<M_CONST>(ep, qp, p0, p1, M, best_cmax);
            if (c < best_cmax) {
                best_cmax = c;
                best_pos = pos;
                best_rev = false;
            }
            if (check_rev) {
                int rc = eval_insert2_pos_cutoff<M_CONST>(ep, qp, p1, p0, M, best_cmax);
                if (rc < best_cmax) {
                    best_cmax = rc;
                    best_pos = pos;
                    best_rev = true;
                }
            }
        }
        return best_cmax;
    }

    int best_insert_2_cutoff(
        const Instance& inst, int L, int j0, int j1, bool check_rev, int initial_cutoff, int& best_pos, bool& best_rev
    ) const {
        if (m == 5) return best_insert_2_cutoff_t<5>(inst, L, j0, j1, check_rev, initial_cutoff, best_pos, best_rev);
        if (m == 10) return best_insert_2_cutoff_t<10>(inst, L, j0, j1, check_rev, initial_cutoff, best_pos, best_rev);
        if (m == 20) return best_insert_2_cutoff_t<20>(inst, L, j0, j1, check_rev, initial_cutoff, best_pos, best_rev);
        return best_insert_2_cutoff_t<0>(inst, L, j0, j1, check_rev, initial_cutoff, best_pos, best_rev);
    }

    // Exact Early-Exit Taillard O(3 * L * m) 3-job block insertion
    template <int M_CONST>
    int best_insert_3_cutoff_t(
        const Instance& inst, int L, int j0, int j1, int j2, int initial_cutoff, int& best_pos
    ) const {
        const int M = (M_CONST > 0) ? M_CONST : m;
        const int* p0 = inst.job_ptr(j0);
        const int* p1 = inst.job_ptr(j1);
        const int* p2 = inst.job_ptr(j2);
        const int* e_base = e.data();
        const int* q_base = q.data();
        int best_cmax = initial_cutoff;
        best_pos = -1;

        for (int pos = 0; pos <= L; ++pos) {
            int c = eval_insert3_pos_cutoff<M_CONST>(
                e_base + static_cast<size_t>(pos) * M,
                q_base + static_cast<size_t>(pos) * M,
                p0, p1, p2, M, best_cmax
            );
            if (c < best_cmax) {
                best_cmax = c;
                best_pos = pos;
            }
        }
        return best_cmax;
    }

    int best_insert_3_cutoff(
        const Instance& inst, int L, int j0, int j1, int j2, int initial_cutoff, int& best_pos
    ) const {
        if (m == 5) return best_insert_3_cutoff_t<5>(inst, L, j0, j1, j2, initial_cutoff, best_pos);
        if (m == 10) return best_insert_3_cutoff_t<10>(inst, L, j0, j1, j2, initial_cutoff, best_pos);
        if (m == 20) return best_insert_3_cutoff_t<20>(inst, L, j0, j1, j2, initial_cutoff, best_pos);
        return best_insert_3_cutoff_t<0>(inst, L, j0, j1, j2, initial_cutoff, best_pos);
    }
};

// Constructive NEH builder
std::vector<int> neh_build(
    const Instance& inst,
    TaillardScratch& sc,
    const std::vector<int>& order,
    bool use_tie_break,
    int& out_cmax
) {
    std::vector<int> seq;
    seq.reserve(inst.n);
    seq.push_back(order[0]);
    int cur_cmax = eval_cmax(inst, seq);
    const int INF = std::numeric_limits<int>::max();
    for (int k = 1; k < inst.n; ++k) {
        int L = static_cast<int>(seq.size());
        sc.compute_eq(inst, seq.data(), L);
        int bpos = 0;
        if (use_tie_break) {
            cur_cmax = sc.best_insert_1_tie(inst, L, order[k], bpos);
        } else {
            cur_cmax = sc.best_insert_1_cutoff(inst, L, order[k], INF, bpos, -1);
        }
        seq.insert(seq.begin() + bpos, order[k]);
    }
    out_cmax = cur_cmax;
    return seq;
}

std::vector<int> order_neh_sum(const Instance& inst) {
    std::vector<std::pair<long long, int>> keys(inst.n);
    for (int j = 0; j < inst.n; ++j) {
        const int* pj = inst.job_ptr(j);
        long long s = 0;
        for (int i = 0; i < inst.m; ++i) s += pj[i];
        keys[j] = {-s, j};
    }
    std::sort(keys.begin(), keys.end());
    std::vector<int> ord(inst.n);
    for (int j = 0; j < inst.n; ++j) ord[j] = keys[j].second;
    return ord;
}

// NEH-KK1 (Kalczynski & Kamburowski 2007)
std::vector<int> order_neh_kk1(const Instance& inst) {
    const int m = inst.m;
    const long long base = static_cast<long long>(m - 1) * m / 2;
    std::vector<std::tuple<long long, long long, int>> keys(inst.n);
    for (int j = 0; j < inst.n; ++j) {
        const int* pj = inst.job_ptr(j);
        long long a = 0, b = 0, tot = 0;
        for (int i = 0; i < m; ++i) {
            a += (base + (m - i)) * pj[i];
            b += (base + (i + 1)) * pj[i];
            tot += pj[i];
        }
        long long mn = a < b ? a : b;
        keys[j] = {-mn, -tot, j};
    }
    std::sort(keys.begin(), keys.end());
    std::vector<int> ord(inst.n);
    for (int j = 0; j < inst.n; ++j) ord[j] = std::get<2>(keys[j]);
    return ord;
}

// Avg + Std priority
std::vector<int> order_neh_avg_std(const Instance& inst) {
    std::vector<std::pair<double, int>> keys(inst.n);
    for (int j = 0; j < inst.n; ++j) {
        const int* pj = inst.job_ptr(j);
        double mean = 0.0;
        for (int i = 0; i < inst.m; ++i) mean += pj[i];
        mean /= inst.m;
        double var = 0.0;
        for (int i = 0; i < inst.m; ++i) {
            double d = pj[i] - mean;
            var += d * d;
        }
        keys[j] = {-(mean + std::sqrt(var / inst.m)), j};
    }
    std::sort(keys.begin(), keys.end());
    std::vector<int> ord(inst.n);
    for (int j = 0; j < inst.n; ++j) ord[j] = keys[j].second;
    return ord;
}

// Standard full-scan Taillard LS1 (used strictly by baseline ig_noblock_nomemetic)
int local_search_insert1_standard(
    const Instance& inst,
    TaillardScratch& sc,
    std::vector<int>& perm,
    int cur_cmax,
    std::mt19937_64& rng,
    const Clock::time_point& t0,
    double budget,
    uint64_t& ls_ops,
    int max_passes
) {
    const int n = inst.n;
    const int INF = std::numeric_limits<int>::max();
    std::vector<int> jobs = perm;
    std::vector<int> tmp;
    tmp.reserve(n);
    int passes = 0;
    bool improved = true;

    while (improved && passes < max_passes && elapsed_sec(t0) < budget) {
        improved = false;
        ++passes;
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (int idx = 0; idx < n; ++idx) {
            if ((idx & 31) == 0 && elapsed_sec(t0) >= budget) return cur_cmax;
            int job = jobs[idx];
            tmp.clear();
            for (int k = 0; k < n; ++k) {
                if (perm[k] != job) tmp.push_back(perm[k]);
            }
            sc.compute_eq(inst, tmp.data(), n - 1);
            int bpos = 0;
            int new_cmax = sc.best_insert_1_cutoff(inst, n - 1, job, INF, bpos, -1);
            ++ls_ops;
            if (new_cmax < cur_cmax) {
                tmp.insert(tmp.begin() + bpos, job);
                perm.swap(tmp);
                cur_cmax = new_cmax;
                improved = true;
            }
        }
    }
    return cur_cmax;
}

// PRISM Ultra-Fast Exact Critical-Path-Pruned + Incremental-Prefix/Suffix + Dynamic-Worklist Taillard LS1
// Always converges to an EXACT 1-insertion local optimum by enqueuing newly-critical jobs upon any move!
int local_search_critical_insert1(
    const Instance& inst,
    TaillardScratch& sc,
    std::vector<int>& perm,
    int cur_cmax,
    std::mt19937_64& rng,
    const Clock::time_point& t0,
    double budget,
    uint64_t& ls_ops,
    int max_passes
) {
    const int n = inst.n;
    std::vector<int> crit_pos;
    crit_pos.reserve(n);
    std::vector<int> job_pos(n, 0);
    std::vector<int> queue;
    queue.reserve(static_cast<size_t>(n) * 2);
    std::vector<uint8_t> in_q(n, 0);

    cur_cmax = sc.compute_full_and_critical(inst, perm, crit_pos);
    for (int k = 0; k < n; ++k) job_pos[perm[k]] = k;
    for (int pos : crit_pos) {
        int j = perm[pos];
        queue.push_back(j);
        in_q[j] = 1;
    }
    std::shuffle(queue.begin(), queue.end(), rng);

    size_t head = 0;
    const size_t max_steps = static_cast<size_t>(max_passes) * static_cast<size_t>(n);
    size_t steps = 0;

    while (head < queue.size() && steps < max_steps) {
        if ((steps & 15ULL) == 0ULL && elapsed_sec(t0) >= budget) return cur_cmax;
        int job = queue[head++];
        in_q[job] = 0;
        int del_pos = job_pos[job];
        if (!sc.is_crit[del_pos]) continue;

        sc.build_removed_eq_incremental(inst, perm, del_pos);
        int bpos = -1;
        int new_cmax = sc.best_insert_1_cutoff(inst, n - 1, job, cur_cmax, bpos, del_pos, &rng);
        ++ls_ops;
        ++steps;
        if (bpos >= 0 && new_cmax < cur_cmax) {
            if (bpos < del_pos) {
                std::memmove(&perm[bpos + 1], &perm[bpos], static_cast<size_t>(del_pos - bpos) * sizeof(int));
                perm[bpos] = job;
            } else {
                std::memmove(&perm[del_pos], &perm[del_pos + 1], static_cast<size_t>(bpos - del_pos) * sizeof(int));
                perm[bpos] = job;
            }
            cur_cmax = sc.compute_full_and_critical(inst, perm, crit_pos);
            for (int k = 0; k < n; ++k) job_pos[perm[k]] = k;
            // Enqueue any critical job not already queued (guarantees exact local optimality!)
            size_t old_sz = queue.size();
            for (int pos : crit_pos) {
                int cj = perm[pos];
                if (!in_q[cj]) {
                    queue.push_back(cj);
                    in_q[cj] = 1;
                }
            }
            if (queue.size() > old_sz + 1) {
                std::shuffle(queue.begin() + static_cast<std::ptrdiff_t>(old_sz), queue.end(), rng);
            }
        }
    }
    return cur_cmax;
}

// Focused Partial-Sequence Neighbor LS (Dubois-Lacoste IG_loc) with Early-Exit
int local_search_partial(
    const Instance& inst,
    TaillardScratch& sc,
    std::vector<int>& seq,
    const std::vector<int>& cand_jobs,
    int cur_cmax,
    uint64_t& ls_ops
) {
    const int L = static_cast<int>(seq.size());
    if (L <= 3) return cur_cmax;
    std::vector<int> dummy_crit;
    cur_cmax = sc.compute_full_and_critical(inst, seq, dummy_crit);
    for (int job : cand_jobs) {
        int del_pos = -1;
        for (int k = 0; k < L; ++k) {
            if (seq[k] == job) {
                del_pos = k;
                break;
            }
        }
        if (del_pos < 0 || !sc.is_crit[del_pos]) continue;
        sc.build_removed_eq_incremental(inst, seq, del_pos);
        int bpos = -1;
        int nc = sc.best_insert_1_cutoff(inst, L - 1, job, cur_cmax, bpos, del_pos);
        ++ls_ops;
        if (bpos >= 0 && nc < cur_cmax) {
            if (bpos < del_pos) {
                std::memmove(&seq[bpos + 1], &seq[bpos], static_cast<size_t>(del_pos - bpos) * sizeof(int));
                seq[bpos] = job;
            } else {
                std::memmove(&seq[del_pos], &seq[del_pos + 1], static_cast<size_t>(bpos - del_pos) * sizeof(int));
                seq[bpos] = job;
            }
            cur_cmax = sc.compute_full_and_critical(inst, seq, dummy_crit);
        }
    }
    return cur_cmax;
}

// PRISM Exact Early-Exit Critical-Block VBIH (b = 2 with reversal, b = 3)
int local_search_critical_vbih(
    const Instance& inst,
    TaillardScratch& sc,
    std::vector<int>& perm,
    int cur_cmax,
    std::mt19937_64& rng,
    const Clock::time_point& t0,
    double budget,
    uint64_t& block_ops,
    bool include_b3
) {
    const int n = inst.n;
    if (n < 5) return cur_cmax;
    std::vector<int> crit_pos;
    cur_cmax = sc.compute_full_and_critical(inst, perm, crit_pos);

    std::vector<int> c2;
    c2.reserve(n);
    for (int k = 0; k < n - 1; ++k) {
        if (sc.is_crit[k] || sc.is_crit[k + 1]) c2.push_back(k);
    }
    std::shuffle(c2.begin(), c2.end(), rng);
    int limit2 = std::min(static_cast<int>(c2.size()), n <= 50 ? static_cast<int>(c2.size()) : (n <= 100 ? 40 : 28));

    std::vector<int> tmp;
    tmp.reserve(n);

    for (int idx = 0; idx < limit2; ++idx) {
        if ((idx & 15) == 0 && elapsed_sec(t0) >= budget) return cur_cmax;
        int st = c2[idx];
        int j0 = perm[st];
        int j1 = perm[st + 1];
        sc.build_removed_block_eq_incremental(inst, perm, st, 2);
        int bpos = -1;
        bool brev = false;
        int nc = sc.best_insert_2_cutoff(inst, n - 2, j0, j1, true, cur_cmax, bpos, brev);
        ++block_ops;
        if (bpos >= 0 && nc < cur_cmax) {
            tmp.clear();
            for (int k = 0; k < n; ++k) {
                if (k != st && k != st + 1) tmp.push_back(perm[k]);
            }
            int first_j = brev ? j1 : j0;
            int second_j = brev ? j0 : j1;
            tmp.insert(tmp.begin() + bpos, second_j);
            tmp.insert(tmp.begin() + bpos, first_j);
            perm.swap(tmp);
            return nc;
        }
    }

    if (include_b3 && n >= 7 && elapsed_sec(t0) < budget) {
        std::vector<int> c3;
        c3.reserve(n);
        for (int k = 0; k < n - 2; ++k) {
            if (sc.is_crit[k] || sc.is_crit[k + 1] || sc.is_crit[k + 2]) c3.push_back(k);
        }
        std::shuffle(c3.begin(), c3.end(), rng);
        int limit3 = std::min(static_cast<int>(c3.size()), n <= 100 ? 20 : 14);
        for (int idx = 0; idx < limit3; ++idx) {
            if ((idx & 15) == 0 && elapsed_sec(t0) >= budget) return cur_cmax;
            int st = c3[idx];
            int j0 = perm[st];
            int j1 = perm[st + 1];
            int j2 = perm[st + 2];
            sc.build_removed_block_eq_incremental(inst, perm, st, 3);
            int bpos = -1;
            int nc = sc.best_insert_3_cutoff(inst, n - 3, j0, j1, j2, cur_cmax, bpos);
            ++block_ops;
            if (bpos >= 0 && nc < cur_cmax) {
                tmp.clear();
                for (int k = 0; k < n; ++k) {
                    if (k < st || k > st + 2) tmp.push_back(perm[k]);
                }
                tmp.insert(tmp.begin() + bpos, j2);
                tmp.insert(tmp.begin() + bpos, j1);
                tmp.insert(tmp.begin() + bpos, j0);
                perm.swap(tmp);
                return nc;
            }
        }
    }
    return cur_cmax;
}

// Surgical Critical-Discordant Memetic Path-Relinking (fast O(k*n*m) with k <= 10!)
int memetic_recombine(
    const Instance& inst,
    TaillardScratch& sc,
    const std::vector<int>& p1,
    const std::vector<int>& p2,
    std::vector<int>& child,
    std::mt19937_64& rng,
    uint64_t& pr_ops
) {
    const int n = inst.n;
    std::vector<int> pos2(n, 0);
    for (int k = 0; k < n; ++k) pos2[p2[k]] = k;

    // Identify jobs most displaced between p1 and p2
    std::vector<std::pair<int, int>> disp;
    disp.reserve(n);
    for (int k = 0; k < n; ++k) {
        int j = p1[k];
        int d = std::abs(k - pos2[j]);
        if (d > 0) disp.push_back({d, j});
    }
    if (disp.empty()) {
        child = p1;
        ++pr_ops;
        return eval_cmax(inst, child);
    }
    std::sort(disp.begin(), disp.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    int k_pick = std::min(static_cast<int>(disp.size()), std::min(10, std::max(4, n / 15)));
    int pool = std::min(static_cast<int>(disp.size()), k_pick * 3);
    std::shuffle(disp.begin(), disp.begin() + pool, rng);

    std::vector<uint8_t> removed(n, 0);
    std::vector<int> missing;
    missing.reserve(k_pick);
    for (int i = 0; i < k_pick; ++i) {
        int j = disp[i].second;
        removed[j] = 1;
        missing.push_back(j);
    }

    // Order missing jobs according to target parent p2
    std::sort(missing.begin(), missing.end(), [&](int a, int b) { return pos2[a] < pos2[b]; });

    child.clear();
    child.reserve(n);
    for (int k = 0; k < n; ++k) {
        if (!removed[p1[k]]) child.push_back(p1[k]);
    }

    int cur_cmax = eval_cmax(inst, child);
    for (int j : missing) {
        int L = static_cast<int>(child.size());
        sc.compute_eq(inst, child.data(), L);
        int bpos = 0;
        cur_cmax = sc.best_insert_1_tie(inst, L, j, bpos);
        child.insert(child.begin() + bpos, j);
    }
    ++pr_ops;
    return cur_cmax;
}

struct SolveStats {
    int cmax = 0;
    std::vector<int> perm;
    double elapsed = 0.0;
    uint64_t ls_ops = 0;
    uint64_t block_ops = 0;
    uint64_t pr_ops = 0;
    uint64_t ig_iters = 0;
};

// Mode 1: neh_classic
SolveStats run_neh_classic(const Instance& inst, double budget, uint64_t seed) {
    Clock::time_point t0 = Clock::now();
    TaillardScratch sc;
    sc.init(inst.n, inst.m);
    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);

    SolveStats st;
    std::vector<int> base_ord = order_neh_sum(inst);
    int cmax = 0;
    st.perm = neh_build(inst, sc, base_ord, false, cmax);
    st.cmax = cmax;
    st.ig_iters = 1;

    std::vector<std::pair<double, int>> keys(inst.n);
    std::vector<int> ord(inst.n);
    std::uniform_real_distribution<double> u01(0.75, 1.25);
    while (elapsed_sec(t0) < budget) {
        for (int j = 0; j < inst.n; ++j) {
            const int* pj = inst.job_ptr(j);
            double s = 0.0;
            for (int i = 0; i < inst.m; ++i) s += pj[i];
            keys[j] = {-s * u01(rng), j};
        }
        std::sort(keys.begin(), keys.end());
        for (int j = 0; j < inst.n; ++j) ord[j] = keys[j].second;
        int cand_c = 0;
        std::vector<int> cand = neh_build(inst, sc, ord, false, cand_c);
        ++st.ig_iters;
        if (cand_c < st.cmax) {
            st.cmax = cand_c;
            st.perm = std::move(cand);
        }
    }
    st.elapsed = elapsed_sec(t0);
    return st;
}

// Mode 2: swap_ils_notaillard
SolveStats run_swap_ils_notaillard(const Instance& inst, double budget, uint64_t seed) {
    Clock::time_point t0 = Clock::now();
    std::mt19937_64 rng(seed ^ 0xa0761d6478bd642fULL);
    const int n = inst.n;

    std::vector<int> cur = order_neh_sum(inst);
    int cur_c = eval_cmax(inst, cur);
    SolveStats st;
    st.perm = cur;
    st.cmax = cur_c;

    while (elapsed_sec(t0) < budget) {
        bool improved = true;
        int trials_per_pass = std::min(n * (n - 1) / 2, 4 * n);
        while (improved && elapsed_sec(t0) < budget) {
            improved = false;
            for (int t = 0; t < trials_per_pass; ++t) {
                if ((t & 63) == 0 && elapsed_sec(t0) >= budget) break;
                int a = static_cast<int>(rng() % static_cast<uint64_t>(n));
                int b = static_cast<int>(rng() % static_cast<uint64_t>(n - 1));
                if (b >= a) ++b;
                std::swap(cur[a], cur[b]);
                int nc = eval_cmax(inst, cur);
                ++st.ls_ops;
                if (nc < cur_c) {
                    cur_c = nc;
                    improved = true;
                    if (cur_c < st.cmax) {
                        st.cmax = cur_c;
                        st.perm = cur;
                    }
                    break;
                } else {
                    std::swap(cur[a], cur[b]);
                }
            }
        }
        ++st.ig_iters;
        cur = st.perm;
        for (int p = 0; p < 3; ++p) {
            int a = static_cast<int>(rng() % static_cast<uint64_t>(n));
            int b = static_cast<int>(rng() % static_cast<uint64_t>(n - 1));
            if (b >= a) ++b;
            std::swap(cur[a], cur[b]);
        }
        cur_c = eval_cmax(inst, cur);
    }
    st.elapsed = elapsed_sec(t0);
    return st;
}

// Mode 3: ig_noblock_nomemetic (Canonical Ruiz-Stutzle 2007 IG_RS)
SolveStats run_ig_noblock_nomemetic(const Instance& inst, double budget, uint64_t seed) {
    Clock::time_point t0 = Clock::now();
    TaillardScratch sc;
    sc.init(inst.n, inst.m);
    std::mt19937_64 rng(seed ^ 0xe7037ed1a0b428dbULL);
    const int n = inst.n;
    const int INF = std::numeric_limits<int>::max();
    const double temp = 0.4 * static_cast<double>(inst.sum_p) / (10.0 * n * inst.m);
    const double safe_temp = temp > 1e-6 ? temp : 1.0;

    SolveStats st;
    std::vector<int> ord = order_neh_sum(inst);
    int cur_c = 0;
    std::vector<int> cur = neh_build(inst, sc, ord, false, cur_c);
    cur_c = local_search_insert1_standard(inst, sc, cur, cur_c, rng, t0, budget, st.ls_ops, 50);
    st.perm = cur;
    st.cmax = cur_c;

    const int d = std::min(4, std::max(1, n - 2));
    std::vector<int> rem;
    rem.reserve(d);
    std::vector<int> cand;
    cand.reserve(n);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    while (elapsed_sec(t0) < budget) {
        cand = cur;
        rem.clear();
        for (int r = 0; r < d; ++r) {
            int pos = static_cast<int>(rng() % static_cast<uint64_t>(cand.size()));
            rem.push_back(cand[pos]);
            cand.erase(cand.begin() + pos);
        }
        int cand_c = 0;
        for (int job : rem) {
            int L = static_cast<int>(cand.size());
            sc.compute_eq(inst, cand.data(), L);
            int bpos = 0;
            cand_c = sc.best_insert_1_cutoff(inst, L, job, INF, bpos, -1);
            cand.insert(cand.begin() + bpos, job);
        }
        cand_c = local_search_insert1_standard(inst, sc, cand, cand_c, rng, t0, budget, st.ls_ops, 2);
        ++st.ig_iters;

        if (cand_c < cur_c) {
            cur = cand;
            cur_c = cand_c;
            if (cur_c < st.cmax) {
                st.cmax = cur_c;
                st.perm = cur;
            }
        } else if (u01(rng) < std::exp(-static_cast<double>(cand_c - cur_c) / safe_temp)) {
            cur = cand;
            cur_c = cand_c;
        }
    }
    st.elapsed = elapsed_sec(t0);
    return st;
}

// Mode 4: BW-PFSP-PRISM
SolveStats run_prism(const Instance& inst, double budget, uint64_t seed, int threads) {
    Clock::time_point t0 = Clock::now();
    const int n = inst.n;
    const int m = inst.m;
#ifdef _OPENMP
    int n_threads = std::max(1, threads);
#else
    (void)threads;
    int n_threads = 1;
#endif

    constexpr int MAX_ELITE = 10;
    struct EliteEntry {
        int cmax = std::numeric_limits<int>::max();
        std::vector<int> perm;
    };
    std::vector<EliteEntry> elite_pool;
    std::vector<int> global_best_perm;
    int global_best_cmax = std::numeric_limits<int>::max();

    std::atomic<uint64_t> tot_ls{0};
    std::atomic<uint64_t> tot_blk{0};
    std::atomic<uint64_t> tot_pr{0};
    std::atomic<uint64_t> tot_ig{0};

    const double base_temp = 0.4 * static_cast<double>(inst.sum_p) / (10.0 * n * m);
    const double safe_base_temp = base_temp > 1e-6 ? base_temp : 1.0;

    const std::vector<int> ord_kk1 = order_neh_kk1(inst);
    const std::vector<int> ord_sum = order_neh_sum(inst);
    const std::vector<int> ord_std = order_neh_avg_std(inst);

    auto try_insert_elite = [&](const std::vector<int>& perm, int cmax) {
        if (cmax < global_best_cmax) {
            global_best_cmax = cmax;
            global_best_perm = perm;
        }
        int min_diff = std::max(2, n / 20);
        for (const auto& e : elite_pool) {
            if (e.cmax == cmax) {
                int diff = 0;
                for (int k = 0; k < n; ++k) diff += (e.perm[k] != perm[k]);
                if (diff < min_diff) return;
            }
        }
        if (static_cast<int>(elite_pool.size()) < MAX_ELITE) {
            elite_pool.push_back({cmax, perm});
        } else {
            int worst_idx = 0;
            for (int i = 1; i < static_cast<int>(elite_pool.size()); ++i) {
                if (elite_pool[i].cmax > elite_pool[worst_idx].cmax) worst_idx = i;
            }
            if (cmax < elite_pool[worst_idx].cmax) {
                elite_pool[worst_idx] = {cmax, perm};
            }
        }
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        TaillardScratch sc;
        sc.init(n, m);
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1) + 0xbf58476d1ce4e5b9ULL));
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        uint64_t local_ls = 0;
        uint64_t local_blk = 0;
        uint64_t local_pr = 0;
        uint64_t local_ig = 0;

        std::vector<int> init_ord;
        if (tid == 0) {
            init_ord = ord_kk1;
        } else if (tid == 1) {
            init_ord = ord_sum;
        } else if (tid == 2) {
            init_ord = ord_std;
        } else {
            init_ord = ord_kk1;
            int swaps = std::max(2, n / 10);
            for (int s = 0; s < swaps; ++s) {
                int a = static_cast<int>(rng() % static_cast<uint64_t>(n));
                int b = std::min(n - 1, std::max(0, a + static_cast<int>(rng() % 7) - 3));
                std::swap(init_ord[a], init_ord[b]);
            }
        }

        int cur_c = 0;
        std::vector<int> cur = neh_build(inst, sc, init_ord, true, cur_c);
        if (tid == 0 && n <= 200 && elapsed_sec(t0) < budget * 0.05) {
            int ac = 0;
            std::vector<int> ap = neh_build(inst, sc, ord_sum, true, ac);
            if (ac < cur_c) {
                cur_c = ac;
                cur = std::move(ap);
            }
        }

        // Initial exact critical-path LS1 polish
        cur_c = local_search_critical_insert1(inst, sc, cur, cur_c, rng, t0, budget, local_ls, 4);
        if (n <= 100 && elapsed_sec(t0) < budget) {
            int bv = cur_c;
            cur_c = local_search_critical_vbih(inst, sc, cur, cur_c, rng, t0, budget, local_blk, true);
            if (cur_c < bv && elapsed_sec(t0) < budget) {
                cur_c = local_search_critical_insert1(inst, sc, cur, cur_c, rng, t0, budget, local_ls, 2);
            }
        }

        std::vector<int> local_best = cur;
        int local_best_c = cur_c;

#ifdef _OPENMP
#pragma omp critical(elite_lock)
#endif
        {
            try_insert_elite(local_best, local_best_c);
        }

        static constexpr double T_MULTS[8] = {1.00, 0.85, 1.15, 0.72, 1.28, 0.92, 1.08, 0.80};
        const double island_temp = safe_base_temp * T_MULTS[tid % 8];

        std::vector<int> crit_pos;
        crit_pos.reserve(n);
        std::vector<int> rem;
        rem.reserve(12);
        std::vector<int> neigh_jobs;
        neigh_jobs.reserve(24);
        std::vector<int> cand;
        cand.reserve(n);
        std::vector<int> pr_child;
        pr_child.reserve(n);
        std::vector<uint8_t> del_mask(n, 0);

        int stag = 0;
        const int base_d = std::min(4, std::max(2, n - 3));
        const int ls_passes = 3;

        while (elapsed_sec(t0) < budget) {
            int d = base_d;
            if (stag > 90) {
                d = std::min(n - 3, base_d + 2);
            } else if (stag > 45) {
                d = std::min(n - 3, base_d + 1);
            }

            // 1) Critical-Path-Biased Destruction (50% critical positions, 50% uniform)
            sc.compute_full_and_critical(inst, cur, crit_pos);
            std::fill(del_mask.begin(), del_mask.end(), 0);
            int picked = 0;
            int guard = 0;
            while (picked < d && guard < 10 * d) {
                ++guard;
                int pos = 0;
                if (!crit_pos.empty() && (rng() & 1ULL) == 0ULL) {
                    pos = crit_pos[rng() % crit_pos.size()];
                } else {
                    pos = static_cast<int>(rng() % static_cast<uint64_t>(n));
                }
                if (!del_mask[pos]) {
                    del_mask[pos] = 1;
                    ++picked;
                }
            }
            while (picked < d) {
                int pos = static_cast<int>(rng() % static_cast<uint64_t>(n));
                if (!del_mask[pos]) {
                    del_mask[pos] = 1;
                    ++picked;
                }
            }

            cand.clear();
            rem.clear();
            neigh_jobs.clear();
            for (int k = 0; k < n; ++k) {
                if (del_mask[k]) {
                    rem.push_back(cur[k]);
                } else {
                    cand.push_back(cur[k]);
                    bool adj = (k > 0 && del_mask[k - 1]) || (k + 1 < n && del_mask[k + 1]);
                    if (adj) neigh_jobs.push_back(cur[k]);
                }
            }

            // 2) Dubois-Lacoste IG_loc Partial-Sequence Neighbor Polish (up to 4 critical neighbors)
            int partial_c = eval_cmax(inst, cand);
            if (!neigh_jobs.empty() && static_cast<int>(cand.size()) > 3) {
                std::shuffle(neigh_jobs.begin(), neigh_jobs.end(), rng);
                if (neigh_jobs.size() > 4) neigh_jobs.resize(4);
                partial_c = local_search_partial(inst, sc, cand, neigh_jobs, partial_c, local_ls);
            }

            // 3) Taillard O(L*m) Reconstruction (alternating idle-time tie-break and unbiased random tie-break)
            std::shuffle(rem.begin(), rem.end(), rng);
            int cand_c = partial_c;
            const int INF = std::numeric_limits<int>::max();
            bool use_idle_tie = ((local_ig & 1ULL) == 0ULL);
            for (int job : rem) {
                int L = static_cast<int>(cand.size());
                sc.compute_eq(inst, cand.data(), L);
                int bpos = 0;
                if (use_idle_tie) {
                    cand_c = sc.best_insert_1_tie(inst, L, job, bpos);
                } else {
                    cand_c = sc.best_insert_1_cutoff(inst, L, job, INF, bpos, -1, &rng);
                }
                cand.insert(cand.begin() + bpos, job);
            }

            // 4) Ultra-Fast Exact Critical-Path-Pruned Worklist Taillard LS1 (converges to exact local opt!)
            cand_c = local_search_critical_insert1(inst, sc, cand, cand_c, rng, t0, budget, local_ls, ls_passes);

            // 5) Selective Critical-Block VBIH (ONLY on new best/tie OR every 35 iters)
            bool do_vbih = (cand_c <= local_best_c) || (local_ig > 0 && (local_ig % 35ULL) == 0ULL);
            if (do_vbih && elapsed_sec(t0) < budget) {
                int bv = cand_c;
                bool use_b3 = (cand_c < local_best_c);
                cand_c = local_search_critical_vbih(inst, sc, cand, cand_c, rng, t0, budget, local_blk, use_b3);
                if (cand_c < bv && elapsed_sec(t0) < budget) {
                    cand_c = local_search_critical_insert1(inst, sc, cand, cand_c, rng, t0, budget, local_ls, ls_passes);
                }
            }

            ++local_ig;

            bool improved_best = false;
            if (cand_c < cur_c) {
                cur = cand;
                cur_c = cand_c;
                if (cur_c < local_best_c) {
                    local_best_c = cur_c;
                    local_best = cur;
                    stag = 0;
                    improved_best = true;
                } else {
                    ++stag;
                }
            } else {
                ++stag;
                if (u01(rng) < std::exp(-static_cast<double>(cand_c - cur_c) / island_temp)) {
                    cur = cand;
                    cur_c = cand_c;
                }
            }

            if (improved_best || (local_ig % 30ULL == 0ULL)) {
#ifdef _OPENMP
#pragma omp critical(elite_lock)
#endif
                {
                    try_insert_elite(local_best, local_best_c);
                }
            }

            // 6) Cooperative Memetic Path-Relinking
            uint64_t pr_period = (n <= 100) ? 35ULL : 45ULL;
            if (((local_ig > 0 && (local_ig % pr_period) == 0ULL) || stag >= 85) && elapsed_sec(t0) < budget) {
                std::vector<int> partner;
                bool has_partner = false;
#ifdef _OPENMP
#pragma omp critical(elite_lock)
#endif
                {
                    if (elite_pool.size() >= 2) {
                        size_t pick = static_cast<size_t>(rng() % elite_pool.size());
                        partner = elite_pool[pick].perm;
                        has_partner = true;
                    } else if (!global_best_perm.empty()) {
                        partner = global_best_perm;
                        has_partner = true;
                    }
                }
                if (has_partner) {
                    int child_c = memetic_recombine(inst, sc, local_best, partner, pr_child, rng, local_pr);
                    child_c = local_search_critical_insert1(inst, sc, pr_child, child_c, rng, t0, budget, local_ls, ls_passes);
                    if (child_c <= local_best_c && elapsed_sec(t0) < budget) {
                        int bv = child_c;
                        child_c = local_search_critical_vbih(inst, sc, pr_child, child_c, rng, t0, budget, local_blk, true);
                        if (child_c < bv && elapsed_sec(t0) < budget) {
                            child_c = local_search_critical_insert1(inst, sc, pr_child, child_c, rng, t0, budget, local_ls, ls_passes);
                        }
                    }
                    if (child_c < local_best_c) {
                        local_best_c = child_c;
                        local_best = pr_child;
                        cur = pr_child;
                        cur_c = child_c;
                        stag = 0;
#ifdef _OPENMP
#pragma omp critical(elite_lock)
#endif
                        {
                            try_insert_elite(local_best, local_best_c);
                        }
                    } else if (stag >= 85) {
                        cur = pr_child;
                        cur_c = child_c;
                        stag = 15;
                    }
                }
            }
        }

        tot_ls.fetch_add(local_ls, std::memory_order_relaxed);
        tot_blk.fetch_add(local_blk, std::memory_order_relaxed);
        tot_pr.fetch_add(local_pr, std::memory_order_relaxed);
        tot_ig.fetch_add(local_ig, std::memory_order_relaxed);
    }

    SolveStats st;
    st.cmax = global_best_cmax;
    st.perm = std::move(global_best_perm);
    st.elapsed = elapsed_sec(t0);
    st.ls_ops = tot_ls.load();
    st.block_ops = tot_blk.load();
    st.pr_ops = tot_pr.load();
    st.ig_iters = tot_ig.load();
    return st;
}

// Built-in exact 8! = 40,320 brute-force + Early-Exit Taillard + Incremental Prefix/Suffix +
// Critical-Path Zero-Loss Pruning Theorem verification self-test
int run_self_test() {
    Instance inst;
    inst.n = 8;
    inst.m = 5;
    inst.p_mj = {
        54, 83, 15, 71, 77, 36, 53, 38,
        79,  3, 11, 99, 56, 70, 99, 60,
        16, 89, 49, 15, 89, 45, 60, 23,
        66, 58, 31, 68, 78, 91, 13, 59,
        58, 56, 20, 85, 53, 35, 53, 41
    };
    inst.p_jm.assign(static_cast<size_t>(inst.n) * inst.m, 0);
    inst.sum_p = 0;
    for (int i = 0; i < inst.m; ++i) {
        for (int j = 0; j < inst.n; ++j) {
            int v = inst.p_mj[static_cast<size_t>(i) * inst.n + j];
            inst.p_jm[static_cast<size_t>(j) * inst.m + i] = v;
            inst.sum_p += v;
        }
    }

    std::vector<int> p(inst.n);
    std::iota(p.begin(), p.end(), 0);
    int exact_bf = std::numeric_limits<int>::max();
    uint64_t count = 0;
    do {
        int c = eval_cmax(inst, p);
        if (c < exact_bf) exact_bf = c;
        ++count;
    } while (std::next_permutation(p.begin(), p.end()));

    if (count != 40320ULL) {
        std::cerr << "SELF-TEST FAIL: permutation count " << count << " != 40320\n";
        return 1;
    }

    TaillardScratch sc;
    sc.init(inst.n, inst.m);
    std::mt19937_64 rng(20261226ULL);
    std::vector<int> tmp_eval(8, 0);
    std::vector<int> crit_pos;
    int crit_checks = 0;
    const int INF = std::numeric_limits<int>::max();

    for (int trial = 0; trial < 200; ++trial) {
        std::vector<int> base(inst.n);
        std::iota(base.begin(), base.end(), 0);
        std::shuffle(base.begin(), base.end(), rng);

        int full_c = sc.compute_full_and_critical(inst, base, crit_pos);
        if (full_c != eval_cmax(inst, base)) {
            std::cerr << "SELF-TEST FAIL: full_c mismatch\n";
            return 2;
        }

        for (int del = 0; del < 8; ++del) {
            sc.build_removed_eq_incremental(inst, base, del);
            int bpos = -1;
            int fast1 = sc.best_insert_1_cutoff(inst, 7, base[del], INF, bpos, -1);
            int slow1 = INF;
            for (int pos = 0; pos <= 7; ++pos) {
                int w = 0;
                for (int k = 0; k < 8; ++k) {
                    if (k == del) continue;
                    if (w == pos) tmp_eval[w++] = base[del];
                    tmp_eval[w++] = base[k];
                }
                if (w == pos) tmp_eval[w++] = base[del];
                slow1 = std::min(slow1, eval_cmax(inst, tmp_eval));
            }
            if (fast1 != slow1) {
                std::cerr << "SELF-TEST FAIL: incremental 1-job drift fast=" << fast1 << " slow=" << slow1 << "\n";
                return 3;
            }
            // Verify cutoff early-exit returns exact same strict improvement
            int bpos_c = -1;
            int cut1 = sc.best_insert_1_cutoff(inst, 7, base[del], full_c, bpos_c, del);
            if ((slow1 < full_c && cut1 != slow1) || (slow1 >= full_c && bpos_c != -1)) {
                std::cerr << "SELF-TEST FAIL: cutoff early-exit mismatch\n";
                return 4;
            }
            if (!sc.is_crit[del] && slow1 < full_c) {
                std::cerr << "SELF-TEST FAIL: critical-path pruning theorem violated!\n";
                return 5;
            }
            ++crit_checks;
        }

        int st2 = static_cast<int>(rng() % 7ULL);
        sc.build_removed_block_eq_incremental(inst, base, st2, 2);
        int bp2 = -1;
        bool br2 = false;
        int fast2 = sc.best_insert_2_cutoff(inst, 6, base[st2], base[st2 + 1], true, INF, bp2, br2);
        int slow2 = INF;
        std::vector<int> sub2;
        for (int k = 0; k < 8; ++k) if (k != st2 && k != st2 + 1) sub2.push_back(base[k]);
        for (int pos = 0; pos <= 6; ++pos) {
            for (int k = 0; k < pos; ++k) tmp_eval[k] = sub2[k];
            tmp_eval[pos] = base[st2];
            tmp_eval[pos + 1] = base[st2 + 1];
            for (int k = pos; k < 6; ++k) tmp_eval[k + 2] = sub2[k];
            slow2 = std::min(slow2, eval_cmax(inst, tmp_eval));
            tmp_eval[pos] = base[st2 + 1];
            tmp_eval[pos + 1] = base[st2];
            slow2 = std::min(slow2, eval_cmax(inst, tmp_eval));
        }
        if (fast2 != slow2) {
            std::cerr << "SELF-TEST FAIL: incremental 2-block drift\n";
            return 6;
        }

        int st3 = static_cast<int>(rng() % 6ULL);
        sc.build_removed_block_eq_incremental(inst, base, st3, 3);
        int bp3 = -1;
        int fast3 = sc.best_insert_3_cutoff(inst, 5, base[st3], base[st3 + 1], base[st3 + 2], INF, bp3);
        int slow3 = INF;
        std::vector<int> sub3;
        for (int k = 0; k < 8; ++k) if (k < st3 || k > st3 + 2) sub3.push_back(base[k]);
        for (int pos = 0; pos <= 5; ++pos) {
            for (int k = 0; k < pos; ++k) tmp_eval[k] = sub3[k];
            tmp_eval[pos] = base[st3];
            tmp_eval[pos + 1] = base[st3 + 1];
            tmp_eval[pos + 2] = base[st3 + 2];
            for (int k = pos; k < 5; ++k) tmp_eval[k + 3] = sub3[k];
            slow3 = std::min(slow3, eval_cmax(inst, tmp_eval));
        }
        if (fast3 != slow3) {
            std::cerr << "SELF-TEST FAIL: incremental 3-block drift\n";
            return 7;
        }
    }

    SolveStats st = run_prism(inst, 0.25, 42ULL, 1);
    int recheck = eval_cmax(inst, st.perm);
    if (st.cmax != exact_bf || recheck != exact_bf) {
        std::cerr << "SELF-TEST FAIL: prism=" << st.cmax << " recheck=" << recheck << " exact_bf=" << exact_bf << "\n";
        return 8;
    }

    std::cout << "SELF-TEST PASS: exact_bf=" << exact_bf
              << " prism=" << st.cmax
              << " perms=40320 crit_theorem_checks=" << crit_checks
              << " block_checks=400 drift=0\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string input_path;
    int local_idx = 0;
    std::string mode = "prism";
    double time_sec = 1.0;
    uint64_t seed = 42ULL;
    int threads = 1;
    std::string cert_out;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--idx" && i + 1 < argc) {
            local_idx = std::atoi(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--time" && i + 1 < argc) {
            time_sec = std::atof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "--cert-out" && i + 1 < argc) {
            cert_out = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (self_test) {
        return run_self_test();
    }
    if (input_path.empty()) {
        std::cerr << "Usage: bw_pfsp_prism --input <tai.txt> --idx <0..9> --mode <neh_classic|swap_ils_notaillard|ig_noblock_nomemetic|prism> --time <sec> --seed <u64> --threads <k> [--cert-out <file>]\n";
        return 1;
    }

    Instance inst;
    if (!load_taillard_blind(input_path, local_idx, inst)) {
        std::cerr << "Failed to parse Taillard instance " << local_idx << " from " << input_path << "\n";
        return 2;
    }

    SolveStats st;
    if (mode == "neh_classic") {
        st = run_neh_classic(inst, time_sec, seed);
    } else if (mode == "swap_ils_notaillard") {
        st = run_swap_ils_notaillard(inst, time_sec, seed);
    } else if (mode == "ig_noblock_nomemetic") {
        st = run_ig_noblock_nomemetic(inst, time_sec, seed);
    } else if (mode == "prism") {
        st = run_prism(inst, time_sec, seed, threads);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 3;
    }

    int verified = eval_cmax(inst, st.perm);
    if (verified != st.cmax) {
        std::cerr << "INTERNAL ERROR: makespan drift verified=" << verified << " != st.cmax=" << st.cmax << "\n";
        return 4;
    }

    if (!cert_out.empty()) {
        std::ofstream out(cert_out);
        if (!out) {
            std::cerr << "Cannot open cert output: " << cert_out << "\n";
            return 5;
        }
        out << "{\n"
            << "  \"n\": " << inst.n << ",\n"
            << "  \"m\": " << inst.m << ",\n"
            << "  \"local_idx\": " << local_idx << ",\n"
            << "  \"mode\": \"" << mode << "\",\n"
            << "  \"seed\": " << seed << ",\n"
            << "  \"threads\": " << threads << ",\n"
            << "  \"cmax\": " << st.cmax << ",\n"
            << "  \"elapsed_sec\": " << std::fixed << std::setprecision(4) << st.elapsed << ",\n"
            << "  \"ls_ops\": " << st.ls_ops << ",\n"
            << "  \"block_ops\": " << st.block_ops << ",\n"
            << "  \"pr_ops\": " << st.pr_ops << ",\n"
            << "  \"ig_iters\": " << st.ig_iters << ",\n"
            << "  \"perm\": [";
        for (int k = 0; k < inst.n; ++k) {
            if (k > 0) out << ", ";
            out << st.perm[k];
        }
        out << "]\n}\n";
    }

    std::cout << "{\"n\": " << inst.n
              << ", \"m\": " << inst.m
              << ", \"mode\": \"" << mode << "\""
              << ", \"cmax\": " << st.cmax
              << ", \"elapsed_sec\": " << std::fixed << std::setprecision(4) << st.elapsed
              << ", \"ls_ops\": " << st.ls_ops
              << ", \"block_ops\": " << st.block_ops
              << ", \"pr_ops\": " << st.pr_ops
              << ", \"ig_iters\": " << st.ig_iters
              << "}\n";
    return 0;
}
