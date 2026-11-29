// metal/kernels/qsa_sel.metal - 0ics: qsa_topk3, the QSA cell selection of qsa_topk / qsa_topk2 (the same ids: the
// QBUDGET cells of the highest-scoring blocks, the lowest cells first among equal scores, ascending) reading the score
// row about 2 times instead of 6.  Compiled after qsa.metal (QBUDGET, QsaArgs, okey).
//   1. a lower bound L: the R-th largest key of a sample (every 16th block), found in two 11-bit levels and floored;
//   2. the candidates, every block with key >= L, collected in index order into threadgroup memory;
//   3. the exact radix select of qsa_topk2 over the candidates only.
// Every selected block has key >= T >= L when the candidates hold at least QBUDGET cells, so the result is exact; when
// they hold fewer, or more than QSA_CAND blocks, the select runs over all the blocks (qsa_topk2's work).  STRATA_METAL_QSA_SEL.
#define QSA_CAND 4096
#define QSA_STRIDE 16u

// the bin v of a histogram of H bins (1024 threads, H / 1024 bins each, highest bin first) where the count of the bins
// above it is below need and with it reaches need: sel[0] = v, sel[1] = need - (count above v)
template <int H>
static inline void qsa_find_bin(threadgroup atomic_uint* hist, uint need, threadgroup uint* sgs, threadgroup uint* sel,
                                ushort tid, ushort sg, ushort lane) {
    constexpr int PER = H / 1024 > 0 ? H / 1024 : 1;
    const int nthr = H / PER;
    uint cnt = 0, c[PER];
    if (int(tid) < nthr)
        for (int j = 0; j < PER; ++j) {
            c[j] = atomic_load_explicit(&hist[H - 1 - (int(tid) * PER + j)], memory_order_relaxed);
            cnt += c[j];
        }
    const uint ex = simd_prefix_exclusive_sum(cnt);
    if (lane == 31) sgs[sg] = ex + cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nthr) {
        uint above = ex;
        for (int i = 0; i < int(sg); ++i) above += sgs[i];
        for (int j = 0; j < PER; ++j) {
            if (above < need && above + c[j] >= need) { sel[0] = uint(H - 1 - (int(tid) * PER + j)); sel[1] = need - above; }
            above += c[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// the exact selection over the n blocks bid(i), i = 0..n-1 ascending in i (qsa_topk2's radix passes and emission)
template <typename Ix>
static inline void qsa_select(device const float* sc, device int* out, uint n_kv, uint n_bid, uint n, Ix bid,
                              threadgroup atomic_uint* hist, threadgroup uint* sgs, threadgroup uint* sgs2,
                              threadgroup uint* sel, ushort tid, ushort sg, ushort lane) {
    uint prefix = 0, pmask = 0, need = QBUDGET;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += 1024) {
            const uint b = bid(i), k = okey(sc[b]);
            if ((k & pmask) == prefix) {
                const uint w = b < n_bid ? 4u : (n_kv & 3u);
                if (w) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_find_bin<256>(hist, need, sgs, sel, tid, sg, lane);
        prefix |= sel[0] << shift;
        pmask |= 255u << shift;
        need = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T = prefix;
    const uint per = (n + 1023) / 1024, i0 = min(n, uint(tid) * per), i1 = min(n, i0 + per);
    uint gt = 0, eq = 0;
    for (uint i = i0; i < i1; ++i) {
        const uint b = bid(i), k = okey(sc[b]);
        const uint cells = b < n_bid ? 4u : (n_kv & 3u);
        if (k > T) gt += cells;
        else if (k == T) eq += cells;
    }
    const uint eqb = simd_prefix_exclusive_sum(eq);
    if (lane == 31) sgs2[sg] = eqb + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_before = eqb;
    for (int i = 0; i < int(sg); ++i) eq_before += sgs2[i];
    const uint eq_take = eq_before >= need ? 0u : min(eq, need - eq_before);
    const uint mine = gt + eq_take;
    const uint mb = simd_prefix_exclusive_sum(mine);
    if (lane == 31) sgs[sg] = mb + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = mb;
    for (int i = 0; i < int(sg); ++i) off += sgs[i];
    uint left = eq_take;
    for (uint i = i0; i < i1; ++i) {
        const uint b = bid(i), k = okey(sc[b]);
        const uint cells = b < n_bid ? 4u : (n_kv & 3u);
        uint take = 0;
        if (k > T) take = cells;
        else if (k == T) { take = min(cells, left); left -= take; }
        for (uint c = 0; c < take; ++c) out[off + c] = int(4 * b + c);
        off += take;
    }
}

struct QsaAll { uint operator()(uint i) const { return i; } };
struct QsaCand {
    threadgroup const uint* c;
    uint operator()(uint i) const { return c[i]; }
};

kernel void qsa_topk3(device const float* scores [[buffer(0)]], device int* ids [[buffer(1)]],
                      constant QsaArgs& a [[buffer(2)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[2048];
    threadgroup uint cand[QSA_CAND];
    threadgroup uint sgs[32], sgs2[32], sel[2];
    const int t = int(tg.x);
    const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2, nb = n_bid + 1;
    device int* out = ids + (uint(t) + a.row0) * QBUDGET;
    device const float* sc = scores + (uint(t) + a.row0) * (a.max_cells / 4 + 2);
    if (n_kv <= QBUDGET) {
        for (uint c = tid; c < n_kv; c += 1024) out[c] = int(c);
        return;
    }
    // R: twice the sampled blocks the budget needs, plus slack; the bound is worth it when the sample is much larger
    const uint R = 2u * (QBUDGET / 4u / QSA_STRIDE) + 16u, ns = (nb + QSA_STRIDE - 1) / QSA_STRIDE;
    bool full = ns < 4u * R;
    uint L = 0;
    if (!full) {
        // 1. the lower bound: the sample's R-th largest key, its top 11 bits then the next 11, floored
        uint need = R, hi = 0;
        for (int lvl = 0; lvl < 2; ++lvl) {
            for (uint i = tid; i < 2048; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tid; s < ns; s += 1024) {
                const uint k = okey(sc[s * QSA_STRIDE]);
                if (lvl == 0) atomic_fetch_add_explicit(&hist[k >> 21], 1u, memory_order_relaxed);
                else if ((k >> 21) == hi) atomic_fetch_add_explicit(&hist[(k >> 10) & 2047u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_find_bin<2048>(hist, need, sgs, sel, tid, sg, lane);
            if (lvl == 0) hi = sel[0];
            else L = (hi << 21) | (sel[0] << 10);
            need = sel[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // 2. the candidates in index order: a count per contiguous range, a scan, then the writes
        const uint per = (nb + 1023) / 1024, b0 = min(nb, uint(tid) * per), b1 = min(nb, b0 + per);
        uint cnt = 0, cells = 0;
        for (uint b = b0; b < b1; ++b)
            if (okey(sc[b]) >= L) { ++cnt; cells += b < n_bid ? 4u : (n_kv & 3u); }
        const uint ex = simd_prefix_exclusive_sum(cnt), cx = simd_sum(cells);
        if (lane == 31) sgs[sg] = ex + cnt;
        if (lane == 0) sgs2[sg] = cx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = ex, tot = 0, tcells = 0;
        for (int i = 0; i < 32; ++i) { if (i < int(sg)) off += sgs[i]; tot += sgs[i]; tcells += sgs2[i]; }
        full = tot > QSA_CAND || tcells < QBUDGET;
        if (!full) {
            for (uint b = b0; b < b1; ++b)
                if (okey(sc[b]) >= L) cand[off++] = b;
            sel[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!full) {
            // 3. the exact select over the candidates
            const uint n = sel[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QsaCand ix{cand};
            qsa_select(sc, out, n_kv, n_bid, n, ix, hist, sgs, sgs2, sel, tid, sg, lane);
            return;
        }
    }
    qsa_select(sc, out, n_kv, n_bid, nb, QsaAll{}, hist, sgs, sgs2, sel, tid, sg, lane);
}

// qsa_score_rows: qsa_score for all the window's rows in one threadgroup a block group - the block's pooled key read
// once for every row instead of once a row (grid (blocks / 8, 1), 256 threads); each row's score is qsa_score's
// arithmetic in qsa_score's order, so the scores are the same bits.  STRATA_METAL_QSA_SEL=3.
kernel void qsa_score_rows(device const float* qidx [[buffer(0)]], device const float* pooled [[buffer(1)]],
                           device const float* dead [[buffer(2)]], device float* scores [[buffer(3)]],
                           constant QsaArgs& a [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x * 8 + sg;
    const uint n_last = (a.pos0 + a.n_tok) >> 2;   // the last row's n_bid
    if (b > n_last) return;
    float kp[4] = {0.0f, 0.0f, 0.0f, 0.0f}, kd[4];
    if (b < n_last)
        for (int i = 0; i < 4; ++i) kp[i] = pooled[b * ID + lane + 32 * i];
    for (int i = 0; i < 4; ++i) kd[i] = dead[lane + 32 * i];
    for (uint t = 0; t < a.n_tok; ++t) {
        const uint n_kv = a.pos0 + t + 1, n_bid = n_kv >> 2;
        if (b > n_bid) continue;
        const int tr = int(t) + int(a.row0);
        const bool dd = b == n_bid;
        float s = 0.0f;
        for (int h = 0; h < IH; ++h) {
            float d = 0.0f;
            for (int i = 0; i < 4; ++i) d = fma(qidx[(tr * IH + h) * ID + lane + 32 * i], dd ? kd[i] : kp[i], d);
            d = simd_sum(d);
            s += max(d, 0.0f);
        }
        if (dd && (n_kv & 3) != 0) s += 1e9f;
        if (lane == 0) scores[uint(tr) * (a.max_cells / 4 + 2) + b] = s;
    }
}
