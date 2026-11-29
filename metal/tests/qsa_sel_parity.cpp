// metal/tests/qsa_sel_parity.cpp - 0ics: the QSA cell selection (qsa_sel.metal: qsa_topk3, the sampled lower bound
// then the exact select over the candidates) against a CPU reference and against qsa_topk2, bitwise ids, on score rows
// of several shapes: random, few distinct values (ties), all equal, mostly zero (the scores are sums of ReLUs),
// rising with the position, a few spikes.  The last partial block holds +1e9 as qsa_score writes it.
//
//   qsa_sel_parity                 parity (exits 1 at the first difference)
//   qsa_sel_parity --bench [P]     GPU time of qsa_topk, qsa_topk2 and qsa_topk3 at context P (default 360000), 8192 and 4 rows
#include "mtl_rt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {
constexpr int BUDGET = 2051, IH = 4, ID = 128;
struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; uint32_t row0; };

uint64_t g_s = 88172645463325252ull;
double uni() {
    g_s ^= g_s << 13; g_s ^= g_s >> 7; g_s ^= g_s << 17;
    return (double) (g_s >> 11) / 9007199254740992.0;
}

// a score row of nb blocks (the last one the partial block, +1e9 when n_kv % 4 != 0)
void fill(float* row, uint32_t n_kv, int shape) {
    const uint32_t n_bid = n_kv / 4, nb = n_bid + 1;
    for (uint32_t b = 0; b < nb; ++b) {
        float v = 0;
        switch (shape) {
            case 0: v = (float) uni() * 40.0f; break;                                    // random
            case 1: v = (float) (int) (uni() * 16) * 0.5f; break;                         // 16 values: ties
            case 2: v = 3.0f; break;                                                      // all equal
            case 3: v = uni() < 0.9 ? 0.0f : (float) uni() * 10.0f; break;                // mostly zero
            case 4: v = (float) b * 1e-3f + (float) uni(); break;                         // rising
            default: v = uni() < 0.001 ? 100.0f + (float) uni() : (float) uni(); break;   // spikes
        }
        row[b] = v;
    }
    if (n_kv & 3) row[n_bid] = 1e9f;
}

// the reference: blocks by (score desc, index asc), cells taken greedily (the lowest cells of the last block), ascending
std::vector<int> ref_sel(const float* row, uint32_t n_kv) {
    std::vector<int> out;
    if (n_kv <= (uint32_t) BUDGET) {
        out.resize(n_kv);
        std::iota(out.begin(), out.end(), 0);
        return out;
    }
    const uint32_t n_bid = n_kv / 4, nb = n_bid + 1;
    std::vector<uint32_t> ord(nb);
    std::iota(ord.begin(), ord.end(), 0u);
    std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b]; });
    uint32_t left = BUDGET;
    for (uint32_t b : ord) {
        const uint32_t cells = b < n_bid ? 4u : (n_kv & 3u);
        const uint32_t take = std::min(cells, left);
        for (uint32_t c = 0; c < take; ++c) out.push_back((int) (4 * b + c));
        left -= take;
        if (left == 0) break;
    }
    std::sort(out.begin(), out.end());
    return out;
}

double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    uint32_t P = 360000;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) bench = true;
        else P = (uint32_t) std::atoi(argv[i]);
    }
    mtl::Context cx;
    const int lib = cx.compile({"qsa.metal", "qsa2.metal", "qsa_sel.metal"}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline p1 = cx.pipeline(lib, "qsa_topk"), p2 = cx.pipeline(lib, "qsa_topk2"), p3 = cx.pipeline(lib, "qsa_topk3");
    mtl::Pipeline ps1 = cx.pipeline(lib, "qsa_score"), ps2 = cx.pipeline(lib, "qsa_score_rows");
    const uint32_t MAXC = 524288, stride = MAXC / 4 + 2;
    if (!bench) {
        int fail = 0, rows_checked = 0;
        const uint32_t ctxs[] = {1500, 2052, 9000, 12000, 40001, 100002, 262143, 450000};
        for (uint32_t pos0 : ctxs) {
            for (int shape = 0; shape < 6; ++shape) {
                const uint32_t nt = 3;
                mtl::Buffer sc = cx.alloc((size_t) nt * stride * 4), i2 = cx.alloc((size_t) nt * BUDGET * 4), i3 = cx.alloc((size_t) nt * BUDGET * 4);
                for (uint32_t t = 0; t < nt; ++t) fill(sc.as<float>() + (size_t) t * stride, pos0 + t + 1, shape);
                QsaArgs a{pos0, 0, MAXC, nt, 1e-6f, 0};
                std::vector<mtl::Dispatch> ds(2);
                ds[0].p = &p2; ds[0].args = {mtl::Arg::B(sc), mtl::Arg::B(i2), mtl::Arg::V(a)}; ds[0].grid[0] = nt; ds[0].tg[0] = 1024;
                ds[1].p = &p3; ds[1].args = {mtl::Arg::B(sc), mtl::Arg::B(i3), mtl::Arg::V(a)}; ds[1].grid[0] = nt; ds[1].tg[0] = 1024;
                cx.run_graph(ds);
                for (uint32_t t = 0; t < nt; ++t) {
                    const uint32_t n_kv = pos0 + t + 1;
                    const std::vector<int> r = ref_sel(sc.as<float>() + (size_t) t * stride, n_kv);
                    const int* g2 = i2.as<int>() + (size_t) t * BUDGET;
                    const int* g3 = i3.as<int>() + (size_t) t * BUDGET;
                    const bool ok2 = std::equal(r.begin(), r.end(), g2), ok3 = std::equal(r.begin(), r.end(), g3);
                    ++rows_checked;
                    if (!ok2 || !ok3) {
                        std::printf("FAIL context %u shape %d row %u: topk2 %s, topk3 %s\n", pos0, shape, t, ok2 ? "ok" : "DIFFERS",
                                    ok3 ? "ok" : "DIFFERS");
                        fail = 1;
                    }
                }
            }
        }
        // qsa_score_rows against qsa_score, bitwise, windows of 1..8 rows at contexts that cross block boundaries
        int score_fail = 0, score_rows = 0;
        for (uint32_t pos0 : {2049u, 9000u, 40001u, 200003u}) {
            for (uint32_t nt : {1u, 3u, 4u, 5u, 8u}) {
                const uint32_t nblk = (pos0 + nt) / 4 + 1;
                mtl::Buffer qidx = cx.alloc((size_t) nt * IH * ID * 4), pooled = cx.alloc((size_t) nblk * ID * 4), dead = cx.alloc(ID * 4),
                            s1 = cx.alloc((size_t) nt * stride * 4), s2 = cx.alloc((size_t) nt * stride * 4);
                for (size_t i = 0; i < (size_t) nt * IH * ID; ++i) qidx.as<float>()[i] = (float) (uni() - 0.5);
                for (size_t i = 0; i < (size_t) nblk * ID; ++i) pooled.as<float>()[i] = (float) (uni() - 0.4);
                for (size_t i = 0; i < (size_t) ID; ++i) dead.as<float>()[i] = (float) (uni() - 0.4);
                QsaArgs a{pos0, 0, MAXC, nt, 1e-6f, 0};
                std::vector<mtl::Dispatch> ds(2);
                ds[0].p = &ps1; ds[0].args = {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(s1), mtl::Arg::V(a)};
                ds[0].grid[0] = (pos0 + nt) / 4 / 8 + 1; ds[0].grid[1] = nt; ds[0].tg[0] = 256;
                ds[1].p = &ps2; ds[1].args = {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(s2), mtl::Arg::V(a)};
                ds[1].grid[0] = (pos0 + nt) / 4 / 8 + 1; ds[1].tg[0] = 256;
                cx.run_graph(ds);
                for (uint32_t t = 0; t < nt; ++t) {
                    const uint32_t nb = (pos0 + t + 1) / 4 + 1;
                    ++score_rows;
                    if (std::memcmp(s1.as<float>() + (size_t) t * stride, s2.as<float>() + (size_t) t * stride, 4 * (size_t) nb) != 0) {
                        std::printf("FAIL score context %u rows %u row %u: qsa_score_rows differs from qsa_score\n", pos0, nt, t);
                        score_fail = 1;
                    }
                }
            }
        }
        std::printf("qsa_sel_parity: %d rows of selection, %d rows of scores, %s\n", rows_checked, score_rows,
                    fail || score_fail ? "FAIL" : "PASS");
        return fail || score_fail;
    }
    {   // the scores of a window of 4 rows at context P: qsa_score against qsa_score_rows
        const uint32_t nt = 4, nblk = (P + nt) / 4 + 1;
        mtl::Buffer qidx = cx.alloc((size_t) nt * IH * ID * 4), pooled = cx.alloc((size_t) nblk * ID * 4), dead = cx.alloc(ID * 4),
                    s1 = cx.alloc((size_t) nt * stride * 4);
        for (size_t i = 0; i < (size_t) nblk * ID; ++i) pooled.as<float>()[i] = (float) (uni() - 0.4);
        QsaArgs a{P, 0, MAXC, nt, 1e-6f, 0};
        for (mtl::Pipeline* p : {&ps1, &ps2}) {
            std::vector<double> ms;
            for (int rep = 0; rep < 9; ++rep) {
                std::vector<mtl::Dispatch> ds(12);   // the 12 QSA layers of a window
                for (auto& d : ds) {
                    d.p = p; d.args = {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(s1), mtl::Arg::V(a)};
                    d.grid[0] = (P + nt) / 4 / 8 + 1; d.grid[1] = p == &ps1 ? nt : 1; d.tg[0] = 256;
                }
                ms.push_back(cx.run_graph(ds) * 1e3);
            }
            std::printf("context %u, %u rows, 12 layers: %s %.3f ms GPU\n", P, nt, p == &ps1 ? "qsa_score" : "qsa_score_rows", median(ms));
        }
    }
    for (uint32_t nt : {8192u, 4u}) {
        mtl::Buffer sc = cx.alloc((size_t) nt * stride * 4), ids = cx.alloc((size_t) nt * BUDGET * 4);
        for (uint32_t t = 0; t < nt; ++t) fill(sc.as<float>() + (size_t) t * stride, P + t + 1, t % 2 ? 3 : 0);
        QsaArgs a{P, 0, MAXC, nt, 1e-6f, 0};
        for (mtl::Pipeline* p : {&p1, &p2, &p3}) {
            std::vector<double> ms;
            for (int rep = 0; rep < 7; ++rep) {
                std::vector<mtl::Dispatch> ds(1);
                ds[0].p = p; ds[0].args = {mtl::Arg::B(sc), mtl::Arg::B(ids), mtl::Arg::V(a)}; ds[0].grid[0] = nt; ds[0].tg[0] = 1024;
                const auto t0 = std::chrono::steady_clock::now();
                cx.run_graph(ds);
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::printf("context %u, %u rows: %s %.3f ms\n", P, nt, p == &p1 ? "qsa_topk" : p == &p2 ? "qsa_topk2" : "qsa_topk3", median(ms));
        }
    }
    return 0;
}
