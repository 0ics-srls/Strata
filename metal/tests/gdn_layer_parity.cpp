// metal/tests/gdn_layer_parity.cpp - 0ics: a GDN layer's mixer in ONE persistent dispatch (gdn_layer.metal: gdn_layer_p,
// phases separated by gridbar.metal's grid barrier) against the chain of dispatches it replaces, on fake Q8_0 weights:
//   ils_q8 (attn_qkv + attn_gate, IL32) and ils_q8 (ssm_alpha + ssm_beta, IL32) -> gdn_step (raw y) -> ils_q8 (ssm_out)
// for 1 / 2 / 4 rows, a verify window (no commit: the state untouched) and a committed one.  The projections and the
// recurrence are the same arithmetic in the same order (bitwise: qkv, z, alpha, beta, y, the committed state and conv
// history); ssm_out adds its K split in another order (relative L2 of bo < 1e-5).
//
//   gdn_layer_parity                    parity, NG = GDN_LAYER_NG (default 40) threadgroups: ALL PASS (exit 0), else exit 1
//   gdn_layer_parity --bench            us a layer, the chain against the persistent kernel for NG 20 / 40 / 80, 1 / 2 / 4
//                                       rows (36 states and 8 weight sets rotated, beyond the SLC)
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int S = 128, HK = 16, HV = 48, C = (2 * HK + HV) * S, N = 2560, NZ = HV * S, MAXT = 8;
constexpr int PROJ = C + NZ + 2 * HV;   // 10240 + 6144 + 96 = 16480 rows (515 IL32 blocks)
struct GdnArgs { uint32_t h_k, h_v, channels, commit; float eps; uint32_t plane; };
struct IlsArgs { uint32_t n_in, n_out, x_stride, ups, end0, end1, ys0, ys1, ys2, pl0, pl1, pl2; };
struct GLArgs { uint32_t commit; float eps; uint32_t splits; uint32_t pad; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
void il32(const uint8_t* q8, int rows, int n_in, uint8_t* q, uint8_t* s) {
    const int U = n_in / 32;
    for (int r = 0; r < rows; ++r)
        for (int u = 0; u < U; ++u) {
            const uint8_t* blk = q8 + ((size_t)r * U + u) * 34;
            const size_t i = ((size_t)(r / 32) * U + u) * 32 + r % 32;
            std::memcpy(q + i * 32, blk + 2, 32);
            std::memcpy(s + i * 2, blk, 2);
        }
}
// one Q8_0 matrix (rows x n_in) of values in [-amp, amp], as IL32 into q / s
void fake_il32(ref::Rng& r, int rows, int n_in, float amp, uint8_t* q, uint8_t* s) {
    std::vector<uint8_t> std8((size_t)rows * (n_in / 32) * 34);
    std::vector<float> row(n_in);
    for (int o = 0; o < rows; ++o) {
        for (int k = 0; k < n_in; ++k) row[k] = r.sym() * amp;
        ref::quantize_q8_0(row.data(), n_in, std8.data() + (size_t)o * (n_in / 32) * 34);
    }
    il32(std8.data(), rows, n_in, q, s);
}
int splits_for(int ng) { return std::max(1, std::min(16, ng / 5)); }
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    mtl::Context cx;
    const int lgdn = cx.compile({"gdn.metal"}, "#define NO_GGML_COMMON 1\n");
    const int lil = cx.compile({"il_gemv.metal"}, "#define NO_GGML_COMMON 1\n");
    const int lgl = cx.compile({"gdn.metal", "gridbar.metal", "il_gemv.metal", "gdn_layer.metal"}, "#define NO_GGML_COMMON 1\n");
    std::printf("device %s\n", cx.device_name().c_str());
    const int SETS = bench ? 8 : 1, LAYERS = bench ? 36 : 1;
    // one weight set: proj IL32 (PROJ x N), ssm_out IL32 (N x NZ)
    const size_t pq = (size_t)PROJ * N, ps = (size_t)PROJ * (N / 32) * 2, oq = (size_t)N * NZ, os = (size_t)N * (NZ / 32) * 2;
    const size_t set = (pq + ps + oq + os + 255) / 256 * 256;
    mtl::Buffer W = cx.alloc(set * SETS);
    {
        ref::Rng r(23);
        uint8_t* b = W.as<uint8_t>();
        // the projection rows: qkv, gate, alpha, beta - one IL32 matrix (the engine's "gdnp" group)
        fake_il32(r, PROJ, N, 0.03f, b, b + pq);
        fake_il32(r, N, NZ, 0.02f, b + pq + ps, b + pq + ps + oq);
        for (int s = 1; s < SETS; ++s) std::memcpy(b + (size_t)s * set, b, set);
    }
    const size_t st_elems = (size_t)S * HV * S;
    mtl::Buffer state = cx.alloc(4 * st_elems * LAYERS), st0 = cx.alloc(4 * st_elems), hist = cx.alloc(4 * C * 3 * LAYERS),
                h0 = cx.alloc(4 * C * 3), histO = cx.alloc(4 * C * 3 * LAYERS), x = cx.alloc(4 * MAXT * N),
                cw = cx.alloc(4 * C * 4), dt = cx.alloc(4 * HV), sa = cx.alloc(4 * HV), gm = cx.alloc(4 * S);
    // the chain's buffers (A) and the persistent kernel's (B)
    mtl::Buffer qkvA = cx.alloc(4 * C * MAXT), zA = cx.alloc(4 * NZ * MAXT), alA = cx.alloc(4 * HV * MAXT), beA = cx.alloc(4 * HV * MAXT),
                yA = cx.alloc(4 * NZ * MAXT), boA = cx.alloc(4 * N * MAXT);
    mtl::Buffer qkvB = cx.alloc(4 * C * MAXT), zB = cx.alloc(4 * NZ * MAXT), alB = cx.alloc(4 * HV * MAXT), beB = cx.alloc(4 * HV * MAXT),
                yB = cx.alloc(4 * NZ * MAXT), boB = cx.alloc(4 * N * MAXT), part = cx.alloc(4 * 16 * MAXT * N),
                bar = cx.alloc(4 * 16 * LAYERS);
    {
        ref::Rng r(17);
        for (size_t i = 0; i < st_elems; ++i) st0.as<float>()[i] = r.sym() * 0.1f;
        for (int i = 0; i < C * 3; ++i) h0.as<float>()[i] = r.sym();
        for (int i = 0; i < MAXT * N; ++i) x.as<float>()[i] = r.sym();
        for (int i = 0; i < C * 4; ++i) cw.as<float>()[i] = r.sym() * 0.5f;
        for (int i = 0; i < HV; ++i) { dt.as<float>()[i] = r.sym(); sa.as<float>()[i] = -std::exp(r.sym()); }
        for (int i = 0; i < S; ++i) gm.as<float>()[i] = 1.0f + 0.2f * r.sym();
    }
    auto reset_state = [&]() {
        for (int l = 0; l < LAYERS; ++l) {
            std::memcpy(state.as<float>() + l * st_elems, st0.ptr, 4 * st_elems);
            std::memcpy(hist.as<float>() + l * C * 3, h0.ptr, 4 * C * 3);
            std::memcpy(histO.as<float>() + l * C * 3, h0.ptr, 4 * C * 3);
        }
    };
    int fails = 0;
    for (int nt : {1, 2, 4}) {
        // the chain: tiles as Window::gemv_il picks them for nt rows
        const int RS = nt == 1 ? 4 : 8, UN = nt == 1 ? 2 : (nt <= 3 ? 2 : 1);
        int CHp = nt == 1 ? 8 : (nt <= 3 ? 0 : 32), CHo = CHp;
        if (CHp == 0 && (size_t)nt * (N / 32) * 128 > 32768) CHp = 32768 / (nt * 128) / UN * UN;
        if (CHo == 0 && (size_t)nt * (NZ / 32) * 128 > 32768) CHo = 32768 / (nt * 128) / UN * UN;
        const std::string iln = "ils_q8_" + std::to_string(RS) + "_" + std::to_string(UN);
        mtl::Pipeline pp = cx.pipeline(lil, iln, mtl::Constants().i(0, nt).i(1, CHp)),
                      po = cx.pipeline(lil, iln, mtl::Constants().i(0, nt).i(1, CHo)),
                      pg = cx.pipeline(lgdn, "gdn_step", mtl::Constants().i(2, nt));
        auto chain = [&](int w, int l, uint32_t commit, std::vector<mtl::Dispatch>& ds) {
            const size_t o = (size_t)w * set;
            // qkv + gate (rows 0 .. 16383)
            mtl::Dispatch d1;
            d1.p = &pp;
            const IlsArgs a1{N, (uint32_t)(C + NZ), N, N / 32, C, C + NZ, C, NZ, 0, 0, 0, 0};
            d1.args = {mtl::Arg::B(W, o), mtl::Arg::B(W, o + pq), mtl::Arg::B(x), mtl::Arg::B(qkvA), mtl::Arg::B(zA), mtl::Arg::B(zA),
                       mtl::Arg::V(a1)};
            d1.grid[0] = (uint32_t)(((C + NZ) / 32 + RS - 1) / RS);
            d1.tg[0] = 32 * RS;
            d1.tg_mem = (uint32_t)(nt * (CHp ? CHp : N / 32) * 128);
            ds.push_back(d1);
            // alpha + beta: the last 96 rows (block 512 .. 514 of the same IL32 matrix)
            mtl::Dispatch d2;
            d2.p = &pp;
            const IlsArgs a2{N, (uint32_t)(2 * HV), N, N / 32, HV, 2 * HV, HV, HV, 0, 0, 0, 0};
            const size_t rb0 = (size_t)(C + NZ) / 32;
            d2.args = {mtl::Arg::B(W, o + rb0 * (N / 32) * 1024), mtl::Arg::B(W, o + pq + rb0 * (N / 32) * 64), mtl::Arg::B(x),
                       mtl::Arg::B(alA), mtl::Arg::B(beA), mtl::Arg::B(beA), mtl::Arg::V(a2)};
            d2.grid[0] = (uint32_t)((3 + RS - 1) / RS);
            d2.tg[0] = 32 * RS;
            d2.tg_mem = d1.tg_mem;
            d2.barrier = false;
            ds.push_back(d2);
            mtl::Dispatch d3;
            d3.p = &pg;
            const GdnArgs ga{HK, HV, C, commit, 1e-6f, 0};
            d3.args = {mtl::Arg::B(state, 4 * st_elems * l), mtl::Arg::B(hist, 4 * (size_t)C * 3 * l), mtl::Arg::B(qkvA),
                       mtl::Arg::B(alA), mtl::Arg::B(beA), mtl::Arg::B(zA), mtl::Arg::B(cw), mtl::Arg::B(dt), mtl::Arg::B(sa),
                       mtl::Arg::B(gm), mtl::Arg::B(yA), mtl::Arg::V(ga), mtl::Arg::B(histO, 4 * (size_t)C * 3 * l)};
            d3.grid[0] = HV;
            d3.tg[0] = 512;
            ds.push_back(d3);
            mtl::Dispatch d4;
            d4.p = &po;
            const IlsArgs a4{NZ, N, NZ, NZ / 32, N, N, N, N, N, 0, 0, 0};
            d4.args = {mtl::Arg::B(W, o + pq + ps), mtl::Arg::B(W, o + pq + ps + oq), mtl::Arg::B(yA), mtl::Arg::B(boA),
                       mtl::Arg::B(boA), mtl::Arg::B(boA), mtl::Arg::V(a4)};
            d4.grid[0] = (uint32_t)((N / 32 + RS - 1) / RS);
            d4.tg[0] = 32 * RS;
            d4.tg_mem = (uint32_t)(nt * (CHo ? CHo : NZ / 32) * 128);
            ds.push_back(d4);
        };
        auto persistent = [&](const mtl::Pipeline& p, int ng, int w, int l, uint32_t commit, std::vector<mtl::Dispatch>& ds) {
            const size_t o = (size_t)w * set;
            const GLArgs g{commit, 1e-6f, (uint32_t)splits_for(ng), 0};
            mtl::Dispatch d;
            d.p = &p;
            d.args = {mtl::Arg::B(W, o), mtl::Arg::B(W, o + pq), mtl::Arg::B(x), mtl::Arg::B(W, o + pq + ps),
                      mtl::Arg::B(W, o + pq + ps + oq), mtl::Arg::B(state, 4 * st_elems * l), mtl::Arg::B(hist, 4 * (size_t)C * 3 * l),
                      mtl::Arg::B(qkvB), mtl::Arg::B(zB), mtl::Arg::B(alB), mtl::Arg::B(beB), mtl::Arg::B(cw), mtl::Arg::B(dt),
                      mtl::Arg::B(sa), mtl::Arg::B(gm), mtl::Arg::B(yB), mtl::Arg::B(part), mtl::Arg::B(bar, 64 * (size_t)l),
                      mtl::Arg::B(boB), mtl::Arg::B(histO, 4 * (size_t)C * 3 * l), mtl::Arg::V(g)};
            d.grid[0] = (uint32_t)ng;
            d.tg[0] = 512;
            ds.push_back(d);
        };
        if (bench) {
            reset_state();
            auto timed = [&](auto&& one) {
                std::vector<mtl::Dispatch> ds;
                for (int k = 0; k < 72; ++k) one(k % SETS, k % LAYERS, ds);
                cx.warm(ds, 0.1);
                std::vector<double> t;
                for (int i = 0; i < 7; ++i) t.push_back(cx.run(ds) / 72);
                return median(t) * 1e6;
            };
            std::printf("bench ntok %d chain (4 dispatches)      : %7.2f us a layer\n", nt,
                        timed([&](int w, int l, std::vector<mtl::Dispatch>& ds) { chain(w, l, 0, ds); }));
            for (int ng : {20, 40, 80}) {
                mtl::Pipeline p = cx.pipeline(lgl, "gdn_layer_p", mtl::Constants().i(2, nt).i(30, ng));
                std::printf("bench ntok %d persistent NG %2d (S %2d): %7.2f us a layer\n", nt, ng, splits_for(ng),
                            timed([&](int w, int l, std::vector<mtl::Dispatch>& ds) { persistent(p, ng, w, l, 0, ds); }));
            }
            continue;
        }
        const int ng = std::getenv("GDN_LAYER_NG") ? std::atoi(std::getenv("GDN_LAYER_NG")) : 40;
        mtl::Pipeline pl = cx.pipeline(lgl, "gdn_layer_p", mtl::Constants().i(2, nt).i(30, ng));
        for (uint32_t commit : {0u, 1u}) {
            // the chain, from the initial state
            reset_state();
            std::vector<mtl::Dispatch> da;
            chain(0, 0, commit, da);
            cx.run(da);
            std::vector<float> stA((float*)state.ptr, (float*)state.ptr + st_elems), hA((float*)histO.ptr, (float*)histO.ptr + C * 3);
            // the persistent kernel, from the same state, 20 times (the barrier counters reset themselves; a stale
            // read in any run shows as a difference)
            bool ok = true;
            for (int rep = 0; rep < 20 && ok; ++rep) {
                reset_state();
                std::vector<mtl::Dispatch> db;
                persistent(pl, ng, 0, 0, commit, db);
                cx.run(db);
                auto same = [&](const mtl::Buffer& a, const mtl::Buffer& b, size_t n) { return std::memcmp(a.ptr, b.ptr, n) == 0; };
                const bool proj = same(qkvA, qkvB, 4 * (size_t)C * nt) && same(zA, zB, 4 * (size_t)NZ * nt) &&
                                  same(alA, alB, 4 * (size_t)HV * nt) && same(beA, beB, 4 * (size_t)HV * nt);
                const bool ybit = same(yA, yB, 4 * (size_t)NZ * nt);
                const bool stbit = std::memcmp(state.ptr, stA.data(), 4 * st_elems) == 0;
                const bool hbit = std::memcmp(histO.ptr, hA.data(), 4 * C * 3) == 0;
                const bool untouched = commit || std::memcmp(state.ptr, st0.ptr, 4 * st_elems) == 0;
                double se = 0, sr = 0;
                for (int i = 0; i < N * nt; ++i) {
                    const double g = boB.as<float>()[i], rv = boA.as<float>()[i];
                    se += (g - rv) * (g - rv);
                    sr += rv * rv;
                }
                const double l2 = std::sqrt(se / std::max(sr, 1e-30));
                ok = proj && ybit && stbit && hbit && untouched && l2 < 1e-5;
                if (!ok || rep == 19) std::printf("parity ntok %d commit %u NG %d run %d: projections %s, y %s, state %s, history %s%s, bo rel L2 %.2e  %s\n",
                            nt, commit, ng, rep, proj ? "bitwise" : "DIFFERENT", ybit ? "bitwise" : "DIFFERENT",
                            stbit ? "bitwise" : "DIFFERENT", hbit ? "bitwise" : "DIFFERENT",
                            commit ? "" : (untouched ? ", verify left the state" : ", verify CHANGED the state"), l2,
                            ok ? "PASS" : "FAIL");
            }
            fails += !ok;
        }
    }
    if (!bench) std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
