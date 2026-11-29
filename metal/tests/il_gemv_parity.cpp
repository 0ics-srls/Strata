// metal/tests/il_gemv_parity.cpp - 0ics: the decode window's IL32 GEMV (il_gemv.metal, ils_q8_<RS>_<UN>, the kernel
// Window::gemv_il dispatches) against a double-precision reference on Q8_0 weights repacked as Window::build_il does,
// for the window's shapes: 2560 -> 16384 (attn_qkv + attn_gate, two outputs), 2560 -> 13312 (attn_q + attn_k + attn_v,
// three outputs) and 6144 -> 2560 (ssm_out / attn_output, ONE output: end0 = end1 = n_out), 1 / 2 / 4 / 8 tokens, for
// the three tiles Window::gemv_il picks (RS,UN,CH = 4,2,8 / 8,2,0 / 8,1,32).
//
//   il_gemv_parity           parity (relative L2 < 1e-5, as gemv_il_bench's checks): ALL PASS, exit 0; else exit 1
//   il_gemv_parity --bench   us a dispatch of 6144 -> 2560 at 1 / 2 / 4 tokens for every tile, beside the engine's
//                            per-lane GEMV gemv_8_32_1_8_2 (gemv.metal) on the same Q8_0 rows
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int MAXT = 8;
struct IlsArgs { uint32_t n_in, n_out, x_stride, ups, end0, end1, ys0, ys1, ys2, pl0, pl1, pl2; };
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct Shape { const char* name; int n_in; std::vector<int> outs; };
struct Tile { int RS, UN, CH; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
// ggml Q8_0 rows -> IL32: quants [rows / 32][U][32][32], then scales [rows / 32][U][32] half (Window::build_il)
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
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    mtl::Context cx;
    const int lil = cx.compile({"il_gemv.metal"}, "#define NO_GGML_COMMON 1\n");
    const int lib = cx.compile({"quant.metal", "units.metal", "gemv.metal"});
    std::printf("device %s\n", cx.device_name().c_str());
    const std::vector<Shape> shapes = bench ? std::vector<Shape>{{"ssm_out", 6144, {2560}}}
                                            : std::vector<Shape>{{"qkvz", 2560, {10240, 6144}},
                                                                 {"qkv", 2560, {12288, 512, 512}},
                                                                 {"out", 6144, {2560}}};
    const std::vector<Tile> tiles = {{4, 2, 8}, {8, 2, 0}, {8, 1, 32}};
    int fails = 0;
    for (const Shape& s : shapes) {
        int n_out = 0;
        for (int o : s.outs) n_out += o;
        const int U = s.n_in / 32;
        std::vector<uint8_t> std8((size_t)n_out * U * 34);
        {
            ref::Rng r(11);
            std::vector<float> row(s.n_in);
            for (int o = 0; o < n_out; ++o) {
                for (int k = 0; k < s.n_in; ++k) row[k] = r.sym() * 0.05f;
                ref::quantize_q8_0(row.data(), s.n_in, std8.data() + (size_t)o * U * 34);
            }
        }
        const size_t qb = (size_t)n_out * s.n_in, sb = (size_t)n_out * U * 2;
        // copies beyond the SLC for the bench (one for the parity)
        const int copies = bench ? std::max<size_t>(1, (768u << 20) / (qb + sb)) + 1 : 1;
        mtl::Buffer W = cx.alloc((qb + sb) * copies), Wstd = cx.alloc(std8.size() * copies);
        il32(std8.data(), n_out, s.n_in, W.as<uint8_t>(), W.as<uint8_t>() + qb);
        for (int c = 1; c < copies; ++c) std::memcpy(W.as<uint8_t>() + c * (qb + sb), W.as<uint8_t>(), qb + sb);
        for (int c = 0; c < copies; ++c) std::memcpy(Wstd.as<uint8_t>() + c * std8.size(), std8.data(), std8.size());
        // x: the raw plane (MAXT rows of n_in), then xprep's other planes and sums for the per-lane GEMV
        const size_t plane = (size_t)MAXT * s.n_in;
        mtl::Buffer x = cx.alloc(4 * (5 * plane + (size_t)MAXT * s.n_in / 16));
        {
            ref::Rng r(5);
            for (size_t i = 0; i < plane; ++i) x.as<float>()[i] = r.sym();
        }
        std::vector<double> yr((size_t)MAXT * n_out);
        {
            std::vector<float> wf(s.n_in);
            for (int o = 0; o < n_out; ++o) {
                ref::dequant(ref::Q8_0, std8.data() + (size_t)o * U * 34, wf.data(), s.n_in);
                for (int t = 0; t < MAXT; ++t) {
                    double a = 0;
                    for (int k = 0; k < s.n_in; ++k) a += (double)wf[k] * x.as<float>()[t * s.n_in + k];
                    yr[(size_t)t * n_out + o] = a;
                }
            }
        }
        std::vector<mtl::Buffer> ys;
        for (int o : s.outs) ys.push_back(cx.alloc(4 * (size_t)MAXT * o));
        while (ys.size() < 3) ys.push_back(cx.alloc(16));
        const uint32_t end0 = (uint32_t)s.outs[0], end1 = s.outs.size() > 1 ? end0 + (uint32_t)s.outs[1] : end0;
        for (int nt : bench ? std::vector<int>{1, 2, 4} : std::vector<int>{1, 2, 4, 8}) {
            for (const Tile& tl : tiles) {
                int CH = tl.CH;
                if (CH == 0 && (size_t)nt * U * 128 > 32768) CH = 32768 / (nt * 128) / tl.UN * tl.UN;
                const std::string fn = "ils_q8_" + std::to_string(tl.RS) + "_" + std::to_string(tl.UN);
                mtl::Pipeline p = cx.pipeline(lil, fn, mtl::Constants().i(0, nt).i(1, CH));
                const IlsArgs a{(uint32_t)s.n_in, (uint32_t)n_out, (uint32_t)s.n_in, (uint32_t)U, end0, end1,
                                (uint32_t)s.outs[0], s.outs.size() > 1 ? (uint32_t)s.outs[1] : 0u,
                                s.outs.size() > 2 ? (uint32_t)s.outs[2] : 0u, 0, 0, 0};
                auto disp = [&](int c) {
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(W, (size_t)c * (qb + sb)), mtl::Arg::B(W, (size_t)c * (qb + sb) + qb), mtl::Arg::B(x),
                              mtl::Arg::B(ys[0]), mtl::Arg::B(ys[1]), mtl::Arg::B(ys[2]), mtl::Arg::V(a)};
                    d.grid[0] = (uint32_t)((n_out / 32 + tl.RS - 1) / tl.RS);
                    d.tg[0] = 32 * tl.RS;
                    d.tg_mem = (uint32_t)(nt * (CH ? CH : U) * 128);
                    return d;
                };
                if (bench) {
                    std::vector<mtl::Dispatch> ds;
                    for (int k = 0; k < 64; ++k) ds.push_back(disp(k % copies));
                    cx.warm(ds, 0.1);
                    std::vector<double> t;
                    for (int i = 0; i < 7; ++i) t.push_back(cx.run(ds) / 64);
                    std::printf("bench %s ntok %d ils_q8 %d,%d,%-2d   : %7.2f us\n", s.name, nt, tl.RS, tl.UN, CH, median(t) * 1e6);
                    continue;
                }
                for (auto& y : ys) std::memset(y.ptr, 0, y.bytes);
                cx.run({disp(0)});
                double se = 0, sr = 0;
                for (int t = 0; t < nt; ++t)
                    for (int o = 0; o < n_out; ++o) {
                        const int k = o < (int)end0 ? 0 : o < (int)end1 ? 1 : 2;
                        const int r = o - (k == 0 ? 0 : k == 1 ? (int)end0 : (int)end1);
                        const double g = ys[(size_t)k].as<float>()[(size_t)t * s.outs[(size_t)k] + r], ref = yr[(size_t)t * n_out + o];
                        se += (g - ref) * (g - ref);
                        sr += ref * ref;
                    }
                const double l2 = std::sqrt(se / std::max(sr, 1e-30));
                const bool ok = l2 < 1e-5;
                fails += !ok;
                std::printf("parity %-5s ntok %d tile %d,%d,%-2d: rel L2 %.2e  %s\n", s.name, nt, tl.RS, tl.UN, CH, l2, ok ? "PASS" : "FAIL");
            }
            if (bench) {
                // the engine's per-lane GEMV on the standard rows (xprep planes are not prepared: timing only)
                mtl::Pipeline pg = cx.pipeline(lib, "gemv_8_32_1_8_2", mtl::Constants().i(0, nt));
                const GemvArgs ga{(uint32_t)s.n_in, (uint32_t)n_out, (uint32_t)nt, (uint32_t)(U * 34), (uint32_t)s.n_in, (uint32_t)n_out};
                std::vector<mtl::Dispatch> ds;
                for (int k = 0; k < 64; ++k) {
                    mtl::Dispatch d;
                    d.p = &pg;
                    d.args = {mtl::Arg::B(Wstd, (size_t)(k % copies) * std8.size()), mtl::Arg::B(x, 4 * plane),
                              mtl::Arg::B(x, 4 * 4 * plane), mtl::Arg::B(ys[0]), mtl::Arg::V(ga)};
                    d.grid[0] = (uint32_t)((n_out + 3) / 4);   // (S / K) * (32 / L) * Rr = 4 rows a threadgroup
                    d.tg[0] = 8 * 32;
                    ds.push_back(d);
                }
                cx.warm(ds, 0.1);
                std::vector<double> t;
                for (int i = 0; i < 7; ++i) t.push_back(cx.run(ds) / 64);
                std::printf("bench %s ntok %d gemv_8_32_1_8_2: %7.2f us\n", s.name, nt, median(t) * 1e6);
            }
        }
    }
    if (!bench) std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
