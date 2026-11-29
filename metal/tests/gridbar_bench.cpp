// metal/tests/gridbar_bench.cpp - phases of a streaming read separated by dispatch boundaries vs by an in-kernel
// grid barrier (gridbar.metal), and whether a phase sees the previous phase's writes of the other threadgroups.
//   gridbar_bench [MiB per phase] [phases]
//   gridbar_bench --check   0ics: the barrier as a test - 96 phases of 0.3 and 3.4 MiB, 10 / 20 / 40 / 80 threadgroups,
//                           20 runs each: ALL PASS (exit 0) when no phase ever saw a stale flag, else exit 1.  The
//                           variants of gridbar.metal are chosen with GB_VARIANT (the prelude's #defines)
#include "mtl_rt.h"

#include <algorithm>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// the prelude: GB_FENCE=1 adds the device-scope fences; GB_VARIANT=a,b,.. adds #define GB_<A> 1 for each
static std::string prelude() {
    std::string p = "#define NO_GGML_COMMON 1\n";
    if (std::getenv("GB_FENCE")) p += "#define GB_FENCE 1\n";
    if (const char* v = std::getenv("GB_VARIANT")) {
        std::string s = v, w;
        for (char c : s + ",") {
            if (c == ',') { if (!w.empty()) p += "#define GB_" + w + " 1\n"; w.clear(); }
            else w += (char) std::toupper((unsigned char) c);
        }
    }
    return p;
}

// 0ics: one grid-barrier run: the number of stale flags phase p + 1 saw of phase p
static uint32_t barrier_run(mtl::Context& cx, const mtl::Pipeline& pp, mtl::Buffer& src, mtl::Buffer& out, mtl::Buffer& bar,
                            mtl::Buffer& flag, mtl::Buffer& bad, uint32_t n, uint32_t phases, uint32_t groups, double* secs) {
    mtl::Dispatch d;
    d.p = &pp;
    d.args = {mtl::Arg::B(src), mtl::Arg::B(out), mtl::Arg::B(bar), mtl::Arg::B(flag), mtl::Arg::B(bad),
              mtl::Arg::V(n), mtl::Arg::V(phases)};
    d.grid[0] = groups;
    d.tg[0] = 1024;
    std::memset(bar.ptr, 0, bar.bytes);
    bad.as<uint32_t>()[0] = 0;
    for (size_t k = 0; k < flag.bytes / 4; ++k) flag.as<uint32_t>()[k] = 0xFFFFFFFFu;
    const double s = cx.run({d});
    if (secs) *secs = s;
    return bad.as<uint32_t>()[0];
}

int main(int argc, char** argv) {
    mtl::Context cx;
    const int lib = cx.compile({"gridbar.metal"}, prelude());
    if (argc > 1 && std::string(argv[1]) == "--check") {
        mtl::Pipeline pp = cx.pipeline(lib, "k_phases");
        const uint32_t phases = 96;
        int fails = 0;
        for (double mib : {0.3, 3.4}) {
            const uint32_t n = (uint32_t)(mib * 1048576 / 16);
            mtl::Buffer src = cx.alloc((size_t)n * 16 * phases), out = cx.alloc(4u << 20), bar = cx.alloc(4 * 128),
                        flag = cx.alloc(4 * 128 * (size_t)phases), bad = cx.alloc(4);
            for (uint32_t groups : {10u, 20u, 40u, 80u}) {
                uint32_t stale = 0;
                for (int rep = 0; rep < 20; ++rep) stale += barrier_run(cx, pp, src, out, bar, flag, bad, n, phases, groups, nullptr);
                fails += stale != 0;
                std::printf("check %.1f MiB x %u phases, %2u groups, 20 runs: stale flags %u  %s\n", mib, phases, groups, stale,
                            stale ? "FAIL" : "PASS");
            }
        }
        std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
        return fails ? 1 : 0;
    }
    const double mib = argc > 1 ? std::atof(argv[1]) : 4.5;
    const int phases = argc > 2 ? std::atoi(argv[2]) : 96;
    mtl::Pipeline pp = cx.pipeline(lib, "k_phases"), p1 = cx.pipeline(lib, "k_phase1");
    const uint32_t n = (uint32_t)(mib * 1048576 / 16);
    mtl::Buffer src = cx.alloc((size_t)n * 16 * phases), out = cx.alloc(4u << 20), bar = cx.alloc(4 * 128),
                flag = cx.alloc(4 * 128 * (size_t)phases), bad = cx.alloc(4);
    for (size_t i = 0; i < src.bytes / 4; i += 1024) src.as<uint32_t>()[i] = (uint32_t)i;
    std::printf("device %s: %d phases of %.1f MiB\n", cx.device_name().c_str(), phases, mib);
    // dispatch boundaries
    for (uint32_t groups : {40u, 160u, 640u}) {
        std::vector<mtl::Dispatch> ds;
        for (int p = 0; p < phases; ++p) {
            mtl::Dispatch d;
            d.p = &p1;
            const uint32_t pu = p;
            d.args = {mtl::Arg::B(src), mtl::Arg::B(out), mtl::Arg::V(n), mtl::Arg::V(pu)};
            d.grid[0] = groups;
            d.tg[0] = 1024;
            ds.push_back(d);
        }
        cx.warm(ds, 0.2);
        std::vector<double> t;
        for (int i = 0; i < 5; ++i) t.push_back(cx.run(ds));
        std::sort(t.begin(), t.end());
        std::printf("dispatch per phase, %4u x 1024 threads: %7.2f us a phase  %6.1f GB/s\n", groups,
                    t[2] / phases * 1e6, n * 16.0 * phases / t[2] / 1e9);
    }
    // grid barrier, at most one threadgroup a core
    for (uint32_t groups : {10u, 20u, 40u, 80u}) {
        std::vector<double> t;
        uint32_t badc = 0;
        for (int i = 0; i < 6; ++i) {
            double s = 0;
            badc += barrier_run(cx, pp, src, out, bar, flag, bad, n, (uint32_t)phases, groups, &s);
            if (i) t.push_back(s);
        }
        std::sort(t.begin(), t.end());
        std::printf("grid barrier,       %4u x 1024 threads: %7.2f us a phase  %6.1f GB/s  stale flags seen: %u\n",
                    groups, t[2] / phases * 1e6, n * 16.0 * phases / t[2] / 1e9, badc);
    }
    return 0;
}
