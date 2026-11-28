// metal/tests/graph_modes_test.cpp - 0ics: Context::run_graph gives the same bytes in every mode of the runtime: a chain
// of 64 dependent dispatches (k_chain_step, rt_bench.metal: out = in * 3 + step, each dispatch reading the buffer the
// previous one wrote) over 1 MiB buffers, run
//   - as it ships (waitUntilCompleted, tracked buffers),
//   - with set_spin(true) (wait_spin: spin on the command buffer's status, then block),
//   - on buffers made by alloc_untracked (no hazard tracking: the graph's barriers alone order the dispatches),
// and compared byte for byte with the same arithmetic on the CPU.
//
//   graph_modes_test        ALL PASS (exit 0) or the mode that differs (exit 1)
#include "mtl_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kN = (1u << 20) / 4;   // uints in a 1 MiB buffer
constexpr int kSteps = 64;

std::vector<uint32_t> cpu_chain(const std::vector<uint32_t>& in) {
    std::vector<uint32_t> a = in;
    for (int s = 0; s < kSteps; ++s)
        for (uint32_t& v : a) v = v * 3u + (uint32_t) s;
    return a;
}

// the chain ping-pongs between two buffers: step s reads bufs[s % 2] and writes bufs[1 - s % 2]
bool run_mode(mtl::Context& cx, const mtl::Pipeline& p, mtl::Buffer (&bufs)[2], const std::vector<uint32_t>& in,
              const std::vector<uint32_t>& want, const char* name) {
    std::memcpy(bufs[0].ptr, in.data(), in.size() * 4);
    std::memset(bufs[1].ptr, 0, in.size() * 4);
    std::vector<mtl::Dispatch> ds;
    for (int s = 0; s < kSteps; ++s) {
        mtl::Dispatch d;
        d.p = &p;
        const uint32_t step = (uint32_t) s, n = kN;
        d.args = {mtl::Arg::B(bufs[s % 2]), mtl::Arg::B(bufs[1 - s % 2]), mtl::Arg::V(step), mtl::Arg::V(n)};
        d.grid[0] = kN / 256;
        d.tg[0] = 256;
        d.barrier = true;
        ds.push_back(d);
    }
    bool ok = true;
    for (int rep = 0; rep < 8 && ok; ++rep) {
        std::memcpy(bufs[0].ptr, in.data(), in.size() * 4);
        cx.run_graph(ds);
        ok = std::memcmp(bufs[kSteps % 2].ptr, want.data(), want.size() * 4) == 0;
    }
    std::printf("%-28s %s\n", name, ok ? "PASS" : "DIFFERENT");
    return ok;
}
}  // namespace

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"rt_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    const mtl::Pipeline p = cx.pipeline(lib, "k_chain_step");
    std::vector<uint32_t> in(kN);
    for (uint32_t i = 0; i < kN; ++i) in[i] = i * 2654435761u;
    const std::vector<uint32_t> want = cpu_chain(in);
    std::printf("device %s: %d dependent dispatches over %u uints\n", cx.device_name().c_str(), kSteps, kN);
    int fails = 0;
    {
        mtl::Buffer b[2] = {cx.alloc(kN * 4), cx.alloc(kN * 4)};
        fails += run_mode(cx, p, b, in, want, "tracked, waitUntilCompleted") ? 0 : 1;
        cx.set_spin(true);
        fails += run_mode(cx, p, b, in, want, "tracked, spin wait") ? 0 : 1;
        cx.set_spin(false);
    }
    {
        mtl::Buffer b[2] = {cx.alloc_untracked(kN * 4), cx.alloc_untracked(kN * 4)};
        fails += run_mode(cx, p, b, in, want, "untracked, waitUntilCompleted") ? 0 : 1;
        cx.set_spin(true);
        fails += run_mode(cx, p, b, in, want, "untracked, spin wait") ? 0 : 1;
        cx.set_spin(false);
    }
    std::printf(fails ? "SOME FAILED\n" : "ALL PASS\n");
    return fails ? 1 : 0;
}
