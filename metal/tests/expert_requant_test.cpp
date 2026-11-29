// metal/tests/expert_requant_test.cpp - 0ics: the routed experts rewritten at load (STRATA_METAL_EXPERT_FMT,
// src/engine/expert_requant.h).  Host only, no GPU.  Checks:
//   1. requant_rows: for every type the window has kernels for, the rows dequantize close to the Q8_0 ones (relative L2
//      under a bound per type);
//   2. requant_image on a small GGUF written here: the other tensors byte for byte, the experts equal to requant_rows of
//      the file's rows, offsets aligned and in order, the types updated, and the file on disk unchanged; with Q8_0,Q8_0
//      the image holds the file's bytes;
//   3. the parser takes "<gate/up>,<down>" with the types the window's kernels cover and refuses the others.
// Exits 1 at the first failure.
#include "engine/expert_requant.h"
#include "gguf_lite.h"
#include "ref_quant.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) g_fail = 1;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (double) (a[i] - b[i]) * (a[i] - b[i]);
        den += (double) a[i] * a[i];
    }
    return std::sqrt(num / den);
}

// smooth values quantized to Q8_0 (random codes would be all-outlier blocks)
std::vector<uint8_t> q8_rows(int64_t rows, int64_t cols, uint64_t seed) {
    std::vector<float> x((size_t) (rows * cols));
    uint64_t s = seed;
    for (size_t i = 0; i < x.size(); ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double u = ((s >> 11) & ((1ull << 53) - 1)) / 9007199254740992.0;
        x[i] = (float) ((u - 0.5) * 0.04 * (1.0 + 0.5 * std::sin((double) i * 0.01)));
    }
    std::vector<uint8_t> q(ref::row_bytes(ref::Q8_0, (int) cols) * (size_t) rows);
    ref::quantize_q8_0(x.data(), x.size(), q.data());
    return q;
}

struct Src { std::string name; std::vector<uint64_t> shape; int type; std::vector<uint8_t> data; };

void put(std::vector<uint8_t>& o, const void* p, size_t n) { o.insert(o.end(), (const uint8_t*) p, (const uint8_t*) p + n); }
void put_str(std::vector<uint8_t>& o, const std::string& s) {
    const uint64_t n = s.size();
    put(o, &n, 8);
    put(o, s.data(), s.size());
}

// a GGUF v3 with no metadata (alignment 32) and the tensors in order
std::vector<uint8_t> gguf_bytes(const std::vector<Src>& ts) {
    std::vector<uint8_t> o;
    const uint32_t magic = 0x46554747u, ver = 3;
    const uint64_t nt = ts.size(), nkv = 0;
    put(o, &magic, 4); put(o, &ver, 4); put(o, &nt, 8); put(o, &nkv, 8);
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const Src& t : ts) {
        put_str(o, t.name);
        const uint32_t nd = (uint32_t) t.shape.size(), ty = (uint32_t) t.type;
        put(o, &nd, 4);
        for (uint64_t d : t.shape) put(o, &d, 8);
        put(o, &ty, 4);
        put(o, &off, 8);
        offs.push_back(off);
        off = (off + t.data.size() + 31) / 32 * 32;
    }
    o.resize((o.size() + 31) / 32 * 32);
    const size_t data = o.size();
    o.resize(data + off);
    for (size_t i = 0; i < ts.size(); ++i) std::memcpy(o.data() + data + offs[i], ts[i].data.data(), ts[i].data.size());
    return o;
}

}  // namespace

int main() {
    namespace er = strata::metal_engine;
    {   // 1. requant_rows per type
        const int64_t rows = 96, cols = 1024;
        const std::vector<uint8_t> src = q8_rows(rows, cols, 12345);
        std::vector<float> ref_f((size_t) (rows * cols));
        ref::dequant(ref::Q8_0, src.data(), ref_f.data(), ref_f.size());
        struct Case { int type; double bound; };
        const Case cases[] = {{ref::Q8_0, 0.01}, {ref::Q6_K, 0.03}, {ref::Q5_K, 0.06}, {ref::Q4_K, 0.12}, {ref::IQ4_XS, 0.12},
                              {ref::Q5_1, 0.06}, {ref::Q4_0, 0.15}, {ref::IQ4_NL, 0.12}};
        for (const Case& c : cases) {
            const std::string tn = ref::type_name(c.type);
            std::vector<uint8_t> dst(ref::row_bytes(c.type, (int) cols) * (size_t) rows);
            const uint64_t nb = er::requant_rows(src.data(), ref::Q8_0, dst.data(), c.type, rows, cols);
            check(nb == dst.size(), tn + ": compact size " + std::to_string(nb));
            std::vector<float> back(ref_f.size());
            ref::dequant(c.type, dst.data(), back.data(), back.size());
            const double e = rel_l2(ref_f, back);
            char buf[96];
            std::snprintf(buf, sizeof buf, ": rel L2 against the Q8_0 rows %.4f (bound %.2f)", e, c.bound);
            check(e < c.bound, tn + buf);
        }
    }
    {   // 2. requant_image on a small file
        const int64_t cols = 1024, rows = 16, nexp = 4;
        std::vector<Src> ts;
        std::vector<uint8_t> norm(cols * 4);
        for (int64_t i = 0; i < cols; ++i) { const float v = 1.0f + 0.001f * (float) i; std::memcpy(norm.data() + 4 * i, &v, 4); }
        ts.push_back({"blk.0.attn_norm.weight", {(uint64_t) cols}, ref::F32, norm});
        ts.push_back({"blk.0.ffn_gate_exps.weight", {(uint64_t) cols, (uint64_t) rows, (uint64_t) nexp}, ref::Q8_0, q8_rows(rows * nexp, cols, 1)});
        ts.push_back({"blk.0.ffn_up_exps.weight", {(uint64_t) cols, (uint64_t) rows, (uint64_t) nexp}, ref::Q8_0, q8_rows(rows * nexp, cols, 2)});
        ts.push_back({"blk.0.ffn_down_exps.weight", {(uint64_t) cols, (uint64_t) rows, (uint64_t) nexp}, ref::Q8_0, q8_rows(rows * nexp, cols, 3)});
        ts.push_back({"output_norm.weight", {(uint64_t) cols}, ref::F32, norm});
        const std::vector<uint8_t> file = gguf_bytes(ts);
        const char* tmp = std::getenv("TMPDIR");
        const std::string path = std::string(tmp ? tmp : "/tmp") + "/expert_requant_test_" + std::to_string(getpid()) + ".gguf";
        FILE* fp = std::fopen(path.c_str(), "wb");
        std::fwrite(file.data(), 1, file.size(), fp);
        std::fclose(fp);
        for (const char* spec : {"Q4_K,Q5_1", "Q8_0,Q8_0"}) {
            er::ExpertFmt fmt;
            std::string err;
            er::parse_expert_fmt(spec, fmt, err);
            gguf::File f;
            check(f.open(path, err), std::string(spec) + ": open " + err);
            double sec = 0;
            uint64_t img = 0;
            check(er::requant_image(f, fmt, 3, err, &sec, &img), std::string(spec) + ": requant_image " + err);
            uint64_t prev_end = 0;
            for (const Src& s : ts) {
                const gguf::Tensor* t = f.find(s.name);
                const bool exp = s.name.find("_exps") != std::string::npos, down = s.name.find("down") != std::string::npos;
                const int want = exp ? (down ? fmt.dn : fmt.gu) : s.type;
                std::vector<uint8_t> expect = s.data;
                if (exp && want != s.type) {
                    expect.assign(ref::row_bytes(want, (int) cols) * (size_t) (rows * nexp), 0);
                    er::requant_rows(s.data.data(), s.type, expect.data(), want, rows * nexp, cols);
                }
                const bool same = t && t->type == want && t->bytes == expect.size() && t->offset % 256 == 0 && t->offset >= prev_end &&
                                  t->offset + t->bytes <= img && std::memcmp((const uint8_t*) f.map + t->offset, expect.data(), expect.size()) == 0;
                check(same, std::string(spec) + ": " + s.name + (exp ? " rewritten" : " copied"));
                if (t) prev_end = t->offset + t->bytes;
            }
        }
        std::vector<uint8_t> after(file.size());
        fp = std::fopen(path.c_str(), "rb");
        const size_t n = std::fread(after.data(), 1, after.size(), fp);
        std::fclose(fp);
        check(n == file.size() && after == file, "the file on disk is unchanged");
        std::remove(path.c_str());
    }
    {   // 3. the parser
        er::ExpertFmt f;
        std::string err;
        check(er::parse_expert_fmt("Q4_K,Q5_1", f, err) && f.gu == ref::Q4_K && f.dn == ref::Q5_1, "parse Q4_K,Q5_1");
        check(er::parse_expert_fmt("IQ4_NL", f, err) && f.gu == ref::IQ4_NL && f.dn == ref::IQ4_NL, "parse IQ4_NL (both)");
        check(!er::parse_expert_fmt("Q6_K,Q6_K", f, err), "refuse a K-quant down (no window kernel): " + err);
        check(!er::parse_expert_fmt("Q3_K,Q5_1", f, err), "refuse a gate/up type without kernels: " + err);
        check(!er::parse_expert_fmt("Q9_X", f, err), "refuse an unknown name: " + err);
    }
    return g_fail;
}
