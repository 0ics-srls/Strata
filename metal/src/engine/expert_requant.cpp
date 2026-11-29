// metal/src/engine/expert_requant.cpp - 0ics: the routed experts rewritten at load (expert_requant.h).
#include "expert_requant.h"

#include "gguf_lite.h"
#include "ref_quant.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace strata::metal_engine {

namespace {

constexpr int kGu[] = {ref::Q8_0, ref::Q6_K, ref::Q5_K, ref::Q4_K, ref::IQ4_XS, ref::Q5_1, ref::Q4_0, ref::IQ4_NL};
constexpr int kDn[] = {ref::Q8_0, ref::Q5_1, ref::Q4_0, ref::IQ4_NL};
constexpr uint64_t kAlign = 256;               // a tensor's offset in the image (Metal buffer offsets)
constexpr uint64_t kReadBytes = 4ull << 20;    // the source read a step

int type_by_name(const std::string& s) {
    for (int t : kGu)
        if (s == ref::type_name(t)) return t;
    return -1;
}

bool in(const int* b, const int* e, int t) { return std::find(b, e, t) != e; }

bool is_expert(const std::string& name, bool* down) {
    const bool g = name.find(".ffn_gate_exps.weight") != std::string::npos, u = name.find(".ffn_up_exps.weight") != std::string::npos,
               d = name.find(".ffn_down_exps.weight") != std::string::npos;
    *down = d;
    return g || u || d;
}

bool read_all(int fd, void* dst, uint64_t bytes, uint64_t off) {
    uint8_t* p = (uint8_t*) dst;
    while (bytes > 0) {
        const ssize_t n = pread(fd, p, (size_t) std::min<uint64_t>(bytes, 1ull << 30), (off_t) off);
        if (n <= 0) return false;
        p += n;
        off += (uint64_t) n;
        bytes -= (uint64_t) n;
    }
    return true;
}

}  // namespace

bool parse_expert_fmt(const char* s, ExpertFmt& out, std::string& err) {
    const std::string v = s ? s : "";
    const size_t comma = v.find(',');
    const std::string a = v.substr(0, comma), b = comma == std::string::npos ? a : v.substr(comma + 1);
    const int gu = type_by_name(a), dn = type_by_name(b);
    if (gu < 0 || !in(std::begin(kGu), std::end(kGu), gu)) {
        err = "STRATA_METAL_EXPERT_FMT: gate/up type '" + a + "' has no window kernel (Q8_0 Q6_K Q5_K Q4_K IQ4_XS Q5_1 Q4_0 IQ4_NL)";
        return false;
    }
    if (dn < 0 || !in(std::begin(kDn), std::end(kDn), dn)) {
        err = "STRATA_METAL_EXPERT_FMT: down type '" + b + "' has no window kernel (Q8_0 Q5_1 Q4_0 IQ4_NL)";
        return false;
    }
    out.gu = gu;
    out.dn = dn;
    return true;
}

uint64_t requant_rows(const uint8_t* src, int src_type, uint8_t* dst, int dst_type, int64_t nrows, int64_t n_per_row) {
    std::vector<float> f((size_t) (nrows * n_per_row));
    ref::dequant(src_type, src, f.data(), f.size());
    return (uint64_t) ggml_quantize_chunk((ggml_type) dst_type, f.data(), dst, 0, nrows, n_per_row, nullptr);
}

bool requant_image(gguf::File& f, const ExpertFmt& fmt, int threads, std::string& err, double* seconds,
                   uint64_t* image_bytes) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Job { gguf::Tensor* t; uint64_t src_off; int want; };
    std::vector<Job> jobs;
    for (auto& kv : f.tensors) {
        bool down = false;
        int want = kv.second.type;
        if (is_expert(kv.first, &down)) {
            want = down ? fmt.dn : fmt.gu;
            if (kv.second.type != want && kv.second.type != ref::Q8_0) {
                err = "STRATA_METAL_EXPERT_FMT: " + kv.first + " is " + ref::type_name(kv.second.type) + ", only Q8_0 experts are rewritten";
                return false;
            }
        }
        if (kv.first == "per_layer_token_embd.weight") {   // the host reads this one from the file at its offset
            err = "STRATA_METAL_EXPERT_FMT: the file holds per_layer_token_embd.weight (read from the file by the host): not supported";
            return false;
        }
        jobs.push_back({&kv.second, kv.second.offset, want});
    }
    // the image: the tensors in file order, each at an aligned offset after the first tensor's data start
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.src_off < b.src_off; });
    uint64_t pos = jobs.empty() ? 0 : jobs.front().src_off;
    std::vector<uint64_t> dst_off(jobs.size()), dst_bytes(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
        const gguf::Tensor& t = *jobs[i].t;
        uint64_t n = 1;
        for (uint64_t d : t.shape) n *= d;
        dst_bytes[i] = n / ref::block_elems(jobs[i].want) * ref::block_bytes(jobs[i].want);
        pos = (pos + kAlign - 1) / kAlign * kAlign;
        dst_off[i] = pos;
        pos += dst_bytes[i];
    }
    const size_t page = (size_t) getpagesize();
    const size_t bytes = (size_t) ((pos + page - 1) / page * page);
    void* img = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (img == MAP_FAILED) { err = "STRATA_METAL_EXPERT_FMT: cannot allocate the " + std::to_string(bytes >> 30) + " GiB image"; return false; }
    const int fd = ::open(f.path.c_str(), O_RDONLY);
    if (fd < 0) { munmap(img, bytes); err = "STRATA_METAL_EXPERT_FMT: cannot open " + f.path; return false; }
    fcntl(fd, F_NOCACHE, 1);
    // the header, so that the image starts like the file
    bool ok = jobs.empty() || read_all(fd, img, jobs.front().src_off, 0);
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{!ok};
    auto work = [&]() {
        std::vector<uint8_t> buf;
        for (size_t i; !failed && (i = next.fetch_add(1)) < jobs.size();) {
            const gguf::Tensor& t = *jobs[i].t;
            uint8_t* dst = (uint8_t*) img + dst_off[i];
            if (jobs[i].want == t.type) {
                if (!read_all(fd, dst, t.bytes, jobs[i].src_off)) failed = true;
                continue;
            }
            const int64_t n_per_row = (int64_t) t.shape[0];
            int64_t nrows = 1;
            for (size_t d = 1; d < t.shape.size(); ++d) nrows *= (int64_t) t.shape[d];
            const uint64_t orb = ref::row_bytes(t.type, (int) n_per_row), nrb = ref::row_bytes(jobs[i].want, (int) n_per_row);
            const int64_t step = std::max<int64_t>(1, (int64_t) (kReadBytes / orb));
            buf.resize((size_t) (step * orb));
            for (int64_t r0 = 0; r0 < nrows && !failed; r0 += step) {
                const int64_t n = std::min(step, nrows - r0);
                if (!read_all(fd, buf.data(), (uint64_t) n * orb, jobs[i].src_off + (uint64_t) r0 * orb)) { failed = true; break; }
                requant_rows(buf.data(), t.type, dst + (uint64_t) r0 * nrb, jobs[i].want, n, n_per_row);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < std::max(1, threads); ++i) pool.emplace_back(work);
    for (auto& th : pool) th.join();
    ::close(fd);
    if (failed) { munmap(img, bytes); err = "STRATA_METAL_EXPERT_FMT: a read of " + f.path + " failed"; return false; }
    for (size_t i = 0; i < jobs.size(); ++i) {
        jobs[i].t->offset = dst_off[i];
        jobs[i].t->type = jobs[i].want;
        jobs[i].t->bytes = dst_bytes[i];
    }
    f.adopt(img, bytes);
    if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (image_bytes) *image_bytes = bytes;
    return true;
}

}  // namespace strata::metal_engine
