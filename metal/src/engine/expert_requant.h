// metal/src/engine/expert_requant.h - 0ics: STRATA_METAL_EXPERT_FMT=<gate/up type>[,<down type>] rewrites the routed
// experts (every layer's ffn_gate_exps / ffn_up_exps / ffn_down_exps) into another weight format when the model loads.
// The window then reads a compact image in anonymous memory - the other tensors copied as they are, the experts in the
// new format - instead of the file: the file is never written and no second copy of the model stays on disk.  The file
// is read with the cache off (F_NOCACHE): a cached copy of the 134 GB file beside the image had the system compress
// memory until it killed the engine (29/11, feature 34: "memorystatus: System is unhealthy", compressor 109 GB, low swap).
// The quantizers are ggml's (ggml_quantize_chunk, no importance matrix).
#pragma once

#include <cstdint>
#include <string>

namespace gguf { struct File; }

namespace strata::metal_engine {

struct ExpertFmt {
    int gu = -1;   // ggml type of gate and up (-1: unchanged)
    int dn = -1;   // ggml type of down
    bool on() const { return gu >= 0; }
};

// "<gate/up>,<down>" or "<type>" (both): the types the window and the prompt chain have kernels for
// (gate/up: Q8_0 Q6_K Q5_K Q4_K IQ4_XS Q5_1 Q4_0 IQ4_NL; down: Q8_0 Q5_1 Q4_0 IQ4_NL).  false with err otherwise.
bool parse_expert_fmt(const char* s, ExpertFmt& out, std::string& err);

// nrows rows of n_per_row values of src_type at src, written as dst_type at dst (compact); the bytes written
uint64_t requant_rows(const uint8_t* src, int src_type, uint8_t* dst, int dst_type, int64_t nrows, int64_t n_per_row);

// The compact image of f with the routed experts in fmt (only Q8_0 experts are rewritten): f's mapping is replaced by
// the image (gguf::File::adopt), the tensors' offsets, types and bytes follow it.  threads workers, a tensor each at a
// time.  seconds: the wall time; image_bytes: the image's size.
bool requant_image(gguf::File& f, const ExpertFmt& fmt, int threads, std::string& err, double* seconds,
                   uint64_t* image_bytes);

}  // namespace strata::metal_engine
