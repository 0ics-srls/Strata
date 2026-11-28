// ink_metal_ops.metal - Fused 48-Visit Inkling2Loop Metal Shaders
// Implements bit-exact Thinking Machines Inkling-2-Mini ops:
//   - Embedding lookup + embed_norm (bypassing embed_norm for Vision image tokens!)
//   - k1_attn_res_mix: Kimi Attention-Residuals depth mix (S=1..6 states, Q=1/3/4 queries)
//   - k1_loop_ctrl: Rank-64 tanh Gain/Forget loop controller + RMSNorm
//   - k2_sconv4_step: 4-tap causal ShortConv (static + global dynamic taps, 1/sqrt(5) vs 1/3)
//     supporting both sequential chunked prefill AND multi-slot continuous batching (c=1..64)!
//   - k2_qkvr_clip_tau_kv: L2 clip (22.627417 on Q/K, 8.0 on R), parameterless V RMSNorm,
//     global log-pos tau(pos), and KV cache write (SWA-1024 ring or Global linear, FP16 or FP8_E4M3)
//   - k3_relpos_sink_gqa: 24:8 GQA Flash-SWA/Global Attention with learned RelPos bias [16,1025]
//     + per-query attention sinks + fused sigmoid(gate_attn), multi-slot (c=1..64) & prefill!
//   - k4_router_topk8: exact F32 Top-8/128 sigmoid router with bias selection & route_scale=8.0
//   - k5_softcap_argmax: 30.0 * tanh(z / 30.0) + deterministic first-max GPU argmax
// 100% MIT clean-room implementation.
#include <metal_stdlib>
using namespace metal;

#define INK_D 2304
#define INK_NH 24
#define INK_NKV 8
#define INK_HD 128
#define INK_DREL 16
#define INK_RMS_EPS 1e-6f

// 0ics INK_METAL_KV8=1: the global layers' K/V cache in int8, one float scale (max|x| / 127) per token and KV head.
// The library is compiled a second time with INK_KV8 defined; its pipelines serve the global visits only.
#ifdef INK_KV8
typedef char ink_kv_t;
#define INK_KV_LD4(p, sc, off, lane) (float4(((device const char4*)((p) + (off)))[lane]) * (sc)[(off) >> 7])
#define INK_KV_AT(p, sc, i) (float((p)[i]) * (sc)[(i) >> 7])
#define INK_KV_SC_ARGS device float* k_sc [[buffer(20)]], device float* v_sc [[buffer(21)]],
#define INK_KSC k_sc
#define INK_VSC v_sc
#else
typedef half ink_kv_t;
#define INK_KV_LD4(p, sc, off, lane) float4(((device const half4*)((p) + (off)))[lane])
#define INK_KV_AT(p, sc, i) float((p)[i])
#define INK_KV_SC_ARGS
#define INK_KSC nullptr
#define INK_VSC nullptr
#endif

#ifdef INK_KV8
// one (token, head) row of 128 values over the 128 threads of the threadgroup, into int8 and its scale
static inline void ink_kv_store8(device char* cache, device float* sc, size_t off, float x, threadgroup float* sh, uint tid) {
    const float mx = simd_max(abs(x));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sh[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    const float s = max(m, 1e-30f) / 127.0f;
    cache[off] = char(int(clamp(rint(x / s), -127.0f, 127.0f)));
    if (tid == 0) sc[off >> 7] = s;
}
#endif

static inline float ops_bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }

static inline float ops_tg_sum(float v, threadgroup float* sh, uint tid, uint nthr) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sh[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    const uint nw = (nthr + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) r += sh[i];
    return r;
}

// ============================================================================
// 1. Embedding Lookup + RMSNorm (BF16 or Q8_ROW) + Vision Bypass
//    is_img[m] == 1 -> copy img_embeds[m, :] directly WITHOUT embed_norm!
//    grid (M, 1, 1), 256 threads
// ============================================================================
kernel void ink_embed_bf16(
    device const ushort* embed_w  [[buffer(0)]],
    device const float* norm_w    [[buffer(1)]],
    device const int* tok_ids     [[buffer(2)]],
    device const uchar* is_img    [[buffer(3)]],
    device const float* img_emb   [[buffer(4)]],
    device float* cur_out         [[buffer(5)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if (is_img && is_img[m] != 0) {
        for (uint d = tid; d < INK_D; d += 256)
            cur_out[(size_t)m * INK_D + d] = img_emb[(size_t)m * INK_D + d];
        return;
    }
    const int id = tok_ids[m];
    device const ushort* row = embed_w + (size_t)id * INK_D;
    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        const float v = ops_bf16_to_f32(row[d]);
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    for (uint d = tid; d < INK_D; d += 256) {
        cur_out[(size_t)m * INK_D + d] = ops_bf16_to_f32(row[d]) * inv * norm_w[d];
    }
}

kernel void ink_embed_q8row(
    device const uchar* embed_w   [[buffer(0)]],
    device const float* norm_w    [[buffer(1)]],
    device const int* tok_ids     [[buffer(2)]],
    device const uchar* is_img    [[buffer(3)]],
    device const float* img_emb   [[buffer(4)]],
    device float* cur_out         [[buffer(5)]],
    constant int& V_padded        [[buffer(6)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if (is_img && is_img[m] != 0) {
        for (uint d = tid; d < INK_D; d += 256)
            cur_out[(size_t)m * INK_D + d] = img_emb[(size_t)m * INK_D + d];
        return;
    }
    const int id = tok_ids[m];
    const float sc = ((device const float*)embed_w)[id];
    device const char* row = (device const char*)(embed_w + (size_t)V_padded * 4) + (size_t)id * INK_D;
    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        const float v = float(row[d]) * sc;
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    for (uint d = tid; d < INK_D; d += 256) {
        cur_out[(size_t)m * INK_D + d] = float(row[d]) * sc * inv * norm_w[d];
    }
}

// ============================================================================
// 2. Kimi Attention-Residuals Depth Mix (Fused RMSNorm + Dot + Softmax + Weighted Sum)
//    states_buf: contiguous [n_blocks_max, M_stride, INK_D] where slots 0..n_blocks-1 hold blocks
//    cur: [M, INK_D] (appended as state index n_blocks -> total S = n_blocks + 1 <= 8)
//    queries: [n_queries, INK_D] F32 (n_queries in {1, 3, 4})
//    out: [n_queries, M, INK_D] F32 (or [M, INK_D] when n_queries==1)
//    grid (M, 1, 1), 256 threads
// ============================================================================
kernel void ink_attn_res_mix(
    device const float* blocks_buf [[buffer(0)]],
    device const float* cur_buf    [[buffer(1)]],
    device const float* queries    [[buffer(2)]],
    device float* out_buf          [[buffer(3)]],
    constant int& n_blocks         [[buffer(4)]],
    constant int& block_stride     [[buffer(5)]],  // floats between consecutive block slots (= M_max * 2304)
    constant int& M_stride         [[buffer(6)]],  // floats between consecutive query outputs (= M * 2304)
    constant int& n_queries        [[buffer(7)]],
    constant int& block_offset     [[buffer(8)]],  // starting block slot index (0 normally, len(prelude)+1 for core bank)
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float inv_s[8];
    threadgroup float probs[4][8];

    const int S = n_blocks + 1;  // <= 8
    // 1. Compute RMS inv for each state s in 0..S-1
    for (int s = 0; s < S; ++s) {
        device const float* sp = (s < n_blocks)
            ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
            : (cur_buf + (size_t)m * INK_D);
        float ss = 0.0f;
        for (uint d = tid; d < INK_D; d += 256) {
            const float v = sp[d];
            ss += v * v;
        }
        const float tot = ops_tg_sum(ss, sh, tid, 256);
        if (tid == 0) inv_s[s] = rsqrt(tot / float(INK_D) + INK_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. For each query q in 0..n_queries-1, compute scores[s] = dot(normed_s, q) / sqrt(2304) and softmax
    const float inv_sqrt_d = 1.0f / 48.0f;  // sqrt(2304) == 48.0 exact!
    for (int q = 0; q < n_queries; ++q) {
        device const float* qv = queries + (size_t)q * INK_D;
        for (int s = 0; s < S; ++s) {
            device const float* sp = (s < n_blocks)
                ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
                : (cur_buf + (size_t)m * INK_D);
            const float inv = inv_s[s];
            float dt = 0.0f;
            for (uint d = tid; d < INK_D; d += 256) dt += sp[d] * qv[d];
            const float score = ops_tg_sum(dt, sh, tid, 256) * inv * inv_sqrt_d;
            if (tid == 0) probs[q][s] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float mx = -1e30f;
            for (int s = 0; s < S; ++s) mx = max(mx, probs[q][s]);
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                probs[q][s] = exp(probs[q][s] - mx);
                sum += probs[q][s];
            }
            const float isum = 1.0f / sum;
            for (int s = 0; s < S; ++s) probs[q][s] *= isum * inv_s[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Weighted sum of normed states -> out[q, m, :]
        device float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
        for (uint d = tid; d < INK_D; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                device const float* sp = (s < n_blocks)
                    ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
                    : (cur_buf + (size_t)m * INK_D);
                acc = fma(probs[q][s], sp[d], acc);
            }
            dst[d] = acc;
        }
    }
}

// Fused Attention-Residual Depth Mix + RMSNorm (kills 90+ GPU barriers/token when !has_msgs!)
// norm_w_all: [n_queries, INK_D] OR single [INK_D] when n_queries == 1; norm_stride = 0 for shared or INK_D for per-query
kernel void ink_attn_res_mix_norm(
    device const float* blocks_buf [[buffer(0)]],
    device const float* cur_buf    [[buffer(1)]],
    device const float* queries    [[buffer(2)]],
    device const float* norm_w0    [[buffer(3)]],
    device const float* norm_w1    [[buffer(4)]],
    device const float* norm_w2    [[buffer(5)]],
    device float* out_buf          [[buffer(6)]],
    constant int& n_blocks         [[buffer(7)]],
    constant int& block_stride     [[buffer(8)]],
    constant int& M_stride         [[buffer(9)]],
    constant int& n_queries        [[buffer(10)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float inv_s[8];
    threadgroup float probs[4][8];
    const int S = n_blocks + 1;
    for (int s = 0; s < S; ++s) {
        device const float* sp = (s < n_blocks)
            ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
            : (cur_buf + (size_t)m * INK_D);
        float ss = 0.0f;
        for (uint d = tid; d < INK_D; d += 256) { const float v = sp[d]; ss += v * v; }
        const float tot = ops_tg_sum(ss, sh, tid, 256);
        if (tid == 0) inv_s[s] = rsqrt(tot / float(INK_D) + INK_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sqrt_d = 1.0f / 48.0f;
    for (int q = 0; q < n_queries; ++q) {
        device const float* qv = queries + (size_t)q * INK_D;
        for (int s = 0; s < S; ++s) {
            device const float* sp = (s < n_blocks)
                ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                : (cur_buf + (size_t)m * INK_D);
            float dt = 0.0f;
            for (uint d = tid; d < INK_D; d += 256) dt += sp[d] * qv[d];
            const float score = ops_tg_sum(dt, sh, tid, 256) * inv_s[s] * inv_sqrt_d;
            if (tid == 0) probs[q][s] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float mx = -1e30f;
            for (int s = 0; s < S; ++s) mx = max(mx, probs[q][s]);
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) { probs[q][s] = exp(probs[q][s] - mx); sum += probs[q][s]; }
            const float isum = 1.0f / sum;
            for (int s = 0; s < S; ++s) probs[q][s] *= isum * inv_s[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
        device const float* nw = (q == 0) ? norm_w0 : ((q == 1) ? norm_w1 : norm_w2);
        float ss = 0.0f;
        for (uint d = tid; d < INK_D; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                device const float* sp = (s < n_blocks)
                    ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                    : (cur_buf + (size_t)m * INK_D);
                acc = fma(probs[q][s], sp[d], acc);
            }
            dst[d] = acc;
            ss += acc * acc;
        }
        const float invn = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
        for (uint d = tid; d < INK_D; d += 256) dst[d] = dst[d] * invn * nw[d];
    }
}

// 0ics (INK_METAL_TUNED=1): the same two mixes with one simdgroup per state. Each simdgroup reads its state once and
// takes its sum of squares and its dots with all the queries together (no threadgroup barrier); one barrier, the
// softmax of each query by one thread, one barrier, then the weighted sum in float4 (and the RMSNorm of each output).
// The originals chain (S + n_queries * S) threadgroup reductions, two barriers each: ~20 us a dispatch at M=1.
template <bool NORM>
static inline void attn_res_mix_sg(
    device const float* blocks_buf, device const float* cur_buf, device const float* queries,
    device const float* nw0, device const float* nw1, device const float* nw2, device float* out_buf,
    int n_blocks, int block_stride, int M_stride, int n_queries, int block_offset, uint m, uint tid,
    threadgroup float* st_ss, threadgroup float* st_dt, threadgroup float* probs, threadgroup float* red) {
    const uint sg = tid >> 5, lane = tid & 31u;
    const int S = n_blocks + 1;
    constexpr int D4 = INK_D / 4;
    if (int(sg) < S) {
        const int s = int(sg);
        device const float4* sp4 = (device const float4*)((s < n_blocks)
            ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
            : (cur_buf + (size_t)m * INK_D));
        device const float4* q4 = (device const float4*)queries;
        float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        // D4 / 32 = 18 loads a lane, unrolled: all of them in flight at once (one threadgroup: latency, not bandwidth)
        float4 vv[D4 / 32];
#pragma unroll
        for (int j = 0; j < D4 / 32; ++j) vv[j] = sp4[int(lane) + 32 * j];
#pragma unroll
        for (int j = 0; j < D4 / 32; ++j) {
            const int i = int(lane) + 32 * j;
            const float4 v = vv[j];
            ss += dot(v, v);
            d0 += dot(v, q4[i]);
            if (n_queries > 1) d1 += dot(v, q4[D4 + i]);
            if (n_queries > 2) d2 += dot(v, q4[2 * D4 + i]);
            if (n_queries > 3) d3 += dot(v, q4[3 * D4 + i]);
        }
        ss = simd_sum(ss); d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
        if (lane == 0) { st_ss[s] = ss; st_dt[(0) * 8 + s] = d0; st_dt[(1) * 8 + s] = d1; st_dt[(2) * 8 + s] = d2; st_dt[(3) * 8 + s] = d3; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < n_queries) {
        const int q = int(tid);
        float sc[8], inv[8];
        float mx = -1e30f;
        for (int s = 0; s < 8; ++s) {
            if (s < S) {
                inv[s] = rsqrt(st_ss[s] / float(INK_D) + INK_RMS_EPS);
                sc[s] = st_dt[(q) * 8 + s] * inv[s] * (1.0f / 48.0f);
                mx = max(mx, sc[s]);
            }
        }
        float sum = 0.0f;
        for (int s = 0; s < 8; ++s) if (s < S) { sc[s] = exp(sc[s] - mx); sum += sc[s]; }
        const float isum = 1.0f / sum;
        for (int s = 0; s < 8; ++s) if (s < S) probs[(q) * 8 + s] = sc[s] * isum * inv[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ssq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = int(tid); i < D4; i += 256) {
        float4 v[8];
        for (int s = 0; s < 8; ++s) {
            if (s < S) {
                v[s] = ((device const float4*)((s < n_blocks)
                    ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
                    : (cur_buf + (size_t)m * INK_D)))[i];
            }
        }
        for (int q = 0; q < 4; ++q) {
            if (q < n_queries) {
                float4 acc = float4(0.0f);
                for (int s = 0; s < 8; ++s) if (s < S) acc = fma(float4(probs[(q) * 8 + s]), v[s], acc);
                ((device float4*)(out_buf + (size_t)q * M_stride + (size_t)m * INK_D))[i] = acc;
                if (NORM) ssq[q] += dot(acc, acc);
            }
        }
    }
    if (!NORM) return;
    for (int q = 0; q < 4; ++q) {
        const float r = simd_sum(ssq[q]);
        if (lane == 0) red[(q) * 8 + sg] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < n_queries; ++q) {
        float tot = 0.0f;
        for (int g = 0; g < 8; ++g) tot += red[(q) * 8 + g];
        const float invn = rsqrt(tot / float(INK_D) + INK_RMS_EPS);
        device const float4* nw4 = (device const float4*)((q == 0) ? nw0 : ((q == 1) ? nw1 : nw2));
        device float4* dst4 = (device float4*)(out_buf + (size_t)q * M_stride + (size_t)m * INK_D);
        for (int i = int(tid); i < D4; i += 256) dst4[i] = dst4[i] * invn * nw4[i];
    }
}

kernel void ink_attn_res_mix2(
    device const float* blocks_buf [[buffer(0)]],
    device const float* cur_buf    [[buffer(1)]],
    device const float* queries    [[buffer(2)]],
    device float* out_buf          [[buffer(3)]],
    constant int& n_blocks         [[buffer(4)]],
    constant int& block_stride     [[buffer(5)]],
    constant int& M_stride         [[buffer(6)]],
    constant int& n_queries        [[buffer(7)]],
    constant int& block_offset     [[buffer(8)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float st_ss[8];
    threadgroup float st_dt[32];
    threadgroup float probs[32];
    threadgroup float red[32];
    attn_res_mix_sg<false>(blocks_buf, cur_buf, queries, queries, queries, queries, out_buf, n_blocks, block_stride,
                           M_stride, n_queries, block_offset, m, tid, st_ss, st_dt, probs, red);
}

kernel void ink_attn_res_mix_norm2(
    device const float* blocks_buf [[buffer(0)]],
    device const float* cur_buf    [[buffer(1)]],
    device const float* queries    [[buffer(2)]],
    device const float* norm_w0    [[buffer(3)]],
    device const float* norm_w1    [[buffer(4)]],
    device const float* norm_w2    [[buffer(5)]],
    device float* out_buf          [[buffer(6)]],
    constant int& n_blocks         [[buffer(7)]],
    constant int& block_stride     [[buffer(8)]],
    constant int& M_stride         [[buffer(9)]],
    constant int& n_queries        [[buffer(10)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float st_ss[8];
    threadgroup float st_dt[32];
    threadgroup float probs[32];
    threadgroup float red[32];
    attn_res_mix_sg<true>(blocks_buf, cur_buf, queries, norm_w0, norm_w1, norm_w2, out_buf, n_blocks, block_stride,
                          M_stride, n_queries, 0, m, tid, st_ss, st_dt, probs, red);
}

// ============================================================================
// 3. Fused Rank-64 tanh Loop Controller + Optional RMSNorm
//    Step A (ink_ctrl_cat_rms): build cat [M, 4608] = [rms(cur); rms(msg)]
//    (then ink_linear_f32 computes gate [M, 64] = W_down @ cat)
//    Step B (ink_ctrl_apply_norm): out[m, d] = ((1 - tanh(W_forget @ gate)) * cur + tanh(W_gain @ gate) * msg)
//                                  followed optionally by RMSNorm(norm_w)!
// ============================================================================
kernel void ink_ctrl_cat_rms(
    device const float* cur_buf [[buffer(0)]],
    device const float* msg_buf [[buffer(1)]],
    device float* cat_out       [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    device const float* cp = cur_buf + (size_t)m * INK_D;
    device const float* mp = msg_buf + (size_t)m * INK_D;
    float ssc = 0.0f, ssm = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        const float cv = cp[d], mv = mp[d];
        ssc += cv * cv;
        ssm += mv * mv;
    }
    const float invc = rsqrt(ops_tg_sum(ssc, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    const float invm = rsqrt(ops_tg_sum(ssm, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    device float* dst = cat_out + (size_t)m * (2 * INK_D);
    for (uint d = tid; d < INK_D; d += 256) {
        dst[d] = cp[d] * invc;
        dst[INK_D + d] = mp[d] * invm;
    }
}

// grid (M, 1, 1), 256 threads
kernel void ink_ctrl_apply_norm(
    device const float* cur_buf  [[buffer(0)]],
    device const float* msg_buf  [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],  // [M, 64]
    device const float* w_gain   [[buffer(3)]],  // [2304, 64]
    device const float* w_forget [[buffer(4)]],  // [2304, 64]
    device const float* norm_w   [[buffer(5)]],  // [2304] (applied if do_norm != 0)
    device float* out_buf        [[buffer(6)]],  // [M, 2304]
    constant int& do_norm        [[buffer(7)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float g_sh[64];
    if (tid < 64) g_sh[tid] = gate_buf[(size_t)m * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* cp = cur_buf + (size_t)m * INK_D;
    device const float* mp = msg_buf + (size_t)m * INK_D;
    device float* dst = out_buf + (size_t)m * INK_D;

    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        device const float4* wg = (device const float4*)(w_gain + (size_t)d * 64);
        device const float4* wf = (device const float4*)(w_forget + (size_t)d * 64);
        float sg = 0.0f, sf = 0.0f;
        for (int r = 0; r < 16; ++r) {
            const float4 gv = float4(g_sh[4*r], g_sh[4*r+1], g_sh[4*r+2], g_sh[4*r+3]);
            sg += dot(wg[r], gv);
            sf += dot(wf[r], gv);
        }
        const float g_act = tanh(clamp(sg, -15.0f, 15.0f));
        const float f_act = tanh(clamp(sf, -15.0f, 15.0f));
        const float v = (1.0f - f_act) * cp[d] + g_act * mp[d];
        dst[d] = v;
        ss += v * v;
    }
    if (do_norm) {
        const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
        for (uint d = tid; d < INK_D; d += 256) dst[d] = dst[d] * inv * norm_w[d];
    }
}

// Fast batched controller fuse + RMSNorm for M > 8 (sg_buf = W_gain @ gate, sf_buf = W_forget @ gate via simdgroup_matrix!)
kernel void ink_ctrl_fuse_norm(
    device const float* cur_buf [[buffer(0)]],
    device const float* msg_buf [[buffer(1)]],
    device const float* sg_buf  [[buffer(2)]],
    device const float* sf_buf  [[buffer(3)]],
    device const float* norm_w  [[buffer(4)]],
    device float* out_buf       [[buffer(5)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    const size_t off = (size_t)m * INK_D;
    device const float* cp = cur_buf + off;
    device const float* mp = msg_buf + off;
    device const float* sgp = sg_buf + off;
    device const float* sfp = sf_buf + off;
    device float* dst = out_buf + off;
    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        const float v = (1.0f - tanh(clamp(sfp[d], -15.0f, 15.0f))) * cp[d]
                      + tanh(clamp(sgp[d], -15.0f, 15.0f)) * mp[d];
        dst[d] = v;
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    for (uint d = tid; d < INK_D; d += 256) dst[d] = dst[d] * inv * norm_w[d];
}

// Ultra-fast 40-core parallel Rank-64 controller Gain/Forget apply for M <= 8!
// grid (144, M, 1), 256 threads = 16 rows/TG x 16 lanes/row (100% coalesced 256-byte reads, 40x faster than 1-TG!)
kernel void ink_ctrl_gf_64(
    device const float* cur_buf  [[buffer(0)]],
    device const float* msg_buf  [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],  // [M, 64]
    device const float* w_gain   [[buffer(3)]],  // [2304, 64]
    device const float* w_forget [[buffer(4)]],  // [2304, 64]
    device float* out_buf        [[buffer(5)]],  // [M, 2304]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float g_sh[64];
    const int m = int(tgp.y);
    if (tid < 64) g_sh[tid] = gate_buf[(size_t)m * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int local_row = int(tid >> 4);   // 0..15
    const int k4 = int(tid & 15u);         // 0..15 -> 4 floats each = 64 floats total!
    const int d = int(tgp.x) * 16 + local_row;
    if (d >= INK_D) return;
    const float4 gv = float4(g_sh[4 * k4], g_sh[4 * k4 + 1], g_sh[4 * k4 + 2], g_sh[4 * k4 + 3]);
    float sg = dot(((device const float4*)(w_gain + (size_t)d * 64))[k4], gv);
    float sf = dot(((device const float4*)(w_forget + (size_t)d * 64))[k4], gv);
    // 16-lane butterfly reduction within half-simdgroup (zero barriers!)
    sg += simd_shuffle_xor(sg, ushort(1)); sf += simd_shuffle_xor(sf, ushort(1));
    sg += simd_shuffle_xor(sg, ushort(2)); sf += simd_shuffle_xor(sf, ushort(2));
    sg += simd_shuffle_xor(sg, ushort(4)); sf += simd_shuffle_xor(sf, ushort(4));
    sg += simd_shuffle_xor(sg, ushort(8)); sf += simd_shuffle_xor(sf, ushort(8));
    if (k4 == 0) {
        const size_t idx = (size_t)m * INK_D + d;
        out_buf[idx] = (1.0f - tanh(clamp(sf, -15.0f, 15.0f))) * cur_buf[idx]
                     + tanh(clamp(sg, -15.0f, 15.0f)) * msg_buf[idx];
    }
}

// Simple RMSNorm: out[m, d] = x[m, d] * rsqrt(mean(x^2) + eps) * w[d]
kernel void ink_rms_norm(
    device const float* x_in  [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device float* y_out       [[buffer(2)]],
    constant int& D           [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    device const float* xp = x_in + (size_t)m * D;
    float ss = 0.0f;
    for (uint d = tid; d < uint(D); d += 256) {
        const float v = xp[d];
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(D) + INK_RMS_EPS);
    device float* yp = y_out + (size_t)m * D;
    for (uint d = tid; d < uint(D); d += 256) yp[d] = xp[d] * inv * w[d];
}

// Residual add: out[i] = a[i] + b[i]
kernel void ink_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (int(gid) < N) out[gid] = a[gid] + b[gid];
}

// Fast F32 copy: dst[i] = src[i]
kernel void ink_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant int& N         [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (int(gid) < N) dst[gid] = src[gid];
}

// ============================================================================
// 4. 4-Tap Causal ShortConv (Static + Global Dynamic Taps)
//    Handles BOTH sequential multi-token chunks within a slot AND multi-slot batching (c=1..64)!
//    slot_ids[m]: which request slot (0..63) token m belongs to.
//    Sequential tokens of the SAME slot appear in ascending pos order within the batch, so each
//    slot is processed sequentially along its tokens in the batch (1 threadgroup per active channel block).
//    Wait: even cleaner & 100% race-free for ANY batch composition:
//    Each thread owns channel `c` (grid ceil(C/256), 256 threads) and loops over m = 0..M-1:
//    Because M <= 64 for decode/batching (or chunk <= 512 for prefill) and C = 1024..2304 (4..9 TGs),
//    wait: for prefill M=512, looping 1 thread over 512 tokens would be serial along M.
//    Instead, split into two ultra-fast cases:
//      - ink_sconv4_batched (for decode/verify/batching where each slot has <= 16 tokens in the batch,
//        grid = (n_active_slots, ceil(C/256), 1), 256 threads; per-slot token index list slot_toks!):
//        zero race, full parallelism across slots AND channels!
//      - ink_sconv4_prefill_single_slot (when batch is 1 slot with M tokens):
//        grid = (ceil(M/64), ceil(C/256), 1) reads history for t < 3 and x_in[t-3..t] directly in parallel,
//        then updates history with the last 3 tokens! 100% parallel across M AND C!
// ============================================================================

// Fast general multi-slot ShortConv:
// hist: [max_slots, 3, C] float (for this visit & stream: k/v/attn/mlp)
// slot_tok_off[s], slot_tok_cnt[s], slot_tok_idx[]: tokens belonging to slot s in ascending time order
// static_w: [C, 4] (lag3, lag2, lag1, lag0)
// dyn_taps: optional [M, 8, 4] (lag0, lag1, lag2, lag3) when has_dyn != 0
// grid (n_active_slots, ceil(C/256), 1), 256 threads
kernel void ink_sconv4_multi(
    device const float* x_in        [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device const float* dyn_taps    [[buffer(2)]],
    device float* hist_pool         [[buffer(3)]],
    device const int* active_slots  [[buffer(4)]],
    device const int* slot_tok_off  [[buffer(5)]],
    device const int* slot_tok_cnt  [[buffer(6)]],
    device const int* slot_tok_idx  [[buffer(7)]],
    device float* y_out             [[buffer(8)]],
    constant int& C                 [[buffer(9)]],
    constant int& has_dyn           [[buffer(10)]],
    device float* ring_out          [[buffer(11)]],
    constant int& save_ring         [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= C) return;
    const int si = int(tgp.x);
    const int slot = active_slots[si];
    const int off = slot_tok_off[si];
    const int cnt = slot_tok_cnt[si];

    device float* h = hist_pool + (size_t)slot * 3 * C;
    float h0 = h[0 * C + c];  // t-3
    float h1 = h[1 * C + c];  // t-2
    float h2 = h[2 * C + c];  // t-1

    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;  // 1/sqrt(5)
    const int hd_idx = c >> 7;  // C=1024, 8 heads x 128

    for (int k = 0; k < cnt; ++k) {
        const int m = slot_tok_idx[off + k];
        const float cur = x_in[(size_t)m * C + c];
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        if (has_dyn) {
            // dyn_taps[m, hd_idx, 0..3]: lag 0=cur, 1=h2, 2=h1, 3=h0
            const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + hd_idx) * 4));
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        y_out[(size_t)m * C + c] = (cur + acc) * scale;
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (save_ring && si == 0 && k < 8) {
            device float* rdst = ring_out + (size_t)k * 3 * C;
            rdst[0 * C + c] = h0;
            rdst[1 * C + c] = h1;
            rdst[2 * C + c] = h2;
        }
    }
    h[0 * C + c] = h0;
    h[1 * C + c] = h1;
    h[2 * C + c] = h2;
}

// Fused attn_sconv + residual update (or block boundary save) — kills 48+ barriers/token!
kernel void ink_sconv4_attn_res(
    device const float* x_in        [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device float* hist_pool         [[buffer(2)]],
    device const int* active_slots  [[buffer(3)]],
    device const int* slot_tok_off  [[buffer(4)]],
    device const int* slot_tok_cnt  [[buffer(5)]],
    device const int* slot_tok_idx  [[buffer(6)]],
    device float* cur_buf           [[buffer(7)]],
    device float* block_dst         [[buffer(8)]],
    device float* ring_out          [[buffer(9)]],
    constant int& save_block        [[buffer(10)]],
    constant int& save_ring         [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    const int si = int(tgp.x);
    const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
    device float* h = hist_pool + (size_t)slot * 3 * INK_D;
    float h0 = h[0 * INK_D + c], h1 = h[1 * INK_D + c], h2 = h[2 * INK_D + c];
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = 0.4472135954999579f;
    for (int k = 0; k < cnt; ++k) {
        const int m = slot_tok_idx[off + k];
        const size_t idx = (size_t)m * INK_D + c;
        const float cur = x_in[idx];
        const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * scale;
        if (save_block) {
            block_dst[idx] = cur_buf[idx];
            cur_buf[idx] = y;
        } else {
            cur_buf[idx] += y;
        }
        h0 = h1; h1 = h2; h2 = cur;
        if (save_ring && si == 0 && k < 8) {
            device float* rdst = ring_out + (size_t)k * 3 * INK_D;
            rdst[0 * INK_D + c] = h0; rdst[1 * INK_D + c] = h1; rdst[2 * INK_D + c] = h2;
        }
    }
    h[0 * INK_D + c] = h0; h[1 * INK_D + c] = h1; h[2 * INK_D + c] = h2;
}

// Fused MoE reduce8 + mlp_sconv + residual add — kills 96 dispatches & 96 barriers/token!
kernel void ink_moe_red8_sconv_add(
    device const float* y_pairs     [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device float* hist_pool         [[buffer(2)]],
    device const int* active_slots  [[buffer(3)]],
    device const int* slot_tok_off  [[buffer(4)]],
    device const int* slot_tok_cnt  [[buffer(5)]],
    device const int* slot_tok_idx  [[buffer(6)]],
    device float* cur_buf           [[buffer(7)]],
    device float* ring_out          [[buffer(8)]],
    constant int& save_ring         [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    const int si = int(tgp.x);
    const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
    device float* h = hist_pool + (size_t)slot * 3 * INK_D;
    float h0 = h[0 * INK_D + c], h1 = h[1 * INK_D + c], h2 = h[2 * INK_D + c];
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = 0.4472135954999579f;
    for (int k = 0; k < cnt; ++k) {
        const int m = slot_tok_idx[off + k];
        float cur = 0.0f;
        for (int e = 0; e < 8; ++e) cur += y_pairs[((size_t)m * 8 + e) * INK_D + c];
        const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * scale;
        cur_buf[(size_t)m * INK_D + c] += y;
        h0 = h1; h1 = h2; h2 = cur;
        if (save_ring && si == 0 && k < 8) {
            device float* rdst = ring_out + (size_t)k * 3 * INK_D;
            rdst[0 * INK_D + c] = h0; rdst[1 * INK_D + c] = h1; rdst[2 * INK_D + c] = h2;
        }
    }
    h[0 * INK_D + c] = h0; h[1 * INK_D + c] = h1; h[2 * INK_D + c] = h2;
}

// Ultra-fast parallel single-slot prefill ShortConv (100% parallel over M AND C!)
// grid (M, ceil(C/256), 1), 256 threads -> computes y_out[0..M-1] from hist_pool[slot] + x_in[0..M-1]
kernel void ink_sconv4_prefill_single(
    device const float* x_in        [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device const float* dyn_taps    [[buffer(2)]],
    device const float* hist_pool   [[buffer(3)]],
    device float* y_out             [[buffer(4)]],
    constant int& slot              [[buffer(5)]],
    constant int& M                 [[buffer(6)]],
    constant int& C                 [[buffer(7)]],
    constant int& has_dyn           [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (m >= M || c >= C) return;
    device const float* h = hist_pool + (size_t)slot * 3 * C;
    const float cur = x_in[(size_t)m * C + c];
    const float h2 = (m >= 1) ? x_in[(size_t)(m - 1) * C + c] : h[2 * C + c];
    const float h1 = (m >= 2) ? x_in[(size_t)(m - 2) * C + c] : h[(1 + m) * C + c];
    const float h0 = (m >= 3) ? x_in[(size_t)(m - 3) * C + c] : h[m * C + c];
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    if (has_dyn) {
        const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + (c >> 7)) * 4));
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
    }
    y_out[(size_t)m * C + c] = (cur + acc) * scale;
}

// Update hist_pool[slot] after ink_sconv4_prefill_single (grid ceil(C/256), 256 threads)
kernel void ink_sconv4_prefill_commit(
    device const float* x_in        [[buffer(0)]],
    device float* hist_pool         [[buffer(1)]],
    constant int& slot              [[buffer(2)]],
    constant int& M                 [[buffer(3)]],
    constant int& C                 [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= C) return;
    device float* h = hist_pool + (size_t)slot * 3 * C;
    const float o0 = h[0 * C + c], o1 = h[1 * C + c], o2 = h[2 * C + c];
    h[0 * C + c] = (M >= 3) ? x_in[(size_t)(M - 3) * C + c] : (M == 2 ? o2 : o1);
    h[1 * C + c] = (M >= 2) ? x_in[(size_t)(M - 2) * C + c] : o2;
    h[2 * C + c] = x_in[(size_t)(M - 1) * C + c];
}

// ============================================================================
// 5. Fused Q/K/V/R Post-Processing + Log-Pos Tau + KV Cache Write
//    - Q [M, 24, 128]: L2 clip (scale q_l2_clip, thr=22.627417), * tau(pos) if global
//    - R [M, 24, 16]:  L2 clip (scale rel_l2_clip, thr=8.0), * tau(pos) if global
//    - K [M, 8, 128]:  L2 clip (no scale, thr=22.627417) -> write to KV cache (FP16 or FP8_E4M3)
//    - V [M, 8, 128]:  parameterless RMSNorm(eps=1e-6) -> write to KV cache (FP16 or FP8_E4M3)
//    grid (M, 24, 1), 128 threads (for Q & R); grid (M, 8, 1), 128 threads (for K & V)
// ============================================================================
static inline float log_pos_tau(int pos) {
    const float r = float(pos + 1) * (1.0f / 8192.0f);
    return 1.0f + 0.1f * log(max(1.0f, r));
}

kernel void ink_qr_clip_tau(
    device float* q_buf           [[buffer(0)]],  // [M, 24, 128] in-place
    device const float* q_scale   [[buffer(1)]],  // [24, 128]
    device float* r_buf           [[buffer(2)]],  // [M, 24, 16] in-place
    device const float* r_scale   [[buffer(3)]],  // [24, 16]
    device const int* pos_buf     [[buffer(4)]],  // [M]
    constant int& is_swa          [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int m = int(tgp.x), h = int(tgp.y);
    const float tau = is_swa ? 1.0f : log_pos_tau(pos_buf[m]);

    // Q head [128]
    device float* qp = q_buf + ((size_t)m * INK_NH + h) * INK_HD;
    const float qv = qp[tid] * q_scale[h * INK_HD + tid];
    const float qss = ops_tg_sum(qv * qv, sh, tid, 128);
    const float qfac = min(1.0f, 22.627416997969522f / (sqrt(qss) + 1e-6f)) * tau;
    qp[tid] = qv * qfac;

    // R head [16] handled by lanes 0..15
    if (tid < 16) {
        device float* rp = r_buf + ((size_t)m * INK_NH + h) * INK_DREL;
        const float rv = rp[tid] * r_scale[h * INK_DREL + tid];
        float rss = rv * rv;
        rss += simd_shuffle_xor(rss, ushort(1));
        rss += simd_shuffle_xor(rss, ushort(2));
        rss += simd_shuffle_xor(rss, ushort(4));
        rss += simd_shuffle_xor(rss, ushort(8));
        const float rfac = min(1.0f, 8.0f / (sqrt(rss) + 1e-6f)) * tau;
        rp[tid] = rv * rfac;
    }
}

// K L2 clip + V parameterless RMSNorm + KV Cache Write (FP16)
// kv_cache_k, kv_cache_v: [max_slots, kv_stride, 8, 128] half
// grid (M, 8, 1), 128 threads
kernel void ink_kv_norm_store_f16(
    device const float* k_in   [[buffer(0)]],
    device const float* v_in   [[buffer(1)]],
    device ink_kv_t* k_cache       [[buffer(2)]],
    device ink_kv_t* v_cache       [[buffer(3)]],
    device const int* slot_ids [[buffer(4)]],
    device const int* pos_buf  [[buffer(5)]],
    constant int& is_swa       [[buffer(6)]],
    constant int& kv_stride    [[buffer(7)]],
    INK_KV_SC_ARGS
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int m = int(tgp.x), kh = int(tgp.y);
    const int slot = slot_ids[m];
    const int pos = pos_buf[m];
    const int kpos = is_swa ? (pos & 1023) : pos;

    device const float* kp = k_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float kv = kp[tid];
    const float kss = ops_tg_sum(kv * kv, sh, tid, 128);
    const float kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));

    device const float* vp = v_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float vv = vp[tid];
    const float vss = ops_tg_sum(vv * vv, sh, tid, 128);
    const float vfac = rsqrt(vss / float(INK_HD) + INK_RMS_EPS);

    const size_t dst_off = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
#ifdef INK_KV8
    ink_kv_store8(k_cache, k_sc, dst_off, kv * kfac, sh, tid);
    ink_kv_store8(v_cache, v_sc, dst_off, vv * vfac, sh, tid);
#else
    k_cache[dst_off] = half(kv * kfac);
    v_cache[dst_off] = half(vv * vfac);
#endif
}

// ============================================================================
// 6. Fused RelPos + Sink 24:8 GQA Flash Attention + Sigmoid Gate
//    Computes exact:
//      score(k) = dot(Q[m, h], K_cache[slot, kpos, h/3]) / sqrt(128) + dot(R[m, h], rel_proj_pad[:, min(pos-k, 1024)])
//      with per-query attention sink s_val = sinks[m, h] included in softmax denominator!
//      out[m, h, d] = (sum_k P(k) * V_cache[slot, kpos, h/3, d]) * sigmoid(gate[m, h, d])
//    Online Flash softmax over keys in blocks of 64!
//    grid (M, 24, 1), 128 threads (4 simdgroups, each thread holds 1 head_dim element d in 0..127 ->
//    Q[d] & O[d] stay in registers! 4 SGs collaborate over 32-key tiles via simd_sum!)
//    Wait: 1 thread per d=0..127 -> to compute dot(Q, K_j) across 128 dims, 128 threads = 4 SGs ->
//    Wait: even faster! 4 SGs (128 threads) = each SG computes 1 key at a time across 32 lanes (4 dims/lane)!
//    Let's compute the exact math:
//      4 SGs x 32 lanes = 128 threads. Each lane owns 4 head dims (d = 4*lane .. 4*lane+3).
//      Q[4] and O[4] stay in registers for ALL 4 SGs!
//      Each SG processes keys k = k0 + sg, k0 + sg + 4, ... in parallel (4 keys simultaneously per step!),
//      computes dot(Q, K) in 1 simd_sum (zero threadgroup barrier!), computes rel_bias = dot(R, rel_proj[:, dist])
//      in 16 FMAs, updates per-SG online softmax (m_sg, l_sg, o_sg[4]), and merges the 4 SGs ONCE at the end!
//    ZERO threadgroup barriers inside the entire K/V loop! Blazing fast on Apple Silicon M1-M5!
// ============================================================================
struct InkAttnArgs {
    int M;
    int is_swa;
    int swa_win;
    int rel_extent;
    int kv_stride;
    int kv_fp8;
    float scale;
    int pad;     // 0ics: key slices of ink_relpos_gqa_splitk (0 = 8)
    int sel_k;   // 0ics: blocks of 16 keys selected per (row, KV head) by ink_sparse_select (0 = dense)
    int tail;    // 0ics: the last keys always read (relative bias + verify + margin)
    int pad2;
    int pad3;
};

kernel void ink_relpos_sink_gqa(
    device const float* q_buf        [[buffer(0)]],  // [M, 24, 128]
    device const float* r_buf        [[buffer(1)]],  // [M, 24, 16]
    device const half* rel_proj_t    [[buffer(2)]],  // [1025, 16] transposed half (L1-hot coalesced!)
    device const float* sinks_buf    [[buffer(3)]],  // [M, 24]
    device const float* gate_buf     [[buffer(4)]],  // [M, 24, 128]
    device const ink_kv_t* k_cache       [[buffer(5)]],  // [max_slots, kv_stride, 8, 128]
    device const ink_kv_t* v_cache       [[buffer(6)]],  // [max_slots, kv_stride, 8, 128]
    device const int* slot_ids       [[buffer(7)]],  // [M]
    device const int* pos_buf        [[buffer(8)]],  // [M]
    device float* attn_out           [[buffer(9)]],  // [M, 24, 128]
    constant InkAttnArgs& A          [[buffer(10)]],
    INK_KV_SC_ARGS
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * INK_HD];
    threadgroup float sh_r[16];

    const int m = int(tgp.x), h = int(tgp.y);
    const int kh = h / 3;  // 24:8 GQA -> 3 Q heads per KV head
    const int slot = slot_ids[m];
    const int qpos = pos_buf[m];

    if (sg == 0 && lane < 16) {
        sh_r[lane] = r_buf[((size_t)m * INK_NH + h) * INK_DREL + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load Q[4] into registers (each lane handles dims 4*lane .. 4*lane+3)
    const float4 qv = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h) * INK_HD))[lane] * A.scale;
    const int k_start = A.is_swa ? max(0, qpos - A.swa_win + 1) : 0;
    const int k_end = qpos + 1;

    // Each SG maintains its own online softmax accumulator over its strided keys!
    // SG 0 seeds with the per-query attention sink (score = sinks_buf[m, h], V = 0)!
    float m_max = (sg == 0) ? sinks_buf[(size_t)m * INK_NH + h] : -1e30f;
    float l_sum = (sg == 0) ? 1.0f : 0.0f;
    float4 o_acc = float4(0.0f);

    const size_t slot_kv_base = (size_t)slot * A.kv_stride;

    for (int k = k_start + int(sg); k < k_end; k += 4) {
        const int kidx = A.is_swa ? (k & 1023) : k;
        const size_t kv_off = ((slot_kv_base + kidx) * INK_NKV + kh) * INK_HD;
        const float4 kv = INK_KV_LD4(k_cache, k_sc, kv_off, lane);
        float sc = simd_sum(dot(qv, kv));

        // RelPos bias: coalesced 32-byte L1-hot load from rel_proj_t[dist, 0..15]!
        const int dist = min(qpos - k, A.rel_extent);
        float rb = (lane < 16) ? (sh_r[lane] * float(rel_proj_t[(size_t)dist * 16 + lane])) : 0.0f;
        rb = simd_sum(rb);
        sc += rb;

        const float mn = max(m_max, sc);
        const float corr = exp(m_max - mn);
        const float p = exp(sc - mn);
        l_sum = l_sum * corr + p;
        m_max = mn;
        const float4 vv = INK_KV_LD4(v_cache, v_sc, kv_off, lane);
        o_acc = o_acc * corr + p * vv;
    }

    // Merge 4 SGs via threadgroup memory (1 barrier total!)
    if (lane == 0) {
        sh_m[sg] = m_max;
        sh_l[sg] = l_sum;
    }
    *((threadgroup float4*)(sh_o + sg * INK_HD + lane * 4)) = o_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        for (int s = 0; s < 4; ++s) {
            const float w = exp(sh_m[s] - gm);
            gl += sh_l[s] * w;
            go += (*((threadgroup float4*)(sh_o + s * INK_HD + lane * 4))) * w;
        }
        const float4 out_v = go * (1.0f / gl);
        const float4 g_in = ((device const float4*)(gate_buf + ((size_t)m * INK_NH + h) * INK_HD))[lane];
        const float4 g_sig = 1.0f / (1.0f + exp(-g_in));
        ((device float4*)(attn_out + ((size_t)m * INK_NH + h) * INK_HD))[lane] = out_v * g_sig;
    }
}

// ============================================================================
// 6b. GQA-Grouped 3-Q-per-KV Split-K Flash-Decoding (S_PARTS = 8!)
//     - 3x LESS KV DRAM bandwidth (loads K & V ONCE for all 3 Q heads per KV head!)
//     - 8x MORE threadgroups (64 TGs for M=1, 512 TGs for M=8 -> saturates all 40 cores!)
//     - Cuts decode attention at P=1024/2048 by ~10-15x with exact FP32 online softmax!
// ============================================================================
kernel void ink_relpos_gqa_splitk(
    device const float* q_buf        [[buffer(0)]],  // [M, 24, 128]
    device const float* r_buf        [[buffer(1)]],  // [M, 24, 16]
    device const half* rel_proj_t    [[buffer(2)]],  // [1025, 16]
    device const ink_kv_t* k_cache       [[buffer(3)]],  // [max_slots, kv_stride, 8, 128]
    device const ink_kv_t* v_cache       [[buffer(4)]],  // [max_slots, kv_stride, 8, 128]
    device const int* slot_ids       [[buffer(5)]],  // [M]
    device const int* pos_buf        [[buffer(6)]],  // [M]
    device float* part_o             [[buffer(7)]],  // [M, 24, S_PARTS, 128]
    device float* part_ml            [[buffer(8)]],  // [M, 24, S_PARTS, 2]
    constant InkAttnArgs& A          [[buffer(9)]],
    device const int* sel            [[buffer(10)]], // 0ics: [M, 8, sel_k] ascending block indices (ink_sparse_select)
    INK_KV_SC_ARGS
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    // 0ics: A.pad = key slices (grid z) chosen by the host from the context (InkMetalRunner::splitk_parts), 0 = 8
    const int S_PARTS = A.pad > 0 ? A.pad : 8;
    threadgroup float sh_m[3][4];
    threadgroup float sh_l[3][4];
    threadgroup float sh_o[3][4 * INK_HD];
    threadgroup float sh_r[3][16];

    const int m = int(tgp.x), kh = int(tgp.y), sp = int(tgp.z);
    const int h0 = kh * 3;
    const int slot = slot_ids[m];
    const int qpos = pos_buf[m];

    if (sg < 3 && lane < 16) {
        sh_r[sg][lane] = r_buf[((size_t)m * INK_NH + h0 + int(sg)) * INK_DREL + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane] * A.scale;
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane] * A.scale;
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane] * A.scale;

    const int k_lo = A.is_swa ? max(0, qpos - A.swa_win + 1) : 0;
    const int k_hi = qpos + 1;
    // 0ics sparse globals: the sel_k selected blocks, then the keys from `far` (>= tail keys back) to qpos; positions
    // of that list map to cache keys, so distances, the relative bias and the causal bound stay the full attention's
    const int nbf = A.tail > 0 ? (k_hi - A.tail) / 16 : 0;
    const bool sparse = !A.is_swa && A.sel_k > 0 && nbf > A.sel_k;
    const int picked = sparse ? A.sel_k * 16 : 0;
    const int far = nbf * 16;
    device const int* row_sel = sel + ((size_t)m * INK_NKV + kh) * (size_t)max(A.sel_k, 1);
    const int k_tot = sparse ? picked + (k_hi - far) : k_hi - k_lo;
    const int chunk = (k_tot + S_PARTS - 1) / S_PARTS;
    const int p_start = sp * chunk;
    const int p_end = min(k_tot, p_start + chunk);

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const size_t slot_kv_base = (size_t)slot * A.kv_stride;
    // 0ics (A.pad3 & 1, INK_METAL_TUNED=1): a key at least rel_extent back has the bias of distance rel_extent, the
    // same three sums every time: computed once here with the same expression (the result is unchanged bit for bit),
    // so a far key costs 3 reductions instead of 6
    const bool far_fast = (A.pad3 & 1) != 0;
    float rbf0 = 0.0f, rbf1 = 0.0f, rbf2 = 0.0f;
    if (far_fast) {
        const float rpf = (lane < 16) ? float(rel_proj_t[(size_t)A.rel_extent * 16 + lane]) : 0.0f;
        rbf0 = simd_sum((lane < 16) ? (sh_r[0][lane] * rpf) : 0.0f);
        rbf1 = simd_sum((lane < 16) ? (sh_r[1][lane] * rpf) : 0.0f);
        rbf2 = simd_sum((lane < 16) ? (sh_r[2][lane] * rpf) : 0.0f);
    }
    for (int vk = p_start + int(sg); vk < p_end; vk += 4) {
        const int k = !sparse ? k_lo + vk : (vk < picked ? row_sel[vk >> 4] * 16 + (vk & 15) : far + vk - picked);
        const int kidx = A.is_swa ? (k & 1023) : k;
        const size_t kv_off = ((slot_kv_base + kidx) * INK_NKV + kh) * INK_HD;
        const float4 kv = INK_KV_LD4(k_cache, k_sc, kv_off, lane);
        const float4 vv = INK_KV_LD4(v_cache, v_sc, kv_off, lane);
        const int dist = min(qpos - k, A.rel_extent);
        const bool is_far = far_fast && dist == A.rel_extent;
        const float rp = (!is_far && lane < 16) ? float(rel_proj_t[(size_t)dist * 16 + lane]) : 0.0f;

        {
            const float sc = simd_sum(dot(q0, kv)) + (is_far ? rbf0 : simd_sum((lane < 16) ? (sh_r[0][lane] * rp) : 0.0f));
            const float mn = max(m0, sc);
            const float corr = exp(m0 - mn);
            const float p = exp(sc - mn);
            l0 = l0 * corr + p; m0 = mn; o0 = o0 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q1, kv)) + (is_far ? rbf1 : simd_sum((lane < 16) ? (sh_r[1][lane] * rp) : 0.0f));
            const float mn = max(m1, sc);
            const float corr = exp(m1 - mn);
            const float p = exp(sc - mn);
            l1 = l1 * corr + p; m1 = mn; o1 = o1 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q2, kv)) + (is_far ? rbf2 : simd_sum((lane < 16) ? (sh_r[2][lane] * rp) : 0.0f));
            const float mn = max(m2, sc);
            const float corr = exp(m2 - mn);
            const float p = exp(sc - mn);
            l2 = l2 * corr + p; m2 = mn; o2 = o2 * corr + p * vv;
        }
    }

    if (lane == 0) {
        sh_m[0][sg] = m0; sh_l[0][sg] = l0;
        sh_m[1][sg] = m1; sh_l[1][sg] = l1;
        sh_m[2][sg] = m2; sh_l[2][sg] = l2;
    }
    *((threadgroup float4*)(sh_o[0] + sg * INK_HD + lane * 4)) = o0;
    *((threadgroup float4*)(sh_o[1] + sg * INK_HD + lane * 4)) = o1;
    *((threadgroup float4*)(sh_o[2] + sg * INK_HD + lane * 4)) = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3 of the 4 SGs each reduce 1 Q head in parallel!
    if (sg < 3) {
        const int qi = int(sg);
        const int h = h0 + qi;
        const float gm = max(max(sh_m[qi][0], sh_m[qi][1]), max(sh_m[qi][2], sh_m[qi][3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        if (gm > -1e29f) {
            for (int s = 0; s < 4; ++s) {
                const float w = (sh_m[qi][s] > -1e29f) ? exp(sh_m[qi][s] - gm) : 0.0f;
                gl += sh_l[qi][s] * w;
                go += (*((threadgroup float4*)(sh_o[qi] + s * INK_HD + lane * 4))) * w;
            }
        }
        const size_t pidx = ((size_t)m * INK_NH + h) * S_PARTS + sp;
        ((device float4*)(part_o + pidx * INK_HD))[lane] = go;
        if (lane == 0) {
            part_ml[pidx * 2 + 0] = gm;
            part_ml[pidx * 2 + 1] = gl;
        }
    }
}

// Merge S_PARTS=8 splits + exact deferred attention sink + sigmoid(gate)
// grid (M, 24, 1), 128 threads
kernel void ink_relpos_gqa_splitk_reduce(
    device const float* part_o    [[buffer(0)]],  // [M, 24, 8, 128]
    device const float* part_ml   [[buffer(1)]],  // [M, 24, 8, 2]
    device const float* sinks_buf [[buffer(2)]],  // [M, 24]
    device const float* gate_buf  [[buffer(3)]],  // [M, 24, 128]
    device float* attn_out        [[buffer(4)]],  // [M, 24, 128]
    constant int& n_parts         [[buffer(5)]],  // 0ics: slices of the split kernel, 0 = 8
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int S_PARTS = n_parts > 0 ? n_parts : 8;
    const int m = int(tgp.x), h = int(tgp.y);
    const size_t base = ((size_t)m * INK_NH + h) * S_PARTS;

    float gm = sinks_buf[(size_t)m * INK_NH + h];
    for (int sp = 0; sp < S_PARTS; ++sp) {
        const float pm = part_ml[(base + sp) * 2 + 0];
        gm = max(gm, pm);
    }
    float gl = exp(sinks_buf[(size_t)m * INK_NH + h] - gm);
    float acc = 0.0f;
    for (int sp = 0; sp < S_PARTS; ++sp) {
        const float pm = part_ml[(base + sp) * 2 + 0];
        const float pl = part_ml[(base + sp) * 2 + 1];
        if (pl > 0.0f && pm > -1e29f) {
            const float w = exp(pm - gm);
            gl += pl * w;
            acc = fma(part_o[(base + sp) * INK_HD + tid], w, acc);
        }
    }
    const size_t out_off = ((size_t)m * INK_NH + h) * INK_HD + tid;
    const float g = gate_buf[out_off];
    attn_out[out_off] = (acc / gl) * (1.0f / (1.0f + exp(-g)));
}

// ============================================================================
// 0ics INK_METAL_SPARSE: the global layers read a fixed number of keys at any context (training-free, as Quest).
// Per block of 16 keys and KV head: c = (max + min) / 2, r = (max - min) / 2 per dimension, so that
// q.k <= q.c + |q|.r for every key of the block. Each (row, KV head) reads the sel_k blocks with the highest bound
// (each of the 3 query heads against its own best block, block 0 always) and the keys from `far` to the query.
// Measured in oMLX on Inkling 2 Small (omlx/patches/inkling2/attn_sparse.py, 28/11): 8,192 keys, NLL -0.001 at 128K,
// +0.007 at 512K on real code.
// ============================================================================
struct InkBoundsArgs {
    int slot;
    int blk0;
    int kv_stride;
    int nblk_stride;
};

// grid (blocks, 8 KV heads), 128 threads: one dimension each
kernel void ink_kv_block_bounds(
    device const ink_kv_t* k_cache [[buffer(0)]],  // [max_slots, kv_stride, 8, 128]
    device half* bnd_c         [[buffer(1)]],  // [max_slots, nblk_stride, 8, 128]
    device half* bnd_r         [[buffer(2)]],
    constant InkBoundsArgs& A  [[buffer(3)]],
    INK_KV_SC_ARGS
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int b = A.blk0 + int(tgp.x), kh = int(tgp.y);
    const size_t base = (size_t)A.slot * A.kv_stride + (size_t)b * 16;
    float lo = INFINITY, hi = -INFINITY;
    for (int j = 0; j < 16; ++j) {
        const float v = INK_KV_AT(k_cache, k_sc, ((base + j) * INK_NKV + kh) * INK_HD + tid);
        lo = min(lo, v);
        hi = max(hi, v);
    }
    const size_t o = (((size_t)A.slot * A.nblk_stride + b) * INK_NKV + kh) * INK_HD + tid;
    bnd_c[o] = half((hi + lo) * 0.5f);
    bnd_r[o] = half((hi - lo) * 0.5f);
}

// 0ics INK_METAL_SPARSE_Q8=1: the same bounds in 8 bits, half the bytes the selection reads. c = round(c / sc) in int8
// (sc = max|c| / 127 over the head's 128 dims), and r grows by the rounding error of c before it is rounded UP in
// uint8 (sr = max r / 254 with a margin): [c' - r', c' + r'] holds [c - r, c + r], so the bound stays an upper bound.
kernel void ink_kv_block_bounds8(
    device const ink_kv_t* k_cache [[buffer(0)]],  // [max_slots, kv_stride, 8, 128]
    device char* bnd_c         [[buffer(1)]],  // [max_slots, nblk_stride, 8, 128]
    device uchar* bnd_r        [[buffer(2)]],
    constant InkBoundsArgs& A  [[buffer(3)]],
    device float2* bnd_s       [[buffer(4)]],  // [max_slots, nblk_stride, 8]
    INK_KV_SC_ARGS
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int b = A.blk0 + int(tgp.x), kh = int(tgp.y);
    const uint sg = tid / 32, lane = tid % 32;
    const size_t base = (size_t)A.slot * A.kv_stride + (size_t)b * 16;
    float lo = INFINITY, hi = -INFINITY;
    for (int j = 0; j < 16; ++j) {
        const float v = INK_KV_AT(k_cache, k_sc, ((base + j) * INK_NKV + kh) * INK_HD + tid);
        lo = min(lo, v);
        hi = max(hi, v);
    }
    const float c = (hi + lo) * 0.5f, r = (hi - lo) * 0.5f;
    float mc = simd_max(abs(c));
    if (lane == 0) sh[sg] = mc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mc = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = max(mc, 1e-20f) / 127.0f;
    const float cq = clamp(rint(c / sc), -127.0f, 127.0f);
    const float rr = r + abs(c - cq * sc);
    float mr = simd_max(rr);
    if (lane == 0) sh[sg] = mr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mr = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    const float sr = max(mr, 1e-20f) * (1.0f / 254.0f);
    const float rq = min(255.0f, ceil(rr / sr));
    const size_t hb = ((size_t)A.slot * A.nblk_stride + b) * INK_NKV + kh;
    bnd_c[hb * INK_HD + tid] = char(int(cq));
    bnd_r[hb * INK_HD + tid] = uchar(int(rq));
    if (tid == 0) bnd_s[hb] = float2(sc, sr);
}

struct InkSparseArgs {
    int sel_k;
    int tail;
    int nblk_stride;
    int raw_stride;
};

// a float as an unsigned key in the same order
inline uint ink_ord(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// a candidate position to its block: the first T * 16 are the blocks of the chosen superblocks (ascending), the rest
// the blocks past the last complete superblock
inline int ink_hier_blk(device const int* cand_row, int T, int nsbc, int p) {
    return p < T * 16 ? cand_row[p >> 4] * 16 + (p & 15) : nsbc * 16 + (p - T * 16);
}

// the inverse of ink_ord
inline float ink_unord(uint o) {
    return as_type<float>((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}

// exclusive prefix sum over the 1024 threads of a threadgroup; returns the total in *total
inline uint ink_tg_scan(uint x, threadgroup uint* sh, uint tid, thread uint* total) {
    const uint sg = tid / 32, lane = tid % 32;
    const uint pre = simd_prefix_exclusive_sum(x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 31) sh[sg] = pre + x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint s = sh[lane];
        const uint p = simd_prefix_exclusive_sum(s);
        sh[lane] = p;
        if (lane == 31) sh[32] = p + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *total = sh[32];
    return sh[sg] + pre;
}

inline uint ink_tg_sum_u(uint x, threadgroup uint* sh, uint tid) {
    uint t;
    (void)ink_tg_scan(x, sh, tid, &t);
    return t;
}

// grid (M, 8 KV heads), 1024 threads. Rows whose cache has no more than sel_k blocks before the tail read densely
// (ink_relpos_gqa_splitk checks the same condition) and are skipped here.
// Q8 (0ics INK_METAL_SPARSE_Q8=1, ink_kv_block_bounds8): c in int8 and r in uint8, a float2 of scales per block and head.
template <bool Q8, bool REG, bool SPLIT = false, bool HIER = false>
static inline void sparse_select_body(
    device const float* q_buf, device const uchar* bnd_c, device const uchar* bnd_r, device const float2* bnd_s,
    device const int* slot_ids, device const int* pos_buf, device float* raw, device float* vote, device int* sel,
    constant InkSparseArgs& A, uint2 tgp, uint tid, threadgroup float* sh_max, threadgroup uint* sh_u,
    device uint* mx = nullptr, device const int* cand = nullptr, int tcap = 0) {
    const int m = int(tgp.x), kh = int(tgp.y);
    const uint sg = tid / 32, lane = tid % 32;
    const int qpos = pos_buf[m];
    const int nbf = (qpos + 1 - A.tail) / 16;
    if (nbf <= A.sel_k) return;
    // HIER: the votes are over candidate positions (ink_sparse_raw8_c): the blocks of the T chosen superblocks, then
    // the blocks past the last complete superblock
    const int nsbc = nbf / 16;
    const int Tsb = HIER ? min(nsbc, tcap) : 0;
    const int nsel = HIER ? (Tsb * 16 + (nbf - nsbc * 16)) : nbf;
    device const int* cand_row = HIER ? (cand + ((size_t)m * INK_NKV + kh) * (size_t)tcap) : nullptr;
    const int slot = slot_ids[m];
    const int h0 = kh * 3;
    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane];
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane];
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane];
    const float4 a0 = abs(q0), a1 = abs(q1), a2 = abs(q2);
    device float* raw_row = raw + ((size_t)m * INK_NKV + kh) * 3 * (size_t)A.raw_stride;
    device float* vote_row = vote + ((size_t)m * INK_NKV + kh) * (size_t)A.raw_stride;

    // 1. the three heads' bounds of every block, a simdgroup per block (SPLIT: ink_sparse_raw did it, the maxima in mx)
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY;
    const size_t bbase = ((size_t)slot * A.nblk_stride) * INK_NKV + kh;
    for (int b = int(sg); !SPLIT && b < nbf; b += 32) {
        const size_t hb = bbase + (size_t)b * INK_NKV, o = hb * INK_HD;
        float4 c4, r4;
        if (Q8) {
            const float2 sc = bnd_s[hb];
            c4 = float4(((device const char4*)(bnd_c + o))[lane]) * sc.x;
            r4 = float4(((device const uchar4*)(bnd_r + o))[lane]) * sc.y;
        } else {
            c4 = float4(((device const half4*)(bnd_c + 2 * o))[lane]);
            r4 = float4(((device const half4*)(bnd_r + 2 * o))[lane]);
        }
        const float s0 = simd_sum(dot(q0, c4) + dot(a0, r4));
        const float s1 = simd_sum(dot(q1, c4) + dot(a1, r4));
        const float s2 = simd_sum(dot(q2, c4) + dot(a2, r4));
        if (lane == 0) {
            raw_row[b] = s0;
            raw_row[A.raw_stride + b] = s1;
            raw_row[2 * A.raw_stride + b] = s2;
        }
        mx0 = max(mx0, s0); mx1 = max(mx1, s1); mx2 = max(mx2, s2);
    }
    if (lane == 0) { sh_max[0 * 32 + sg] = mx0; sh_max[1 * 32 + sg] = mx1; sh_max[2 * 32 + sg] = mx2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float M0 = -INFINITY, M1 = -INFINITY, M2 = -INFINITY;
    for (int i = 0; i < 32; ++i) { M0 = max(M0, sh_max[0 * 32 + i]); M1 = max(M1, sh_max[1 * 32 + i]); M2 = max(M2, sh_max[2 * 32 + i]); }
    if (SPLIT) {
        device uint* mr = mx + ((size_t)m * INK_NKV + kh) * 3;
        M0 = ink_unord(mr[0]); M1 = ink_unord(mr[1]); M2 = ink_unord(mr[2]);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) { mr[0] = 0u; mr[1] = 0u; mr[2] = 0u; }   // for the next step (0: below every float's order)
    }

    // 2. a block is worth what it is to the head that wants it most; contiguous ranges per thread (order of output)
    const int per = (nsel + 1023) / 1024;
    const int r0 = min(nsel, int(tid) * per), r1 = min(nsel, r0 + per);
    const uint K = uint(A.sel_k);
    device int* sel_row = sel + ((size_t)m * INK_NKV + kh) * (size_t)A.sel_k;
    if (REG && per <= 32) {
        // 0ics (INK_METAL_TUNED=1): the votes of a thread stay in registers (up to 32: a 512k context) for steps 3 and 4,
        // the same threshold and the same blocks: 32 rounds of compares in registers instead of 32 reads of the votes
        uint v[32];
        for (int j = 0; j < 32; ++j) {
            const int b = r0 + j;
            uint u = 0u;   // below the order of every float: never counted, never taken
            if (b < r1) {
                const float x = max(max(raw_row[b] - M0, raw_row[A.raw_stride + b] - M1), raw_row[2 * A.raw_stride + b] - M2);
                u = ink_ord(b == 0 ? 1e30f : x);
            }
            v[j] = u;
        }
        uint T = 0u;
        for (int bit = 31; bit >= 0; --bit) {
            const uint cand = T | (1u << uint(bit));
            uint cnt = 0u;
            for (int j = 0; j < 32; ++j) cnt += (v[j] >= cand) ? 1u : 0u;
            if (ink_tg_sum_u(cnt, sh_u, tid) >= K) T = cand;
        }
        uint n_gt = 0u, n_eq = 0u;
        for (int j = 0; j < 32; ++j) { n_gt += (v[j] > T) ? 1u : 0u; n_eq += (v[j] == T) ? 1u : 0u; }
        uint gt_tot;
        (void)ink_tg_scan(n_gt, sh_u, tid, &gt_tot);
        uint eq_tot;
        const uint eq_pre = ink_tg_scan(n_eq, sh_u, tid, &eq_tot);
        const uint need = K - min(K, gt_tot);
        const uint eq_take = (eq_pre >= need) ? 0u : min(n_eq, need - eq_pre);
        uint out_tot;
        uint at = ink_tg_scan(n_gt + eq_take, sh_u, tid, &out_tot);
        uint eq_seen = 0u;
        for (int j = 0; j < 32 && at < K; ++j) {
            const uint u = v[j];
            if (u > T || (u == T && u != 0u && eq_seen < eq_take)) {
                if (u == T) ++eq_seen;
                sel_row[at++] = HIER ? ink_hier_blk(cand_row, Tsb, nsbc, r0 + j) : r0 + j;
            }
        }
        return;
    }
    for (int b = r0; b < r1; ++b) {
        const float v = max(max(raw_row[b] - M0, raw_row[A.raw_stride + b] - M1), raw_row[2 * A.raw_stride + b] - M2);
        vote_row[b] = (b == 0) ? 1e30f : v;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // 3. the sel_k-th largest vote, bit by bit
    uint T = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint cand = T | (1u << uint(bit));
        uint cnt = 0u;
        for (int b = r0; b < r1; ++b) cnt += (ink_ord(vote_row[b]) >= cand) ? 1u : 0u;
        if (ink_tg_sum_u(cnt, sh_u, tid) >= K) T = cand;
    }

    // 4. every vote above T, then the first votes equal to T up to sel_k, in block order
    uint n_gt = 0u, n_eq = 0u;
    for (int b = r0; b < r1; ++b) {
        const uint u = ink_ord(vote_row[b]);
        n_gt += (u > T) ? 1u : 0u;
        n_eq += (u == T) ? 1u : 0u;
    }
    uint gt_tot;
    (void)ink_tg_scan(n_gt, sh_u, tid, &gt_tot);
    uint eq_tot;
    const uint eq_pre = ink_tg_scan(n_eq, sh_u, tid, &eq_tot);
    const uint need = K - min(K, gt_tot);
    const uint eq_take = (eq_pre >= need) ? 0u : min(n_eq, need - eq_pre);
    uint out_tot;
    uint at = ink_tg_scan(n_gt + eq_take, sh_u, tid, &out_tot);
    uint eq_seen = 0u;
    for (int b = r0; b < r1 && at < K; ++b) {
        const uint u = ink_ord(vote_row[b]);
        if (u > T || (u == T && eq_seen < eq_take)) {
            if (u == T) ++eq_seen;
            sel_row[at++] = HIER ? ink_hier_blk(cand_row, Tsb, nsbc, b) : b;
        }
    }
}

kernel void ink_sparse_select(
    device const float* q_buf   [[buffer(0)]],  // [M, 24, 128]
    device const half* bnd_c    [[buffer(1)]],
    device const half* bnd_r    [[buffer(2)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],  // [32, 8, 3, raw_stride] the three heads' bounds
    device float* vote          [[buffer(6)]],  // [32, 8, raw_stride]
    device int* sel             [[buffer(7)]],  // [32, 8, sel_k]
    constant InkSparseArgs& A   [[buffer(8)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh_max[96];
    threadgroup uint sh_u[33];
    sparse_select_body<false, false>(q_buf, (device const uchar*)bnd_c, (device const uchar*)bnd_r, nullptr, slot_ids, pos_buf,
                              raw, vote, sel, A, tgp, tid, sh_max, sh_u);
}

kernel void ink_sparse_select8(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* bnd_c   [[buffer(1)]],  // int8 [max_slots, nblk_stride, 8, 128]
    device const uchar* bnd_r   [[buffer(2)]],  // uint8
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device float* vote          [[buffer(6)]],
    device int* sel             [[buffer(7)]],
    constant InkSparseArgs& A   [[buffer(8)]],
    device const float2* bnd_s  [[buffer(9)]],  // [max_slots, nblk_stride, 8] (scale of c, scale of r)
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh_max[96];
    threadgroup uint sh_u[33];
    sparse_select_body<true, false>(q_buf, bnd_c, bnd_r, bnd_s, slot_ids, pos_buf, raw, vote, sel, A, tgp, tid, sh_max, sh_u);
}

// 0ics (INK_METAL_TUNED=1): the two selections with the votes in registers
kernel void ink_sparse_select_r(
    device const float* q_buf   [[buffer(0)]],
    device const half* bnd_c    [[buffer(1)]],
    device const half* bnd_r    [[buffer(2)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device float* vote          [[buffer(6)]],
    device int* sel             [[buffer(7)]],
    constant InkSparseArgs& A   [[buffer(8)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh_max[96];
    threadgroup uint sh_u[33];
    sparse_select_body<false, true>(q_buf, (device const uchar*)bnd_c, (device const uchar*)bnd_r, nullptr, slot_ids, pos_buf,
                                    raw, vote, sel, A, tgp, tid, sh_max, sh_u);
}

kernel void ink_sparse_select8_r(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* bnd_c   [[buffer(1)]],
    device const uchar* bnd_r   [[buffer(2)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device float* vote          [[buffer(6)]],
    device int* sel             [[buffer(7)]],
    constant InkSparseArgs& A   [[buffer(8)]],
    device const float2* bnd_s  [[buffer(9)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh_max[96];
    threadgroup uint sh_u[33];
    sparse_select_body<true, true>(q_buf, bnd_c, bnd_r, bnd_s, slot_ids, pos_buf, raw, vote, sel, A, tgp, tid, sh_max, sh_u);
}

// 0ics (INK_METAL_TUNED=1): step 1 of the selection over the whole GPU. grid (blocks / 256, 8 KV heads, M), 256 threads:
// the three heads' bounds of 256 blocks (a simdgroup per block, as in the selection), and their maxima into mx with an
// atomic max on the float's order (ink_sparse_select_s reads them, then puts 0 back).
template <bool Q8>
static inline void sparse_raw_body(
    device const float* q_buf, device const uchar* bnd_c, device const uchar* bnd_r, device const float2* bnd_s,
    device const int* slot_ids, device const int* pos_buf, device float* raw, device atomic_uint* mx,
    constant InkSparseArgs& A, uint3 tgp, uint tid, threadgroup float* sh) {
    const int m = int(tgp.z), kh = int(tgp.y);
    const uint sg = tid / 32, lane = tid % 32;
    const int nbf = (pos_buf[m] + 1 - A.tail) / 16;
    if (nbf <= A.sel_k) return;
    const int b0 = int(tgp.x) * 256;
    if (b0 >= nbf) return;
    const int b1 = min(nbf, b0 + 256);
    const int slot = slot_ids[m];
    const int h0 = kh * 3;
    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane];
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane];
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane];
    const float4 a0 = abs(q0), a1 = abs(q1), a2 = abs(q2);
    device float* raw_row = raw + ((size_t)m * INK_NKV + kh) * 3 * (size_t)A.raw_stride;
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY;
    const size_t bbase = ((size_t)slot * A.nblk_stride) * INK_NKV + kh;
    for (int b = b0 + int(sg); b < b1; b += 8) {
        const size_t hb = bbase + (size_t)b * INK_NKV, o = hb * INK_HD;
        float4 c4, r4;
        if (Q8) {
            const float2 sc = bnd_s[hb];
            c4 = float4(((device const char4*)(bnd_c + o))[lane]) * sc.x;
            r4 = float4(((device const uchar4*)(bnd_r + o))[lane]) * sc.y;
        } else {
            c4 = float4(((device const half4*)(bnd_c + 2 * o))[lane]);
            r4 = float4(((device const half4*)(bnd_r + 2 * o))[lane]);
        }
        const float s0 = simd_sum(dot(q0, c4) + dot(a0, r4));
        const float s1 = simd_sum(dot(q1, c4) + dot(a1, r4));
        const float s2 = simd_sum(dot(q2, c4) + dot(a2, r4));
        if (lane == 0) {
            raw_row[b] = s0;
            raw_row[A.raw_stride + b] = s1;
            raw_row[2 * A.raw_stride + b] = s2;
        }
        mx0 = max(mx0, s0); mx1 = max(mx1, s1); mx2 = max(mx2, s2);
    }
    if (lane == 0) { sh[sg] = mx0; sh[8 + sg] = mx1; sh[16 + sg] = mx2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3) {
        float v = -INFINITY;
        for (int i = 0; i < 8; ++i) v = max(v, sh[tid * 8 + i]);
        atomic_fetch_max_explicit(&mx[((size_t)m * INK_NKV + kh) * 3 + tid], ink_ord(v), memory_order_relaxed);
    }
}

kernel void ink_sparse_raw(
    device const float* q_buf   [[buffer(0)]],
    device const half* bnd_c    [[buffer(1)]],
    device const half* bnd_r    [[buffer(2)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device atomic_uint* mx      [[buffer(6)]],  // [32, 8, 3]
    constant InkSparseArgs& A   [[buffer(7)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh[24];
    sparse_raw_body<false>(q_buf, (device const uchar*)bnd_c, (device const uchar*)bnd_r, nullptr, slot_ids, pos_buf, raw, mx,
                           A, tgp, tid, sh);
}

kernel void ink_sparse_raw8(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* bnd_c   [[buffer(1)]],
    device const uchar* bnd_r   [[buffer(2)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device atomic_uint* mx      [[buffer(6)]],
    constant InkSparseArgs& A   [[buffer(7)]],
    device const float2* bnd_s  [[buffer(8)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh[24];
    sparse_raw_body<true>(q_buf, bnd_c, bnd_r, bnd_s, slot_ids, pos_buf, raw, mx, A, tgp, tid, sh);
}

// steps 2-4 after ink_sparse_raw*: the votes from raw and the maxima in mx (no bounds read here)
kernel void ink_sparse_select_s(
    device const float* q_buf   [[buffer(0)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device float* vote          [[buffer(6)]],
    device int* sel             [[buffer(7)]],
    constant InkSparseArgs& A   [[buffer(8)]],
    device uint* mx             [[buffer(10)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh_max[96];
    threadgroup uint sh_u[33];
    sparse_select_body<false, true, true>(q_buf, nullptr, nullptr, nullptr, slot_ids, pos_buf, raw, vote, sel, A, tgp, tid,
                                          sh_max, sh_u, mx);
}

// 0ics INK_METAL_SPARSE_HIER=R (tuned, 8-bit bounds): a two-level selection. Superblocks of 16 blocks (256 keys) keep
// the union of their blocks' boxes (ink_sb_bounds8: an upper bound of every block bound inside), the selection keeps
// the R * sel_k / 16 superblocks of highest vote (ink_sparse_sb_select), reads the block bounds of those only
// (ink_sparse_raw8_c) and takes the sel_k blocks among them (ink_sparse_select_c).
struct InkHierArgs {
    int sel_k;
    int tail;
    int nblk_stride;
    int nsb_stride;
    int tcap;        // R * ceil(sel_k / 16): superblocks kept
    int raw_stride;
    int slot;        // ink_sb_bounds8 only
    int sb0;         // ink_sb_bounds8 only: the first superblock
};

// grid (superblocks, 8 KV heads), 128 threads: the box of the 16 blocks of a superblock, in the 8-bit form of
// ink_kv_block_bounds8 (c rounded, r grown by c's error and rounded up)
kernel void ink_sb_bounds8(
    device const char* bnd_c   [[buffer(0)]],
    device const uchar* bnd_r  [[buffer(1)]],
    device const float2* bnd_s [[buffer(2)]],
    device char* sb_c          [[buffer(3)]],
    device uchar* sb_r         [[buffer(4)]],
    device float2* sb_s        [[buffer(5)]],
    constant InkHierArgs& H    [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int sb = H.sb0 + int(tgp.x), kh = int(tgp.y);
    const uint sg = tid / 32, lane = tid % 32;
    float lo = INFINITY, hi = -INFINITY;
    for (int j = 0; j < 16; ++j) {
        const size_t hb = ((size_t)H.slot * H.nblk_stride + (size_t)sb * 16 + j) * INK_NKV + kh;
        const float2 sc = bnd_s[hb];
        const float c = float(bnd_c[hb * INK_HD + tid]) * sc.x, r = float(bnd_r[hb * INK_HD + tid]) * sc.y;
        lo = min(lo, c - r);
        hi = max(hi, c + r);
    }
    const float c = (hi + lo) * 0.5f, r = (hi - lo) * 0.5f;
    float mc = simd_max(abs(c));
    if (lane == 0) sh[sg] = mc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mc = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scc = max(mc, 1e-20f) / 127.0f;
    const float cq = clamp(rint(c / scc), -127.0f, 127.0f);
    const float rr = r + abs(c - cq * scc);
    float mr = simd_max(rr);
    if (lane == 0) sh[sg] = mr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mr = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    const float scr = max(mr, 1e-20f) * (1.0f / 254.0f);
    const float rq = min(255.0f, ceil(rr / scr));
    const size_t ho = ((size_t)H.slot * H.nsb_stride + sb) * INK_NKV + kh;
    sb_c[ho * INK_HD + tid] = char(int(cq));
    sb_r[ho * INK_HD + tid] = uchar(int(rq));
    if (tid == 0) sb_s[ho] = float2(scc, scr);
}

// grid (M, 8 KV heads), 1024 threads: the votes of the complete superblocks (as the blocks' votes: the bound of the
// head that wants it most, against that head's maximum; superblock 0 always), the T of highest vote, ascending
kernel void ink_sparse_sb_select(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* sb_c    [[buffer(1)]],
    device const uchar* sb_r    [[buffer(2)]],
    device const float2* sb_s   [[buffer(3)]],
    device const int* slot_ids  [[buffer(4)]],
    device const int* pos_buf   [[buffer(5)]],
    device float* sbraw         [[buffer(6)]],  // [32, 8, 3, nsb_stride]
    device int* cand            [[buffer(7)]],  // [32, 8, tcap]
    constant InkHierArgs& H     [[buffer(8)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh_max[96];
    threadgroup uint sh_u[33];
    const int m = int(tgp.x), kh = int(tgp.y);
    const uint sg = tid / 32, lane = tid % 32;
    const int nbf = (pos_buf[m] + 1 - H.tail) / 16;
    if (nbf <= H.sel_k) return;
    const int nsbc = nbf / 16;
    const int T = min(nsbc, H.tcap);
    device int* cand_row = cand + ((size_t)m * INK_NKV + kh) * (size_t)H.tcap;
    if (T == nsbc) {   // every superblock is a candidate
        for (int i = int(tid); i < nsbc; i += 1024) cand_row[i] = i;
        return;
    }
    const int slot = slot_ids[m];
    const int h0 = kh * 3;
    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane];
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane];
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane];
    const float4 a0 = abs(q0), a1 = abs(q1), a2 = abs(q2);
    device float* raw_row = sbraw + ((size_t)m * INK_NKV + kh) * 3 * (size_t)H.nsb_stride;
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY;
    const size_t bbase = ((size_t)slot * H.nsb_stride) * INK_NKV + kh;
    for (int b = int(sg); b < nsbc; b += 32) {
        const size_t hb = bbase + (size_t)b * INK_NKV, o = hb * INK_HD;
        const float2 sc = sb_s[hb];
        const float4 c4 = float4(((device const char4*)(sb_c + o))[lane]) * sc.x;
        const float4 r4 = float4(((device const uchar4*)(sb_r + o))[lane]) * sc.y;
        const float s0 = simd_sum(dot(q0, c4) + dot(a0, r4));
        const float s1 = simd_sum(dot(q1, c4) + dot(a1, r4));
        const float s2 = simd_sum(dot(q2, c4) + dot(a2, r4));
        if (lane == 0) {
            raw_row[b] = s0;
            raw_row[H.nsb_stride + b] = s1;
            raw_row[2 * H.nsb_stride + b] = s2;
        }
        mx0 = max(mx0, s0); mx1 = max(mx1, s1); mx2 = max(mx2, s2);
    }
    if (lane == 0) { sh_max[sg] = mx0; sh_max[32 + sg] = mx1; sh_max[64 + sg] = mx2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float M0 = -INFINITY, M1 = -INFINITY, M2 = -INFINITY;
    for (int i = 0; i < 32; ++i) { M0 = max(M0, sh_max[i]); M1 = max(M1, sh_max[32 + i]); M2 = max(M2, sh_max[64 + i]); }
    const int per = (nsbc + 1023) / 1024;   // <= 4 up to 1M keys
    const int r0 = min(nsbc, int(tid) * per), r1 = min(nsbc, r0 + per);
    uint v[4];
    for (int jj = 0; jj < 4; ++jj) {
        const int b = r0 + jj;
        uint u = 0u;
        if (b < r1) {
            const float x = max(max(raw_row[b] - M0, raw_row[H.nsb_stride + b] - M1), raw_row[2 * H.nsb_stride + b] - M2);
            u = ink_ord(b == 0 ? 1e30f : x);
        }
        v[jj] = u;
    }
    const uint K = uint(T);
    uint Tt = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint candv = Tt | (1u << uint(bit));
        uint cnt = 0u;
        for (int jj = 0; jj < 4; ++jj) cnt += (v[jj] >= candv) ? 1u : 0u;
        if (ink_tg_sum_u(cnt, sh_u, tid) >= K) Tt = candv;
    }
    uint n_gt = 0u, n_eq = 0u;
    for (int jj = 0; jj < 4; ++jj) { n_gt += (v[jj] > Tt) ? 1u : 0u; n_eq += (v[jj] == Tt) ? 1u : 0u; }
    uint gt_tot;
    (void)ink_tg_scan(n_gt, sh_u, tid, &gt_tot);
    uint eq_tot;
    const uint eq_pre = ink_tg_scan(n_eq, sh_u, tid, &eq_tot);
    const uint need = K - min(K, gt_tot);
    const uint eq_take = (eq_pre >= need) ? 0u : min(n_eq, need - eq_pre);
    uint out_tot;
    uint at = ink_tg_scan(n_gt + eq_take, sh_u, tid, &out_tot);
    uint eq_seen = 0u;
    for (int jj = 0; jj < 4 && at < K; ++jj) {
        const uint u = v[jj];
        if (u > Tt || (u == Tt && u != 0u && eq_seen < eq_take)) {
            if (u == Tt) ++eq_seen;
            cand_row[at++] = r0 + jj;
        }
    }
}

// grid (candidate positions / 256, 8 KV heads, M), 256 threads: ink_sparse_raw8 over the candidate positions
kernel void ink_sparse_raw8_c(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* bnd_c   [[buffer(1)]],
    device const uchar* bnd_r   [[buffer(2)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device atomic_uint* mx      [[buffer(6)]],
    constant InkSparseArgs& A   [[buffer(7)]],
    device const float2* bnd_s  [[buffer(8)]],
    device const int* cand      [[buffer(9)]],
    constant int& tcap          [[buffer(10)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh[24];
    const int m = int(tgp.z), kh = int(tgp.y);
    const uint sg = tid / 32, lane = tid % 32;
    const int nbf = (pos_buf[m] + 1 - A.tail) / 16;
    if (nbf <= A.sel_k) return;
    const int nsbc = nbf / 16;
    const int T = min(nsbc, tcap);
    const int L = T * 16 + (nbf - nsbc * 16);
    const int j0 = int(tgp.x) * 256;
    if (j0 >= L) return;
    const int j1 = min(L, j0 + 256);
    device const int* cand_row = cand + ((size_t)m * INK_NKV + kh) * (size_t)tcap;
    const int slot = slot_ids[m];
    const int h0 = kh * 3;
    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane];
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane];
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane];
    const float4 a0 = abs(q0), a1 = abs(q1), a2 = abs(q2);
    device float* raw_row = raw + ((size_t)m * INK_NKV + kh) * 3 * (size_t)A.raw_stride;
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY;
    const size_t bbase = ((size_t)slot * A.nblk_stride) * INK_NKV + kh;
    for (int jp = j0 + int(sg); jp < j1; jp += 8) {
        const int b = ink_hier_blk(cand_row, T, nsbc, jp);
        const size_t hb = bbase + (size_t)b * INK_NKV, o = hb * INK_HD;
        const float2 sc = bnd_s[hb];
        const float4 c4 = float4(((device const char4*)(bnd_c + o))[lane]) * sc.x;
        const float4 r4 = float4(((device const uchar4*)(bnd_r + o))[lane]) * sc.y;
        const float s0 = simd_sum(dot(q0, c4) + dot(a0, r4));
        const float s1 = simd_sum(dot(q1, c4) + dot(a1, r4));
        const float s2 = simd_sum(dot(q2, c4) + dot(a2, r4));
        if (lane == 0) {
            raw_row[jp] = s0;
            raw_row[A.raw_stride + jp] = s1;
            raw_row[2 * A.raw_stride + jp] = s2;
        }
        mx0 = max(mx0, s0); mx1 = max(mx1, s1); mx2 = max(mx2, s2);
    }
    if (lane == 0) { sh[sg] = mx0; sh[8 + sg] = mx1; sh[16 + sg] = mx2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3) {
        float vv = -INFINITY;
        for (int i = 0; i < 8; ++i) vv = max(vv, sh[tid * 8 + i]);
        atomic_fetch_max_explicit(&mx[((size_t)m * INK_NKV + kh) * 3 + tid], ink_ord(vv), memory_order_relaxed);
    }
}

// steps 2-4 over the candidate positions; the chosen positions written back as blocks, ascending
kernel void ink_sparse_select_c(
    device const float* q_buf   [[buffer(0)]],
    device const int* slot_ids  [[buffer(3)]],
    device const int* pos_buf   [[buffer(4)]],
    device float* raw           [[buffer(5)]],
    device float* vote          [[buffer(6)]],
    device int* sel             [[buffer(7)]],
    constant InkSparseArgs& A   [[buffer(8)]],
    device uint* mx             [[buffer(10)]],
    device const int* cand      [[buffer(11)]],
    constant int& tcap          [[buffer(12)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    threadgroup float sh_max[96];
    threadgroup uint sh_u[33];
    sparse_select_body<false, true, true, true>(q_buf, nullptr, nullptr, nullptr, slot_ids, pos_buf, raw, vote, sel, A, tgp,
                                                tid, sh_max, sh_u, mx, cand, tcap);
}

// ============================================================================
// 7. Exact F32 Top-8 / 128 Sigmoid Router (bias used for selection ONLY!)
//    r_logits [M, 128] F32, r_bias [128] F32 -> topk_idx [M, 8], topk_w [M, 8]
//    grid (M, 1, 1), 128 threads
// ============================================================================
kernel void ink_router_topk8(
    device const float* r_logits [[buffer(0)]],
    device const float* r_bias   [[buffer(1)]],
    device int* topk_idx         [[buffer(2)]],
    device float* topk_w         [[buffer(3)]],
    constant float& route_scale  [[buffer(4)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_prob[128];
    threadgroup float sh_score[128];

    const float p = 1.0f / (1.0f + exp(-r_logits[(size_t)m * 128 + tid]));
    const float sc = p + r_bias[tid];
    sh_prob[tid] = isfinite(p) ? p : 0.0f;
    sh_score[tid] = isfinite(sc) ? sc : -1e29f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int sel[8];
        float pw[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int bi = -1;
            float bs = -1e30f;
            for (int e = 0; e < 128; ++e) {
                const float s = sh_score[e];
                if (s > bs) {
                    bs = s;
                    bi = e;
                }
            }
            if (bi < 0) bi = k;
            sel[k] = bi;
            pw[k] = sh_prob[bi];
            sum += pw[k];
            sh_score[bi] = -1e30f;
        }
        const float inv = route_scale / (sum + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            topk_idx[(size_t)m * 8 + k] = sel[k];
            topk_w[(size_t)m * 8 + k] = pw[k] * inv;
        }
    }
}

// Fused M==1 Router Top-8 + MoE Plan — eliminates 48 ink_moe_plan dispatches & 48 barriers!
kernel void ink_router_topk8_plan_m1(
    device const float* r_logits [[buffer(0)]],
    device const float* r_bias   [[buffer(1)]],
    device int* topk_idx         [[buffer(2)]],
    device float* topk_w         [[buffer(3)]],
    device int* uexp             [[buffer(4)]],
    device int* uoff             [[buffer(5)]],
    device int* ucnt             [[buffer(6)]],
    device int* pair_list        [[buffer(7)]],
    device uint* meta            [[buffer(8)]],
    constant float& route_scale  [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_prob[128];
    threadgroup float sh_score[128];
    const float p = 1.0f / (1.0f + exp(-r_logits[tid]));
    const float sc = p + r_bias[tid];
    sh_prob[tid] = isfinite(p) ? p : 0.0f;
    sh_score[tid] = isfinite(sc) ? sc : -1e29f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int sel[8]; float pw[8]; float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int bi = -1; float bs = -1e30f;
            for (int e = 0; e < 128; ++e) if (sh_score[e] > bs) { bs = sh_score[e]; bi = e; }
            if (bi < 0) bi = k;
            sel[k] = bi; pw[k] = sh_prob[bi]; sum += pw[k]; sh_score[bi] = -1e30f;
        }
        const float inv = route_scale / (sum + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            topk_idx[k] = sel[k];
            topk_w[k] = pw[k] * inv;
            uexp[k] = sel[k];
            uoff[k] = k;
            ucnt[k] = 1;
            pair_list[k] = k;
        }
        meta[0] = 8u; meta[1] = 8u;
        meta[2] = 144u; meta[3] = 8u; meta[4] = 1u;   // 8-row/TG (mx8 gu, sk/gen)
        meta[5] = 72u;  meta[6] = 8u; meta[7] = 1u;   // 16-row/TG (sf4 gu, mx8 dn)
        meta[8] = 36u;  meta[9] = 8u; meta[10] = 1u;  // mm tiles / 32-pair/TG
        meta[11] = 36u; meta[12] = 8u; meta[13] = 1u; // 32-pair/TG (sf4 dn)
    }
}

// 0ics (INK_METAL_TUNED=1): ink_router_topk8 and ink_moe_plan in one threadgroup for M = 2..8 (one barrier group
// less a visit), 256 threads. Simdgroup m < M takes row m's top 8: a lane holds experts lane + 32 j, 8 rounds of
// simd_max (the lowest expert on a tie, as the serial scan of ink_router_topk8), no barrier; then thread e < 128 plans
// expert e over the M * 8 pairs as ink_moe_plan does (pairs in row order, tiles of 32).
kernel void ink_router_topk8_plan_m8(
    device const float* r_logits [[buffer(0)]],
    device const float* r_bias   [[buffer(1)]],
    device int* topk_idx         [[buffer(2)]],
    device float* topk_w         [[buffer(3)]],
    device int* uexp             [[buffer(4)]],
    device int* uoff             [[buffer(5)]],
    device int* ucnt             [[buffer(6)]],
    device int* pair_list        [[buffer(7)]],
    device uint* meta            [[buffer(8)]],
    constant float& route_scale  [[buffer(9)]],
    device uint2* tiles          [[buffer(10)]],
    constant int& M              [[buffer(11)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup int sh_sel[64];
    threadgroup int sg_u[4], sg_p[4], sg_t[4];
    if (int(sg) < M) {
        const int m = int(sg);
        float sc[4], pr[4];
        for (int j = 0; j < 4; ++j) {
            const int e = int(lane) + 32 * j;
            const float p = 1.0f / (1.0f + exp(-r_logits[(size_t)m * 128 + e]));
            const float s = p + r_bias[e];
            pr[j] = isfinite(p) ? p : 0.0f;
            sc[j] = isfinite(s) ? s : -1e29f;
        }
        int sel[8];
        float pw[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float bv = -1e30f;
            int bi = 1 << 30;
            for (int j = 0; j < 4; ++j)
                if (sc[j] > bv) { bv = sc[j]; bi = int(lane) + 32 * j; }
            const float mxv = simd_max(bv);
            int pick = simd_min((bv == mxv && bv > -1e30f) ? bi : (1 << 30));
            if (pick >= 128) pick = k;   // nothing above -1e30 left (the serial scan's bi < 0)
            const int pj = pick >> 5;
            const float mp = simd_shuffle(pr[pj], ushort(pick & 31));
            if (int(lane) == (pick & 31)) sc[pj] = -1e30f;
            sel[k] = pick;
            pw[k] = mp;
            sum += mp;
        }
        const float inv = route_scale / (sum + 1e-20f);
        if (lane < 8) {
            const int k = int(lane);
            topk_idx[(size_t)m * 8 + k] = sel[k];
            topk_w[(size_t)m * 8 + k] = pw[k] * inv;
            sh_sel[m * 8 + k] = sel[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int P = M * 8, e = int(tid);
    int c = 0;
    for (int i = 0; i < P; ++i) if (sh_sel[i] == e) ++c;
    const int has = c > 0 ? 1 : 0;
    const int nt = (c + 31) >> 5;
    const int ex_u = simd_prefix_exclusive_sum(has);
    const int ex_p = simd_prefix_exclusive_sum(c);
    const int ex_t = simd_prefix_exclusive_sum(nt);
    if (lane == 31 && sg < 4) { sg_u[sg] = ex_u + has; sg_p[sg] = ex_p + c; sg_t[sg] = ex_t + nt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e >= 128) return;   // the second half of the threadgroup only took rows 4..7 of the top 8
    int base_u = 0, base_p = 0, base_t = 0;
    for (uint w = 0; w < sg; ++w) { base_u += sg_u[w]; base_p += sg_p[w]; base_t += sg_t[w]; }
    const int pos_u = base_u + ex_u, pos_p = base_p + ex_p, pos_t = base_t + ex_t;
    if (has) {
        uexp[pos_u] = e; uoff[pos_u] = pos_p; ucnt[pos_u] = c;
        int k = 0;
        for (int i = 0; i < P; ++i) if (sh_sel[i] == e) pair_list[pos_p + k++] = i;
        for (int ti = 0; ti < nt; ++ti) {
            const int rem = min(32, c - ti * 32);
            tiles[pos_t + ti] = uint2((uint(e) << 16) | uint(rem), uint(pos_p + ti * 32));
        }
    }
    if (e == 127) {
        const uint n_uniq = uint(base_u + ex_u + has);
        const uint n_tiles = uint(base_t + ex_t + nt);
        meta[0] = n_uniq; meta[1] = uint(P);
        meta[2] = 144u; meta[3] = n_uniq; meta[4] = 1u;
        meta[5] = 72u;  meta[6] = n_uniq; meta[7] = 1u;
        meta[8] = 36u;  meta[9] = n_tiles; meta[10] = 1u;
        meta[11] = 36u; meta[12] = n_uniq; meta[13] = 1u;
    }
}

// ============================================================================
// 8. Output Softcap 30.0 * tanh(z / 30.0) + Deterministic First-Max GPU Argmax
// ============================================================================
kernel void ink_softcap_f32(
    device float* logits [[buffer(0)]],
    constant int& total  [[buffer(1)]],
    constant float& cap  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (int(gid) < total) {
        const float inv = 1.0f / cap;
        logits[gid] = cap * tanh(clamp(logits[gid] * inv, -15.0f, 15.0f));
    }
}

// Deterministic first-max argmax per row m in [0..M-1], V = 200058
// grid (M, 1, 1), 256 threads
kernel void ink_argmax_rows(
    device const float* logits [[buffer(0)]],
    device int* out_ids        [[buffer(1)]],
    constant int& V            [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[256];
    threadgroup int sh_i[256];
    device const float* row = logits + (size_t)m * V;
    float bv = -1e30f;
    int bi = 0;
    for (int i = int(tid); i < V; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    sh_v[tid] = bv;
    sh_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v1 = sh_v[tid + s];
            const int i1 = sh_i[tid + s];
            if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) {
                sh_v[tid] = v1;
                sh_i[tid] = i1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_ids[m] = sh_i[0];
}

// ============================================================================
// 9. Exact Multi-Branch Tree Verification Kernels (0.00000 KLD, M <= 32 nodes!)
//    - Non-destructive tree ShortConv (walks parent[m] 3 ancestor hops, saves raw x_in)
//    - Non-destructive tree KV store + 3-Q-per-KV Split-K Tree Flash-Decoding
//    - Concurrent O(1) GPU commit of winning accepted path[0..L-1] into KV & ShortConv!
// ============================================================================

// Tree 4-tap ShortConv for K/V (or general C): reads hist_pool[slot] + parent[m] ancestors in parallel!
// grid (M, ceil(C/256), 1), 256 threads
kernel void ink_sconv4_tree(
    device const float* x_in     [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* dyn_taps [[buffer(2)]],
    device const float* hist_pool [[buffer(3)]],
    device const int* parent_buf [[buffer(4)]],
    device float* raw_save       [[buffer(5)]],  // [32, C]
    device float* y_out          [[buffer(6)]],
    constant int& slot           [[buffer(7)]],
    constant int& C              [[buffer(8)]],
    constant int& has_dyn        [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= C) return;
    device const float* h = hist_pool + (size_t)slot * 3 * C;
    const int p1 = parent_buf[m];
    const int p2 = (p1 >= 0) ? parent_buf[p1] : -1;
    const int p3 = (p2 >= 0) ? parent_buf[p2] : -1;
    const float cur = x_in[(size_t)m * C + c];
    const float h2  = (p1 >= 0) ? x_in[(size_t)p1 * C + c] : h[2 * C + c];
    const float h1  = (p2 >= 0) ? x_in[(size_t)p2 * C + c] : ((p1 >= 0) ? h[2 * C + c] : h[1 * C + c]);
    const float h0  = (p3 >= 0) ? x_in[(size_t)p3 * C + c] : ((p2 >= 0) ? h[2 * C + c] : ((p1 >= 0) ? h[1 * C + c] : h[0 * C + c]));
    raw_save[(size_t)m * C + c] = cur;
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    if (has_dyn) {
        const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + (c >> 7)) * 4));
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
    }
    y_out[(size_t)m * C + c] = (cur + acc) * scale;
}

// Fused Tree attn_sconv + residual/block update (grid (M, 9, 1), 256 threads)
kernel void ink_sconv4_attn_res_tree(
    device const float* x_in     [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* hist_pool [[buffer(2)]],
    device const int* parent_buf [[buffer(3)]],
    device float* raw_save       [[buffer(4)]],
    device float* cur_buf        [[buffer(5)]],
    device float* block_dst      [[buffer(6)]],
    constant int& slot           [[buffer(7)]],
    constant int& save_block     [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    device const float* h = hist_pool + (size_t)slot * 3 * INK_D;
    const int p1 = parent_buf[m];
    const int p2 = (p1 >= 0) ? parent_buf[p1] : -1;
    const int p3 = (p2 >= 0) ? parent_buf[p2] : -1;
    const size_t idx = (size_t)m * INK_D + c;
    const float cur = x_in[idx];
    const float h2  = (p1 >= 0) ? x_in[(size_t)p1 * INK_D + c] : h[2 * INK_D + c];
    const float h1  = (p2 >= 0) ? x_in[(size_t)p2 * INK_D + c] : ((p1 >= 0) ? h[2 * INK_D + c] : h[1 * INK_D + c]);
    const float h0  = (p3 >= 0) ? x_in[(size_t)p3 * INK_D + c] : ((p2 >= 0) ? h[2 * INK_D + c] : ((p1 >= 0) ? h[1 * INK_D + c] : h[0 * INK_D + c]));
    raw_save[idx] = cur;
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.4472135954999579f;
    if (save_block) {
        block_dst[idx] = cur_buf[idx];
        cur_buf[idx] = y;
    } else {
        cur_buf[idx] += y;
    }
}

// Fused Tree mlp_sconv + residual add (reads b_moe_raw [M, 2304], grid (M, 9, 1), 256 threads)
kernel void ink_sconv4_mlp_add_tree(
    device const float* x_in     [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* hist_pool [[buffer(2)]],
    device const int* parent_buf [[buffer(3)]],
    device float* raw_save       [[buffer(4)]],
    device float* cur_buf        [[buffer(5)]],
    constant int& slot           [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    device const float* h = hist_pool + (size_t)slot * 3 * INK_D;
    const int p1 = parent_buf[m];
    const int p2 = (p1 >= 0) ? parent_buf[p1] : -1;
    const int p3 = (p2 >= 0) ? parent_buf[p2] : -1;
    const size_t idx = (size_t)m * INK_D + c;
    const float cur = x_in[idx];
    const float h2  = (p1 >= 0) ? x_in[(size_t)p1 * INK_D + c] : h[2 * INK_D + c];
    const float h1  = (p2 >= 0) ? x_in[(size_t)p2 * INK_D + c] : ((p1 >= 0) ? h[2 * INK_D + c] : h[1 * INK_D + c]);
    const float h0  = (p3 >= 0) ? x_in[(size_t)p3 * INK_D + c] : ((p2 >= 0) ? h[2 * INK_D + c] : ((p1 >= 0) ? h[1 * INK_D + c] : h[0 * INK_D + c]));
    raw_save[idx] = cur;
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.4472135954999579f;
    cur_buf[idx] += y;
}

// Commit winning path[0..L-1] into ShortConv hist_pool[slot] (grid (ceil(C/256), 1, 1), 256 threads)
kernel void ink_sconv4_tree_commit(
    device const float* raw_save [[buffer(0)]],  // [32, C]
    device float* hist_pool      [[buffer(1)]],  // [max_slots, 3, C]
    device const int* path_ids   [[buffer(2)]],  // [L]
    constant int& slot           [[buffer(3)]],
    constant int& L              [[buffer(4)]],
    constant int& C              [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= C) return;
    device float* h = hist_pool + (size_t)slot * 3 * C;
    const float o1 = h[1 * C + c], o2 = h[2 * C + c];
    if (L >= 3) {
        h[0 * C + c] = raw_save[(size_t)path_ids[L - 3] * C + c];
        h[1 * C + c] = raw_save[(size_t)path_ids[L - 2] * C + c];
        h[2 * C + c] = raw_save[(size_t)path_ids[L - 1] * C + c];
    } else if (L == 2) {
        h[0 * C + c] = o2;
        h[1 * C + c] = raw_save[(size_t)path_ids[0] * C + c];
        h[2 * C + c] = raw_save[(size_t)path_ids[1] * C + c];
    } else {
        h[0 * C + c] = o1;
        h[1 * C + c] = o2;
        h[2 * C + c] = raw_save[(size_t)path_ids[0] * C + c];
    }
}

// Store tree K (L2 clip) + V (RMSNorm) into scratch tree_k/v [32, 8, 128] FP16 (grid (M, 8, 1), 128 threads)
kernel void ink_kv_store_tree_f16(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device half* tree_k      [[buffer(2)]],
    device half* tree_v      [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int m = int(tgp.x), kh = int(tgp.y);
    device const float* kp = k_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float kv = kp[tid];
    const float kss = ops_tg_sum(kv * kv, sh, tid, 128);
    const float kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));

    device const float* vp = v_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float vv = vp[tid];
    const float vss = ops_tg_sum(vv * vv, sh, tid, 128);
    const float vfac = rsqrt(vss / float(INK_HD) + INK_RMS_EPS);

    const size_t dst_off = ((size_t)m * INK_NKV + kh) * INK_HD + tid;
    tree_k[dst_off] = half(kv * kfac);
    tree_v[dst_off] = half(vv * vfac);
}

// Commit winning path[0..L-1] from tree_k/v into kv_k/v[slot, kpos(anchor_pos + i)] (grid (L, 8, 1), 128 threads)
kernel void ink_kv_tree_commit_f16(
    device const half* tree_k  [[buffer(0)]],
    device const half* tree_v  [[buffer(1)]],
    device ink_kv_t* k_cache       [[buffer(2)]],
    device ink_kv_t* v_cache       [[buffer(3)]],
    device const int* path_ids [[buffer(4)]],
    constant int& slot         [[buffer(5)]],
    constant int& anchor_pos   [[buffer(6)]],
    constant int& is_swa       [[buffer(7)]],
    constant int& kv_stride    [[buffer(8)]],
    INK_KV_SC_ARGS
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int i = int(tgp.x), kh = int(tgp.y);
    const int node = path_ids[i];
    const int pos = anchor_pos + i;
    const int kpos = is_swa ? (pos & 1023) : pos;
    const size_t src_off = ((size_t)node * INK_NKV + kh) * INK_HD + tid;
    const size_t dst_off = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
#ifdef INK_KV8
    threadgroup float sh[4];
    ink_kv_store8(k_cache, k_sc, dst_off, float(tree_k[src_off]), sh, tid);
    ink_kv_store8(v_cache, v_sc, dst_off, float(tree_v[src_off]), sh, tid);
#else
    k_cache[dst_off] = tree_k[src_off];
    v_cache[dst_off] = tree_v[src_off];
#endif
}

struct InkTreeAttnArgs {
    int M;
    int slot;
    int anchor_pos;
    int is_swa;
    int swa_win;
    int rel_extent;
    int kv_stride;
    int pad;
    float scale;
    int pad2;
};

// 3-Q-per-KV Split-K Tree Flash-Decoding (S_PARTS = 8): exact prefix [< anchor_pos] + masked tree ancestors!
// Reduced via existing ink_relpos_gqa_splitk_reduce! grid (M, 8, 8), 128 threads
kernel void ink_relpos_tree_gqa_splitk(
    device const float* q_buf     [[buffer(0)]],
    device const float* r_buf     [[buffer(1)]],
    device const half* rel_proj_t [[buffer(2)]],
    device const ink_kv_t* k_cache    [[buffer(3)]],
    device const ink_kv_t* v_cache    [[buffer(4)]],
    device const half* tree_k     [[buffer(5)]],
    device const half* tree_v     [[buffer(6)]],
    device const int* pos_buf     [[buffer(7)]],
    device const uint* anc_mask   [[buffer(8)]],
    device float* part_o          [[buffer(9)]],
    device float* part_ml         [[buffer(10)]],
    constant InkTreeAttnArgs& A   [[buffer(11)]],
    INK_KV_SC_ARGS
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    // 0ics: A.pad = key slices of the prefix (grid z), as ink_relpos_gqa_splitk; 0 = 8
    const int S_PARTS = A.pad > 0 ? A.pad : 8;
    threadgroup float sh_m[3][4];
    threadgroup float sh_l[3][4];
    threadgroup float sh_o[3][4 * INK_HD];
    threadgroup float sh_r[3][16];

    const int m = int(tgp.x), kh = int(tgp.y), sp = int(tgp.z);
    const int h0 = kh * 3;
    const int qpos = pos_buf[m];

    if (sg < 3 && lane < 16) {
        sh_r[sg][lane] = r_buf[((size_t)m * INK_NH + h0 + int(sg)) * INK_DREL + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane] * A.scale;
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane] * A.scale;
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane] * A.scale;

    const int k_lo = A.is_swa ? max(0, qpos - A.swa_win + 1) : 0;
    const int k_hi = A.anchor_pos;
    const int k_tot = max(0, k_hi - k_lo);
    const int chunk = (k_tot + S_PARTS - 1) / S_PARTS;
    const int p_start = k_lo + sp * chunk;
    const int p_end = min(k_hi, p_start + chunk);

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const size_t slot_kv_base = (size_t)A.slot * A.kv_stride;
    for (int k = p_start + int(sg); k < p_end; k += 4) {
        const int kidx = A.is_swa ? (k & 1023) : k;
        const size_t kv_off = ((slot_kv_base + kidx) * INK_NKV + kh) * INK_HD;
        const float4 kv = INK_KV_LD4(k_cache, k_sc, kv_off, lane);
        const float4 vv = INK_KV_LD4(v_cache, v_sc, kv_off, lane);
        const int dist = min(qpos - k, A.rel_extent);
        const float rp = (lane < 16) ? float(rel_proj_t[(size_t)dist * 16 + lane]) : 0.0f;
        {
            const float sc = simd_sum(dot(q0, kv)) + simd_sum((lane < 16) ? (sh_r[0][lane] * rp) : 0.0f);
            const float mn = max(m0, sc); const float corr = exp(m0 - mn); const float p = exp(sc - mn);
            l0 = l0 * corr + p; m0 = mn; o0 = o0 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q1, kv)) + simd_sum((lane < 16) ? (sh_r[1][lane] * rp) : 0.0f);
            const float mn = max(m1, sc); const float corr = exp(m1 - mn); const float p = exp(sc - mn);
            l1 = l1 * corr + p; m1 = mn; o1 = o1 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q2, kv)) + simd_sum((lane < 16) ? (sh_r[2][lane] * rp) : 0.0f);
            const float mn = max(m2, sc); const float corr = exp(m2 - mn); const float p = exp(sc - mn);
            l2 = l2 * corr + p; m2 = mn; o2 = o2 * corr + p * vv;
        }
    }

    // Split 0 also scores the <= 8 tree ancestor keys (exact path from root to node m!)
    if (sp == 0) {
        int anc[8];
        int n_anc = 0;
        uint bm = anc_mask[m];
        while (bm != 0u && n_anc < 8) {
            const int j = int(ctz(bm));
            anc[n_anc++] = j;
            bm &= (bm - 1u);
        }
        for (int ai = int(sg); ai < n_anc; ai += 4) {
            const int j = anc[ai];
            const size_t toff = ((size_t)j * INK_NKV + kh) * INK_HD;
            const float4 kv = float4(((device const half4*)(tree_k + toff))[lane]);
            const float4 vv = float4(((device const half4*)(tree_v + toff))[lane]);
            const int dist = min(qpos - pos_buf[j], A.rel_extent);
            const float rp = (lane < 16) ? float(rel_proj_t[(size_t)dist * 16 + lane]) : 0.0f;
            {
                const float sc = simd_sum(dot(q0, kv)) + simd_sum((lane < 16) ? (sh_r[0][lane] * rp) : 0.0f);
                const float mn = max(m0, sc); const float corr = exp(m0 - mn); const float p = exp(sc - mn);
                l0 = l0 * corr + p; m0 = mn; o0 = o0 * corr + p * vv;
            }
            {
                const float sc = simd_sum(dot(q1, kv)) + simd_sum((lane < 16) ? (sh_r[1][lane] * rp) : 0.0f);
                const float mn = max(m1, sc); const float corr = exp(m1 - mn); const float p = exp(sc - mn);
                l1 = l1 * corr + p; m1 = mn; o1 = o1 * corr + p * vv;
            }
            {
                const float sc = simd_sum(dot(q2, kv)) + simd_sum((lane < 16) ? (sh_r[2][lane] * rp) : 0.0f);
                const float mn = max(m2, sc); const float corr = exp(m2 - mn); const float p = exp(sc - mn);
                l2 = l2 * corr + p; m2 = mn; o2 = o2 * corr + p * vv;
            }
        }
    }

    if (lane == 0) {
        sh_m[0][sg] = m0; sh_l[0][sg] = l0;
        sh_m[1][sg] = m1; sh_l[1][sg] = l1;
        sh_m[2][sg] = m2; sh_l[2][sg] = l2;
    }
    *((threadgroup float4*)(sh_o[0] + sg * INK_HD + lane * 4)) = o0;
    *((threadgroup float4*)(sh_o[1] + sg * INK_HD + lane * 4)) = o1;
    *((threadgroup float4*)(sh_o[2] + sg * INK_HD + lane * 4)) = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 3) {
        const int qi = int(sg);
        const int h = h0 + qi;
        const float gm = max(max(sh_m[qi][0], sh_m[qi][1]), max(sh_m[qi][2], sh_m[qi][3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        if (gm > -1e29f) {
            for (int s = 0; s < 4; ++s) {
                const float w = (sh_m[qi][s] > -1e29f) ? exp(sh_m[qi][s] - gm) : 0.0f;
                gl += sh_l[qi][s] * w;
                go += (*((threadgroup float4*)(sh_o[qi] + s * INK_HD + lane * 4))) * w;
            }
        }
        const size_t pidx = ((size_t)m * INK_NH + h) * S_PARTS + sp;
        ((device float4*)(part_o + pidx * INK_HD))[lane] = go;
        if (lane == 0) {
            part_ml[pidx * 2 + 0] = gm;
            part_ml[pidx * 2 + 1] = gl;
        }
    }
}

