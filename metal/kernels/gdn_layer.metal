// metal/kernels/gdn_layer.metal - 0ics (feature 34 block 09): a GDN layer's mixer in ONE persistent dispatch, compiled
// after gdn.metal (gdn_head), gridbar.metal (grid_barrier) and il_gemv.metal (il_unit_dot):
//
//   phase 1  the projections: attn_qkv + attn_gate + ssm_alpha + ssm_beta as ONE IL32 matrix (16480 rows = 515 blocks of
//            32, the window's "gdnp" group), one simdgroup a block over all 80 units of x in order - ils_q8's arithmetic
//            and order (bitwise) - written to qkv / z / alpha / beta
//   phase 2  the 48 heads of the recurrence (gdn_head<4>, gdn_step's arithmetic), raw y
//   phase 3  ssm_out (IL32, 2560 rows = 80 blocks, 192 units) split in S = splits K ranges: the GL_NG / S threadgroups of
//            a range stage its y once and give one block a simdgroup, partial sums to part[s][t][row]
//   phase 4  bo[t][row] = the S partials added in range order
//
// The phases are separated by grid_barrier (one device counter a barrier, target = the threadgroups); every value that
// one threadgroup writes and another reads in this dispatch is a relaxed device atomic (on the M5 Ultra plain stores and
// loads are not seen across cores: gridbar.metal).  Threadgroup 0 resets each counter once nobody reads it any more
// (bar[0] after barrier 1, bar[1] after barrier 2, bar[2] after barrier 0 of the NEXT dispatch), so a cached graph runs
// again unchanged.  At most one threadgroup a core is resident by design: GL_NG <= the GPU's cores (20 / 40 / 80 on
// the M5 Ultra).  Rows of the window: GDN_NTOK (gdn.metal's constant), at most 4 (the staged y chunk).

constant int GL_NG [[function_constant(30)]];

struct GLArgs {
    uint commit;   // GdnArgs::commit
    float eps;     // 1e-6
    uint splits;   // S: ssm_out's K ranges; GL_NG / S threadgroups a range, GL_NG / S * 16 >= 80
    uint pad;
};

static inline float gl_dot_dev(uint4 q0, uint4 q1, device const float4* xv) {
    const uint v[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float s0 = 0.0f, s1 = 0.0f;
    for (int j = 0; j < 8; j += 2) {
        s0 += dot(float4(as_type<char4>(v[j])), xv[j]);
        s1 += dot(float4(as_type<char4>(v[j + 1])), xv[j + 1]);
    }
    return s0 + s1;
}

[[max_total_threads_per_threadgroup(512)]]
kernel void gdn_layer_p(device const uchar* Pq [[buffer(0)]], device const half* Ps [[buffer(1)]],
                        device const float* x [[buffer(2)]], device const uchar* Oq [[buffer(3)]],
                        device const half* Os [[buffer(4)]], device float* state [[buffer(5)]],
                        device float* hist [[buffer(6)]], device float* qkv [[buffer(7)]], device float* z [[buffer(8)]],
                        device float* alpha [[buffer(9)]], device float* beta [[buffer(10)]],
                        device const float* conv_w [[buffer(11)]], device const float* dt [[buffer(12)]],
                        device const float* ssm_a [[buffer(13)]], device const float* gamma [[buffer(14)]],
                        device float* yraw [[buffer(15)]], device float* part [[buffer(16)]],
                        device atomic_uint* bar [[buffer(17)]], device float* bo [[buffer(18)]],
                        device float* hist_out [[buffer(19)]], constant GLArgs& g [[buffer(20)]],
                        uint3 tgp [[threadgroup_position_in_grid]], uint3 ntgp [[threadgroups_per_grid]],
                        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const int NT = GDN_NTOK;
    constexpr int N = 2560, C = 10240, NZ = 6144, HV = 48, HK = 16;
    constexpr int PU = N / 32, PB = (C + NZ + 2 * HV) / 32, OU = NZ / 32, OB = N / 32;
    threadgroup float qs[128], ks[128], vs[128];
    threadgroup float red[4][128];
    threadgroup float part_tg[32];
    threadgroup float gb[2];
    threadgroup float ys[128];
    threadgroup float4 ystg[4 * 48 * 8];   // phase 3: NT x (OU / S) units x 8 float4 (S >= 4)
    const int tg = int(tgp.x), ntg = int(ntgp.x), TSG = ntg * 16, gsg = tg * 16 + int(sg);

    // ---- phase 1: the projections, one 32-row block a simdgroup
    device const float4* x4 = (device const float4*)x;
    for (int b = gsg; b < PB; b += TSG) {
        device const uint4* qb = (device const uint4*)(Pq + ulong(b) * PU * 1024) + lane * 2;
        device const half* sb = Ps + ulong(b) * PU * 32 + lane;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int u = 0; u < PU; ++u) {
            const uint4 q0 = qb[u * 64], q1 = qb[u * 64 + 1];
            const float d = float(sb[u * 32]);
            for (int t = 0; t < NT; ++t) acc[t] = fma(d, gl_dot_dev(q0, q1, x4 + t * (N / 4) + u * 8), acc[t]);
        }
        const int row = b * 32 + int(lane);
        for (int t = 0; t < NT; ++t) {
            if (row < C) gdn_st(qkv, t * C + row, acc[t], true);
            else if (row < C + NZ) gdn_st(z, t * NZ + row - C, acc[t], true);
            else if (row < C + NZ + HV) gdn_st(alpha, t * HV + row - C - NZ, acc[t], true);
            else gdn_st(beta, t * HV + row - C - NZ - HV, acc[t], true);
        }
    }
    grid_barrier(bar + 0, uint(ntg), tid);
    if (tg == 0 && tid == 0) atomic_store_explicit(bar + 2, 0u, memory_order_relaxed);   // the previous dispatch's last one

    // ---- phase 2: the heads
    const GdnArgs ga{uint(HK), uint(HV), uint(C), g.commit, g.eps, 0u};
    for (int h = tg; h < HV; h += ntg) {
        gdn_head<4, true>(h, state, hist, qkv, alpha, beta, z, conv_w, dt, ssm_a, gamma, yraw, ga, hist_out, tid, sg, lane,
                          qs, ks, vs, red, part_tg, gb, ys);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    grid_barrier(bar + 1, uint(ntg), tid);
    if (tg == 0 && tid == 0) atomic_store_explicit(bar + 0, 0u, memory_order_relaxed);

    // ---- phase 3: ssm_out, K range s of the threadgroup, its y staged once
    const int S = int(g.splits), P = ntg / S, s = tg % S, slot = tg / S, US = OU / S, u0 = s * US;
    if (slot < P) {
        device atomic_uint* ya = (device atomic_uint*)yraw;
        threadgroup float* yf = (threadgroup float*)ystg;
        for (int e = tid; e < NT * US * 32; e += 512) {
            const int t = e / (US * 32), k = e - t * (US * 32);
            yf[e] = as_type<float>(atomic_load_explicit(ya + t * NZ + u0 * 32 + k, memory_order_relaxed));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot < P) {
        for (int b = slot * 16 + int(sg); b < OB; b += P * 16) {
            device const uint4* qb = (device const uint4*)(Oq + ulong(b) * OU * 1024) + lane * 2;
            device const half* sb = Os + ulong(b) * OU * 32 + lane;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int u = 0; u < US; ++u) {
                const uint4 q0 = qb[(u0 + u) * 64], q1 = qb[(u0 + u) * 64 + 1];
                const float d = float(sb[(u0 + u) * 32]);
                for (int t = 0; t < NT; ++t) acc[t] = fma(d, il_unit_dot(q0, q1, ystg + (t * US + u) * 8), acc[t]);
            }
            for (int t = 0; t < NT; ++t) gdn_st(part, (s * NT + t) * N + b * 32 + int(lane), acc[t], true);
        }
    }
    grid_barrier(bar + 2, uint(ntg), tid);
    if (tg == 0 && tid == 0) atomic_store_explicit(bar + 1, 0u, memory_order_relaxed);

    // ---- phase 4: bo = the partials in range order (bo is read by the next dispatch: a plain store)
    for (int e = tg * 512 + int(tid); e < NT * N; e += ntg * 512) {
        const int t = e / N, r = e - t * N;
        float v = 0.0f;
        for (int k = 0; k < S; ++k) v += gdn_ld(part, (k * NT + t) * N + r, true);
        bo[t * N + r] = v;
    }
}
