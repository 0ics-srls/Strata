// metal/kernels/hc2.metal - 0ics: the hyper-connection read (gr.metal's gr_norm + gr_down + gr_up) in two dispatches
// on IL32 copies of the HC matrices, with the stream norm DEFERRED (hc_il.metal's form re-staged the whole stream's sum
// of squares in every threadgroup: 44-64 us a read on the M5 Ultra against gr.metal's 23-32):
//
//   The norm of stream c is one scalar rs_c = rsqrt(mean_d R'[c][d]^2 + eps), so a row's dot over xn is
//   w . xn = sum_c rs_c * (w_c . (R'_c * w_norm_c)).
//
//   hc2_dn<KS>  grid (LR / 32 + 1, G), KS simdgroups on one 32-row block.  Threadgroup (b, g) owns the K chunk
//               [g ups, (g + 1) ups) units, inside one stream c = g / (G / hc).  It stages xw = R' * w_norm for its chunk
//               in threadgroup memory once (R' = fma(bo, g_c, R) when apply, as gr_norm), its KS simdgroups take every
//               KS-th unit of the chunk for the block's 32 rows (lane = row) and add their partials in simdgroup order:
//               loP[g][t][row], the dot WITHOUT rs.  The last column does the 4 F32 inject rows: injP[g][t][c'].
//               Column 0 also writes the chunk's sum of squares of R': ssP[g][t].  R is only read.
//   hc2_up      grid (n / 32), 4 simdgroups (one a stream), lane = d.  rs_c from the G / hc chunks of stream c;
//               lo = silu((sum_c rs_c * sum_{g in c} loP) / hc) staged per threadgroup; gate[t][c][d] =
//               sigmoid(w_up[c n + d] . lo[t]) (IL32, 10 units); then per (t, d): R'[t][c][d] formed again (written
//               back in place when apply - every element read and written by this one thread), xn = (R' * w_norm) * rs,
//               mixed = (sum_c xn gate) / hc in c order, written as the prepared planes and per-16 sums (xprep's layout).
//               Threadgroup 0 also writes inject = sum_c rs_c * sum_{g in c} injP (the next read's g).
//
//   hc2_mid     (the three-dispatch form) grid (ceil(HC_NT * lr / 128)), 128 threads, one lo element a thread: rs,
//               lo and inject formed ONCE into buffers (rs again in every threadgroup, 4 x G / hc loads), so hc2_up_m
//               reads them instead of every one of its threadgroups adding the G chunk planes again (the cost of
//               hc2_up at 4 rows: 22-32 us against the 12 of hc2_dn).
//
// Same numbers as gr.metal, other roundings (the K order, the norm applied after the dots).  G is a multiple of hc and
// divides the 320 units; the staged chunk is HC_NT * ups * 128 bytes.
#include <metal_stdlib>
using namespace metal;

constant int HC_NT [[function_constant(0)]];   // tokens of the window (1..8)

struct HcArgs {
    uint n;        // 2560
    uint hc;       // 4
    uint lr;       // 320
    uint apply;    // fold the previous sublayer's write (bo, inj) into R
    uint G;        // K chunks of hc2_dn
    uint ups;      // units a chunk (10240 / 32 / G)
    uint plane;    // floats between the prepared planes of the output (MAXT * n)
    uint maxt;     // token stride of the partial planes
    float eps;
};

static inline float hc2_g(device const float* inj, constant HcArgs& a, int t, int c) {
    return a.apply ? 2.0f / (1.0f + exp(-inj[t * int(a.hc) + c] / float(a.hc))) : 0.0f;
}

template <int KS>
[[max_total_threads_per_threadgroup(KS * 32)]]
kernel void hc2_dn(device const uchar* Wq [[buffer(0)]], device const half* Ws [[buffer(1)]],
                   device const float* winj [[buffer(2)]], device const float* R [[buffer(3)]],
                   device const float* bo [[buffer(4)]], device const float* inj [[buffer(5)]],
                   device const float* wn [[buffer(6)]], device float* loP [[buffer(7)]], device float* injP [[buffer(8)]],
                   device float* ssP [[buffer(9)]], constant HcArgs& a [[buffer(10)]],
                   threadgroup float4* xs [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
                   uint3 ntg [[threadgroups_per_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[KS][8][32];
    threadgroup float ssr[KS][8];
    threadgroup float g_tg[8];
    const int n = int(a.n), hc = int(a.hc), ups = int(a.ups), NIN = hc * n, U = NIN / 32;
    const int g = int(tg.y), u0 = g * ups, c = u0 / (n / 32), d0 = (u0 % (n / 32)) * 32, len4 = ups * 8;
    const bool col0 = tg.x == 0;
    if (tid < HC_NT) g_tg[tid] = hc2_g(inj, a, tid, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // xw = R' * w_norm for the chunk, staged once; column 0 sums R'^2 of the chunk (per token, in thread then simd order)
    device const float4* R4 = (device const float4*)R;
    device const float4* bo4 = (device const float4*)bo;
    device const float4* wn4 = (device const float4*)wn;
    float ssl[8];
    for (int t = 0; t < 8; ++t) ssl[t] = 0.0f;
    for (int e = tid; e < HC_NT * len4; e += KS * 32) {
        const int t = e / len4, i = e - t * len4;
        float4 v = R4[((t * hc + c) * n + d0) / 4 + i];
        if (a.apply) v = fma(bo4[(t * n + d0) / 4 + i], float4(g_tg[t]), v);
        if (col0) ssl[t] += dot(v, v);
        xs[t * len4 + i] = v * wn4[(c * n + d0) / 4 + i];
    }
    if (col0) {
        for (int t = 0; t < HC_NT; ++t) {
            const float s = simd_sum(ssl[t]);
            if (lane == 0) ssr[sg][t] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col0 && tid < HC_NT) {
        float s = 0.0f;
        for (int k = 0; k < KS; ++k) s += ssr[k][tid];
        ssP[g * int(a.maxt) + tid] = s;
    }
    const int ncol = int(ntg.x);
    if (int(tg.x) < ncol - 1) {
        const int b = int(tg.x);
        device const uint4* qb = (device const uint4*)(Wq + ulong(b) * ulong(U) * 1024) + lane * 2;
        device const half* sb = Ws + ulong(b) * ulong(U) * 32 + lane;
        float acc[8];
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int u = int(sg); u < ups; u += KS) {
            const uint4 q0 = qb[(u0 + u) * 64], q1 = qb[(u0 + u) * 64 + 1];
            const float dsc = float(sb[(u0 + u) * 32]);
            const uint v[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            for (int t = 0; t < HC_NT; ++t) {
                threadgroup const float4* xv = xs + t * len4 + u * 8;
                float s0 = 0.0f, s1 = 0.0f;
                for (int j = 0; j < 8; j += 2) {
                    s0 += dot(float4(as_type<char4>(v[j])), xv[j]);
                    s1 += dot(float4(as_type<char4>(v[j + 1])), xv[j + 1]);
                }
                acc[t] = fma(dsc, s0 + s1, acc[t]);
            }
        }
        for (int t = 0; t < HC_NT; ++t) red[sg][t][lane] = acc[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0)
            for (int t = 0; t < HC_NT; ++t) {
                float v = 0.0f;
                for (int k = 0; k < KS; ++k) v += red[k][t][lane];
                loP[(g * int(a.maxt) + t) * int(a.lr) + b * 32 + int(lane)] = v;
            }
    } else {
        // the inject rows (F32 [hc][hc n]): simdgroup s takes rows s, s + KS, ..; lanes split the chunk
        threadgroup const float* xf = (threadgroup const float*)xs;
        for (int r = sg; r < hc; r += KS) {
            device const float* w = winj + r * NIN + c * n + d0;
            float acc[8];
            for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
            for (int k = lane; k < ups * 32; k += 32) {
                const float wv = w[k];
                for (int t = 0; t < HC_NT; ++t) acc[t] = fma(wv, xf[t * ups * 32 + k], acc[t]);
            }
            for (int t = 0; t < HC_NT; ++t) {
                const float s = simd_sum(acc[t]);
                if (lane == 0) injP[(g * int(a.maxt) + t) * hc + r] = s;
            }
        }
    }
}

// rs of stream c for token t: its chunks' sums of squares in chunk order
static inline float hc2_rs(device const float* ssP, constant HcArgs& a, int t, int c) {
    const int Gc = int(a.G) / int(a.hc), mt = int(a.maxt);
    float s = 0.0f;
    for (int j = 0; j < Gc; ++j) s += ssP[(c * Gc + j) * mt + t];
    return rsqrt(s / float(a.n) + a.eps);
}

// rsb[t][c], lo[t][k] (silu applied) and inj_out[t][c'] from the chunk partials; threadgroup 0 writes rsb and inject
kernel void hc2_mid(device const float* loP [[buffer(0)]], device const float* injP [[buffer(1)]],
                    device const float* ssP [[buffer(2)]], device float* lo [[buffer(3)]], device float* rsb [[buffer(4)]],
                    device float* inj_out [[buffer(5)]], constant HcArgs& a [[buffer(6)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float rs_tg[8][4];
    const int hc = int(a.hc), lr = int(a.lr), mt = int(a.maxt), Gc = int(a.G) / hc;
    if (tid < HC_NT * hc) {
        const int t = tid / hc, c = tid - t * hc;
        rs_tg[t][c] = hc2_rs(ssP, a, t, c);
        if (tg.x == 0) rsb[t * hc + c] = rs_tg[t][c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(tg.x) * 128 + tid; e < HC_NT * lr; e += 1 << 30) {
        const int t = e / lr, k = e - t * lr;
        float v = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float sc = 0.0f;
            for (int j = 0; j < Gc; ++j) sc += loP[((c * Gc + j) * mt + t) * lr + k];
            v = fma(sc, rs_tg[t][c], v);
        }
        const float z = v / float(hc);
        lo[t * lr + k] = z / (1.0f + exp(-z));
    }
    if (tg.x == 0 && tid < HC_NT * hc) {
        const int t = tid / hc, r = tid - t * hc;
        float v = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float sc = 0.0f;
            for (int j = 0; j < Gc; ++j) sc += injP[((c * Gc + j) * mt + t) * hc + r];
            v = fma(sc, rs_tg[t][c], v);
        }
        inj_out[t * hc + r] = v;
    }
}

// MID = false: hc2_up (reduces the partials itself: loP, injP, ssP); MID = true: hc2_up_m reads hc2_mid's lo and rsb
// through the same argument slots (loP = lo, ssP = rsb; injP and inj_out unused: hc2_mid wrote the inject)
template <bool MID>
kernel void hc2_up_t(device const uchar* Wq [[buffer(0)]], device const half* Ws [[buffer(1)]],
                   device const float* loP [[buffer(2)]], device const float* injP [[buffer(3)]],
                   device const float* ssP [[buffer(4)]], device float* R [[buffer(5)]], device const float* bo [[buffer(6)]],
                   device const float* inj [[buffer(7)]], device const float* wn [[buffer(8)]], device float* xp [[buffer(9)]],
                   device float* inj_out [[buffer(10)]], constant HcArgs& a [[buffer(11)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float lo_tg[8][320];
    threadgroup float gate[8][4][32];
    threadgroup float msum[8][32];
    threadgroup float g_tg[8][4];
    threadgroup float rs_tg[8][4];
    const int n = int(a.n), hc = int(a.hc), lr = int(a.lr), G = int(a.G), mt = int(a.maxt), Gc = G / hc;
    // rs of every stream and token: its chunks' sums of squares in chunk order (MID: hc2_mid's)
    if (tid < HC_NT * hc) {
        const int t = tid / hc, c = tid - t * hc;
        rs_tg[t][c] = MID ? ssP[t * hc + c] : hc2_rs(ssP, a, t, c);
        g_tg[t][c] = hc2_g(inj, a, t, c);
    }
    if (MID) {
        for (int e = tid; e < HC_NT * lr; e += 128) lo_tg[e / lr][e % lr] = loP[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // lo: per stream the chunk partials added in chunk order, scaled by the stream's rs, the streams added in c order
    device const float4* loP4 = (device const float4*)loP;
    const int lr4 = lr / 4;
    for (int e = tid; e < (MID ? 0 : HC_NT * lr4); e += 128) {
        const int t = e / lr4, k4 = e - t * lr4;
        float4 v = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float4 sc = 0.0f;
            for (int j = 0; j < Gc; ++j) sc += loP4[((c * Gc + j) * mt + t) * lr4 + k4];
            v = fma(sc, float4(rs_tg[t][c]), v);
        }
        const float4 z = v / float(hc);
        const float4 sl = z / (1.0f + exp(-z));
        for (int j = 0; j < 4; ++j) lo_tg[t][4 * k4 + j] = sl[j];
    }
    if (!MID && tg.x == 0 && tid < HC_NT * hc) {
        const int t = tid / hc, r = tid - t * hc;
        float v = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float sc = 0.0f;
            for (int j = 0; j < Gc; ++j) sc += injP[((c * Gc + j) * mt + t) * hc + r];
            v = fma(sc, rs_tg[t][c], v);
        }
        inj_out[t * hc + r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // gate: simdgroup c = stream, lane = d (row c n + d = row block c (n / 32) + tg.x, lane)
    {
        const int c = sg, U = lr / 32, b = c * (n / 32) + int(tg.x);
        device const uint4* qb = (device const uint4*)(Wq + ulong(b) * ulong(U) * 1024) + lane * 2;
        device const half* sb = Ws + ulong(b) * ulong(U) * 32 + lane;
        float acc[8];
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int u = 0; u < U; ++u) {
            const uint4 q0 = qb[u * 64], q1 = qb[u * 64 + 1];
            const float dsc = float(sb[u * 32]);
            const uint v[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            for (int t = 0; t < HC_NT; ++t) {
                threadgroup const float4* xv = (threadgroup const float4*)&lo_tg[t][u * 32];
                float s0 = 0.0f, s1 = 0.0f;
                for (int j = 0; j < 8; j += 2) {
                    s0 += dot(float4(as_type<char4>(v[j])), xv[j]);
                    s1 += dot(float4(as_type<char4>(v[j + 1])), xv[j + 1]);
                }
                acc[t] = fma(dsc, s0 + s1, acc[t]);
            }
        }
        for (int t = 0; t < HC_NT; ++t) gate[t][c][lane] = 1.0f / (1.0f + exp(-acc[t]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint plane = a.plane;
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    for (int it = tid; it < HC_NT * 32; it += 128) {
        const int t = it / 32, dl = it - t * 32, d = int(tg.x) * 32 + dl, j = d & 15;
        float m = 0.0f;
        for (int c = 0; c < hc; ++c) {
            device float* rp = R + (t * hc + c) * n + d;
            float r = *rp;
            if (a.apply) {
                r = fma(bo[t * n + d], g_tg[t][c], r);
                *rp = r;
            }
            const float xn = r * wn[c * n + d] * rs_tg[t][c];
            m = fma(xn, gate[t][c][dl], m);
        }
        m = m / float(hc);
        device float* raw = xp + t * n + d;
        raw[0] = m;
        raw[plane] = m * q2s[j & 7];
        raw[2 * plane] = m * p4s[j & 3];
        raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        msum[t][dl] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < HC_NT * 2) {
        const int t = tid / 2, h = tid & 1;
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < 16; k += 2) { s0 += msum[t][16 * h + k]; s1 += msum[t][16 * h + k + 1]; }
        xp[4 * plane + t * (n / 16) + int(tg.x) * 2 + h] = s0 + s1;
    }
}

#define HC2D(KS) template [[host_name("hc2_dn_" #KS)]] kernel decltype(hc2_dn<KS>) hc2_dn<KS>;
HC2D(1) HC2D(2) HC2D(4) HC2D(8)
template [[host_name("hc2_up")]] kernel decltype(hc2_up_t<false>) hc2_up_t<false>;
template [[host_name("hc2_up_m")]] kernel decltype(hc2_up_t<true>) hc2_up_t<true>;
