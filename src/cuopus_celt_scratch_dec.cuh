/* cuopus_celt_scratch_dec.cuh — Full-scratch CUDA-native 48 kHz pure-CELT decoder
 * (2.5 / 5 / 10 / 20 ms frames, RFC 6716 code 0..3 framing, + fused online Kaiser FIR resampler).
 *
 * Designed specifically for Ampere/Ada <=128-register (16 warps/SM) execution:
 *   - Zero libopus ALLOC / SAVE_STACK / cuopus_arena_cfg anywhere in the call graph (0 B stack frame!)
 *   - 5,120 B static __shared__ PVQ table (+ 1,024 B driver = 6,144 B * 8 blocks/SM = 48 KiB exact!)
 *   - Compact 8-deep iterative partition stack + direct SRAM O(N log K) CWRS pulse decoder
 *   - Generalized to ALL CELT frame sizes (LM = 0..3: 120/240/480/960) and multi-frame packets
 *   - Fused warp-cooperative online Kaiser FIR resampler (44.1k / 24k / 16k -> 0 B intermediate d_cat!)
 */
#ifndef CUOPUS_CELT_SCRATCH_DEC_CUH
#define CUOPUS_CELT_SCRATCH_DEC_CUH

#ifdef CUOPUS_CUDA

struct CuopusScSplitFrame {
    float   *X;
    float   *lowband;
    float    gain;
    float    mid;
    float    side;
    int32_t  rem_save;
    int16_t  N;
    int16_t  b;
    int16_t  mbits;
    int16_t  sbits;
    int16_t  itheta;
    int16_t  fill;
    uint16_t cm0;
    uint8_t  B;
    uint8_t  B0;
    int8_t   LM;
    uint8_t  stage;
    uint8_t  swap_order;
};

/* Shared SRAM PVQ U(n,k) table per 64-thread block (5,120 B + 1,024 B driver = 6,144 B * 8 = 48 KiB exact!) */
struct CuopusDecSram {
    opus_uint32 pvq_u[1272];
    int16_t     pvq_off[16];
};

/* Online sliding-window Kaiser FIR resampler state (kept in slot memory for 0 register pressure) */
struct CuopusOnlineRsState {
    int64_t m_cur;
    int64_t m_end;
    int64_t lo_in;
    int64_t hi_in;
    int64_t win_t0;
    int     win_len;
    int     active;
};

__device__ static __forceinline__ opus_uint32 sc_pvq_u(const CuopusDecSram *sr, int n, int k)
{
    int r = (n < k) ? n : k;
    int c = (n < k) ? k : n;
    return sr->pvq_u[sr->pvq_off[r] + c];
}

__device__ static __forceinline__ int sc_bits2pulses(const OpusCustomMode *m, int i, int LM, int bits)
{
    LM++;
    const unsigned char *cache = m->cache.bits + __ldg(&m->cache.index[LM * 21 + i]);
    int lo = 0, hi = __ldg(&cache[0]);
    bits--;
    for (int k = 0; k < 6; k++) {
        int mid = (lo + hi + 1) >> 1;
        if ((int)__ldg(&cache[mid]) >= bits) hi = mid;
        else lo = mid;
    }
    return (bits - (lo == 0 ? -1 : (int)__ldg(&cache[lo])) <= (int)__ldg(&cache[hi]) - bits) ? lo : hi;
}

__device__ static __forceinline__ int sc_pulses2bits(const OpusCustomMode *m, int i, int LM, int pulses)
{
    if (pulses == 0) return 0;
    const unsigned char *cache = m->cache.bits + __ldg(&m->cache.index[(LM + 1) * 21 + i]);
    return (int)__ldg(&cache[pulses]) + 1;
}

/* Per-frame decoded header/allocation state passed between lockstep phases (eliminates caller spills!) */
struct CuopusDecFrameHdr {
    ec_dec      dec;
    opus_int32  total_bits_q3;
    opus_int32  balance;
    float       new_pf_gain;
    int         new_pf_pitch;
    int         new_pf_tapset;
    int         LM;
    int         C;
    int         end;
    int         isTransient;
    int         silence;
    int         spread;
    int         intensity;
    int         dual_stereo;
    int         codedBands;
    int         ac_rsv;
    int         len;
};

__device__ static __forceinline__ float sc_dec_warp_sum(float v, int G, unsigned mask)
{
    for (int d = G >> 1; d >= 1; d >>= 1) v += __shfl_xor_sync(mask, v, d, G);
    return v;
}

/* Flat zero-ALLOC per-chain working slot (~46.6 KiB including 384 B L2 set-skew padding) */
struct CuopusScratchSlot {
    float decode_mem[2][DECODE_BUFFER_SIZE + 120]; /* 17,344 B */
    float X[2][960];                               /*  7,680 B */
    float norm[2][624];                            /*  4,992 B (eBands[20]*8 = 78*8 = 624) */
    float freq[960];                               /*  3,840 B */
    float rs_win[2][1024];                         /*  8,192 B (planar online FIR window; also pkt_pcm[1920] for S16) */
    float oldBandE[42];
    float oldLogE[42];
    float oldLogE2[42];
    float backgroundLogE[42];
    int   pulses[21];
    int   fine_quant[21];
    int   fine_priority[21];
    int   tf_res[21];
    int   cap[21];
    int   offsets[21];
    int   alloc_scratch[4][21];
    int16_t pkt_frame_sizes[48];
    uint8_t collapse_masks[42];
    CuopusScSplitFrame  stk[8];
    CuopusOnlineRsState rs;
    CuopusDecFrameHdr   fhdr;
    float skew_pad[96]; /* 384 B odd cacheline skew to prevent L2 set aliasing across slots */
};

struct CuopusScBandCtx {
    const OpusCustomMode *m;
    const CuopusDecSram  *sr;
    ec_dec               *ec;
    CuopusScratchSlot    *S;
    opus_int32            remaining_bits;
    opus_uint32           seed;
    int                   i;
    int                   intensity;
    int                   spread;
    int                   tf_change;
    int                   disable_inv;
    int                   lane;
    int                   G;
    unsigned              mask;
};

struct CuopusScSplitRes {
    int inv;
    int imid;
    int iside;
    int delta;
    int itheta;
    int qalloc;
};

/* Direct SRAM-backed O(N log K) CWRS pulse decoder:
 *   - Integer yy_i accumulation (exact IMAD, 0 FMA conversions in inner loop)
 *   - Instant O(1) termination for _k == 0 and closed-form O(1) placement for _k == 1
 *   - Pointer-cached row_k / row_kp1 across zero runs when _k < _n */
__device__ __noinline__ static opus_val32 sc_cwrsi_direct(
    const CuopusDecSram *sr, int _n, int _k, opus_uint32 _i,
    float *__restrict__ X, int B, unsigned *out_cm)
{
    int N0 = (B > 1) ? (_n / B) : _n;
    unsigned cm = 0u, sub_nz = 0u;
    int sub_cnt = 0, sub_idx = 0;
    opus_uint32 p;
    int s, k0, val;
    int yy_i = 0;
    int cached_k = -1;
    const opus_uint32 *row_k = NULL, *row_kp1 = NULL;

    while (_n > 2) {
        if (_k <= 1) {
            for (int z = 0; z < _n; z++) X[z] = 0.0f;
            if (_k == 1) {
                int pos;
                float sv;
                if (_i < (opus_uint32)_n) { pos = (int)_i; sv = 1.0f; }
                else { pos = 2 * _n - 1 - (int)_i; sv = -1.0f; }
                X[pos] = sv;
                yy_i += 1;
                if (B > 1) {
                    if (sub_nz) cm |= (1u << sub_idx);
                    cm |= (1u << (sub_idx + (sub_cnt + pos) / N0));
                }
            } else if (B > 1 && sub_nz) {
                cm |= (1u << sub_idx);
            }
            *out_cm = (B <= 1) ? 1u : cm;
            return (float)yy_i;
        }
        opus_uint32 q;
        if (_k >= _n) {
            const opus_uint32 *row = sr->pvq_u + sr->pvq_off[_n];
            p = row[_k + 1];
            s = -(_i >= p);
            _i -= p & s;
            k0 = _k;
            q = row[_n];
            if (q > _i) {
                int lo = 0, hi = _n - 1;
                while (hi - lo > 3) {
                    int mid = (lo + hi + 1) >> 1;
                    if (sr->pvq_u[sr->pvq_off[mid] + _n] > _i) hi = mid - 1;
                    else lo = mid;
                }
                _k = hi;
                for (p = sr->pvq_u[sr->pvq_off[_k] + _n]; p > _i; p = sr->pvq_u[sr->pvq_off[--_k] + _n]) {}
            } else {
                int lo = _n, hi = _k;
                while (hi - lo > 4) {
                    int mid = (lo + hi + 1) >> 1;
                    if (row[mid] > _i) hi = mid - 1;
                    else lo = mid;
                }
                _k = hi;
                for (p = row[_k]; p > _i; p = row[--_k]) {}
            }
            _i -= p;
            val = (k0 - _k + s) ^ s;
        } else {
            if (_k != cached_k) {
                cached_k = _k;
                row_k   = sr->pvq_u + sr->pvq_off[_k];
                row_kp1 = sr->pvq_u + sr->pvq_off[_k + 1];
            }
            p = row_k[_n];
            q = row_kp1[_n];
            if (p <= _i && _i < q) {
                _i -= p;
                *X++ = 0.0f;
                if (B > 1 && ++sub_cnt == N0) {
                    if (sub_nz) cm |= (1u << sub_idx);
                    sub_nz = 0u; sub_cnt = 0; sub_idx++;
                }
                _n--;
                continue;
            }
            s = -(_i >= q);
            _i -= q & s;
            k0 = _k;
            int lo = 0, hi = _k - 1;
            while (hi - lo > 3) {
                int mid = (lo + hi + 1) >> 1;
                if (sr->pvq_u[sr->pvq_off[mid] + _n] > _i) hi = mid - 1;
                else lo = mid;
            }
            _k = hi;
            for (p = sr->pvq_u[sr->pvq_off[_k] + _n]; p > _i; p = sr->pvq_u[sr->pvq_off[--_k] + _n]) {}
            _i -= p;
            val = (k0 - _k + s) ^ s;
        }
        *X++ = (float)val;
        yy_i += val * val;
        if (B > 1) {
            sub_nz |= (unsigned)val;
            if (++sub_cnt == N0) {
                if (sub_nz) cm |= (1u << sub_idx);
                sub_nz = 0u; sub_cnt = 0; sub_idx++;
            }
        }
        _n--;
    }

    p = (opus_uint32)(2 * _k + 1);
    s = -(_i >= p);
    _i -= p & s;
    k0 = _k;
    _k = (int)((_i + 1u) >> 1);
    if (_k) _i -= (opus_uint32)(2 * _k - 1);
    val = (k0 - _k + s) ^ s;
    *X++ = (float)val;
    yy_i += val * val;
    if (B > 1) {
        sub_nz |= (unsigned)val;
        if (++sub_cnt == N0) {
            if (sub_nz) cm |= (1u << sub_idx);
            sub_nz = 0u; sub_cnt = 0; sub_idx++;
        }
    }

    s = -(int)_i;
    val = (_k + s) ^ s;
    *X = (float)val;
    yy_i += val * val;
    if (B > 1) {
        sub_nz |= (unsigned)val;
        if (++sub_cnt == N0 && sub_nz) cm |= (1u << sub_idx);
    }

    *out_cm = (B <= 1) ? 1u : cm;
    return (float)yy_i;
}

/* Warp-cooperative zero-ALLOC Hadamard deinterleave / interleave using S->freq as scratch */
__device__ static __forceinline__ void sc_dec_deinterleave_hadamard_coop(
    float *X, float *tmp, int N0, int stride, int hadamard, int lane, int G, unsigned mask)
{
    static const uint8_t ord_tab[30] = {
         1,  0,
         3,  0,  2,  1,
         7,  0,  4,  3,  6,  1,  5,  2,
        15,  0,  8,  7, 12,  3, 11,  4, 14,  1,  9,  6, 13,  2, 10,  5
    };
    int N = N0 * stride;
    const uint8_t *ord = ord_tab + stride - 2;
    for (int idx = lane; idx < N; idx += G) {
        int i = idx / N0;
        int j = idx - i * N0;
        int dst_i = hadamard ? (int)ord[i] : i;
        tmp[dst_i * N0 + j] = X[j * stride + i];
    }
    __syncwarp(mask);
    for (int idx = lane; idx < N; idx += G) X[idx] = tmp[idx];
    __syncwarp(mask);
}

__device__ static __forceinline__ void sc_dec_interleave_hadamard_coop(
    float *X, float *tmp, int N0, int stride, int hadamard, int lane, int G, unsigned mask)
{
    static const uint8_t ord_tab[30] = {
         1,  0,
         3,  0,  2,  1,
         7,  0,  4,  3,  6,  1,  5,  2,
        15,  0,  8,  7, 12,  3, 11,  4, 14,  1,  9,  6, 13,  2, 10,  5
    };
    int N = N0 * stride;
    const uint8_t *ord = ord_tab + stride - 2;
    for (int idx = lane; idx < N; idx += G) {
        int i = idx / N0;
        int j = idx - i * N0;
        int src_i = hadamard ? (int)ord[i] : i;
        tmp[j * stride + i] = X[src_i * N0 + j];
    }
    __syncwarp(mask);
    for (int idx = lane; idx < N; idx += G) X[idx] = tmp[idx];
    __syncwarp(mask);
}

__device__ static __forceinline__ void sc_haar1_coop(
    float *__restrict__ X, int N0, int stride, int lane, int G, unsigned mask)
{
    int half = N0 >> 1;
    int total = stride * half;
    int s_mask = stride - 1;
    int s_sh   = __ffs(stride) - 1;
    for (int idx = lane; idx < total; idx += G) {
        int i = idx & s_mask;
        int j = idx >> s_sh;
        int a = (j << (s_sh + 1)) + i;
        int b = a + stride;
        float x0 = 0.70710678f * X[a];
        float x1 = 0.70710678f * X[b];
        X[a] = x0 + x1;
        X[b] = x0 - x1;
    }
    __syncwarp(mask);
}

__device__ static __forceinline__ void sc_renormalise_coop(
    float *__restrict__ X, int N, float gain, int lane, int G, unsigned mask)
{
    float e = 0.0f;
    for (int j = lane; j < N; j += G) { float v = X[j]; e = fmaf(v, v, e); }
    float E = 1e-15f + sc_dec_warp_sum(e, G, mask);
    float g = rsqrtf(E) * gain;
    for (int j = lane; j < N; j += G) X[j] *= g;
    __syncwarp(mask);
}

__device__ __noinline__ static void sc_stereo_merge_coop(
    float *__restrict__ X, float *__restrict__ Y, float mid, int N,
    int lane, int G, unsigned mask)
{
    float l_xp = 0.0f, l_side = 0.0f;
    for (int j = lane; j < N; j += G) {
        float yj = Y[j];
        l_xp   = fmaf(X[j], yj, l_xp);
        l_side = fmaf(yj,   yj, l_side);
    }
    float xp   = mid * sc_dec_warp_sum(l_xp,   G, mask);
    float side = sc_dec_warp_sum(l_side, G, mask);
    float mid2 = mid * mid;
    float El = mid2 + side - 2.0f * xp;
    float Er = mid2 + side + 2.0f * xp;
    if (Er < 6e-4f || El < 6e-4f) {
        for (int j = lane; j < N; j += G) Y[j] = X[j];
    } else {
        float lgain = rsqrtf(El);
        float rgain = rsqrtf(Er);
        for (int j = lane; j < N; j += G) {
            float l = mid * X[j], r = Y[j];
            X[j] = lgain * (l - r);
            Y[j] = rgain * (l + r);
        }
    }
    __syncwarp(mask);
}

/* Register-carried Givens sweep: halves global X[] loads/stores on stride=1 */
__device__ static __forceinline__ void sc_exp_rot1_s1(float *__restrict__ X, int len, float c, float s)
{
    if (len < 2) return;
    float ms = -s;
    float x1 = X[0];
    for (int i = 0; i < len - 1; i++) {
        float x2 = X[i + 1];
        X[i] = fmaf(c, x1, ms * x2);
        x1   = fmaf(c, x2,  s * x1);
    }
    X[len - 1] = x1;
    if (len < 3) return;
    float x2 = X[len - 2];
    for (int i = len - 3; i >= 0; i--) {
        float x0 = X[i];
        X[i + 1] = fmaf(c, x2,  s * x0);
        x2       = fmaf(c, x0, ms * x2);
    }
    X[0] = x2;
}

__device__ static __forceinline__ void sc_exp_rot1_strided(float *__restrict__ X, int len, int st, float c, float s)
{
    float ms = -s;
    for (int i = 0; i < len - st; i++) {
        float x1 = X[i], x2 = X[i + st];
        X[i + st] = fmaf(c, x2,  s * x1);
        X[i]      = fmaf(c, x1, ms * x2);
    }
    for (int i = len - 2 * st - 1; i >= 0; i--) {
        float x1 = X[i], x2 = X[i + st];
        X[i + st] = fmaf(c, x2,  s * x1);
        X[i]      = fmaf(c, x1, ms * x2);
    }
}

__device__ static __forceinline__ void sc_exp_rot1_strided_coop(
    float *__restrict__ X, int len, int st, float c, float s,
    int lane, int G, unsigned mask)
{
    float ms = -s;
    int top_fwd = len - st;
    int top_bwd = len - 2 * st - 1;
    for (int r = lane; r < st; r += G) {
        for (int i = r; i < top_fwd; i += st) {
            float x1 = X[i], x2 = X[i + st];
            X[i + st] = fmaf(c, x2,  s * x1);
            X[i]      = fmaf(c, x1, ms * x2);
        }
        if (top_bwd >= r) {
            int i_start = r + ((top_bwd - r) / st) * st;
            for (int i = i_start; i >= r; i -= st) {
                float x1 = X[i], x2 = X[i + st];
                X[i + st] = fmaf(c, x2,  s * x1);
                X[i]      = fmaf(c, x1, ms * x2);
            }
        }
    }
    __syncwarp(mask);
}

__device__ __noinline__ static void sc_exp_rotation_inv_coop(
    float *__restrict__ X, int len, int stride, int K, int spread,
    int lane, int G, unsigned mask)
{
    if (2 * K >= len || spread == SPREAD_NONE) return;
    int factor = (spread == 1) ? 15 : ((spread == 2) ? 10 : 5);
    float gain = (float)len / (float)(len + factor * K);
    float theta = 0.5f * gain * gain;
    float c = celt_cos_norm(theta);
    float s = celt_cos_norm(1.0f - theta);
    int stride2 = 0;
    if (len >= 8 * stride) {
        stride2 = 1;
        while ((stride2 * stride2 + stride2) * stride + (stride >> 2) < len) stride2++;
    }
    len /= stride;
    if (stride > 1) {
        for (int i = lane; i < stride; i += G) {
            float *Xi = X + i * len;
            if (stride2) sc_exp_rot1_strided(Xi, len, stride2, s, c);
            sc_exp_rot1_s1(Xi, len, c, s);
        }
        __syncwarp(mask);
    } else {
        if (stride2) sc_exp_rot1_strided_coop(X, len, stride2, s, c, lane, G, mask);
        if (lane == 0) sc_exp_rot1_s1(X, len, c, s);
        __syncwarp(mask);
    }
}

__device__ __noinline__ static unsigned sc_alg_unquant_coop(
    const CuopusDecSram *sr, float *__restrict__ X, int N, int K, int spread, int B,
    ec_dec *dec, float gain, int lane, int G, unsigned mask)
{
    unsigned cm = 1u;
    float Ryy = 1.0f;
    if (lane == 0) {
        opus_uint32 nc = sc_pvq_u(sr, N, K) + sc_pvq_u(sr, N, K + 1);
        opus_uint32 idx = ec_dec_uint(dec, nc);
        Ryy = sc_cwrsi_direct(sr, N, K, idx, X, B, &cm);
    }
    __syncwarp(mask);
    Ryy = __shfl_sync(mask, Ryy, 0, G);
    cm  = __shfl_sync(mask, cm,  0, G);
    float g = rsqrtf(Ryy) * gain;
    for (int j = lane; j < N; j += G) X[j] *= g;
    __syncwarp(mask);
    sc_exp_rotation_inv_coop(X, N, B, K, spread, lane, G, mask);
    return cm;
}

__device__ __noinline__ static void sc_decode_theta_lane0(
    CuopusScBandCtx *ctx, CuopusScSplitRes *res,
    int N, int *b, int B, int B0, int LM, int stereo, int *fill)
{
    const OpusCustomMode *m = ctx->m;
    int i = ctx->i;
    ec_dec *ec = ctx->ec;

    int pulse_cap = __ldg(&m->logN[i]) + LM * (1 << BITRES);
    int offset = (pulse_cap >> 1) - ((stereo && N == 2) ? QTHETA_OFFSET_TWOPHASE : QTHETA_OFFSET);
    int qn = compute_qn(N, *b, offset, pulse_cap, stereo);
    if (stereo && i >= ctx->intensity) qn = 1;

    opus_int32 tell = ec_tell_frac(ec);
    int itheta = 0, inv = 0;

    if (qn != 1) {
        if (stereo && N > 2) {
            int p0 = 3;
            int x0 = qn >> 1;
            int ft = p0 * (x0 + 1) + x0;
            int fs = (int)ec_decode(ec, (unsigned)ft);
            int x = (fs < (x0 + 1) * p0) ? (fs / p0) : (x0 + 1 + (fs - (x0 + 1) * p0));
            unsigned fl = (unsigned)(x <= x0 ? p0 * x : (x - 1 - x0) + (x0 + 1) * p0);
            unsigned fh = (unsigned)(x <= x0 ? p0 * (x + 1) : (x - x0) + (x0 + 1) * p0);
            ec_dec_update(ec, fl, fh, (unsigned)ft);
            itheta = x;
        } else if (B0 > 1 || stereo) {
            itheta = (int)ec_dec_uint(ec, (unsigned)(qn + 1));
        } else {
            int ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
            int fm = (int)ec_decode(ec, (unsigned)ft);
            int fl, fs;
            if (fm < ((qn >> 1) * ((qn >> 1) + 1) >> 1)) {
                itheta = (int)((isqrt32(8u * (opus_uint32)fm + 1u) - 1u) >> 1);
                fs = itheta + 1;
                fl = (itheta * (itheta + 1)) >> 1;
            } else {
                itheta = (int)((2u * (opus_uint32)(qn + 1)
                          - isqrt32(8u * (opus_uint32)(ft - fm - 1) + 1u)) >> 1);
                fs = qn + 1 - itheta;
                fl = ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1);
            }
            ec_dec_update(ec, (unsigned)fl, (unsigned)(fl + fs), (unsigned)ft);
        }
        itheta = (int)(((opus_uint32)itheta * 16384u) / (opus_uint32)qn);
    } else if (stereo) {
        if (*b > (2 << BITRES) && ctx->remaining_bits > (2 << BITRES))
            inv = ec_dec_bit_logp(ec, 2);
        if (ctx->disable_inv) inv = 0;
        itheta = 0;
    }

    int qalloc = ec_tell_frac(ec) - tell;
    *b -= qalloc;

    int imid, iside, delta;
    if (itheta == 0) {
        imid = 32767; iside = 0;
        *fill &= (1 << B) - 1;
        delta = -16384;
    } else if (itheta == 16384) {
        imid = 0; iside = 32767;
        *fill &= ((1 << B) - 1) << B;
        delta = 16384;
    } else {
        imid  = bitexact_cos((opus_int16)itheta);
        iside = bitexact_cos((opus_int16)(16384 - itheta));
        delta = FRAC_MUL16((N - 1) << 7, bitexact_log2tan(iside, imid));
    }

    res->inv = inv;
    res->imid = imid;
    res->iside = iside;
    res->delta = delta;
    res->itheta = itheta;
    res->qalloc = qalloc;
}

__device__ static __forceinline__ void sc_decode_theta_coop(
    CuopusScBandCtx *ctx, CuopusScSplitRes *res,
    int N, int *b, int B, int B0, int LM, int stereo, int *fill)
{
    int b_v = *b, f_v = *fill;
    if (ctx->lane == 0) {
        sc_decode_theta_lane0(ctx, res, N, &b_v, B, B0, LM, stereo, &f_v);
    }
    int G = ctx->G;
    unsigned mask = ctx->mask;
    *b          = __shfl_sync(mask, b_v,         0, G);
    *fill       = __shfl_sync(mask, f_v,         0, G);
    res->inv    = __shfl_sync(mask, res->inv,    0, G);
    res->imid   = __shfl_sync(mask, res->imid,   0, G);
    res->iside  = __shfl_sync(mask, res->iside,  0, G);
    res->delta  = __shfl_sync(mask, res->delta,  0, G);
    res->itheta = __shfl_sync(mask, res->itheta, 0, G);
    res->qalloc = __shfl_sync(mask, res->qalloc, 0, G);
}

__device__ static __forceinline__ unsigned sc_decode_band_n1_coop(
    CuopusScBandCtx *ctx, float *X, float *Y, float *lowband_out)
{
    if (ctx->lane == 0) {
        int stereo = (Y != NULL) ? 1 : 0;
        float *x = X;
        for (int c = 0; c <= stereo; c++) {
            int sign = 0;
            if (ctx->remaining_bits >= (1 << BITRES)) {
                sign = (int)ec_dec_bits(ctx->ec, 1);
                ctx->remaining_bits -= (1 << BITRES);
            }
            x[0] = sign ? -1.0f : 1.0f;
            x = Y;
        }
        if (lowband_out) lowband_out[0] = X[0];
    }
    __syncwarp(ctx->mask);
    ctx->remaining_bits = __shfl_sync(ctx->mask, ctx->remaining_bits, 0, ctx->G);
    return 1u;
}

__device__ __noinline__ static unsigned sc_decode_partition_coop(
    CuopusScBandCtx *ctx, float *X_in, int N_in, int b_in, int B_in,
    float *lowband_in, int LM_in, float gain_in, int fill_in)
{
    const OpusCustomMode *m = ctx->m;
    const CuopusDecSram *sr = ctx->sr;
    int i = ctx->i, lane = ctx->lane, G = ctx->G;
    unsigned mask = ctx->mask;
    CuopusScSplitFrame *stk = ctx->S->stk;
    int sp = 0;
    unsigned ret_cm = 0;

    if (lane == 0) {
        stk[0].X = X_in; stk[0].lowband = lowband_in;
        stk[0].gain = gain_in; stk[0].N = (int16_t)N_in;
        stk[0].b = (int16_t)b_in; stk[0].B = (uint8_t)B_in; stk[0].B0 = (uint8_t)B_in;
        stk[0].LM = (int8_t)LM_in; stk[0].fill = (int16_t)fill_in;
        stk[0].stage = 0;
    }
    __syncwarp(mask);

    while (sp >= 0) {
        CuopusScSplitFrame f_val = stk[sp];
        __syncwarp(mask);
        if (f_val.stage == 0) {
            const unsigned char *cache = m->cache.bits + __ldg(&m->cache.index[(f_val.LM + 1) * 21 + i]);
            if (f_val.LM != -1 && (int)f_val.b > (int)__ldg(&cache[__ldg(&cache[0])]) + 12 && f_val.N > 2) {
                int N = f_val.N >> 1;
                int LM = f_val.LM - 1;
                int fill = f_val.fill;
                int B0 = f_val.B0;
                if (f_val.B == 1) fill = (fill & 1) | (fill << 1);
                int B = (f_val.B + 1) >> 1;
                int b = f_val.b;
                CuopusScSplitRes sres;
                sc_decode_theta_coop(ctx, &sres, N, &b, B, B0, LM, 0, &fill);

                float mid  = (1.0f / 32768.0f) * (float)sres.imid;
                float side = (1.0f / 32768.0f) * (float)sres.iside;
                int delta = sres.delta;
                if (B0 > 1 && (sres.itheta & 0x3fff)) {
                    if (sres.itheta > 8192) delta -= delta >> (4 - LM);
                    else delta = IMIN(0, delta + ((N << BITRES) >> (5 - LM)));
                }
                int mbits = IMAX(0, IMIN(b, (b - delta) / 2));
                int sbits = b - mbits;
                ctx->remaining_bits -= sres.qalloc;
                int swap_order = (mbits < sbits) ? 1 : 0;

                if (lane == 0) {
                    CuopusScSplitFrame *f = &stk[sp];
                    f->N = (int16_t)N; f->LM = (int8_t)LM;
                    f->B = (uint8_t)B; f->fill = (int16_t)fill;
                    f->mid = mid; f->side = side;
                    f->itheta = (int16_t)sres.itheta;
                    f->mbits = (int16_t)mbits; f->sbits = (int16_t)sbits;
                    f->rem_save = ctx->remaining_bits;
                    f->swap_order = (uint8_t)swap_order;
                    f->stage = 1;

                    CuopusScSplitFrame *ch = &stk[sp + 1];
                    if (!swap_order) {
                        ch->X = f_val.X; ch->lowband = f_val.lowband;
                        ch->N = (int16_t)N; ch->b = (int16_t)mbits;
                        ch->B = (uint8_t)B; ch->B0 = (uint8_t)B;
                        ch->LM = (int8_t)LM; ch->gain = f_val.gain * mid;
                        ch->fill = (int16_t)fill;
                    } else {
                        ch->X = f_val.X + N; ch->lowband = f_val.lowband ? (f_val.lowband + N) : NULL;
                        ch->N = (int16_t)N; ch->b = (int16_t)sbits;
                        ch->B = (uint8_t)B; ch->B0 = (uint8_t)B;
                        ch->LM = (int8_t)LM; ch->gain = f_val.gain * side;
                        ch->fill = (int16_t)(fill >> B);
                    }
                    ch->stage = 0;
                }
                sp++;
                __syncwarp(mask);
            } else {
                int q = sc_bits2pulses(m, i, f_val.LM, f_val.b);
                int curr_bits = sc_pulses2bits(m, i, f_val.LM, q);
                ctx->remaining_bits -= curr_bits;
                while (ctx->remaining_bits < 0 && q > 0) {
                    ctx->remaining_bits += curr_bits;
                    q--;
                    curr_bits = sc_pulses2bits(m, i, f_val.LM, q);
                    ctx->remaining_bits -= curr_bits;
                }
                unsigned cm = 0;
                if (q != 0) {
                    int K = get_pulses(q);
                    cm = sc_alg_unquant_coop(sr, f_val.X, f_val.N, K, ctx->spread, f_val.B, ctx->ec, f_val.gain, lane, G, mask);
                } else {
                    unsigned cm_mask = (1u << f_val.B) - 1u;
                    int fill = f_val.fill & (int)cm_mask;
                    if (!fill) {
                        for (int j = lane; j < f_val.N; j += G) f_val.X[j] = 0.0f;
                        __syncwarp(mask);
                    } else {
                        if (lane == 0) {
                            if (f_val.lowband == NULL) {
                                for (int j = 0; j < f_val.N; j++) {
                                    ctx->seed = celt_lcg_rand(ctx->seed);
                                    f_val.X[j] = (float)((opus_int32)ctx->seed >> 20);
                                }
                                cm = cm_mask;
                            } else {
                                for (int j = 0; j < f_val.N; j++) {
                                    ctx->seed = celt_lcg_rand(ctx->seed);
                                    float tmp = (ctx->seed & 0x8000u) ? (1.0f / 256.0f) : (-1.0f / 256.0f);
                                    f_val.X[j] = f_val.lowband[j] + tmp;
                                }
                                cm = (unsigned)fill;
                            }
                        }
                        __syncwarp(mask);
                        cm = __shfl_sync(mask, cm, 0, G);
                        sc_renormalise_coop(f_val.X, f_val.N, f_val.gain, lane, G, mask);
                    }
                }
                ret_cm = cm;
                sp--;
            }
        } else if (f_val.stage == 1) {
            if (lane == 0) {
                CuopusScSplitFrame *f = &stk[sp];
                f->stage = 2;
                int N = f_val.N;
                if (!f_val.swap_order) {
                    f->cm0 = (uint16_t)ret_cm;
                    int reb = f_val.mbits - (f_val.rem_save - ctx->remaining_bits);
                    int sbits = f_val.sbits;
                    if (reb > (3 << BITRES) && f_val.itheta != 0) sbits += reb - (3 << BITRES);
                    CuopusScSplitFrame *ch = &stk[sp + 1];
                    ch->X = f_val.X + N; ch->lowband = f_val.lowband ? (f_val.lowband + N) : NULL;
                    ch->N = (int16_t)N; ch->b = (int16_t)sbits;
                    ch->B = f_val.B; ch->B0 = f_val.B; ch->LM = f_val.LM;
                    ch->gain = f_val.gain * f_val.side;
                    ch->fill = (int16_t)(f_val.fill >> f_val.B);
                    ch->stage = 0;
                } else {
                    f->cm0 = (uint16_t)(ret_cm << (f_val.B0 >> 1));
                    int reb = f_val.sbits - (f_val.rem_save - ctx->remaining_bits);
                    int mbits = f_val.mbits;
                    if (reb > (3 << BITRES) && f_val.itheta != 16384) mbits += reb - (3 << BITRES);
                    CuopusScSplitFrame *ch = &stk[sp + 1];
                    ch->X = f_val.X; ch->lowband = f_val.lowband;
                    ch->N = (int16_t)N; ch->b = (int16_t)mbits;
                    ch->B = f_val.B; ch->B0 = f_val.B; ch->LM = f_val.LM;
                    ch->gain = f_val.gain * f_val.mid;
                    ch->fill = f_val.fill;
                    ch->stage = 0;
                }
            }
            sp++;
            __syncwarp(mask);
        } else {
            if (!f_val.swap_order) ret_cm = (unsigned)f_val.cm0 | (ret_cm << (f_val.B0 >> 1));
            else                   ret_cm = (unsigned)f_val.cm0 | ret_cm;
            sp--;
        }
    }
    return ret_cm;
}

__device__ __noinline__ static unsigned sc_decode_band_coop(
    CuopusScBandCtx *ctx, float *X, int N, int b, int B,
    float *lowband, int LM, float *lowband_out, float gain,
    float *lowband_scratch, int fill)
{
    if (N == 1) return sc_decode_band_n1_coop(ctx, X, NULL, lowband_out);

    int lane = ctx->lane, G = ctx->G;
    unsigned mask = ctx->mask;
    int N0 = N, B0 = B;
    int longBlocks = (B0 == 1);
    int N_B = N / B;
    int tf_change = ctx->tf_change;
    int recombine = (tf_change > 0) ? tf_change : 0;
    int time_divide = 0;

    if (lowband_scratch && lowband && (recombine || ((N_B & 1) == 0 && tf_change < 0) || B0 > 1)) {
        for (int j = lane; j < N; j += G) lowband_scratch[j] = lowband[j];
        __syncwarp(mask);
        lowband = lowband_scratch;
    }

    for (int k = 0; k < recombine; k++) {
        if (lowband) sc_haar1_coop(lowband, N >> k, 1 << k, lane, G, mask);
        int lo = fill & 0xF, hi = fill >> 4;
        int bl = (lo == 0) ? 0 : ((lo < 4) ? 1 : (((lo & 3) == 0) ? 2 : 3));
        int bh = (hi == 0) ? 0 : ((hi < 4) ? 1 : (((hi & 3) == 0) ? 2 : 3));
        fill = bl | (bh << 2);
    }
    B >>= recombine;
    N_B <<= recombine;

    while ((N_B & 1) == 0 && tf_change < 0) {
        if (lowband) sc_haar1_coop(lowband, N_B, B, lane, G, mask);
        fill |= fill << B;
        B <<= 1;
        N_B >>= 1;
        time_divide++;
        tf_change++;
    }
    B0 = B;
    int N_B0 = N_B;

    if (B0 > 1 && lowband)
        sc_dec_deinterleave_hadamard_coop(lowband, ctx->S->freq, N_B >> recombine, B0 << recombine, longBlocks, lane, G, mask);

    unsigned cm = sc_decode_partition_coop(ctx, X, N, b, B, lowband, LM, gain, fill);

    if (B0 > 1)
        sc_dec_interleave_hadamard_coop(X, ctx->S->freq, N_B >> recombine, B0 << recombine, longBlocks, lane, G, mask);

    N_B = N_B0; B = B0;
    for (int k = 0; k < time_divide; k++) {
        B >>= 1; N_B <<= 1;
        cm |= cm >> B;
        sc_haar1_coop(X, N_B, B, lane, G, mask);
    }
    for (int k = 0; k < recombine; k++) {
        unsigned out_cm = 0;
        if (cm & 1u) out_cm |= 0x03u;
        if (cm & 2u) out_cm |= 0x0Cu;
        if (cm & 4u) out_cm |= 0x30u;
        if (cm & 8u) out_cm |= 0xC0u;
        cm = out_cm;
        sc_haar1_coop(X, N0 >> k, 1 << k, lane, G, mask);
    }
    B <<= recombine;

    if (lowband_out) {
        float sc = sqrtf((float)N0);
        for (int j = lane; j < N0; j += G) lowband_out[j] = sc * X[j];
        __syncwarp(mask);
    }
    return cm & ((1u << B) - 1u);
}

__device__ __noinline__ static unsigned sc_decode_band_stereo_coop(
    CuopusScBandCtx *ctx, float *X, float *Y, int N, int b, int B,
    float *lowband, int LM, float *lowband_out, float *lowband_scratch, int fill)
{
    if (N == 1) return sc_decode_band_n1_coop(ctx, X, Y, lowband_out);

    int lane = ctx->lane, G = ctx->G;
    unsigned mask = ctx->mask;
    int orig_fill = fill;
    CuopusScSplitRes sr;
    sc_decode_theta_coop(ctx, &sr, N, &b, B, B, LM, 1, &fill);
    float mid  = (1.0f / 32768.0f) * (float)sr.imid;
    float side = (1.0f / 32768.0f) * (float)sr.iside;
    unsigned cm;

    if (N == 2) {
        int sbits = (sr.itheta != 0 && sr.itheta != 16384) ? (1 << BITRES) : 0;
        int mbits = b - sbits;
        int c = (sr.itheta > 8192);
        ctx->remaining_bits -= sr.qalloc + sbits;
        float *x2 = c ? Y : X;
        float *y2 = c ? X : Y;
        int sign = 0;
        if (sbits && lane == 0) sign = (int)ec_dec_bits(ctx->ec, 1);
        sign = __shfl_sync(mask, sign, 0, G);
        sign = 1 - 2 * sign;
        cm = sc_decode_band_coop(ctx, x2, 2, mbits, B, lowband, LM, lowband_out, 1.0f, lowband_scratch, orig_fill);
        if (lane == 0) {
            y2[0] = (float)(-sign) * x2[1];
            y2[1] = (float)(sign)  * x2[0];
            float x0 = mid * X[0], x1 = mid * X[1];
            float y0 = side * Y[0], y1 = side * Y[1];
            X[0] = x0 - y0; Y[0] = x0 + y0;
            X[1] = x1 - y1; Y[1] = x1 + y1;
        }
        __syncwarp(mask);
    } else {
        int mbits = IMAX(0, IMIN(b, (b - sr.delta) / 2));
        int sbits = b - mbits;
        ctx->remaining_bits -= sr.qalloc;
        opus_int32 reb_base = ctx->remaining_bits;
        if (mbits >= sbits) {
            cm = sc_decode_band_coop(ctx, X, N, mbits, B, lowband, LM, lowband_out, 1.0f, lowband_scratch, fill);
            int reb = mbits - (reb_base - ctx->remaining_bits);
            if (reb > (3 << BITRES) && sr.itheta != 0) sbits += reb - (3 << BITRES);
            cm |= sc_decode_band_coop(ctx, Y, N, sbits, B, NULL, LM, NULL, side, NULL, fill >> B);
        } else {
            cm = sc_decode_band_coop(ctx, Y, N, sbits, B, NULL, LM, NULL, side, NULL, fill >> B);
            int reb = sbits - (reb_base - ctx->remaining_bits);
            if (reb > (3 << BITRES) && sr.itheta != 16384) mbits += reb - (3 << BITRES);
            cm |= sc_decode_band_coop(ctx, X, N, mbits, B, lowband, LM, lowband_out, 1.0f, lowband_scratch, fill);
        }
        sc_stereo_merge_coop(X, Y, mid, N, lane, G, mask);
    }
    if (sr.inv) {
        for (int j = lane; j < N; j += G) Y[j] = -Y[j];
        __syncwarp(mask);
    }
    return cm;
}

__device__ __noinline__ static void sc_decode_all_bands_coop(
    CuopusScratchSlot *S, const OpusCustomMode *m, const CuopusDecSram *sr,
    opus_uint32 *seed_io, int disable_inv, int lane, int G, unsigned mask)
{
    const opus_int16 *eBands = m->eBands;
    int end         = S->fhdr.end;
    int LM          = S->fhdr.LM;
    int C           = S->fhdr.C;
    int shortBlocks = S->fhdr.isTransient ? (1 << LM) : 0;
    int spread      = S->fhdr.spread;
    int dual_stereo = S->fhdr.dual_stereo;
    int intensity   = S->fhdr.intensity;
    int codedBands  = S->fhdr.codedBands;
    opus_int32 total_bits = S->fhdr.total_bits_q3;
    opus_int32 balance    = S->fhdr.balance;
    ec_dec *ec = &S->fhdr.dec;

    const int M = 1 << LM;
    int B = shortBlocks ? M : 1;
    float *X_ = S->X[0];
    float *Y_ = (C == 2) ? S->X[1] : NULL;
    float *norm  = S->norm[0];
    float *norm2 = S->norm[1];
    float *lowband_scratch = X_ + M * eBands[20];

    CuopusScBandCtx ctx;
    ctx.m = m; ctx.sr = sr; ctx.ec = ec; ctx.S = S;
    ctx.intensity = intensity; ctx.spread = spread;
    ctx.seed = (lane == 0) ? *seed_io : 0u;
    ctx.disable_inv = disable_inv;
    ctx.lane = lane; ctx.G = G; ctx.mask = mask;

    int lowband_offset = 0;
    int update_lowband = 1;

    for (int i = 0; i < end; i++) {
        ctx.i = i;
        int last = (i == end - 1);
        float *X = X_ + M * eBands[i];
        float *Y = Y_ ? (Y_ + M * eBands[i]) : NULL;
        int N = M * (eBands[i + 1] - eBands[i]);
        opus_int32 tell = (lane == 0) ? ec_tell_frac(ec) : 0;
        tell = __shfl_sync(mask, tell, 0, G);
        if (i != 0) balance -= tell;
        opus_int32 rem = total_bits - tell - 1;
        ctx.remaining_bits = rem;
        int b = 0;
        if (i < codedBands) {
            int cb = celt_sudiv(balance, IMIN(3, codedBands - i));
            b = IMAX(0, IMIN(16383, IMIN(rem + 1, S->pulses[i] + cb)));
        }

        if ((M * eBands[i] - N >= 0 || i == 1) && (update_lowband || lowband_offset == 0))
            lowband_offset = i;

        int tf_change = S->tf_res[i];
        ctx.tf_change = tf_change;
        if (last) lowband_scratch = NULL;

        int effective_lowband = -1;
        unsigned x_cm, y_cm;
        if (lowband_offset != 0 && (spread != SPREAD_AGGRESSIVE || B > 1 || tf_change < 0)) {
            effective_lowband = IMAX(0, M * eBands[lowband_offset] - N);
            int fs = lowband_offset;
            while (M * eBands[--fs] > effective_lowband) {}
            int fe = lowband_offset - 1;
            while (++fe < i && M * eBands[fe] < effective_lowband + N) {}
            x_cm = y_cm = 0;
            for (int fi = fs; fi < fe; fi++) {
                x_cm |= S->collapse_masks[fi * C + 0];
                y_cm |= S->collapse_masks[fi * C + C - 1];
            }
        } else {
            x_cm = y_cm = (1u << B) - 1u;
        }

        if (dual_stereo && i == intensity) {
            dual_stereo = 0;
            int n_el = M * eBands[i];
            for (int j = lane; j < n_el; j += G) norm[j] = 0.5f * (norm[j] + norm2[j]);
            __syncwarp(mask);
        }

        float *lb_out = last ? NULL : (norm + M * eBands[i]);
        if (dual_stereo) {
            x_cm = sc_decode_band_coop(&ctx, X, N, b >> 1, B,
                                       effective_lowband >= 0 ? (norm + effective_lowband) : NULL,
                                       LM, lb_out, 1.0f, lowband_scratch, (int)x_cm);
            y_cm = sc_decode_band_coop(&ctx, Y, N, b >> 1, B,
                                       effective_lowband >= 0 ? (norm2 + effective_lowband) : NULL,
                                       LM, last ? NULL : (norm2 + M * eBands[i]), 1.0f, lowband_scratch, (int)y_cm);
        } else if (Y != NULL) {
            x_cm = sc_decode_band_stereo_coop(&ctx, X, Y, N, b, B,
                                              effective_lowband >= 0 ? (norm + effective_lowband) : NULL,
                                              LM, lb_out, lowband_scratch, (int)(x_cm | y_cm));
            y_cm = x_cm;
        } else {
            x_cm = sc_decode_band_coop(&ctx, X, N, b, B,
                                       effective_lowband >= 0 ? (norm + effective_lowband) : NULL,
                                       LM, lb_out, 1.0f, lowband_scratch, (int)(x_cm | y_cm));
            y_cm = x_cm;
        }
        if (lane == 0) {
            S->collapse_masks[i * C + 0]     = (uint8_t)x_cm;
            S->collapse_masks[i * C + C - 1] = (uint8_t)y_cm;
        }
        __syncwarp(mask);
        balance += S->pulses[i] + tell;
        update_lowband = (b > (N << BITRES));
    }
    if (lane == 0) *seed_io = ctx.seed;
}

/* Native zero-ALLOC Warp-cooperative anti-collapse (exact sequential LCG seed + cooperative renormalise) */
__device__ __noinline__ static void sc_anti_collapse_coop(
    CuopusScratchSlot *S, const OpusCustomMode *m, int LM, int C, int end, opus_uint32 seed,
    int lane, int G, unsigned mask)
{
    const opus_int16 *eBands = m->eBands;
    for (int i = 0; i < end; i++) {
        int N0 = eBands[i + 1] - eBands[i];
        int depth = (int)(celt_udiv((opus_uint32)(1 + S->pulses[i]), (opus_uint32)N0) >> LM);
        float thresh = 0.5f * celt_exp2(-0.125f * (float)depth);
        float sqrt_1 = celt_rsqrt((float)(N0 << LM));
        for (int c = 0; c < C; c++) {
            float *X = S->X[c] + (eBands[i] << LM);
            int renormalize = 0;
            if (lane == 0) {
                float prev1 = S->oldLogE[c * 21 + i];
                float prev2 = S->oldLogE2[c * 21 + i];
                if (C == 1) {
                    prev1 = MAX16(prev1, S->oldLogE[21 + i]);
                    prev2 = MAX16(prev2, S->oldLogE2[21 + i]);
                }
                float Ediff = MAX32(0.0f, S->oldBandE[c * 21 + i] - MIN16(prev1, prev2));
                float r = 2.0f * celt_exp2(-Ediff);
                if (LM == 3) r *= 1.41421356f;
                r = MIN16(thresh, r) * sqrt_1;
                uint8_t cm = S->collapse_masks[i * C + c];
                for (int k = 0; k < (1 << LM); k++) {
                    if (!(cm & (1u << k))) {
                        for (int j = 0; j < N0; j++) {
                            seed = celt_lcg_rand(seed);
                            X[(j << LM) + k] = (seed & 0x8000u) ? r : -r;
                        }
                        renormalize = 1;
                    }
                }
            }
            renormalize = __shfl_sync(mask, renormalize, 0, G);
            if (renormalize) {
                __syncwarp(mask);
                sc_renormalise_coop(X, N0 << LM, 1.0f, lane, G, mask);
            }
        }
    }
}

/* ==================== Warp-Cooperative Synthesis + Online Fused Resampler ==================== */

__device__ __noinline__ static void sc_denormalise_coop(
    const OpusCustomMode *m, const float *__restrict__ X, float *__restrict__ freq,
    const float *__restrict__ bandLogE, int LM, int end, int silence,
    int lane, int G, unsigned mask)
{
    const opus_int16 *eBands = m->eBands;
    int M = 1 << LM;
    int N = 120 << LM;
    int bound = silence ? 0 : (M * (int)eBands[end]);
    if (!silence) {
        for (int i = 0; i < end; i++) {
            int j0 = M * (int)eBands[i];
            int j1 = M * (int)eBands[i + 1];
            float lg = bandLogE[i] + eMeans[i];
            float g = celt_exp2(MIN32(32.0f, lg));
            for (int j = j0 + lane; j < j1; j += G) {
                freq[j] = X[j] * g;
            }
        }
    }
    for (int j = bound + lane; j < N; j += G) {
        freq[j] = 0.0f;
    }
    __syncwarp(mask);
}

__device__ __noinline__ static void sc_fft_impl_coop(
    const kiss_fft_state *st, kiss_fft_cpx *fout,
    int lane, int G, unsigned mask)
{
    int shift = st->shift > 0 ? st->shift : 0;
    int fstride[MAXFACTORS];
    fstride[0] = 1;
    int L = 0, p, m;
    do {
        p = st->factors[2 * L];
        m = st->factors[2 * L + 1];
        fstride[L + 1] = fstride[L] * p;
        L++;
    } while (m != 1);

    const kiss_twiddle_cpx *tw = st->twiddles;
    m = st->factors[2 * L - 1];
    for (int s = L - 1; s >= 0; s--) {
        int m2 = (s != 0) ? st->factors[2 * s - 1] : 1;
        int rad = st->factors[2 * s];
        int N = fstride[s];
        int fs = N << shift;

        if (rad == 4) {
            if (m == 1) {
                for (int i = lane; i < N; i += G) {
                    kiss_fft_cpx *F = fout + 4 * i;
                    kiss_fft_cpx f0 = F[0], f1 = F[1], f2 = F[2], f3 = F[3];
                    kiss_fft_cpx s0, s1;
                    s0.r = f0.r - f2.r; s0.i = f0.i - f2.i;
                    f0.r += f2.r;       f0.i += f2.i;
                    s1.r = f1.r + f3.r; s1.i = f1.i + f3.i;
                    F[2].r = f0.r - s1.r; F[2].i = f0.i - s1.i;
                    F[0].r = f0.r + s1.r; F[0].i = f0.i + s1.i;
                    s1.r = f1.r - f3.r; s1.i = f1.i - f3.i;
                    F[1].r = s0.r + s1.i; F[1].i = s0.i - s1.r;
                    F[3].r = s0.r - s1.i; F[3].i = s0.i + s1.r;
                }
            } else {
                int total = N * m;
                int mm2 = 2 * m, mm3 = 3 * m;
                for (int idx = lane; idx < total; idx += G) {
                    int i = idx / m;
                    int j = idx - i * m;
                    kiss_fft_cpx *F = fout + i * m2 + j;
                    kiss_twiddle_cpx w1 = tw[j * fs];
                    kiss_twiddle_cpx w2 = tw[2 * j * fs];
                    kiss_twiddle_cpx w3 = tw[3 * j * fs];
                    kiss_fft_cpx f0 = F[0], s0, s1, s2, s3, s4, s5;
                    C_MUL(s0, F[m],   w1);
                    C_MUL(s1, F[mm2], w2);
                    C_MUL(s2, F[mm3], w3);
                    s5.r = f0.r - s1.r; s5.i = f0.i - s1.i;
                    f0.r += s1.r;       f0.i += s1.i;
                    s3.r = s0.r + s2.r; s3.i = s0.i + s2.i;
                    s4.r = s0.r - s2.r; s4.i = s0.i - s2.i;
                    F[mm2].r = f0.r - s3.r; F[mm2].i = f0.i - s3.i;
                    F[0].r   = f0.r + s3.r; F[0].i   = f0.i + s3.i;
                    F[m].r   = s5.r + s4.i; F[m].i   = s5.i - s4.r;
                    F[mm3].r = s5.r - s4.i; F[mm3].i = s5.i + s4.r;
                }
            }
        } else if (rad == 2) {
            if (m == 1) {
                for (int i = lane; i < N; i += G) {
                    kiss_fft_cpx *F = fout + 2 * i;
                    kiss_fft_cpx f0 = F[0], f1 = F[1];
                    F[0].r = f0.r + f1.r; F[0].i = f0.i + f1.i;
                    F[1].r = f0.r - f1.r; F[1].i = f0.i - f1.i;
                }
            } else {
                const float tw4 = 0.7071067812f;
                int total = N * 4;
                for (int idx = lane; idx < total; idx += G) {
                    int i = idx >> 2;
                    int j = idx & 3;
                    kiss_fft_cpx *F1 = fout + 8 * i + j;
                    kiss_fft_cpx *F2 = F1 + 4;
                    kiss_fft_cpx a = *F1, b = *F2, t;
                    if (j == 0)      { t = b; }
                    else if (j == 1) { t.r = (b.r + b.i) * tw4; t.i = (b.i - b.r) * tw4; }
                    else if (j == 2) { t.r = b.i;               t.i = -b.r; }
                    else             { t.r = (b.i - b.r) * tw4; t.i = -(b.i + b.r) * tw4; }
                    F1->r = a.r + t.r; F1->i = a.i + t.i;
                    F2->r = a.r - t.r; F2->i = a.i - t.i;
                }
            }
        } else if (rad == 3) {
            float epi3i = tw[fs * m].i;
            int total = N * m;
            int mm2 = 2 * m;
            for (int idx = lane; idx < total; idx += G) {
                int i = idx / m;
                int j = idx - i * m;
                kiss_fft_cpx *F = fout + i * m2 + j;
                kiss_twiddle_cpx w1 = tw[j * fs];
                kiss_twiddle_cpx w2 = tw[2 * j * fs];
                kiss_fft_cpx f0 = F[0], s1, s2, s3, s0;
                C_MUL(s1, F[m],   w1);
                C_MUL(s2, F[mm2], w2);
                s3.r = s1.r + s2.r; s3.i = s1.i + s2.i;
                s0.r = (s1.r - s2.r) * epi3i;
                s0.i = (s1.i - s2.i) * epi3i;
                float mr = f0.r - 0.5f * s3.r;
                float mi = f0.i - 0.5f * s3.i;
                F[0].r   = f0.r + s3.r; F[0].i   = f0.i + s3.i;
                F[mm2].r = mr + s0.i;   F[mm2].i = mi - s0.r;
                F[m].r   = mr - s0.i;   F[m].i   = mi + s0.r;
            }
        } else if (rad == 5) {
            kiss_twiddle_cpx ya = tw[fs * m];
            kiss_twiddle_cpx yb = tw[2 * fs * m];
            int total = N * m;
            for (int idx = lane; idx < total; idx += G) {
                int i = idx / m;
                int u = idx - i * m;
                kiss_fft_cpx *F = fout + i * m2 + u;
                kiss_fft_cpx s0 = F[0], s1, s2, s3, s4;
                C_MUL(s1, F[m],     tw[u * fs]);
                C_MUL(s2, F[2 * m], tw[2 * u * fs]);
                C_MUL(s3, F[3 * m], tw[3 * u * fs]);
                C_MUL(s4, F[4 * m], tw[4 * u * fs]);
                kiss_fft_cpx s7  = { s1.r + s4.r, s1.i + s4.i };
                kiss_fft_cpx s10 = { s1.r - s4.r, s1.i - s4.i };
                kiss_fft_cpx s8  = { s2.r + s3.r, s2.i + s3.i };
                kiss_fft_cpx s9  = { s2.r - s3.r, s2.i - s3.i };
                F[0].r = s0.r + s7.r + s8.r;
                F[0].i = s0.i + s7.i + s8.i;
                float s5r  = s0.r + s7.r * ya.r + s8.r * yb.r;
                float s5i  = s0.i + s7.i * ya.r + s8.i * yb.r;
                float s6r  = s10.i * ya.i + s9.i * yb.i;
                float s6i  = -(s10.r * ya.i + s9.r * yb.i);
                F[m].r     = s5r - s6r; F[m].i     = s5i - s6i;
                F[4 * m].r = s5r + s6r; F[4 * m].i = s5i + s6i;
                float s11r = s0.r + s7.r * yb.r + s8.r * ya.r;
                float s11i = s0.i + s7.i * yb.r + s8.i * ya.r;
                float s12r = s9.i * ya.i - s10.i * yb.i;
                float s12i = s10.r * yb.i - s9.r * ya.i;
                F[2 * m].r = s11r + s12r; F[2 * m].i = s11i + s12i;
                F[3 * m].r = s11r - s12r; F[3 * m].i = s11i - s12i;
            }
        }
        __syncwarp(mask);
        m = m2;
    }
}

__device__ __noinline__ static void sc_mdct_backward_coop(
    const mdct_lookup *l, const float *__restrict__ in, float *__restrict__ out,
    const float *__restrict__ window, int shift, int stride,
    int lane, int G, unsigned mask)
{
    int N = l->n;
    const float *trig = l->trig;
    for (int i = 0; i < shift; i++) {
        N >>= 1;
        trig += N;
    }
    int N2 = N >> 1;
    int N4 = N >> 2;
    const opus_int16 *bitrev = l->kfft[shift]->bitrev;
    float *yp = out + 60;

    for (int i = lane; i < N4; i += G) {
        int rev = (int)bitrev[i];
        float x1 = in[2 * i * stride];
        float x2 = in[(N2 - 1 - 2 * i) * stride];
        float t0 = trig[i];
        float t1 = trig[N4 + i];
        yp[2 * rev + 1] = x2 * t0 + x1 * t1;
        yp[2 * rev]     = x1 * t0 - x2 * t1;
    }
    __syncwarp(mask);

    sc_fft_impl_coop(l->kfft[shift], (kiss_fft_cpx *)yp, lane, G, mask);

    int half = (N4 + 1) >> 1;
    for (int i = lane; i < half; i += G) {
        float *p0 = yp + 2 * i;
        float *p1 = yp + N2 - 2 - 2 * i;
        float re0 = p0[1], im0 = p0[0];
        float re1 = p1[1], im1 = p1[0];
        float t0 = trig[i], t1 = trig[N4 + i];
        p0[0] = re0 * t0 + im0 * t1;
        p1[1] = re0 * t1 - im0 * t0;
        float u0 = trig[N4 - i - 1], u1 = trig[N2 - i - 1];
        p1[0] = re1 * u0 + im1 * u1;
        p0[1] = re1 * u1 - im1 * u0;
    }
    __syncwarp(mask);

    for (int i = lane; i < 60; i += G) {
        float x1 = out[119 - i];
        float x2 = out[i];
        float w1 = window[i];
        float w2 = window[119 - i];
        out[i]       = w2 * x2 - w1 * x1;
        out[119 - i] = w1 * x2 + w2 * x1;
    }
    __syncwarp(mask);
}

__device__ __noinline__ static void sc_comb_filter_coop(
    float *out0, float *out1, int CC,
    int T0, int T1, int N, float g0, float g1, int tapset0, int tapset1,
    const float *__restrict__ window, int overlap,
    int lane, int G, unsigned mask)
{
    if ((g0 == 0.0f && g1 == 0.0f) || N <= 0) return;
    static const float gains[3][3] = {
        { 0.3066406250f, 0.2170410156f, 0.1296386719f },
        { 0.4638671875f, 0.2680664062f, 0.0f },
        { 0.7998046875f, 0.1000976562f, 0.0f }
    };
    T0 = IMAX(T0, COMBFILTER_MINPERIOD);
    T1 = IMAX(T1, COMBFILTER_MINPERIOD);
    float g00 = g0 * gains[tapset0][0];
    float g01 = g0 * gains[tapset0][1];
    float g02 = g0 * gains[tapset0][2];
    float g10 = g1 * gains[tapset1][0];
    float g11 = g1 * gains[tapset1][1];
    float g12 = g1 * gains[tapset1][2];
    if (g0 == g1 && T0 == T1 && tapset0 == tapset1) overlap = 0;

    int step = (G < 12) ? G : 12;
    int dual = (CC == 2 && G >= 24) ? 1 : 0;
    int ch_iters = dual ? 1 : CC;

    for (int ci = 0; ci < ch_iters; ci++) {
        int c = dual ? (lane >= 12 ? 1 : 0) : ci;
        int off = dual ? (lane - c * 12) : lane;
        int active = dual ? (lane < 24) : (lane < step);
        float *x = (c == 0) ? out0 : out1;

        for (int base = 0; base < overlap; base += step) {
            if (active && base + off < overlap) {
                int i = base + off;
                float w = window[i];
                float f = w * w;
                float nf = 1.0f - f;
                float v = x[i]
                    + (nf * g00) * x[i - T0]
                    + (nf * g01) * (x[i - T0 + 1] + x[i - T0 - 1])
                    + (nf * g02) * (x[i - T0 + 2] + x[i - T0 - 2])
                    + (f  * g10) * x[i - T1]
                    + (f  * g11) * (x[i - T1 + 1] + x[i - T1 - 1])
                    + (f  * g12) * (x[i - T1 + 2] + x[i - T1 - 2]);
                x[i] = v;
            }
            __syncwarp(mask);
        }
        if (g1 != 0.0f) {
            for (int base = overlap; base < N; base += step) {
                if (active && base + off < N) {
                    int i = base + off;
                    x[i] = x[i]
                        + g10 * x[i - T1]
                        + g11 * (x[i - T1 + 1] + x[i - T1 - 1])
                        + g12 * (x[i - T1 + 2] + x[i - T1 - 2]);
                }
                __syncwarp(mask);
            }
        }
    }
}

/* Warp-cooperative online Kaiser FIR resampler step (44.1k / 24k / 16k; 0.0 ULP vs full-buffer FIR!) */
__device__ __noinline__ static void sc_online_resample_step_coop(
    CuopusOnlineRsState *rs, float rs_win[2][1024],
    int CC, int mode_out, const cu_chain_out_desc *desc,
    int lane, int G, unsigned mask)
{
    int64_t m_cur = rs->m_cur;
    int64_t m_end = rs->m_end;
    if (m_cur >= m_end) return;

    int64_t in_frames  = (int64_t)desc->tot_frames;
    int64_t out_frames = (int64_t)desc->out_frames;
    int64_t win_t0     = rs->win_t0;
    int     win_len    = rs->win_len;
    int64_t cur_end    = win_t0 + (int64_t)win_len;

    int64_t m_ready = m_cur;
    if (cur_end >= rs->hi_in) {
        m_ready = m_end;
    } else if (mode_out == MODE_F32_44K1) {
        if (cur_end >= 20) {
            int64_t mr = ((cur_end - 20) * 147 + 146) / 160 + 1;
            m_ready = (mr < m_cur) ? m_cur : ((mr < m_end) ? mr : m_end);
        }
    } else if (mode_out == MODE_F32_24K) {
        if (cur_end >= 25) {
            int64_t mr = (cur_end - 25) / 2 + 1;
            m_ready = (mr < m_cur) ? m_cur : ((mr < m_end) ? mr : m_end);
        }
    } else {
        if (cur_end >= 25) {
            int64_t mr = (cur_end - 25) / 3 + 1;
            m_ready = (mr < m_cur) ? m_cur : ((mr < m_end) ? mr : m_end);
        }
    }

    if (m_ready <= m_cur) return;

    float *dst_base = (float *)desc->dst_ptr;
    const float *__restrict__ taps44 = cuopus_rs44_taps_ptr;

    for (int c = 0; c < CC; c++) {
        const float *__restrict__ sw = rs_win[c];
        float *__restrict__ dst_ch = dst_base + (size_t)c * (size_t)out_frames;

        if (mode_out == MODE_F32_44K1) {
            for (int64_t m = m_cur + lane; m < m_ready; m += G) {
                uint64_t unum = (uint64_t)m * (uint64_t)RS44_DOWN;
                uint64_t uq   = __umul64hi(unum, 0xDEE95C4CA037BA58ULL) >> 7;
                int r         = (int)(unum - uq * (uint64_t)RS44_UP);
                int64_t b_in  = (int64_t)uq - RS44_HALF + 1;
                float acc = 0.0f;
                if (b_in >= 0 && b_in + RS44_TAPS <= in_frames) {
                    const float *s = sw + (b_in - win_t0);
                    #pragma unroll
                    for (int j = 0; j < RS44_TAPS; j++) {
                        acc = fmaf(__ldg(&taps44[j * RS44_UP + r]), s[j], acc);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < RS44_TAPS; j++) {
                        int64_t t = b_in + j;
                        float v = (t >= 0 && t < in_frames) ? sw[t - win_t0] : 0.0f;
                        acc = fmaf(__ldg(&taps44[j * RS44_UP + r]), v, acc);
                    }
                }
                dst_ch[m] = acc;
            }
        } else if (mode_out == MODE_F32_24K) {
            for (int64_t m = m_cur + lane; m < m_ready; m += G) {
                int64_t b_in = 2 * m - RS24_PAD;
                float acc = 0.0f;
                if (b_in >= 0 && b_in + RS24_TAPS <= in_frames) {
                    const float *s = sw + (b_in - win_t0);
                    #pragma unroll
                    for (int j = 0; j < RS24_TAPS; j++) acc = fmaf(cuopus_rs24_taps[j], s[j], acc);
                } else {
                    #pragma unroll
                    for (int j = 0; j < RS24_TAPS; j++) {
                        int64_t t = b_in + j;
                        float v = (t >= 0 && t < in_frames) ? sw[t - win_t0] : 0.0f;
                        acc = fmaf(cuopus_rs24_taps[j], v, acc);
                    }
                }
                dst_ch[m] = acc;
            }
        } else {
            for (int64_t m = m_cur + lane; m < m_ready; m += G) {
                int64_t b_in = 3 * m - RS16_PAD;
                float acc = 0.0f;
                if (b_in >= 0 && b_in + RS16_TAPS <= in_frames) {
                    const float *s = sw + (b_in - win_t0);
                    #pragma unroll
                    for (int j = 0; j < RS16_TAPS; j++) acc = fmaf(cuopus_rs16_taps[j], s[j], acc);
                } else {
                    #pragma unroll
                    for (int j = 0; j < RS16_TAPS; j++) {
                        int64_t t = b_in + j;
                        float v = (t >= 0 && t < in_frames) ? sw[t - win_t0] : 0.0f;
                        acc = fmaf(cuopus_rs16_taps[j], v, acc);
                    }
                }
                dst_ch[m] = acc;
            }
        }
    }
    __syncwarp(mask);

    if (m_ready < m_end) {
        int64_t u_next;
        int pad_l;
        if (mode_out == MODE_F32_44K1) {
            uint64_t unum = (uint64_t)m_ready * (uint64_t)RS44_DOWN;
            u_next = (int64_t)(__umul64hi(unum, 0xDEE95C4CA037BA58ULL) >> 7);
            pad_l  = RS44_HALF - 1; /* 18 */
        } else if (mode_out == MODE_F32_24K) {
            u_next = 2 * m_ready;
            pad_l  = RS24_PAD;
        } else {
            u_next = 3 * m_ready;
            pad_l  = RS16_PAD;
        }
        int64_t need_lo = (u_next > pad_l) ? (u_next - pad_l) : 0;
        if (need_lo > cur_end) need_lo = cur_end;
        if (need_lo > win_t0) {
            int drop  = (int)(need_lo - win_t0);
            int rem_w = win_len - drop;
            for (int c = 0; c < CC; c++) {
                float *rw = rs_win[c];
                for (int base = 0; base < rem_w; base += G) {
                    int idx = base + lane;
                    float v = (idx < rem_w) ? rw[idx + drop] : 0.0f;
                    __syncwarp(mask);
                    if (idx < rem_w) rw[idx] = v;
                    __syncwarp(mask);
                }
            }
            win_t0  = need_lo;
            win_len = rem_w;
        }
    }
    if (lane == 0) {
        rs->m_cur   = m_ready;
        rs->win_t0  = win_t0;
        rs->win_len = win_len;
    }
    __syncwarp(mask);
}

__device__ __noinline__ static void sc_synth_and_emit_coop(
    CuopusScratchSlot *S, const OpusCustomMode *m, int LM, int C, int CC,
    int isTransient, int effEnd, int silence,
    int p_old, float g_old, int t_old,
    int p_cur, float g_cur, int t_cur,
    int new_pitch, float new_gain, int new_tapset,
    float *preemph_mem, float gain_scale, int soft_clip, float *softclip_mem,
    unsigned frames, int mode_out, const cu_chain_out_desc *desc,
    int lane, int G, unsigned mask)
{
    const int N     = 120 << LM;
    const int B     = isTransient ? (1 << LM) : 1;
    const int NB    = isTransient ? 120 : N;
    const int shift = isTransient ? 3 : (3 - LM);
    float *out_syn[2] = {
        S->decode_mem[0] + (DECODE_BUFFER_SIZE - N),
        S->decode_mem[1] + (DECODE_BUFFER_SIZE - N)
    };

    /* 1. Race-free strip-mined shift of decode_mem in steps of N (>= 120) */
    int total_move = DECODE_BUFFER_SIZE - N + 120;
    for (int c = 0; c < CC; c++) {
        float *dm = S->decode_mem[c];
        for (int base = 0; base < total_move; base += N) {
            int lim = (base + N < total_move) ? (base + N) : total_move;
            for (int i = base + lane; i < lim; i += G) dm[i] = dm[i + N];
            __syncwarp(mask);
        }
    }

    /* 2. Coalesced denormalise + Warp-cooperative IMDCT */
    if (CC == 2 && C == 1) {
        sc_denormalise_coop(m, S->X[0], S->freq, S->oldBandE, LM, effEnd, silence, lane, G, mask);
        float *freq2 = out_syn[1] + 60;
        for (int i = lane; i < N; i += G) freq2[i] = S->freq[i];
        __syncwarp(mask);
        for (int b = 0; b < B; b++)
            sc_mdct_backward_coop(&m->mdct, &freq2[b], out_syn[0] + NB * b, m->window, shift, B, lane, G, mask);
        for (int b = 0; b < B; b++)
            sc_mdct_backward_coop(&m->mdct, &S->freq[b], out_syn[1] + NB * b, m->window, shift, B, lane, G, mask);
    } else if (CC == 1 && C == 2) {
        float *freq2 = S->decode_mem[1]; /* unused ch 1 decode_mem >= 960 floats */
        sc_denormalise_coop(m, S->X[0], S->freq, S->oldBandE, LM, effEnd, silence, lane, G, mask);
        sc_denormalise_coop(m, S->X[1], freq2, S->oldBandE + 21, LM, effEnd, silence, lane, G, mask);
        for (int i = lane; i < N; i += G) S->freq[i] = 0.5f * (S->freq[i] + freq2[i]);
        __syncwarp(mask);
        for (int b = 0; b < B; b++)
            sc_mdct_backward_coop(&m->mdct, &S->freq[b], out_syn[0] + NB * b, m->window, shift, B, lane, G, mask);
    } else {
        for (int c = 0; c < CC; c++) {
            sc_denormalise_coop(m, S->X[c], S->freq, S->oldBandE + c * 21, LM, effEnd, silence, lane, G, mask);
            for (int b = 0; b < B; b++)
                sc_mdct_backward_coop(&m->mdct, &S->freq[b], out_syn[c] + NB * b, m->window, shift, B, lane, G, mask);
        }
    }

    /* 3. Warp-cooperative comb postfilter (exact LM == 0 vs LM != 0 semantics) */
    sc_comb_filter_coop(out_syn[0], out_syn[1], CC, p_old, p_cur, 120, g_old, g_cur, t_old, t_cur, m->window, 120, lane, G, mask);
    if (LM != 0) {
        sc_comb_filter_coop(out_syn[0] + 120, out_syn[1] + 120, CC, p_cur, new_pitch, N - 120, g_cur, new_gain, t_cur, new_tapset, m->window, 120, lane, G, mask);
    }

    /* 4. Warp-scan Hillis-Steele deemphasis + direct emit / online fused Kaiser FIR resample */
    const float coef0 = m->preemph[0];
    const float sc    = (1.0f / 32768.0f) * gain_scale;

    if (mode_out == MODE_F32_48K) {
        unsigned trim     = desc->trim;
        unsigned keep     = desc->keep;
        unsigned pkt_f1   = frames + (unsigned)N;
        unsigned keep_end = trim + keep;
        int emit_any = (keep != 0u && pkt_f1 > trim && frames < keep_end);
        unsigned ov0 = (frames > trim) ? frames : trim;
        unsigned ov1 = (pkt_f1 < keep_end) ? pkt_f1 : keep_end;
        unsigned k0  = emit_any ? (ov0 - frames) : (unsigned)N;
        unsigned k1  = emit_any ? (ov1 - frames) : (unsigned)N;
        size_t out_f = (size_t)desc->chain_f0 + (emit_any ? (size_t)(ov0 - trim) : 0u);
        size_t tot_f = (size_t)desc->tot_frames;

        for (int c = 0; c < CC; c++) {
            const float *src = out_syn[c];
            float mem = preemph_mem[c];
            float *d_planar = (float *)desc->dst_ptr + (size_t)c * tot_f + out_f;
            for (int base = 0; base < N; base += G) {
                int j = base + lane;
                float v = (j < N) ? (src[j] + VERY_SMALL) : 0.0f;
                if (lane == 0) v += mem;
                float a = coef0;
                for (int d = 1; d < G; d <<= 1) {
                    float up = __shfl_up_sync(mask, v, d, G);
                    if (lane >= d) v = fmaf(a, up, v);
                    a *= a;
                }
                int last_lane = (N - base < G) ? (N - base - 1) : (G - 1);
                mem = coef0 * __shfl_sync(mask, v, last_lane, G);
                if (emit_any && (unsigned)j >= k0 && (unsigned)j < k1) {
                    d_planar[(unsigned)j - k0] = v * sc;
                }
            }
            if (lane == 0) preemph_mem[c] = mem;
        }
    } else if (mode_out == MODE_S16_48K) {
        unsigned trim     = desc->trim;
        unsigned keep     = desc->keep;
        unsigned pkt_f1   = frames + (unsigned)N;
        unsigned keep_end = trim + keep;
        int emit_any = (keep != 0u && pkt_f1 > trim && frames < keep_end);
        unsigned ov0 = (frames > trim) ? frames : trim;
        unsigned ov1 = (pkt_f1 < keep_end) ? pkt_f1 : keep_end;
        unsigned k0  = emit_any ? (ov0 - frames) : (unsigned)N;
        unsigned k1  = emit_any ? (ov1 - frames) : (unsigned)N;
        size_t out_f = (size_t)desc->chain_f0 + (emit_any ? (size_t)(ov0 - trim) : 0u);
        float *pkt_pcm = &S->rs_win[0][0];

        for (int c = 0; c < CC; c++) {
            const float *src = out_syn[c];
            float mem = preemph_mem[c];
            for (int base = 0; base < N; base += G) {
                int j = base + lane;
                float v = (j < N) ? (src[j] + VERY_SMALL) : 0.0f;
                if (lane == 0) v += mem;
                float a = coef0;
                for (int d = 1; d < G; d <<= 1) {
                    float up = __shfl_up_sync(mask, v, d, G);
                    if (lane >= d) v = fmaf(a, up, v);
                    a *= a;
                }
                int last_lane = (N - base < G) ? (N - base - 1) : (G - 1);
                mem = coef0 * __shfl_sync(mask, v, last_lane, G);
                if (j < N) pkt_pcm[j * CC + c] = v * sc;
            }
            if (lane == 0) preemph_mem[c] = mem;
        }
        __syncwarp(mask);
        if (soft_clip && lane == 0) opus_pcm_soft_clip(pkt_pcm, N, CC, softclip_mem);
        __syncwarp(mask);
        if (emit_any) {
            int16_t *dst = (int16_t *)desc->dst_ptr + out_f * (size_t)CC;
            const float *src = pkt_pcm + (size_t)k0 * (size_t)CC;
            unsigned n_el = (k1 - k0) * (unsigned)CC;
            for (unsigned i = (unsigned)lane; i < n_el; i += (unsigned)G) {
                dst[i] = FLOAT2INT16(src[i]);
            }
        }
    } else {
        /* Online fused Kaiser FIR resampler (44.1 kHz, 24 kHz, 16 kHz) -> 0 B d_cat! */
        int rs_act = S->rs.active;
        int64_t f_t0  = (int64_t)desc->chain_f0 + (int64_t)frames - (int64_t)desc->trim;
        int64_t f_t1  = f_t0 + (int64_t)N;
        int64_t lo_in = S->rs.lo_in;
        int64_t hi_in = S->rs.hi_in;
        int64_t ov0   = (f_t0 > lo_in) ? f_t0 : lo_in;
        int64_t ov1   = (f_t1 < hi_in) ? f_t1 : hi_in;
        int push_any  = (rs_act && ov1 > ov0);
        int j0        = push_any ? (int)(ov0 - f_t0) : N;
        int j1        = push_any ? (int)(ov1 - f_t0) : N;
        int w_pos     = S->rs.win_len;

        for (int c = 0; c < CC; c++) {
            const float *src = out_syn[c];
            float mem = preemph_mem[c];
            float *rw = S->rs_win[c] + w_pos;
            for (int base = 0; base < N; base += G) {
                int j = base + lane;
                float v = (j < N) ? (src[j] + VERY_SMALL) : 0.0f;
                if (lane == 0) v += mem;
                float a = coef0;
                for (int d = 1; d < G; d <<= 1) {
                    float up = __shfl_up_sync(mask, v, d, G);
                    if (lane >= d) v = fmaf(a, up, v);
                    a *= a;
                }
                int last_lane = (N - base < G) ? (N - base - 1) : (G - 1);
                mem = coef0 * __shfl_sync(mask, v, last_lane, G);
                if (push_any && j >= j0 && j < j1) {
                    rw[j - j0] = v * sc;
                }
            }
            if (lane == 0) preemph_mem[c] = mem;
        }
        if (push_any) {
            if (lane == 0) S->rs.win_len = w_pos + (j1 - j0);
            __syncwarp(mask);
            sc_online_resample_step_coop(&S->rs, S->rs_win, CC, mode_out, desc, lane, G, mask);
        }
    }
    __syncwarp(mask);
}

/* Zero-ALLOC SRAM-backed decode bit-allocation (generalized to LM = 0..3) */
__device__ __noinline__ static int sc_compute_allocation(
    CuopusScratchSlot *S, const OpusCustomMode *m, int end, int LM,
    int alloc_trim, int *intensity, int *dual_stereo,
    opus_int32 total, opus_int32 *out_balance, int C, ec_dec *ec)
{
    const opus_int16 *eBands = m->eBands;
    const unsigned char *alloc_vec = m->allocVectors;
    int *bits1 = S->alloc_scratch[0];
    int *bits2 = S->alloc_scratch[1];
    int *thresh = S->alloc_scratch[2];
    int *trim_off = S->alloc_scratch[3];

    total = IMAX(total, 0);
    int skip_start = 0;
    int skip_rsv = (total >= (1 << BITRES)) ? (1 << BITRES) : 0;
    total -= skip_rsv;

    int intensity_rsv = 0, dual_stereo_rsv = 0;
    if (C == 2) {
        intensity_rsv = LOG2_FRAC_TABLE[end];
        if (intensity_rsv > total) intensity_rsv = 0;
        else {
            total -= intensity_rsv;
            dual_stereo_rsv = (total >= (1 << BITRES)) ? (1 << BITRES) : 0;
            total -= dual_stereo_rsv;
        }
    }

    for (int j = 0; j < end; j++) {
        int nb = eBands[j + 1] - eBands[j];
        thresh[j] = IMAX(C << BITRES, (3 * nb << LM << BITRES) >> 4);
        int to = (C * nb * (alloc_trim - 5 - LM) * (end - j - 1) * (1 << (LM + BITRES))) >> 6;
        if ((nb << LM) == 1) to -= C << BITRES;
        trim_off[j] = to;
    }

    int lo = 1, hi = 10;
    do {
        int done = 0, psum = 0;
        int mid = (lo + hi) >> 1;
        for (int j = end - 1; j >= 0; j--) {
            int nb = eBands[j + 1] - eBands[j];
            int bj = (C * nb * (int)__ldg(&alloc_vec[mid * 21 + j]) << LM) >> 2;
            if (bj > 0) bj = IMAX(0, bj + trim_off[j]);
            bj += S->offsets[j];
            if (bj >= thresh[j] || done) {
                done = 1;
                psum += IMIN(bj, S->cap[j]);
            } else if (bj >= (C << BITRES)) {
                psum += (C << BITRES);
            }
        }
        if (psum > total) hi = mid - 1;
        else lo = mid + 1;
    } while (lo <= hi);
    hi = lo--;

    for (int j = 0; j < end; j++) {
        int nb = eBands[j + 1] - eBands[j];
        int b1 = (C * nb * (int)__ldg(&alloc_vec[lo * 21 + j]) << LM) >> 2;
        int b2 = (hi >= 11) ? S->cap[j] : ((C * nb * (int)__ldg(&alloc_vec[hi * 21 + j]) << LM) >> 2);
        if (b1 > 0) b1 = IMAX(0, b1 + trim_off[j]);
        if (b2 > 0) b2 = IMAX(0, b2 + trim_off[j]);
        if (lo > 0) b1 += S->offsets[j];
        b2 += S->offsets[j];
        if (S->offsets[j] > 0) skip_start = j;
        b2 = IMAX(0, b2 - b1);
        bits1[j] = b1;
        bits2[j] = b2;
    }

    int alloc_floor = C << BITRES;
    int stereo = C > 1;
    int logM = LM << BITRES;
    int ilo = 0, ihi = 1 << ALLOC_STEPS;
    for (int i = 0; i < ALLOC_STEPS; i++) {
        int mid = (ilo + ihi) >> 1;
        opus_int32 psum = 0;
        int done = 0;
        for (int j = end - 1; j >= 0; j--) {
            int tmp = bits1[j] + ((mid * (opus_int32)bits2[j]) >> ALLOC_STEPS);
            if (tmp >= thresh[j] || done) {
                done = 1;
                psum += IMIN(tmp, S->cap[j]);
            } else if (tmp >= alloc_floor) {
                psum += alloc_floor;
            }
        }
        if (psum > total) ihi = mid;
        else ilo = mid;
    }

    opus_int32 psum = 0;
    int done = 0;
    for (int j = end - 1; j >= 0; j--) {
        int tmp = bits1[j] + (((opus_int32)ilo * bits2[j]) >> ALLOC_STEPS);
        if (tmp < thresh[j] && !done) tmp = (tmp >= alloc_floor) ? alloc_floor : 0;
        else done = 1;
        tmp = IMIN(tmp, S->cap[j]);
        S->pulses[j] = tmp;
        psum += tmp;
    }

    int codedBands = end;
    for (;; codedBands--) {
        int j = codedBands - 1;
        if (j <= skip_start) { total += skip_rsv; break; }
        opus_int32 left = total - psum;
        opus_int32 percoeff = celt_udiv(left, eBands[codedBands]);
        left -= eBands[codedBands] * percoeff;
        int rem = IMAX((int)left - eBands[j], 0);
        int bw = eBands[codedBands] - eBands[j];
        int bb = S->pulses[j] + (int)percoeff * bw + rem;
        if (bb >= IMAX((int)thresh[j], alloc_floor + (1 << BITRES))) {
            if (ec_dec_bit_logp(ec, 1)) break;
            psum += 1 << BITRES;
            bb -= 1 << BITRES;
        }
        psum -= S->pulses[j] + intensity_rsv;
        if (intensity_rsv > 0) intensity_rsv = LOG2_FRAC_TABLE[j];
        psum += intensity_rsv;
        if (bb >= alloc_floor) { psum += alloc_floor; S->pulses[j] = alloc_floor; }
        else S->pulses[j] = 0;
    }

    if (intensity_rsv > 0) *intensity = (int)ec_dec_uint(ec, (unsigned)(codedBands + 1));
    else *intensity = 0;
    if (*intensity <= 0) { total += dual_stereo_rsv; dual_stereo_rsv = 0; }
    *dual_stereo = (dual_stereo_rsv > 0) ? ec_dec_bit_logp(ec, 1) : 0;

    opus_int32 left = total - psum;
    opus_int32 percoeff = celt_udiv(left, eBands[codedBands]);
    left -= eBands[codedBands] * percoeff;
    for (int j = 0; j < codedBands; j++) S->pulses[j] += (int)percoeff * (eBands[j + 1] - eBands[j]);
    for (int j = 0; j < codedBands; j++) {
        int tmp = (int)IMIN(left, eBands[j + 1] - eBands[j]);
        S->pulses[j] += tmp;
        left -= tmp;
    }

    opus_int32 balance = 0;
    for (int j = 0; j < codedBands; j++) {
        int N = (eBands[j + 1] - eBands[j]) << LM;
        opus_int32 bit = (opus_int32)S->pulses[j] + balance;
        opus_int32 excess;
        if (N > 1) {
            excess = MAX32(bit - S->cap[j], 0);
            S->pulses[j] = bit - excess;
            int den = C * N + ((C == 2 && N > 2 && !*dual_stereo && j < *intensity) ? 1 : 0);
            int NClogN = den * (__ldg(&m->logN[j]) + logM);
            int offset = (NClogN >> 1) - den * FINE_OFFSET;
            if (N == 2) offset += (den << BITRES) >> 2;
            if (S->pulses[j] + offset < (den * 2 << BITRES)) offset += NClogN >> 2;
            else if (S->pulses[j] + offset < (den * 3 << BITRES)) offset += NClogN >> 3;
            int eb = IMAX(0, S->pulses[j] + offset + (den << (BITRES - 1)));
            eb = (int)(celt_udiv(eb, den) >> BITRES);
            if (C * eb > (S->pulses[j] >> BITRES)) eb = S->pulses[j] >> stereo >> BITRES;
            eb = IMIN(eb, MAX_FINE_BITS);
            S->fine_priority[j] = (eb * (den << BITRES) >= S->pulses[j] + offset);
            S->pulses[j] -= C * eb << BITRES;
            S->fine_quant[j] = eb;
        } else {
            excess = MAX32(0, bit - (C << BITRES));
            S->pulses[j] = bit - excess;
            S->fine_quant[j] = 0;
            S->fine_priority[j] = 1;
        }
        if (excess > 0) {
            int extra_fine = IMIN(excess >> (stereo + BITRES), MAX_FINE_BITS - S->fine_quant[j]);
            S->fine_quant[j] += extra_fine;
            int extra_bits = extra_fine * C << BITRES;
            S->fine_priority[j] = (extra_bits >= excess - balance);
            excess -= extra_bits;
        }
        balance = excess;
    }
    *out_balance = balance;
    for (int j = codedBands; j < end; j++) {
        S->fine_quant[j] = S->pulses[j] >> stereo >> BITRES;
        S->pulses[j] = 0;
        S->fine_priority[j] = (S->fine_quant[j] < 1);
    }
    return codedBands;
}

/* Phase A (lane 0 only, zero spills): Frame header + coarse/fine energy + bit allocation */
__device__ __noinline__ static int sc_dec_header_alloc_lane0(
    CuopusScratchSlot *S, const OpusCustomMode *m,
    const unsigned char *frame_ptr, int len, unsigned char toc)
{
    if (len < 2 || len > 1275) return OPUS_INVALID_PACKET;
    int cfg = toc >> 3;
    int LM  = cfg & 3;
    int C   = (toc & 0x04) ? 2 : 1;
    int end = (cfg < 20) ? 13 : ((cfg < 24) ? 17 : ((cfg < 28) ? 19 : 21));

    const opus_int16 *eBands = m->eBands;
    ec_dec *dec = &S->fhdr.dec;
    ec_dec_init(dec, (unsigned char *)frame_ptr, (opus_uint32)len);

    if (C == 1) {
        for (int i = 0; i < 21; i++) S->oldBandE[i] = MAX16(S->oldBandE[i], S->oldBandE[21 + i]);
    }

    opus_int32 total_bits = len * 8;
    opus_int32 tell = ec_tell(dec);
    int silence = (tell >= total_bits) ? 1 : ((tell == 1) ? ec_dec_bit_logp(dec, 15) : 0);
    if (silence) {
        tell = len * 8;
        dec->nbits_total += tell - ec_tell(dec);
    }

    float new_pf_gain = 0.0f;
    int new_pf_pitch = 0, new_pf_tapset = 0;
    if (tell + 16 <= total_bits) {
        if (ec_dec_bit_logp(dec, 1)) {
            int oct = (int)ec_dec_uint(dec, 6);
            new_pf_pitch = (16 << oct) + (int)ec_dec_bits(dec, 4 + oct) - 1;
            int qg = (int)ec_dec_bits(dec, 3);
            if (ec_tell(dec) + 2 <= total_bits)
                new_pf_tapset = ec_dec_icdf(dec, tapset_icdf, 2);
            new_pf_gain = 0.09375f * (float)(qg + 1);
        }
        tell = ec_tell(dec);
    }

    int isTransient = (LM > 0 && tell + 3 <= total_bits) ? ec_dec_bit_logp(dec, 3) : 0;
    tell = ec_tell(dec);
    int intra_ener = (tell + 3 <= total_bits) ? ec_dec_bit_logp(dec, 3) : 0;

    unquant_coarse_energy(m, 0, end, S->oldBandE, intra_ener, dec, C, LM);
    tf_decode(0, end, isTransient, S->tf_res, LM, dec);

    tell = ec_tell(dec);
    int spread = (tell + 4 <= total_bits) ? ec_dec_icdf(dec, spread_icdf, 5) : SPREAD_NORMAL;
    init_caps(m, S->cap, LM, C);

    int dyn_logp = 6;
    total_bits <<= BITRES;
    tell = ec_tell_frac(dec);
    for (int i = 0; i < end; i++) {
        int width = C * (eBands[i + 1] - eBands[i]) << LM;
        int quanta = IMIN(width << BITRES, IMAX(6 << BITRES, width));
        int lp = dyn_logp, boost = 0;
        while (tell + (lp << BITRES) < total_bits && boost < S->cap[i]) {
            int flg = ec_dec_bit_logp(dec, lp);
            tell = ec_tell_frac(dec);
            if (!flg) break;
            boost += quanta;
            total_bits -= quanta;
            lp = 1;
        }
        S->offsets[i] = boost;
        if (boost > 0) dyn_logp = IMAX(2, dyn_logp - 1);
    }

    int alloc_trim = (tell + (6 << BITRES) <= total_bits) ? ec_dec_icdf(dec, trim_icdf, 7) : 5;
    opus_int32 bits = (((opus_int32)len * 8) << BITRES) - ec_tell_frac(dec) - 1;
    int ac_rsv = (isTransient && LM >= 2 && bits >= ((LM + 2) << BITRES)) ? (1 << BITRES) : 0;
    bits -= ac_rsv;

    int intensity = 0, dual_stereo = 0;
    opus_int32 balance = 0;
    int codedBands = sc_compute_allocation(
        S, m, end, LM, alloc_trim, &intensity, &dual_stereo,
        bits, &balance, C, dec);

    unquant_fine_energy(m, 0, end, S->oldBandE, S->fine_quant, dec, C);

    S->fhdr.total_bits_q3 = len * (8 << BITRES) - ac_rsv;
    S->fhdr.balance       = balance;
    S->fhdr.new_pf_gain   = new_pf_gain;
    S->fhdr.new_pf_pitch  = new_pf_pitch;
    S->fhdr.new_pf_tapset = new_pf_tapset;
    S->fhdr.LM            = LM;
    S->fhdr.C             = C;
    S->fhdr.end           = end;
    S->fhdr.isTransient   = isTransient;
    S->fhdr.silence       = silence;
    S->fhdr.spread        = spread;
    S->fhdr.intensity     = intensity;
    S->fhdr.dual_stereo   = dual_stereo;
    S->fhdr.codedBands    = codedBands;
    S->fhdr.ac_rsv        = ac_rsv;
    S->fhdr.len           = len;
    return 0;
}

/* Phase C (all G lanes lockstep): energy finalise + cooperative anti-collapse + silence clamp */
__device__ __noinline__ static int sc_dec_finalise_coop(
    CuopusScratchSlot *S, const OpusCustomMode *m, opus_uint32 *rng_io,
    int lane, int G, unsigned mask)
{
    int ac_on = 0, rc = 0;
    int LM = S->fhdr.LM, C = S->fhdr.C, end = S->fhdr.end, silence = S->fhdr.silence;
    opus_uint32 ac_seed = 0u;
    if (lane == 0) {
        ec_dec *dec = &S->fhdr.dec;
        int len = S->fhdr.len;
        if (S->fhdr.ac_rsv > 0) ac_on = (int)ec_dec_bits(dec, 1);
        unquant_energy_finalise(m, 0, end, S->oldBandE, S->fine_quant, S->fine_priority,
                                len * 8 - ec_tell(dec), dec, C);
        ac_seed = *rng_io;
        *rng_io = dec->rng;
        if (ec_tell(dec) > 8 * len) rc = OPUS_INTERNAL_ERROR;
    }
    ac_on = __shfl_sync(mask, ac_on, 0, G);
    if (ac_on) {
        ac_seed = __shfl_sync(mask, ac_seed, 0, G);
        sc_anti_collapse_coop(S, m, LM, C, end, ac_seed, lane, G, mask);
    }
    if (silence) {
        int n_el = C * 21;
        for (int i = lane; i < n_el; i += G) S->oldBandE[i] = -28.0f;
        __syncwarp(mask);
    }
    return __shfl_sync(mask, rc, 0, G);
}

/* Full-scratch 48 kHz pure-CELT decode kernel (all frame sizes LM=0..3, code=0..3, + online FIR resampler) */
__global__ __launch_bounds__(64, 8) void cuopus_scratch_celt_kernel(
    const unsigned char *__restrict__ data,
    const unsigned *__restrict__ off,
    const unsigned *__restrict__ len_arr,
    const unsigned *__restrict__ first,
    const unsigned *__restrict__ npkts,
    const uint8_t *__restrict__ chans,
    const int16_t *__restrict__ gains,
    int soft_clip,
    int mode_out,
    int chain0, int n_batch,
    unsigned stride_in,
    CuopusScratchSlot *__restrict__ d_slots,
    const cu_chain_out_desc *__restrict__ out_desc,
    cu_chain_res *__restrict__ res)
{
    if (!data) return;
    __shared__ CuopusDecSram s_dec_sram;
    const OpusCustomMode *m = opus_custom_mode_create(48000, 960, NULL);
    {
        int tx = (int)threadIdx.x;
        for (int i = tx; i < 1272; i += 64) s_dec_sram.pvq_u[i] = CELT_PVQ_U_DATA[i];
        if (tx < 15) s_dec_sram.pvq_off[tx] = (int16_t)(CELT_PVQ_U_ROW[tx] - CELT_PVQ_U_DATA);
    }
    __syncthreads();

    unsigned G = (stride_in > 0u) ? stride_in : 1u;
    unsigned tid = (unsigned)blockIdx.x * (unsigned)blockDim.x + (unsigned)threadIdx.x;
    int t = (int)(tid / G);
    int lane = (int)(tid & (G - 1u));
    if (t >= n_batch) return;
    unsigned w_off = ((unsigned)threadIdx.x & 31u) & ~(G - 1u);
    unsigned mask = (G == 32u) ? 0xFFFFFFFFu : (((1u << G) - 1u) << w_off);

    int c = chain0 + t;
    int CC = (int)chans[c];
    int gain_q8 = (int)gains[c];
    float gain_scale = gain_q8 ? celt_exp2(6.48814081e-4f * (float)gain_q8) : 1.0f;

    CuopusScratchSlot *S = &d_slots[t];
    const cu_chain_out_desc *desc = &out_desc[c];

    for (int ch = 0; ch < CC; ch++) {
        for (int i = lane; i < DECODE_BUFFER_SIZE + 120; i += (int)G) S->decode_mem[ch][i] = 0.0f;
    }
    for (int i = lane; i < 42; i += (int)G) {
        S->oldBandE[i] = 0.0f;
        S->oldLogE[i] = S->oldLogE2[i] = S->backgroundLogE[i] = -28.0f;
    }
    if (lane == 0) {
        int rs_on = (mode_out != MODE_S16_48K && mode_out != MODE_F32_48K && desc->rs_m0 < desc->rs_m1);
        S->rs.active  = rs_on;
        S->rs.m_cur   = (int64_t)desc->rs_m0;
        S->rs.m_end   = (int64_t)desc->rs_m1;
        int64_t cf0   = (int64_t)desc->chain_f0;
        int64_t cend  = cf0 + (int64_t)desc->keep;
        int64_t in_f  = (int64_t)desc->tot_frames;
        int64_t lo_in = (cf0 > 24) ? (cf0 - 24) : 0;
        int64_t hi_in = (cend + 24 < in_f) ? (cend + 24) : in_f;
        S->rs.lo_in   = lo_in;
        S->rs.hi_in   = hi_in;
        S->rs.win_t0  = lo_in;
        S->rs.win_len = 0;
    }
    __syncwarp(mask);

    opus_uint32 rng = 0u;
    int disable_inv = (CC == 1) ? 1 : 0;
    int pf_period = 0, pf_tapset = 0, pf_period_old = 0, pf_tapset_old = 0;
    float pf_gain = 0.0f, pf_gain_old = 0.0f;
    float preemph_mem[2] = { 0.0f, 0.0f };
    float softclip_mem[2] = { 0.0f, 0.0f };

    unsigned frames = 0;
    int stop = 0, n = (int)npkts[c];

    for (int k = 0; k < n && stop == 0; k++) {
        unsigned p = first[c] + (unsigned)k;
        const unsigned char *pkt_ptr = data + off[p];
        int plen = (int)len_arr[p];
        int sub_count = 1, pay_off = 1;
        unsigned char toc = 0u;

        if (lane == 0) {
            if (plen < 3) {
                stop = OPUS_INVALID_PACKET;
            } else {
                toc = pkt_ptr[0];
                if ((toc & 3u) == 0u) {
                    sub_count = 1;
                    pay_off   = 1;
                    S->pkt_frame_sizes[0] = (int16_t)(plen - 1);
                    if (plen - 1 > 1275) stop = OPUS_INVALID_PACKET;
                } else {
                    sub_count = opus_packet_parse_impl(
                        pkt_ptr, plen, 0, &toc, NULL, S->pkt_frame_sizes, &pay_off, NULL, NULL, NULL);
                    if (sub_count <= 0) stop = sub_count;
                }
            }
        }
        stop      = __shfl_sync(mask, stop,      0, (int)G);
        if (stop != 0) break;
        sub_count = __shfl_sync(mask, sub_count, 0, (int)G);

        int sub_byte_off = pay_off;
        for (int sf = 0; sf < sub_count; sf++) {
            if (lane == 0) {
                int flen = (int)S->pkt_frame_sizes[sf];
                stop = sc_dec_header_alloc_lane0(S, m, pkt_ptr + sub_byte_off, flen, toc);
                sub_byte_off += flen;
            }
            stop = __shfl_sync(mask, stop, 0, (int)G);
            if (stop != 0) break;
            __syncwarp(mask);

            sc_decode_all_bands_coop(S, m, &s_dec_sram, &rng, disable_inv, lane, (int)G, mask);

            stop = sc_dec_finalise_coop(S, m, &rng, lane, (int)G, mask);
            if (stop != 0) break;

            int C             = S->fhdr.C;
            int isTransient   = S->fhdr.isTransient;
            int silence       = S->fhdr.silence;
            int end           = S->fhdr.end;
            int new_pf_tapset = S->fhdr.new_pf_tapset;
            int new_pf_pitch  = S->fhdr.new_pf_pitch;
            float new_pf_gain = S->fhdr.new_pf_gain;
            int LM            = S->fhdr.LM;
            int M             = 1 << LM;
            int N             = 120 << LM;

            int p_old = IMAX(pf_period_old, COMBFILTER_MINPERIOD);
            int p_cur = IMAX(pf_period,     COMBFILTER_MINPERIOD);
            sc_synth_and_emit_coop(
                S, m, LM, C, CC, isTransient, end, silence,
                p_old, pf_gain_old, pf_tapset_old,
                p_cur, pf_gain, pf_tapset,
                new_pf_pitch, new_pf_gain, new_pf_tapset,
                preemph_mem, gain_scale, soft_clip, softclip_mem,
                frames, mode_out, desc, lane, (int)G, mask);

            pf_period_old = pf_period;
            pf_gain_old   = pf_gain;
            pf_tapset_old = pf_tapset;
            pf_period     = new_pf_pitch;
            pf_gain       = new_pf_gain;
            pf_tapset     = new_pf_tapset;
            if (LM != 0) {
                pf_period_old = pf_period;
                pf_gain_old   = pf_gain;
                pf_tapset_old = pf_tapset;
            }

            if (C == 1) {
                for (int i = lane; i < 21; i += (int)G) S->oldBandE[21 + i] = S->oldBandE[i];
                __syncwarp(mask);
            }
            float bg_inc = (float)M * 0.001f;
            for (int i = lane; i < 42; i += (int)G) {
                int band = (i >= 21) ? (i - 21) : i;
                if (band >= end) {
                    S->oldBandE[i] = 0.0f;
                    S->oldLogE[i] = S->oldLogE2[i] = -28.0f;
                    S->backgroundLogE[i] = MIN16(S->backgroundLogE[i] + bg_inc, 0.0f);
                } else {
                    float ob = S->oldBandE[i];
                    if (!isTransient) { S->oldLogE2[i] = S->oldLogE[i]; S->oldLogE[i] = ob; }
                    else              { S->oldLogE[i] = MIN16(S->oldLogE[i], ob); }
                    S->backgroundLogE[i] = MIN16(S->backgroundLogE[i] + bg_inc, ob);
                }
            }
            __syncwarp(mask);
            frames += (unsigned)N;
        }
    }

    if (lane == 0) {
        res[c].stop_reason = stop;
        res[c].frames = frames;
        res[c].ovf = 0;
    }
}

#endif /* CUOPUS_CUDA */
#endif /* CUOPUS_CELT_SCRATCH_DEC_CUH */
