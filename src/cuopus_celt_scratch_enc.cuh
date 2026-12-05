/* cuopus_celt_scratch_enc.cuh — Full-Scratch <=128-Register + Lockstep Warp-Cooperative
 * 48 kHz 20 ms CELT Fullband Encoder for Ampere/Ada GPUs (16 warps/SM!).
 *
 * Key design principles:
 *   1) <=128 registers/thread (__launch_bounds__(64, 8)) => 16 warps/SM (2x SM occupancy vs libopus!)
 *   2) Single-PC Lockstep Warp-Cooperative Phase 1 (ALL G lanes at the exact same PC — zero SIMT ping-pong):
 *        - Direct planar audio load + warp-reduced sample_max / overlap_max + coalesced celt_preemphasis
 *        - Precomputed pitch lookup + G-lane non-recursive 5-tap comb prefilter FIR
 *        - Fused zero-ALLOC Window+Fold+PreRotate + G-lane Radix-2/3/4/5 KissFFT + PostRotate Forward MDCT
 *        - G-lane band energy reduction + band normalization
 *   3) Register-Minimal Zero-Spill Phase 2 (lane 0 + 5,120 B __shared__ PVQ SRAM):
 *        - Iterative 8-deep explicit partition stack (zero recursion)
 *        - Zero-ALLOC 4x-ILP PVQ search with 3-register uint64 sign bitmask + SRAM icwrs pulse coder
 *        - Delta-only theta_rdo bitstream save (~6 bytes instead of 600+ bytes)
 *        - Zero EW->d_st buffer (flat ~38 KiB slot inside existing 64 KiB d_arena)
 */
#ifndef CUOPUS_CELT_SCRATCH_ENC_CUH
#define CUOPUS_CELT_SCRATCH_ENC_CUH

#ifdef CUOPUS_CUDA

/* 5,120 B static __shared__ PVQ table (+1,024 B driver = 6,144 B * 8 blocks/SM = 48 KiB exact!) */
struct CuopusEncSram {
    opus_uint32 pvq_u[1272];
    int16_t     pvq_off[16];
};

__device__ static __forceinline__ opus_uint32 sc_enc_pvq_u(const CuopusEncSram *sr, int n, int k)
{
    int r = (n < k) ? n : k;
    int c = (n < k) ? k : n;
    return sr->pvq_u[sr->pvq_off[r] + c];
}

struct CuopusEncSplitFrame {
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

/* Flat per-chain encoder slot (~39 KiB, fits inside 64 KiB ENC_ARENA_BYTES with >24 KiB spare) */
struct CuopusEncScratchSlot {
    /* Persistent state across 20ms frames */
    float in_mem[2][120];
    float prefilter_mem[2][1024];
    float preemph_memE[2];
    float hp_mem[2];
    float oldBandE[42];
    float oldLogE[42];
    float oldLogE2[42];
    float energyError[42];

    int   prefilter_period;
    float prefilter_gain;
    int   prefilter_tapset;
    float overlap_max;
    float delayedIntra;
    int   spread_decision;
    int   tonal_average;
    int   hf_average;
    int   tapset_decision;
    int   vbr_reservoir;
    int   vbr_drift;
    int   vbr_offset;
    int   vbr_count;
    float spec_avg;
    int   intensity;
    float stereo_saving;
    int   lastCodedBands;
    int   consec_transient;
    opus_uint32 rng;

    /* Per-frame working buffers */
    float in_buf[2][1080];     /* 960 + 120 = 1080 per ch */
    float freq[2][960];
    float bandE[42];
    float bandLogE[42];
    float bandLogE2[42];
    float error[42];

    int   offsets[21];
    int   importance[21];
    int   spread_weight[21];
    int   tf_res[21];
    int   cap[21];
    int   fine_quant[21];
    int   pulses[21];
    int   fine_priority[21];
    uint8_t collapse_masks[42];

    /* Handshake outputs from Phase 1 frontend -> Phase 2 backend */
    float sample_max;
    float tf_estimate;
    float pf_gain1;
    int   pf_pitch_index;
    int   pf_qg;
    int   pf_on;
    int   isTransient;
    int   tf_chan;
    AnalysisInfo analysis;

    /* Aliased scratch: pre_buf (only used in Phase 1 prefilter/MDCT) shares space with Phase 2 band arrays */
    union {
        struct {
            float        pre_buf[2][1984]; /* 15,872 B */
            kiss_fft_cpx mdct_f2[480];     /*  3,840 B */
        } p1;
        struct {
            float X[2][960];               /*  7,680 B */
            float norm[2][624];            /*  4,992 B */
            float rdo_save[6][176];        /*  4,224 B (lb_scratch, X_s, Y_s, X_s2, Y_s2, norm_s2) */
            float pvq_y2[176];             /*    704 B */
            int   iy[176];                 /*    704 B */
            uint8_t rdo_bytes[512];        /*    512 B */
            CuopusEncSplitFrame stk[8];    /*    256 B */
            ec_enc ec_save[2];             /*     96 B */
        } p2;
    } u;
};

struct CuopusEncBandCtx {
    const OpusCustomMode *m;
    const CuopusEncSram  *sr;
    ec_enc               *ec;
    CuopusEncScratchSlot *S;
    const float          *bandE;
    opus_int32            remaining_bits;
    opus_uint32           seed;
    int                   i;
    int                   intensity;
    int                   spread;
    int                   tf_change;
    int                   resynth;
    int                   theta_round;
    int                   disable_inv;
    int                   avoid_split_noise;
    int                   lane;
    int                   G;
    unsigned              mask;
};

struct CuopusEncSplitRes {
    int inv;
    int imid;
    int iside;
    int delta;
    int itheta;
    int qalloc;
};

/* ==================== Warp Reduction & Givens Helpers ==================== */

__device__ static __forceinline__ float sc_enc_warp_sum(float v, int G, unsigned mask)
{
    for (int d = G >> 1; d >= 1; d >>= 1) v += __shfl_xor_sync(mask, v, d, G);
    return v;
}

__device__ static __forceinline__ float sc_enc_warp_max(float v, int G, unsigned mask)
{
    for (int d = G >> 1; d >= 1; d >>= 1) v = fmaxf(v, __shfl_xor_sync(mask, v, d, G));
    return v;
}

__device__ static __forceinline__ void sc_enc_rot1_s1(float *__restrict__ X, int len, float c, float s)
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

__device__ static __forceinline__ void sc_enc_rot1_strided(float *__restrict__ X, int len, int st, float c, float s)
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

__device__ static __forceinline__ void sc_enc_rot1_strided_coop(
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

__device__ __noinline__ static void sc_enc_exp_rotation_coop(
    float *__restrict__ X, int len, int dir, int stride, int K, int spread,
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
            if (dir < 0) {
                if (stride2) sc_enc_rot1_strided(Xi, len, stride2, s, c);
                sc_enc_rot1_s1(Xi, len, c, s);
            } else {
                sc_enc_rot1_s1(Xi, len, c, -s);
                if (stride2) sc_enc_rot1_strided(Xi, len, stride2, s, -c);
            }
        }
        __syncwarp(mask);
    } else {
        if (dir < 0) {
            if (stride2) sc_enc_rot1_strided_coop(X, len, stride2, s, c, lane, G, mask);
            if (lane == 0) sc_enc_rot1_s1(X, len, c, s);
            __syncwarp(mask);
        } else {
            if (lane == 0) sc_enc_rot1_s1(X, len, c, -s);
            __syncwarp(mask);
            if (stride2) sc_enc_rot1_strided_coop(X, len, stride2, s, -c, lane, G, mask);
        }
    }
}

/* ==================== Phase 1: Single-PC Lockstep Warp-Cooperative Frontend ==================== */

__device__ __noinline__ static void sc_enc_fft_coop(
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

__device__ __noinline__ static void sc_enc_mdct_fwd_coop(
    kiss_fft_cpx *__restrict__ f2, const mdct_lookup *l,
    const float *__restrict__ in, float *__restrict__ out,
    const float *__restrict__ window, int shift, int stride,
    int lane, int G, unsigned mask)
{
    const int overlap = 120;
    int N = l->n;
    const float *trig = l->trig;
    for (int i = 0; i < shift; i++) {
        N >>= 1;
        trig += N;
    }
    int N2 = N >> 1;
    int N4 = N >> 2;
    const kiss_fft_state *st = l->kfft[shift];
    const opus_int16 *bitrev = st->bitrev;
    float scale = st->scale;
    const int ov4 = 30;
    const int half_ov = 60;

    for (int i = lane; i < N4; i += G) {
        const float *xp1 = in + half_ov + 2 * i;
        const float *xp2 = in + half_ov + N2 - 1 - 2 * i;
        float re, im;
        if (i < ov4) {
            float w1 = window[half_ov + 2 * i];
            float w2 = window[half_ov - 1 - 2 * i];
            re = w2 * xp1[N2] + w1 * xp2[0];
            im = w1 * xp1[0]  - w2 * xp2[-N2];
        } else if (i < N4 - ov4) {
            re = xp2[0];
            im = xp1[0];
        } else {
            int k = i - (N4 - ov4);
            float w1 = window[2 * k];
            float w2 = window[overlap - 1 - 2 * k];
            re = -w1 * xp1[-N2] + w2 * xp2[0];
            im =  w2 * xp1[0]   + w1 * xp2[N2];
        }
        float t0 = trig[i], t1 = trig[N4 + i];
        kiss_fft_cpx yc;
        yc.r = scale * (re * t0 - im * t1);
        yc.i = scale * (im * t0 + re * t1);
        f2[bitrev[i]] = yc;
    }
    __syncwarp(mask);

    sc_enc_fft_coop(st, f2, lane, G, mask);

    for (int i = lane; i < N4; i += G) {
        kiss_fft_cpx fp = f2[i];
        float t0 = trig[i], t1 = trig[N4 + i];
        out[2 * i * stride]            = fp.i * t1 - fp.r * t0;
        out[(N2 - 1 - 2 * i) * stride] = fp.r * t1 + fp.i * t0;
    }
    __syncwarp(mask);
}

__device__ __noinline__ static void sc_enc_mdcts_and_bands_coop(
    CuopusEncScratchSlot *S, const OpusCustomMode *m,
    int shortBlocks, int C, int effEnd, int end, float *__restrict__ out_LogE,
    int lane, int G, unsigned mask)
{
    int B = shortBlocks ? 8 : 1;
    int NB = shortBlocks ? 120 : 960;
    int shift = shortBlocks ? 3 : 0;

    for (int c = 0; c < C; c++) {
        for (int b = 0; b < B; b++) {
            sc_enc_mdct_fwd_coop(S->u.p1.mdct_f2, &m->mdct,
                                 S->in_buf[c] + b * NB, &S->freq[c][b],
                                 m->window, shift, B, lane, G, mask);
        }
    }

    const opus_int16 *eBands = m->eBands;
    for (int c = 0; c < C; c++) {
        const float *fr = S->freq[c];
        for (int i = 0; i < effEnd; i++) {
            int j0 = 8 * (int)eBands[i];
            int j1 = 8 * (int)eBands[i + 1];
            float sum = 0.0f;
            for (int j = j0 + lane; j < j1; j += G) sum = fmaf(fr[j], fr[j], sum);
            sum = sc_enc_warp_sum(sum, G, mask);
            if (lane == 0) {
                float be = sqrtf(1e-27f + sum);
                S->bandE[c * 21 + i] = be;
                out_LogE[c * 21 + i] = celt_log2(be) - eMeans[i];
            }
        }
        if (lane == 0) {
            for (int i = effEnd; i < end; i++) {
                S->bandE[c * 21 + i] = 0.0f;
                out_LogE[c * 21 + i] = -14.0f;
            }
        }
    }
    __syncwarp(mask);
}

__device__ __noinline__ static void sc_enc_comb_fir_coop(
    float *__restrict__ y, const float *__restrict__ x,
    int T0, int T1, int N, float g0, float g1, int tapset0, int tapset1,
    const float *__restrict__ window, int overlap,
    int lane, int G, unsigned mask)
{
    if (g0 == 0.0f && g1 == 0.0f) {
        for (int i = lane; i < N; i += G) y[i] = x[i];
        __syncwarp(mask);
        return;
    }
    static const float gains[3][3] = {
        { 0.3066406250f, 0.2170410156f, 0.1296386719f },
        { 0.4638671875f, 0.2680664062f, 0.0f },
        { 0.7998046875f, 0.1000976562f, 0.0f }
    };
    T0 = IMAX(T0, COMBFILTER_MINPERIOD);
    T1 = IMAX(T1, COMBFILTER_MINPERIOD);
    float g00 = g0 * gains[tapset0][0], g01 = g0 * gains[tapset0][1], g02 = g0 * gains[tapset0][2];
    float g10 = g1 * gains[tapset1][0], g11 = g1 * gains[tapset1][1], g12 = g1 * gains[tapset1][2];
    if (g0 == g1 && T0 == T1 && tapset0 == tapset1) overlap = 0;

    for (int i = lane; i < overlap; i += G) {
        float w = window[i];
        float f = w * w, nf = 1.0f - f;
        y[i] = x[i]
            + (nf * g00) * x[i - T0]
            + (nf * g01) * (x[i - T0 + 1] + x[i - T0 - 1])
            + (nf * g02) * (x[i - T0 + 2] + x[i - T0 - 2])
            + (f  * g10) * x[i - T1]
            + (f  * g11) * (x[i - T1 + 1] + x[i - T1 - 1])
            + (f  * g12) * (x[i - T1 + 2] + x[i - T1 - 2]);
    }
    if (g1 == 0.0f) {
        for (int i = overlap + lane; i < N; i += G) y[i] = x[i];
    } else {
        for (int i = overlap + lane; i < N; i += G) {
            y[i] = x[i]
                + g10 * x[i - T1]
                + g11 * (x[i - T1 + 1] + x[i - T1 - 1])
                + g12 * (x[i - T1 + 2] + x[i - T1 - 2]);
        }
    }
    __syncwarp(mask);
}

/* Zero-ALLOC fallback pitch search for dc_reject_on == 1 (uses S->freq[0..1] + S->u.p1.mdct_f2) */
__device__ __noinline__ static float sc_enc_pitch_fallback(
    CuopusEncScratchSlot *S, int C, int *pitch_out)
{
    for (int c = 0; c < C; c++) {
        for (int i = 0; i < 1024; i++) S->u.p1.pre_buf[c][i] = S->prefilter_mem[c][i];
        for (int i = 0; i < 960; i++)  S->u.p1.pre_buf[c][1024 + i] = S->in_buf[c][120 + i];
    }
    celt_sig *pre_ptrs[2] = { S->u.p1.pre_buf[0], S->u.p1.pre_buf[1] };
    float *pbuf = &S->freq[0][0]; /* S->freq[2][960] = 1,920 contiguous floats >= 992 + 513! */
    float *scr  = (float *)S->u.p1.mdct_f2; /* 960 floats */
    pitch_downsample(pre_ptrs, pbuf, 1984, C, 0);

    float *x_lp4 = scr;             /* [240] */
    float *y_lp4 = scr + 240;       /* [496] */
    float *xcorr = pbuf + 1000;     /* [489] inside S->freq[0..1][1000..1488] */
    const float *x_lp = pbuf + 512;
    for (int j = 0; j < 240; j++) x_lp4[j] = x_lp[2 * j];
    for (int j = 0; j < 496; j++) y_lp4[j] = pbuf[2 * j];
    celt_pitch_xcorr(x_lp4, y_lp4, xcorr, 240, 244, 0);
    int best_pitch[2] = { 0, 0 };
    find_best_pitch(xcorr, y_lp4, 240, 244, best_pitch);
    for (int i = 0; i < 489; i++) {
        xcorr[i] = 0.0f;
        if (abs(i - 2 * best_pitch[0]) > 2 && abs(i - 2 * best_pitch[1]) > 2) continue;
        float sum = 0.0f;
        for (int j = 0; j < 480; j++) sum = fmaf(x_lp[j], pbuf[i + j], sum);
        xcorr[i] = fmaxf(-1.0f, sum);
    }
    find_best_pitch(xcorr, pbuf, 480, 489, best_pitch);
    int offset = 0;
    if (best_pitch[0] > 0 && best_pitch[0] < 488) {
        float a = xcorr[best_pitch[0] - 1], b = xcorr[best_pitch[0]], c = xcorr[best_pitch[0] + 1];
        if ((c - a) > 0.7f * (b - a)) offset = 1;
        else if ((a - c) > 0.7f * (b - c)) offset = -1;
    }
    int pitch_index = 1024 - (2 * best_pitch[0] - offset);

    /* Zero-ALLOC remove_doubling */
    static const int sec_chk[16] = { 0,0,3,2,3,2,5,2,3,2,3,2,5,2,3,2 };
    int T0 = pitch_index / 2;
    if (T0 >= 512) T0 = 511;
    int T = T0;
    int prev_p = S->prefilter_period / 2;
    float prev_g = S->prefilter_gain;
    const float *x = pbuf + 512;
    float *yy_lookup = scr; /* [513] <= 960 */
    float xx = 0.0f, xy = 0.0f;
    for (int j = 0; j < 480; j++) { xx = fmaf(x[j], x[j], xx); xy = fmaf(x[j], x[j - T0], xy); }
    yy_lookup[0] = xx;
    float yy = xx;
    for (int i = 1; i <= 512; i++) {
        yy = yy + x[-i] * x[-i] - x[480 - i] * x[480 - i];
        yy_lookup[i] = fmaxf(0.0f, yy);
    }
    float best_xy = xy, best_yy = yy_lookup[T0];
    float g0 = best_xy * rsqrtf(1.0f + xx * best_yy);
    float g = g0;
    for (int k = 2; k <= 15; k++) {
        int T1 = (2 * T0 + k) / (2 * k);
        if (T1 < 7) break;
        int T1b = (k == 2) ? ((T1 + T0 > 512) ? T0 : (T0 + T1)) : ((2 * sec_chk[k] * T0 + k) / (2 * k));
        float xy1 = 0.0f, xy2 = 0.0f;
        for (int j = 0; j < 480; j++) { xy1 = fmaf(x[j], x[j - T1], xy1); xy2 = fmaf(x[j], x[j - T1b], xy2); }
        float xym = 0.5f * (xy1 + xy2);
        float yym = 0.5f * (yy_lookup[T1] + yy_lookup[T1b]);
        float g1 = xym * rsqrtf(1.0f + xx * yym);
        float cont = (abs(T1 - prev_p) <= 1) ? prev_g : ((abs(T1 - prev_p) <= 2 && 5 * k * k < T0) ? 0.5f * prev_g : 0.0f);
        float thr = fmaxf(0.3f, 0.7f * g0 - cont);
        if (T1 < 21) thr = fmaxf(0.4f, 0.85f * g0 - cont);
        else if (T1 < 14) thr = fmaxf(0.5f, 0.9f * g0 - cont);
        if (g1 > thr) { best_xy = xym; best_yy = yym; T = T1; g = g1; }
    }
    best_xy = fmaxf(0.0f, best_xy);
    float pg = (best_yy <= best_xy) ? 1.0f : (best_xy / (best_yy + 1.0f));
    float xc[3] = { 0.0f, 0.0f, 0.0f };
    for (int d = 0; d < 3; d++) {
        int lag = T + d - 1;
        float s = 0.0f;
        for (int j = 0; j < 480; j++) s = fmaf(x[j], x[j - lag], s);
        xc[d] = s;
    }
    int off2 = ((xc[2] - xc[0]) > 0.7f * (xc[1] - xc[0])) ? 1 : (((xc[0] - xc[2]) > 0.7f * (xc[1] - xc[2])) ? -1 : 0);
    if (pg > g) pg = g;
    *pitch_out = IMAX(COMBFILTER_MINPERIOD, 2 * T + off2);
    return pg;
}

/* Lockstep Phase 1: Planar Load + Preemphasis + Prefilter + Transient + MDCT + BandNorm */
__device__ __noinline__ static void sc_enc_frontend_coop(
    CuopusEncScratchSlot *S, const OpusCustomMode *m,
    const cu_enc_chain *chn, uint32_t frame_idx,
    const CuopusPitchPrecomp *pfp,
    int nbAvailableBytes, int effEnd, int end,
    int lane, int G, unsigned mask)
{
    const int C = (int)chn->channels;
    const int64_t orig_frames = chn->orig_frames;
    const int64_t base_t = (int64_t)frame_idx * 960;
    const float coef0 = m->preemph[0];

    /* 1. Planar load + sample_max / overlap_max + non-recursive 2-tap celt_preemphasis */
    if (!chn->dc_reject_on) {
        float lmax_main = 0.0f, lmax_ov = 0.0f;
        for (int c = 0; c < C; c++) {
            const float *src = chn->src_planar + (int64_t)c * orig_frames;
            float *dst = S->in_buf[c] + 120;
            float prev_mem = S->preemph_memE[c];
            for (int i = lane; i < 960; i += G) {
                int64_t ti = base_t + i;
                float x = (ti < orig_frames) ? src[ti] : 0.0f;
                if (!isfinite(x)) x = 0.0f;
                float ax = fabsf(x);
                if (i < 840) lmax_main = fmaxf(lmax_main, ax);
                else         lmax_ov   = fmaxf(lmax_ov,   ax);
                float xm1;
                if (i == 0) {
                    xm1 = prev_mem;
                } else {
                    int64_t tm1 = ti - 1;
                    float xp = (tm1 < orig_frames) ? src[tm1] : 0.0f;
                    if (!isfinite(xp)) xp = 0.0f;
                    xm1 = coef0 * (xp * 32768.0f);
                }
                dst[i] = x * 32768.0f - xm1;
            }
            if (lane == 0) {
                int64_t tlast = base_t + 959;
                float xlast = (tlast < orig_frames) ? src[tlast] : 0.0f;
                if (!isfinite(xlast)) xlast = 0.0f;
                S->preemph_memE[c] = coef0 * (xlast * 32768.0f);
            }
        }
        float smax_main = sc_enc_warp_max(lmax_main, G, mask);
        float smax_ov   = sc_enc_warp_max(lmax_ov,   G, mask);
        if (lane == 0) {
            float sm = fmaxf(S->overlap_max, smax_main);
            S->overlap_max = smax_ov;
            S->sample_max  = fmaxf(sm, smax_ov);
        }
    } else {
        /* Exact 3 Hz DC-reject IIR path on lane 0 when dc_reject_on == 1 */
        if (lane == 0) {
            const float dc_c  = (6.3f * 3.0f) / 48000.0f;
            const float dc_c2 = 1.0f - dc_c;
            float lmax_main = 0.0f, lmax_ov = 0.0f;
            for (int c = 0; c < C; c++) {
                const float *src = chn->src_planar + (int64_t)c * orig_frames;
                float *dst = S->in_buf[c] + 120;
                float hm = S->hp_mem[c];
                float pm = S->preemph_memE[c];
                for (int i = 0; i < 960; i++) {
                    int64_t ti = base_t + i;
                    float x0 = (ti < orig_frames) ? src[ti] : 0.0f;
                    if (!isfinite(x0)) x0 = 0.0f;
                    float y = x0 - hm;
                    hm = dc_c * x0 + VERY_SMALL + dc_c2 * hm;
                    float ay = fabsf(y);
                    if (i < 840) lmax_main = fmaxf(lmax_main, ay);
                    else         lmax_ov   = fmaxf(lmax_ov,   ay);
                    float xs = y * 32768.0f;
                    dst[i] = xs - pm;
                    pm = coef0 * xs;
                }
                S->hp_mem[c] = hm;
                S->preemph_memE[c] = pm;
            }
            float sm = fmaxf(S->overlap_max, lmax_main);
            S->overlap_max = lmax_ov;
            S->sample_max  = fmaxf(sm, lmax_ov);
        }
    }
    __syncwarp(mask);

    float sample_max = __shfl_sync(mask, S->sample_max, 0, G);
    int silence = (sample_max <= (1.0f / (float)(1 << 24))) ? 1 : 0;
    int pf_enabled = (nbAvailableBytes > 12 * C) && !silence && ((int)chn->complexity >= 5);

    /* 2. Prefilter pitch decision (lane 0) + lockstep G-lane comb prefilter */
    int pf_meta = 0;
    float gain1 = 0.0f;
    if (lane == 0) {
        int pitch_index = COMBFILTER_MINPERIOD;
        int pf_on = 0, qg = 0;
        int pf_tapset = S->tapset_decision;
        if (pf_enabled) {
            if (pfp != NULL && pfp->valid) {
                int T0 = (int)pfp->T0, T = T0, best_k = 1;
                int prev_p = S->prefilter_period / 2;
                float prev_g = S->prefilter_gain;
                float xx = pfp->xx, best_xy = pfp->xy0, best_yy = pfp->yy0;
                float g0 = best_xy * rsqrtf(1.0f + xx * best_yy);
                float g = g0;
                for (int k = 2; k <= 15; k++) {
                    int T1 = (2 * T0 + k) / (2 * k);
                    if (T1 < COMBFILTER_MINPERIOD / 2) break;
                    float xy = pfp->xy_cand[k - 2], yy = pfp->yy_cand[k - 2];
                    float g1 = xy * rsqrtf(1.0f + xx * yy);
                    float cont = (abs(T1 - prev_p) <= 1) ? prev_g : ((abs(T1 - prev_p) <= 2 && 5 * k * k < T0) ? 0.5f * prev_g : 0.0f);
                    float thr = fmaxf(0.3f, 0.7f * g0 - cont);
                    if (T1 < 3 * (COMBFILTER_MINPERIOD / 2)) thr = fmaxf(0.4f, 0.85f * g0 - cont);
                    else if (T1 < 2 * (COMBFILTER_MINPERIOD / 2)) thr = fmaxf(0.5f, 0.9f * g0 - cont);
                    if (g1 > thr) { best_xy = xy; best_yy = yy; T = T1; best_k = k; g = g1; }
                }
                best_xy = fmaxf(0.0f, best_xy);
                gain1 = (best_yy <= best_xy) ? 1.0f : (best_xy / (best_yy + 1.0f));
                float xc0 = pfp->xc_m1[best_k - 1], xc1 = pfp->xc_0[best_k - 1], xc2 = pfp->xc_p1[best_k - 1];
                int off_p = ((xc2 - xc0) > 0.7f * (xc1 - xc0)) ? 1 : (((xc0 - xc2) > 0.7f * (xc1 - xc2)) ? -1 : 0);
                if (gain1 > g) gain1 = g;
                pitch_index = IMAX(COMBFILTER_MINPERIOD, 2 * T + off_p);
            } else {
                gain1 = sc_enc_pitch_fallback(S, C, &pitch_index);
            }
            if (pitch_index > 1022) pitch_index = 1022;
            gain1 *= 0.7f;
            if (S->consec_transient) gain1 = fminf(gain1, 0.5f);
            float pf_threshold = 0.2f;
            if (abs(pitch_index - S->prefilter_period) * 10 > pitch_index) pf_threshold += 0.2f;
            if (nbAvailableBytes < 25) pf_threshold += 0.1f;
            if (nbAvailableBytes < 35) pf_threshold += 0.1f;
            if (S->prefilter_gain > 0.4f) pf_threshold -= 0.1f;
            if (S->prefilter_gain > 0.55f) pf_threshold -= 0.1f;
            pf_threshold = fmaxf(pf_threshold, 0.2f);
            if (gain1 < pf_threshold) {
                gain1 = 0.0f; pf_on = 0; qg = 0;
            } else {
                if (fabsf(gain1 - S->prefilter_gain) < 0.1f) gain1 = S->prefilter_gain;
                qg = (int)floorf(0.5f + gain1 * (32.0f / 3.0f)) - 1;
                qg = IMAX(0, IMIN(7, qg));
                gain1 = 0.09375f * (float)(qg + 1);
                pf_on = 1;
            }
        }
        S->pf_on = pf_on;
        S->pf_pitch_index = pitch_index;
        S->pf_qg = qg;
        S->pf_gain1 = gain1;
        int need_comb = (pf_on || S->prefilter_gain != 0.0f) ? 1 : 0;
        pf_meta = (need_comb & 1) | ((pf_on & 1) << 1) | ((pf_tapset & 3) << 2) | ((pitch_index & 2047) << 4);
    }
    pf_meta = __shfl_sync(mask, pf_meta, 0, G);
    gain1   = __shfl_sync(mask, gain1,   0, G);

    int need_comb   = pf_meta & 1;
    int pf_tapset   = (pf_meta >> 2) & 3;
    int pitch_index = (pf_meta >> 4) & 2047;
    int prev_period = IMAX(__shfl_sync(mask, S->prefilter_period, 0, G), COMBFILTER_MINPERIOD);
    float prev_gain = __shfl_sync(mask, S->prefilter_gain, 0, G);
    int prev_tapset = __shfl_sync(mask, S->prefilter_tapset, 0, G);

    if (!need_comb) {
        for (int c = 0; c < C; c++) {
            /* Save next frame's in_mem BEFORE overwriting if needed (no overlap: [0..119] vs [960..1079]) */
            for (int i = lane; i < 120; i += G) S->in_buf[c][i] = S->in_mem[c][i];
            for (int i = lane; i < 120; i += G) S->in_mem[c][i] = S->in_buf[c][960 + i];
            for (int i = lane; i < 64;  i += G) S->prefilter_mem[c][i] = S->prefilter_mem[c][960 + i];
            __syncwarp(mask);
            for (int i = lane; i < 960; i += G) S->prefilter_mem[c][64 + i] = S->in_buf[c][120 + i];
        }
        __syncwarp(mask);
    } else {
        for (int c = 0; c < C; c++) {
            float *pre = S->u.p1.pre_buf[c];
            for (int i = lane; i < 1024; i += G) pre[i] = S->prefilter_mem[c][i];
            for (int i = lane; i < 960;  i += G) pre[1024 + i] = S->in_buf[c][120 + i];
            __syncwarp(mask);

            for (int i = lane; i < 120; i += G) S->in_buf[c][i] = S->in_mem[c][i];
            sc_enc_comb_fir_coop(S->in_buf[c] + 120, pre + 1024,
                                 prev_period, pitch_index, 960,
                                 -prev_gain, -gain1, prev_tapset, pf_tapset,
                                 m->window, 120, lane, G, mask);
            for (int i = lane; i < 120; i += G) S->in_mem[c][i] = S->in_buf[c][960 + i];
            for (int i = lane; i < 64;  i += G) S->prefilter_mem[c][i] = S->prefilter_mem[c][960 + i];
            __syncwarp(mask);
            for (int i = lane; i < 960; i += G) S->prefilter_mem[c][64 + i] = pre[1024 + i];
            __syncwarp(mask);
        }
    }

    /* 3. 2-Channel Parallel Transient analysis (using S->u.p1.pre_buf[0..1] as scratch, zero ALLOC!) */
    int isTransient = 0;
    if (lane == 0) {
        S->isTransient = 0;
        S->tf_estimate = 0.0f;
        S->tf_chan     = 0;
    }
    if (chn->complexity >= 1) {
        static const unsigned char inv_tab[128] = {
            255,255,156,110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25,
             23, 22, 21, 20, 19, 18, 17, 16, 16, 15, 15, 14, 13, 13, 12, 12,
             12, 12, 11, 11, 11, 10, 10, 10,  9,  9,  9,  9,  9,  9,  8,  8,
              8,  8,  8,  7,  7,  7,  7,  7,  7,  6,  6,  6,  6,  6,  6,  6,
              6,  6,  6,  6,  6,  6,  6,  6,  6,  5,  5,  5,  5,  5,  5,  5,
              5,  5,  5,  5,  5,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,
              4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  3,  3,
              3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  2,
        };
        const int len = 1080, len2 = 540;
        const float fwd_decay = 0.0625f;
        int unmask_c0 = 0, unmask_c1 = 0;
        for (int c = lane; c < C; c += G) {
            float *tmp = S->u.p1.pre_buf[c];
            float mem0 = 0.0f, mem1 = 0.0f;
            const float *inp = S->in_buf[c];
            for (int i = 0; i < len; i++) {
                float x = inp[i];
                float y = mem0 + x;
                float mem00 = mem0;
                mem0 = mem0 - x + 0.5f * mem1;
                mem1 = x - mem00;
                tmp[i] = y;
            }
            for (int i = 0; i < 12; i++) tmp[i] = 0.0f;
            float mean = 0.0f;
            mem0 = 0.0f;
            for (int i = 0; i < len2; i++) {
                float x2 = tmp[2 * i] * tmp[2 * i] + tmp[2 * i + 1] * tmp[2 * i + 1];
                mean += x2;
                mem0 = x2 + (1.0f - fwd_decay) * mem0;
                tmp[i] = fwd_decay * mem0;
            }
            mem0 = 0.0f;
            float maxE = 0.0f;
            for (int i = len2 - 1; i >= 0; i--) {
                mem0 = tmp[i] + 0.875f * mem0;
                float v = 0.125f * mem0;
                tmp[i] = v;
                maxE = fmaxf(maxE, v);
            }
            mean = sqrtf(mean * maxE * 0.5f * (float)len2);
            float norm = (float)len2 / (EPSILON + mean);
            int unmask = 0;
            for (int i = 12; i < len2 - 5; i += 4) {
                int id = (int)fmaxf(0.0f, fminf(127.0f, floorf(64.0f * norm * (tmp[i] + EPSILON))));
                unmask += (int)inv_tab[id];
            }
            unmask = (64 * unmask * 4) / (6 * (len2 - 17));
            if (c == 0) unmask_c0 = unmask;
            else        unmask_c1 = unmask;
        }
        if (C == 2 && G >= 2) unmask_c1 = __shfl_sync(mask, unmask_c1, 1, G);
        if (lane == 0) {
            int mask_metric = unmask_c0, tf_chan = 0;
            if (C == 2 && unmask_c1 > mask_metric) { mask_metric = unmask_c1; tf_chan = 1; }
            isTransient = (mask_metric > 200) ? 1 : 0;
            float tf_max = fmaxf(0.0f, sqrtf(27.0f * (float)mask_metric) - 42.0f);
            S->tf_estimate = sqrtf(fmaxf(0.0f, 0.0069f * fminf(163.0f, tf_max) - 0.139f));
            S->isTransient = isTransient;
            S->tf_chan     = tf_chan;
        }
    }
    isTransient = __shfl_sync(mask, isTransient, 0, G);

    /* 4. Lockstep Warp-Cooperative Forward MDCT + Band Energies + Patch Transient + Normalise */
    int secondMdct = (isTransient && chn->complexity >= 8) ? 1 : 0;
    if (secondMdct) {
        sc_enc_mdcts_and_bands_coop(S, m, 0, C, effEnd, end, S->bandLogE2, lane, G, mask);
        if (lane == 0) {
            for (int c = 0; c < C; c++)
                for (int i = 0; i < end; i++) S->bandLogE2[c * 21 + i] += 1.5f;
        }
    }

    sc_enc_mdcts_and_bands_coop(S, m, isTransient ? 8 : 0, C, effEnd, end, S->bandLogE, lane, G, mask);

    if (lane == 0 && !secondMdct) {
        for (int i = 0; i < C * 21; i++) S->bandLogE2[i] = S->bandLogE[i];
    }

    int patched = 0;
    if (lane == 0 && !isTransient && chn->complexity >= 5) {
        if (patch_transient_decision(S->bandLogE, S->oldBandE, 21, 0, end, C)) {
            patched = 1;
            isTransient = 1;
            S->isTransient = 1;
            S->tf_estimate = 0.2f;
        }
    }
    patched = __shfl_sync(mask, patched, 0, G);
    if (patched) {
        sc_enc_mdcts_and_bands_coop(S, m, 8, C, effEnd, end, S->bandLogE, lane, G, mask);
        if (lane == 0) {
            for (int c = 0; c < C; c++)
                for (int i = 0; i < end; i++) S->bandLogE2[c * 21 + i] += 1.5f;
        }
    }
    __syncwarp(mask);

    /* Normalise bands into S->u.p2.X (safe now that pre_buf / mdct_f2 are finished!) */
    const opus_int16 *eBands = m->eBands;
    for (int c = 0; c < C; c++) {
        const float *fr = S->freq[c];
        float *Xn = S->u.p2.X[c];
        for (int i = 0; i < effEnd; i++) {
            int j0 = 8 * (int)eBands[i];
            int j1 = 8 * (int)eBands[i + 1];
            float g = 1.0f / S->bandE[c * 21 + i];
            for (int j = j0 + lane; j < j1; j += G) Xn[j] = fr[j] * g;
        }
        int b_end = 8 * (int)eBands[effEnd];
        for (int j = b_end + lane; j < 960; j += G) Xn[j] = 0.0f;
    }
    __syncwarp(mask);
}

/* ==================== Phase 2: Full-Scratch <=128-Reg Band Encoder ==================== */

/* Zero-ALLOC 4x-ILP PVQ pulse search with 3-register uint64 sign bitmask */
__device__ __noinline__ static float sc_pvq_search_fast(
    float *__restrict__ X, int *__restrict__ iy, float *__restrict__ y2,
    int K, int N)
{
    uint64_t sgn0 = 0ull, sgn1 = 0ull, sgn2 = 0ull;
    float sum = 0.0f;
    for (int j = 0; j < N; j++) {
        float v = X[j];
        if (v < 0.0f) {
            if (j < 64)       sgn0 |= (1ull << j);
            else if (j < 128) sgn1 |= (1ull << (j - 64));
            else              sgn2 |= (1ull << (j - 128));
            v = -v;
        }
        X[j] = v;
        iy[j] = 0;
        y2[j] = 0.0f;
        sum += v;
    }

    float xy = 0.0f, yy = 0.0f;
    int pulsesLeft = K;

    if (K > (N >> 1)) {
        if (!(sum > EPSILON && sum < 64.0f)) {
            X[0] = 1.0f;
            for (int j = 1; j < N; j++) X[j] = 0.0f;
            sum = 1.0f;
        }
        float rcp = ((float)K + 0.8f) * celt_rcp(sum);
        for (int j = 0; j < N; j++) {
            int q = (int)floorf(rcp * X[j]);
            float yf = (float)q;
            iy[j] = q;
            yy = fmaf(yf, yf, yy);
            xy = fmaf(X[j], yf, xy);
            y2[j] = 2.0f * yf;
            pulsesLeft -= q;
        }
    }

    if (pulsesLeft > N + 3) {
        float tmp = (float)pulsesLeft;
        yy = fmaf(tmp, tmp, yy);
        yy = fmaf(tmp, y2[0], yy);
        iy[0] += pulsesLeft;
        pulsesLeft = 0;
    }

    for (int p = 0; p < pulsesLeft; p++) {
        yy += 1.0f;
        float rxy0 = xy + X[0];
        float best_den = yy + y2[0];
        float best_num = rxy0 * rxy0;
        int best_id = 0;

        int j = 1;
        for (; j + 3 < N; j += 4) {
            float rx0 = xy + X[j + 0], ry0 = yy + y2[j + 0]; rx0 *= rx0;
            float rx1 = xy + X[j + 1], ry1 = yy + y2[j + 1]; rx1 *= rx1;
            float rx2 = xy + X[j + 2], ry2 = yy + y2[j + 2]; rx2 *= rx2;
            float rx3 = xy + X[j + 3], ry3 = yy + y2[j + 3]; rx3 *= rx3;
            int id_a = j,     id_b = j + 2;
            float n_a = rx0,  d_a = ry0;
            if (d_a * rx1 > ry1 * n_a) { id_a = j + 1; n_a = rx1; d_a = ry1; }
            float n_b = rx2,  d_b = ry2;
            if (d_b * rx3 > ry3 * n_b) { id_b = j + 3; n_b = rx3; d_b = ry3; }
            if (d_a * n_b > d_b * n_a) { id_a = id_b;  n_a = n_b; d_a = d_b; }
            if (best_den * n_a > d_a * best_num) { best_id = id_a; best_num = n_a; best_den = d_a; }
        }
        for (; j < N; j++) {
            float rxy = xy + X[j];
            float ryy = yy + y2[j];
            rxy *= rxy;
            if (best_den * rxy > ryy * best_num) {
                best_den = ryy; best_num = rxy; best_id = j;
            }
        }
        xy += X[best_id];
        yy += y2[best_id];
        y2[best_id] += 2.0f;
        iy[best_id] += 1;
    }

    for (int j = 0; j < N; j++) {
        uint64_t m = (j < 64) ? (sgn0 >> j) : ((j < 128) ? (sgn1 >> (j - 64)) : (sgn2 >> (j - 128)));
        int s = (int)(m & 1ull);
        iy[j] = (iy[j] ^ -s) + s;
    }
    return yy;
}

__device__ __noinline__ static void sc_encode_pulses_sram(
    const CuopusEncSram *sr, const int *__restrict__ y, int N, int K, ec_enc *enc)
{
    int j = N - 1;
    opus_uint32 idx = (y[j] < 0) ? 1u : 0u;
    int k = abs(y[j]);
    do {
        j--;
        int nj = N - j;
        idx += sc_enc_pvq_u(sr, nj, k);
        int vj = y[j];
        k += abs(vj);
        if (vj < 0) idx += sc_enc_pvq_u(sr, nj, k + 1);
    } while (j > 0);
    opus_uint32 tot = sc_enc_pvq_u(sr, N, K) + sc_enc_pvq_u(sr, N, K + 1);
    ec_enc_uint(enc, idx, tot);
}

/* Register-resident Single-PC Lockstep Warp PVQ pulse search (N <= 6*G: up to N=192 at G=32!).
 * Zero memory loads/stores inside the greedy pulse loop; exact smallest-index rational tie-break. */
__device__ __noinline__ static float sc_pvq_search_coop_reg6(
    const float *__restrict__ X, int *__restrict__ iy,
    int K, int N, int lane, int G, unsigned mask)
{
    int g_mask  = G - 1;
    int g_shift = __ffs(G) - 1;
    int i0 = lane, i1 = lane + G, i2 = lane + 2 * G, i3 = lane + 3 * G, i4 = lane + 4 * G, i5 = lane + 5 * G;
    float x0 = (i0 < N) ? X[i0] : 0.0f;
    float x1 = (i1 < N) ? X[i1] : 0.0f;
    float x2 = (i2 < N) ? X[i2] : 0.0f;
    float x3 = (i3 < N) ? X[i3] : 0.0f;
    float x4 = (i4 < N) ? X[i4] : 0.0f;
    float x5 = (i5 < N) ? X[i5] : 0.0f;
    unsigned sgn = 0u;
    if (x0 < 0.0f) { sgn |= 1u;  x0 = -x0; }
    if (x1 < 0.0f) { sgn |= 2u;  x1 = -x1; }
    if (x2 < 0.0f) { sgn |= 4u;  x2 = -x2; }
    if (x3 < 0.0f) { sgn |= 8u;  x3 = -x3; }
    if (x4 < 0.0f) { sgn |= 16u; x4 = -x4; }
    if (x5 < 0.0f) { sgn |= 32u; x5 = -x5; }

    int q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0;
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f, y4 = 0.0f, y5 = 0.0f;
    float xy = 0.0f, yy = 0.0f;
    int pulsesLeft = K;

    if (K > (N >> 1)) {
        float sum = sc_enc_warp_sum((x0 + x1) + (x2 + x3) + (x4 + x5), G, mask);
        if (!(sum > EPSILON && sum < 64.0f)) {
            x0 = (lane == 0) ? 1.0f : 0.0f;
            x1 = x2 = x3 = x4 = x5 = 0.0f;
            sum = 1.0f;
        }
        float rcp = ((float)K + 0.8f) * celt_rcp(sum);
        if (i0 < N) { q0 = (int)floorf(rcp * x0); y0 = 2.0f * (float)q0; }
        if (i1 < N) { q1 = (int)floorf(rcp * x1); y1 = 2.0f * (float)q1; }
        if (i2 < N) { q2 = (int)floorf(rcp * x2); y2 = 2.0f * (float)q2; }
        if (i3 < N) { q3 = (int)floorf(rcp * x3); y3 = 2.0f * (float)q3; }
        if (i4 < N) { q4 = (int)floorf(rcp * x4); y4 = 2.0f * (float)q4; }
        if (i5 < N) { q5 = (int)floorf(rcp * x5); y5 = 2.0f * (float)q5; }
        float l_yy = 0.25f * ((y0 * y0 + y1 * y1) + (y2 * y2 + y3 * y3) + (y4 * y4 + y5 * y5));
        float l_xy = 0.5f  * ((x0 * y0 + x1 * y1) + (x2 * y2 + x3 * y3) + (x4 * y4 + x5 * y5));
        int l_q = (q0 + q1) + (q2 + q3) + (q4 + q5);
        yy = sc_enc_warp_sum(l_yy, G, mask);
        xy = sc_enc_warp_sum(l_xy, G, mask);
        for (int d = G >> 1; d >= 1; d >>= 1) l_q += __shfl_xor_sync(mask, l_q, d, G);
        pulsesLeft -= l_q;
    }

    if (pulsesLeft > N + 3) {
        float tmp = (float)pulsesLeft;
        yy = fmaf(tmp, tmp, yy);
        yy = fmaf(tmp, __shfl_sync(mask, y0, 0, G), yy);
        if (lane == 0) q0 += pulsesLeft;
        pulsesLeft = 0;
    }

    for (int p = 0; p < pulsesLeft; p++) {
        yy += 1.0f;
        int best_id = i0;
        float best_num = -1.0f, best_den = 1.0f;
        if (i0 < N) { float rx = xy + x0; best_num = rx * rx; best_den = yy + y0; }
        if (i1 < N) { float rx = xy + x1, ry = yy + y1; rx *= rx; if (best_den * rx > ry * best_num) { best_num = rx; best_den = ry; best_id = i1; } }
        if (i2 < N) { float rx = xy + x2, ry = yy + y2; rx *= rx; if (best_den * rx > ry * best_num) { best_num = rx; best_den = ry; best_id = i2; } }
        if (i3 < N) { float rx = xy + x3, ry = yy + y3; rx *= rx; if (best_den * rx > ry * best_num) { best_num = rx; best_den = ry; best_id = i3; } }
        if (i4 < N) { float rx = xy + x4, ry = yy + y4; rx *= rx; if (best_den * rx > ry * best_num) { best_num = rx; best_den = ry; best_id = i4; } }
        if (i5 < N) { float rx = xy + x5, ry = yy + y5; rx *= rx; if (best_den * rx > ry * best_num) { best_num = rx; best_den = ry; best_id = i5; } }

        for (int d = G >> 1; d >= 1; d >>= 1) {
            float o_num = __shfl_xor_sync(mask, best_num, d, G);
            float o_den = __shfl_xor_sync(mask, best_den, d, G);
            int   o_id  = __shfl_xor_sync(mask, best_id,  d, G);
            if (o_id < N) {
                float lhs = best_den * o_num;
                float rhs = o_den * best_num;
                if (best_id >= N || lhs > rhs || (lhs == rhs && o_id < best_id)) {
                    best_num = o_num; best_den = o_den; best_id = o_id;
                }
            }
        }

        int win_lane = best_id & g_mask;
        int win_r    = best_id >> g_shift;
        float wx = 0.0f, wy = 0.0f;
        if (lane == win_lane) {
            if      (win_r == 0) { wx = x0; wy = y0; y0 += 2.0f; q0++; }
            else if (win_r == 1) { wx = x1; wy = y1; y1 += 2.0f; q1++; }
            else if (win_r == 2) { wx = x2; wy = y2; y2 += 2.0f; q2++; }
            else if (win_r == 3) { wx = x3; wy = y3; y3 += 2.0f; q3++; }
            else if (win_r == 4) { wx = x4; wy = y4; y4 += 2.0f; q4++; }
            else                 { wx = x5; wy = y5; y5 += 2.0f; q5++; }
        }
        xy += __shfl_sync(mask, wx, win_lane, G);
        yy += __shfl_sync(mask, wy, win_lane, G);
    }

    if (i0 < N) iy[i0] = (sgn & 1u)  ? -q0 : q0;
    if (i1 < N) iy[i1] = (sgn & 2u)  ? -q1 : q1;
    if (i2 < N) iy[i2] = (sgn & 4u)  ? -q2 : q2;
    if (i3 < N) iy[i3] = (sgn & 8u)  ? -q3 : q3;
    if (i4 < N) iy[i4] = (sgn & 16u) ? -q4 : q4;
    if (i5 < N) iy[i5] = (sgn & 32u) ? -q5 : q5;
    __syncwarp(mask);
    return yy;
}

/* Memory-backed warp PVQ search for N > 6*G (e.g., G=8/16 on wide bands 19..20) */
__device__ __noinline__ static float sc_pvq_search_coop_mem(
    float *__restrict__ X, int *__restrict__ iy, float *__restrict__ y2,
    int K, int N, int lane, int G, unsigned mask)
{
    unsigned sgn = 0u;
    float l_sum = 0.0f;
    for (int r = 0, j = lane; j < N; r++, j += G) {
        float v = X[j];
        if (v < 0.0f) { sgn |= (1u << r); v = -v; }
        X[j]  = v;
        iy[j] = 0;
        y2[j] = 0.0f;
        l_sum += v;
    }
    __syncwarp(mask);

    float xy = 0.0f, yy = 0.0f;
    int pulsesLeft = K;
    if (K > (N >> 1)) {
        float sum = sc_enc_warp_sum(l_sum, G, mask);
        if (!(sum > EPSILON && sum < 64.0f)) {
            for (int j = lane; j < N; j += G) X[j] = (j == 0) ? 1.0f : 0.0f;
            __syncwarp(mask);
            sum = 1.0f;
        }
        float rcp = ((float)K + 0.8f) * celt_rcp(sum);
        float l_yy = 0.0f, l_xy = 0.0f;
        int l_q = 0;
        for (int j = lane; j < N; j += G) {
            int q = (int)floorf(rcp * X[j]);
            float yf = (float)q;
            iy[j] = q;
            y2[j] = 2.0f * yf;
            l_yy = fmaf(yf, yf, l_yy);
            l_xy = fmaf(X[j], yf, l_xy);
            l_q += q;
        }
        __syncwarp(mask);
        yy = sc_enc_warp_sum(l_yy, G, mask);
        xy = sc_enc_warp_sum(l_xy, G, mask);
        for (int d = G >> 1; d >= 1; d >>= 1) l_q += __shfl_xor_sync(mask, l_q, d, G);
        pulsesLeft -= l_q;
    }

    if (pulsesLeft > N + 3) {
        float tmp = (float)pulsesLeft;
        yy = fmaf(tmp, tmp, yy);
        yy = fmaf(tmp, y2[0], yy);
        if (lane == 0) iy[0] += pulsesLeft;
        __syncwarp(mask);
        pulsesLeft = 0;
    }

    for (int p = 0; p < pulsesLeft; p++) {
        yy += 1.0f;
        int best_id = lane;
        float best_num = -1.0f, best_den = 1.0f;
        if (lane < N) {
            float rx = xy + X[lane];
            best_num = rx * rx;
            best_den = yy + y2[lane];
            for (int j = lane + G; j < N; j += G) {
                float rxy = xy + X[j], ryy = yy + y2[j];
                rxy *= rxy;
                if (best_den * rxy > ryy * best_num) {
                    best_num = rxy; best_den = ryy; best_id = j;
                }
            }
        }
        for (int d = G >> 1; d >= 1; d >>= 1) {
            float o_num = __shfl_xor_sync(mask, best_num, d, G);
            float o_den = __shfl_xor_sync(mask, best_den, d, G);
            int   o_id  = __shfl_xor_sync(mask, best_id,  d, G);
            if (o_id < N) {
                float lhs = best_den * o_num;
                float rhs = o_den * best_num;
                if (best_id >= N || lhs > rhs || (lhs == rhs && o_id < best_id)) {
                    best_num = o_num; best_den = o_den; best_id = o_id;
                }
            }
        }
        xy += X[best_id];
        yy += y2[best_id];
        if (lane == 0) {
            y2[best_id] += 2.0f;
            iy[best_id] += 1;
        }
        __syncwarp(mask);
    }

    for (int r = 0, j = lane; j < N; r++, j += G) {
        if (sgn & (1u << r)) iy[j] = -iy[j];
    }
    __syncwarp(mask);
    return yy;
}

__device__ __noinline__ static unsigned sc_alg_quant(
    CuopusEncScratchSlot *S, const CuopusEncSram *sr,
    float *__restrict__ X, int N, int K, int spread, int B,
    ec_enc *enc, float gain, int resynth,
    int lane, int G, unsigned mask)
{
    int *iy = S->u.p2.iy;
    sc_enc_exp_rotation_coop(X, N, 1, B, K, spread, lane, G, mask);

    float yy = 0.0f;
    if (G >= 8 && N >= 8) {
        if (N <= 6 * G) yy = sc_pvq_search_coop_reg6(X, iy, K, N, lane, G, mask);
        else            yy = sc_pvq_search_coop_mem (X, iy, S->u.p2.pvq_y2, K, N, lane, G, mask);
    } else {
        if (lane == 0) yy = sc_pvq_search_fast(X, iy, S->u.p2.pvq_y2, K, N);
        __syncwarp(mask);
        yy = __shfl_sync(mask, yy, 0, G);
    }

    if (lane == 0) sc_encode_pulses_sram(sr, iy, N, K, enc);

    if (resynth) {
        float g = rsqrtf(yy) * gain;
        for (int j = lane; j < N; j += G) X[j] = g * (float)iy[j];
        __syncwarp(mask);
        sc_enc_exp_rotation_coop(X, N, -1, B, K, spread, lane, G, mask);
    }
    if (B <= 1) return 1u;
    int N0 = N / B;
    unsigned cm = 0u;
    for (int j = lane; j < N; j += G) {
        if (iy[j]) cm |= (1u << (j / N0));
    }
    for (int d = G >> 1; d >= 1; d >>= 1) cm |= __shfl_xor_sync(mask, cm, d, G);
    return cm;
}

__device__ __noinline__ static void sc_enc_compute_theta_lane0(
    CuopusEncBandCtx *ctx, CuopusEncSplitRes *res,
    float *X, float *Y, int N, int *b, int B, int B0, int LM, int stereo, int *fill)
{
    const OpusCustomMode *m = ctx->m;
    int i = ctx->i;
    ec_enc *ec = ctx->ec;

    int pulse_cap = __ldg(&m->logN[i]) + LM * (1 << BITRES);
    int offset = (pulse_cap >> 1) - ((stereo && N == 2) ? QTHETA_OFFSET_TWOPHASE : QTHETA_OFFSET);
    int qn = compute_qn(N, *b, offset, pulse_cap, stereo);
    if (stereo && i >= ctx->intensity) qn = 1;

    int itheta = stereo_itheta(X, Y, stereo, N, 0);
    opus_int32 tell = ec_tell_frac(ec);
    int inv = 0;

    if (qn != 1) {
        if (!stereo || ctx->theta_round == 0) {
            itheta = (itheta * (opus_int32)qn + 8192) >> 14;
            if (!stereo && ctx->avoid_split_noise && itheta > 0 && itheta < qn) {
                int unq = (int)celt_udiv((opus_uint32)itheta * 16384u, (opus_uint32)qn);
                int im = bitexact_cos((opus_int16)unq);
                int is = bitexact_cos((opus_int16)(16384 - unq));
                int dl = FRAC_MUL16((N - 1) << 7, bitexact_log2tan(is, im));
                if (dl > *b) itheta = qn;
                else if (dl < -*b) itheta = 0;
            }
        } else {
            int bias = (itheta > 8192) ? (32767 / qn) : (-32767 / qn);
            int down = IMIN(qn - 1, IMAX(0, (itheta * (opus_int32)qn + bias) >> 14));
            itheta = (ctx->theta_round < 0) ? down : (down + 1);
        }

        if (stereo && N > 2) {
            int p0 = 3, x = itheta, x0 = qn >> 1;
            int ft = p0 * (x0 + 1) + x0;
            unsigned fl = (unsigned)(x <= x0 ? p0 * x : (x - 1 - x0) + (x0 + 1) * p0);
            unsigned fh = (unsigned)(x <= x0 ? p0 * (x + 1) : (x - x0) + (x0 + 1) * p0);
            ec_encode(ec, fl, fh, (unsigned)ft);
        } else if (B0 > 1 || stereo) {
            ec_enc_uint(ec, (unsigned)itheta, (unsigned)(qn + 1));
        } else {
            int ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
            int fs = (itheta <= (qn >> 1)) ? (itheta + 1) : (qn + 1 - itheta);
            int fl = (itheta <= (qn >> 1)) ? ((itheta * (itheta + 1)) >> 1)
                   : (ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1));
            ec_encode(ec, (unsigned)fl, (unsigned)(fl + fs), (unsigned)ft);
        }
        itheta = (int)celt_udiv((opus_uint32)itheta * 16384u, (opus_uint32)qn);
        if (stereo) {
            if (itheta == 0) intensity_stereo(m, X, Y, ctx->bandE, i, N);
            else             stereo_split(X, Y, N);
        }
    } else if (stereo) {
        inv = (itheta > 8192 && !ctx->disable_inv) ? 1 : 0;
        if (inv) { for (int j = 0; j < N; j++) Y[j] = -Y[j]; }
        intensity_stereo(m, X, Y, ctx->bandE, i, N);
        if (*b > (2 << BITRES) && ctx->remaining_bits > (2 << BITRES)) {
            ec_enc_bit_logp(ec, inv, 2);
        } else {
            inv = 0;
        }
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
    res->inv = inv; res->imid = imid; res->iside = iside;
    res->delta = delta; res->itheta = itheta; res->qalloc = qalloc;
}

__device__ static __forceinline__ void sc_enc_compute_theta(
    CuopusEncBandCtx *ctx, CuopusEncSplitRes *res,
    float *X, float *Y, int N, int *b, int B, int B0, int LM, int stereo, int *fill)
{
    int b_v = *b, f_v = *fill;
    if (ctx->lane == 0) {
        sc_enc_compute_theta_lane0(ctx, res, X, Y, N, &b_v, B, B0, LM, stereo, &f_v);
    }
    __syncwarp(ctx->mask);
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

__device__ static __forceinline__ unsigned sc_enc_quant_band_n1(
    CuopusEncBandCtx *ctx, float *X, float *Y, float *lowband_out)
{
    if (ctx->lane == 0) {
        int stereo = (Y != NULL) ? 1 : 0;
        float *x = X;
        for (int c = 0; c <= stereo; c++) {
            int sign = 0;
            if (ctx->remaining_bits >= (1 << BITRES)) {
                sign = (x[0] < 0.0f) ? 1 : 0;
                ec_enc_bits(ctx->ec, (unsigned)sign, 1);
                ctx->remaining_bits -= (1 << BITRES);
            }
            if (ctx->resynth) x[0] = sign ? -1.0f : 1.0f;
            x = Y;
        }
        if (lowband_out) lowband_out[0] = X[0];
    }
    __syncwarp(ctx->mask);
    ctx->remaining_bits = __shfl_sync(ctx->mask, ctx->remaining_bits, 0, ctx->G);
    return 1u;
}

__device__ __noinline__ static unsigned sc_enc_quant_partition(
    CuopusEncBandCtx *ctx, float *X_in, int N_in, int b_in, int B_in,
    float *lowband_in, int LM_in, float gain_in, int fill_in)
{
    const OpusCustomMode *m = ctx->m;
    int i = ctx->i, lane = ctx->lane, G = ctx->G;
    unsigned mask = ctx->mask;
    CuopusEncSplitFrame *stk = ctx->S->u.p2.stk;
    int sp = 0;
    unsigned ret_cm = 0u;

    if (lane == 0) {
        stk[0].X = X_in; stk[0].lowband = lowband_in;
        stk[0].gain = gain_in; stk[0].N = (int16_t)N_in;
        stk[0].b = (int16_t)b_in; stk[0].B = (uint8_t)B_in; stk[0].B0 = (uint8_t)B_in;
        stk[0].LM = (int8_t)LM_in; stk[0].fill = (int16_t)fill_in;
        stk[0].stage = 0;
    }
    __syncwarp(mask);

    while (sp >= 0) {
        CuopusEncSplitFrame f_val = stk[sp];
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
                CuopusEncSplitRes sr;
                sc_enc_compute_theta(ctx, &sr, f_val.X, f_val.X + N, N, &b, B, B0, LM, 0, &fill);

                float mid  = (1.0f / 32768.0f) * (float)sr.imid;
                float side = (1.0f / 32768.0f) * (float)sr.iside;
                int delta = sr.delta;
                if (B0 > 1 && (sr.itheta & 0x3fff)) {
                    if (sr.itheta > 8192) delta -= delta >> (4 - LM);
                    else delta = IMIN(0, delta + ((N << BITRES) >> (5 - LM)));
                }
                int mbits = IMAX(0, IMIN(b, (b - delta) / 2));
                int sbits = b - mbits;
                ctx->remaining_bits -= sr.qalloc;
                int swap_order = (mbits < sbits) ? 1 : 0;

                if (lane == 0) {
                    CuopusEncSplitFrame *f = &stk[sp];
                    f->N = (int16_t)N; f->LM = (int8_t)LM;
                    f->B = (uint8_t)B; f->fill = (int16_t)fill;
                    f->mid = mid; f->side = side;
                    f->itheta = (int16_t)sr.itheta;
                    f->mbits = (int16_t)mbits; f->sbits = (int16_t)sbits;
                    f->rem_save = ctx->remaining_bits;
                    f->swap_order = (uint8_t)swap_order;
                    f->stage = 1;

                    CuopusEncSplitFrame *ch = &stk[sp + 1];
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
                int q = bits2pulses(m, i, f_val.LM, f_val.b);
                int curr_bits = pulses2bits(m, i, f_val.LM, q);
                ctx->remaining_bits -= curr_bits;
                while (ctx->remaining_bits < 0 && q > 0) {
                    ctx->remaining_bits += curr_bits;
                    q--;
                    curr_bits = pulses2bits(m, i, f_val.LM, q);
                    ctx->remaining_bits -= curr_bits;
                }
                unsigned cm = 0u;
                if (q != 0) {
                    int K = get_pulses(q);
                    cm = sc_alg_quant(ctx->S, ctx->sr, f_val.X, f_val.N, K, ctx->spread, f_val.B,
                                      ctx->ec, f_val.gain, ctx->resynth, lane, G, mask);
                } else if (ctx->resynth) {
                    if (lane == 0) {
                        unsigned cm_mask = (1u << f_val.B) - 1u;
                        int fill = f_val.fill & (int)cm_mask;
                        if (!fill) {
                            for (int j = 0; j < f_val.N; j++) f_val.X[j] = 0.0f;
                        } else {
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
                            renormalise_vector(f_val.X, f_val.N, f_val.gain, 0);
                        }
                    }
                    __syncwarp(mask);
                    cm        = __shfl_sync(mask, cm,        0, G);
                    ctx->seed = __shfl_sync(mask, ctx->seed, 0, G);
                }
                ret_cm = cm;
                sp--;
            }
        } else if (f_val.stage == 1) {
            if (lane == 0) {
                CuopusEncSplitFrame *f = &stk[sp];
                f->stage = 2;
                int N = f_val.N;
                if (!f_val.swap_order) {
                    f->cm0 = (uint16_t)ret_cm;
                    int reb = f_val.mbits - (f_val.rem_save - ctx->remaining_bits);
                    int sbits = f_val.sbits;
                    if (reb > (3 << BITRES) && f_val.itheta != 0) sbits += reb - (3 << BITRES);
                    CuopusEncSplitFrame *ch = &stk[sp + 1];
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
                    CuopusEncSplitFrame *ch = &stk[sp + 1];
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

__device__ static __forceinline__ void sc_deinterleave_hadamard_coop(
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

__device__ static __forceinline__ void sc_interleave_hadamard_coop(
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

__device__ __noinline__ static unsigned sc_enc_quant_band(
    CuopusEncBandCtx *ctx, float *X, int N, int b, int B,
    float *lowband, int LM, float *lowband_out, float gain,
    float *lowband_scratch, int fill)
{
    if (N == 1) return sc_enc_quant_band_n1(ctx, X, NULL, lowband_out);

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
        if (lane == 0) {
            haar1(X, N >> k, 1 << k);
            if (lowband) haar1(lowband, N >> k, 1 << k);
        }
        int lo = fill & 0xF, hi = fill >> 4;
        int bl = (lo == 0) ? 0 : ((lo < 4) ? 1 : (((lo & 3) == 0) ? 2 : 3));
        int bh = (hi == 0) ? 0 : ((hi < 4) ? 1 : (((hi & 3) == 0) ? 2 : 3));
        fill = bl | (bh << 2);
    }
    B >>= recombine;
    N_B <<= recombine;

    while ((N_B & 1) == 0 && tf_change < 0) {
        if (lane == 0) {
            haar1(X, N_B, B);
            if (lowband) haar1(lowband, N_B, B);
        }
        fill |= fill << B;
        B <<= 1;
        N_B >>= 1;
        time_divide++;
        tf_change++;
    }
    B0 = B;
    int N_B0 = N_B;

    if (B0 > 1) {
        __syncwarp(mask);
        sc_deinterleave_hadamard_coop(X, ctx->S->freq[0], N_B >> recombine, B0 << recombine, longBlocks, lane, G, mask);
        if (lowband) sc_deinterleave_hadamard_coop(lowband, ctx->S->freq[0], N_B >> recombine, B0 << recombine, longBlocks, lane, G, mask);
    } else {
        __syncwarp(mask);
    }

    unsigned cm = sc_enc_quant_partition(ctx, X, N, b, B, lowband, LM, gain, fill);

    if (ctx->resynth) {
        if (B0 > 1) {
            sc_interleave_hadamard_coop(X, ctx->S->freq[0], N_B >> recombine, B0 << recombine, longBlocks, lane, G, mask);
        }
        if (lane == 0) {
            int nb_t = N_B0, b_t = B0;
            for (int k = 0; k < time_divide; k++) {
                b_t >>= 1; nb_t <<= 1;
                haar1(X, nb_t, b_t);
            }
            for (int k = 0; k < recombine; k++) {
                haar1(X, N0 >> k, 1 << k);
            }
        }
        __syncwarp(mask);
        N_B = N_B0; B = B0;
        for (int k = 0; k < time_divide; k++) {
            B >>= 1; N_B <<= 1;
            cm |= cm >> B;
        }
        for (int k = 0; k < recombine; k++) {
            unsigned out_cm = 0u;
            if (cm & 1u) out_cm |= 0x03u;
            if (cm & 2u) out_cm |= 0x0Cu;
            if (cm & 4u) out_cm |= 0x30u;
            if (cm & 8u) out_cm |= 0xC0u;
            cm = out_cm;
        }
        B <<= recombine;
        if (lowband_out) {
            float sc = sqrtf((float)N0);
            for (int j = lane; j < N0; j += G) lowband_out[j] = sc * X[j];
            __syncwarp(mask);
        }
        cm &= (1u << B) - 1u;
    }
    return cm;
}

__device__ __noinline__ static void sc_enc_stereo_resynth_coop(
    float *__restrict__ X, float *__restrict__ Y, float mid, int N, int inv,
    int lane, int G, unsigned mask)
{
    if (N != 2) {
        for (int j = lane; j < N; j += G) {
            float xl = mid * X[j], yr = Y[j];
            X[j] = xl - yr;
            Y[j] = xl + yr;
        }
        __syncwarp(mask);
        float xp = 0.0f, yp = 0.0f;
        for (int j = lane; j < N; j += G) { xp = fmaf(X[j], X[j], xp); yp = fmaf(Y[j], Y[j], yp); }
        float gl = rsqrtf(1e-15f + sc_enc_warp_sum(xp, G, mask));
        float gr = rsqrtf(1e-15f + sc_enc_warp_sum(yp, G, mask));
        for (int j = lane; j < N; j += G) { X[j] *= gl; Y[j] *= gr; }
    }
    if (inv) {
        for (int j = lane; j < N; j += G) Y[j] = -Y[j];
    }
    __syncwarp(mask);
}

__device__ __noinline__ static unsigned sc_enc_quant_band_stereo(
    CuopusEncBandCtx *ctx, float *X, float *Y, int N, int b, int B,
    float *lowband, int LM, float *lowband_out, float *lowband_scratch, int fill)
{
    if (N == 1) return sc_enc_quant_band_n1(ctx, X, Y, lowband_out);

    int lane = ctx->lane, G = ctx->G;
    unsigned mask = ctx->mask;
    int orig_fill = fill;
    CuopusEncSplitRes sr;
    sc_enc_compute_theta(ctx, &sr, X, Y, N, &b, B, B, LM, 1, &fill);
    float mid  = (1.0f / 32768.0f) * (float)sr.imid;
    float side = (1.0f / 32768.0f) * (float)sr.iside;
    unsigned cm = 0u;

    if (N == 2) {
        int sbits = (sr.itheta != 0 && sr.itheta != 16384) ? (1 << BITRES) : 0;
        int mbits = b - sbits;
        int c = (sr.itheta > 8192);
        ctx->remaining_bits -= sr.qalloc + sbits;
        float *x2 = c ? Y : X;
        float *y2 = c ? X : Y;
        int sign = 0;
        if (sbits && lane == 0) {
            sign = (x2[0] * y2[1] - x2[1] * y2[0] < 0.0f) ? 1 : 0;
            ec_enc_bits(ctx->ec, (unsigned)sign, 1);
        }
        sign = __shfl_sync(mask, sign, 0, G);
        sign = 1 - 2 * sign;
        cm = sc_enc_quant_band(ctx, x2, 2, mbits, B, lowband, LM, lowband_out, 1.0f, lowband_scratch, orig_fill);
        if (lane == 0) {
            y2[0] = (float)(-sign) * x2[1];
            y2[1] = (float)(sign)  * x2[0];
            if (ctx->resynth) {
                float x0 = mid * X[0], x1 = mid * X[1];
                float y0 = side * Y[0], y1 = side * Y[1];
                X[0] = x0 - y0; Y[0] = x0 + y0;
                X[1] = x1 - y1; Y[1] = x1 + y1;
            }
        }
        __syncwarp(mask);
    } else {
        int mbits = IMAX(0, IMIN(b, (b - sr.delta) / 2));
        int sbits = b - mbits;
        ctx->remaining_bits -= sr.qalloc;
        opus_int32 reb_base = ctx->remaining_bits;
        if (mbits >= sbits) {
            cm = sc_enc_quant_band(ctx, X, N, mbits, B, lowband, LM, lowband_out, 1.0f, lowband_scratch, fill);
            int reb = mbits - (reb_base - ctx->remaining_bits);
            if (reb > (3 << BITRES) && sr.itheta != 0) sbits += reb - (3 << BITRES);
            cm |= sc_enc_quant_band(ctx, Y, N, sbits, B, NULL, LM, NULL, side, NULL, fill >> B);
        } else {
            cm = sc_enc_quant_band(ctx, Y, N, sbits, B, NULL, LM, NULL, side, NULL, fill >> B);
            int reb = sbits - (reb_base - ctx->remaining_bits);
            if (reb > (3 << BITRES) && sr.itheta != 16384) mbits += reb - (3 << BITRES);
            cm |= sc_enc_quant_band(ctx, X, N, mbits, B, lowband, LM, lowband_out, 1.0f, lowband_scratch, fill);
        }
    }
    if (ctx->resynth) {
        sc_enc_stereo_resynth_coop(X, Y, mid, N, sr.inv, lane, G, mask);
    }
    return cm;
}

/* Extracted RDO stereo band helper: accesses S->u.p2.rdo_save[] at point of use (minimal live pointer spills!) */
__device__ __noinline__ static unsigned sc_enc_theta_rdo_band(
    CuopusEncBandCtx *ctx, float *X, float *Y, int N, int b, int B,
    float *eff_lb, float *lb_out, float *lb_scr, unsigned cm, int last)
{
    CuopusEncScratchSlot *S = ctx->S;
    int i = ctx->i, lane = ctx->lane, G = ctx->G;
    unsigned mask = ctx->mask;

    float w[2];
    compute_channel_weights(S->bandE[i], S->bandE[i + 21], w);
    if (lane == 0) S->u.p2.ec_save[0] = *ctx->ec;
    opus_int32 rem_s0 = ctx->remaining_bits;
    opus_uint32 seed_s0 = ctx->seed;
    for (int j = lane; j < N; j += G) { S->u.p2.rdo_save[1][j] = X[j]; S->u.p2.rdo_save[2][j] = Y[j]; }
    __syncwarp(mask);

    ctx->theta_round = -1;
    unsigned cm2 = sc_enc_quant_band_stereo(ctx, X, Y, N, b, B, eff_lb, 3, lb_out, lb_scr, (int)cm);
    float d0x = 0.0f, d0y = 0.0f;
    for (int j = lane; j < N; j += G) {
        d0x = fmaf(S->u.p2.rdo_save[1][j], X[j], d0x);
        d0y = fmaf(S->u.p2.rdo_save[2][j], Y[j], d0y);
    }
    float dist0 = w[0] * sc_enc_warp_sum(d0x, G, mask) + w[1] * sc_enc_warp_sum(d0y, G, mask);

    opus_int32 rem_s2 = ctx->remaining_bits;
    opus_uint32 seed_s2 = ctx->seed;
    for (int j = lane; j < N; j += G) {
        S->u.p2.rdo_save[3][j] = X[j];
        S->u.p2.rdo_save[4][j] = Y[j];
        if (!last) S->u.p2.rdo_save[5][j] = lb_out[j];
    }
    if (lane == 0) {
        ec_enc es0 = S->u.p2.ec_save[0];
        ec_enc es2 = *ctx->ec;
        S->u.p2.ec_save[1] = es2;
        int sf = (int)(es2.offs - es0.offs);
        int sb = (int)(es2.end_offs - es0.end_offs);
        unsigned char *bb = es0.buf + es0.offs;
        unsigned char *eb = es0.buf + es0.storage - es2.end_offs;
        for (int j = 0; j < sf; j++) S->u.p2.rdo_bytes[j] = bb[j];
        for (int j = 0; j < sb; j++) S->u.p2.rdo_bytes[sf + j] = eb[j];
        *ctx->ec = es0;
    }
    ctx->remaining_bits = rem_s0;
    ctx->seed = seed_s0;
    for (int j = lane; j < N; j += G) { X[j] = S->u.p2.rdo_save[1][j]; Y[j] = S->u.p2.rdo_save[2][j]; }
    __syncwarp(mask);

    ctx->theta_round = 1;
    unsigned x_cm = sc_enc_quant_band_stereo(ctx, X, Y, N, b, B, eff_lb, 3, lb_out, lb_scr, (int)cm);
    float d1x = 0.0f, d1y = 0.0f;
    for (int j = lane; j < N; j += G) {
        d1x = fmaf(S->u.p2.rdo_save[1][j], X[j], d1x);
        d1y = fmaf(S->u.p2.rdo_save[2][j], Y[j], d1y);
    }
    float dist1 = w[0] * sc_enc_warp_sum(d1x, G, mask) + w[1] * sc_enc_warp_sum(d1y, G, mask);

    int pick0 = __shfl_sync(mask, (int)(dist0 >= dist1), 0, G);
    if (pick0) {
        x_cm = cm2;
        ctx->remaining_bits = rem_s2;
        ctx->seed = seed_s2;
        for (int j = lane; j < N; j += G) {
            X[j] = S->u.p2.rdo_save[3][j];
            Y[j] = S->u.p2.rdo_save[4][j];
            if (!last) lb_out[j] = S->u.p2.rdo_save[5][j];
        }
        if (lane == 0) {
            ec_enc es0 = S->u.p2.ec_save[0];
            ec_enc es2 = S->u.p2.ec_save[1];
            int sf = (int)(es2.offs - es0.offs);
            int sb = (int)(es2.end_offs - es0.end_offs);
            unsigned char *bb = es0.buf + es0.offs;
            unsigned char *eb = es0.buf + es0.storage - es2.end_offs;
            *ctx->ec = es2;
            for (int j = 0; j < sf; j++) bb[j] = S->u.p2.rdo_bytes[j];
            for (int j = 0; j < sb; j++) eb[j] = S->u.p2.rdo_bytes[sf + j];
        }
        __syncwarp(mask);
    }
    return x_cm;
}

__device__ __noinline__ static void sc_enc_quant_all_bands(
    CuopusEncScratchSlot *S, const OpusCustomMode *m, const CuopusEncSram *sr,
    int end, int C, int shortBlocks, int spread, int dual_stereo, int intensity,
    opus_int32 total_bits, opus_int32 balance, ec_enc *ec, int codedBands,
    int complexity, int disable_inv,
    int lane, int G, unsigned mask)
{
    const opus_int16 *eBands = m->eBands;
    const int LM = 3, M = 8;
    int B = shortBlocks ? M : 1;
    int theta_rdo = (C == 2 && !dual_stereo && complexity >= 8) ? 1 : 0;
    int resynth = theta_rdo;

    float *X_ = S->u.p2.X[0];
    float *Y_ = (C == 2) ? S->u.p2.X[1] : NULL;
    float *norm  = S->u.p2.norm[0];
    float *norm2 = S->u.p2.norm[1];
    float *lowband_scratch = resynth ? S->u.p2.rdo_save[0] : (X_ + M * eBands[20]);

    CuopusEncBandCtx ctx;
    ctx.m = m; ctx.sr = sr; ctx.ec = ec; ctx.S = S;
    ctx.bandE = S->bandE; ctx.intensity = intensity; ctx.spread = spread;
    ctx.seed = S->rng; ctx.resynth = resynth; ctx.theta_round = 0;
    ctx.disable_inv = disable_inv; ctx.avoid_split_noise = (B > 1) ? 1 : 0;
    ctx.lane = lane; ctx.G = G; ctx.mask = mask;

    int lowband_offset = 0, update_lowband = 1;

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

        if (resynth && (M * eBands[i] - N >= 0 || i == 1) && (update_lowband || lowband_offset == 0))
            lowband_offset = i;

        int tf_change = S->tf_res[i];
        ctx.tf_change = tf_change;
        float *lb_scr = (last && !theta_rdo) ? NULL : lowband_scratch;

        int effective_lowband = -1;
        unsigned x_cm, y_cm;
        if (lowband_offset != 0 && (spread != SPREAD_AGGRESSIVE || B > 1 || tf_change < 0)) {
            effective_lowband = IMAX(0, M * eBands[lowband_offset] - N);
            int fs = lowband_offset;
            while (M * eBands[--fs] > effective_lowband) {}
            int fe = lowband_offset - 1;
            while (++fe < i && M * eBands[fe] < effective_lowband + N) {}
            x_cm = y_cm = 0u;
            for (int fi = fs; fi < fe; fi++) {
                x_cm |= S->collapse_masks[fi * C + 0];
                y_cm |= S->collapse_masks[fi * C + C - 1];
            }
        } else {
            x_cm = y_cm = (1u << B) - 1u;
        }

        if (dual_stereo && i == intensity) {
            dual_stereo = 0;
            if (resynth) {
                int n_el = M * eBands[i];
                for (int j = lane; j < n_el; j += G) norm[j] = 0.5f * (norm[j] + norm2[j]);
                __syncwarp(mask);
            }
        }

        float *lb_out = last ? NULL : (norm + M * eBands[i]);
        float *eff_lb = (effective_lowband >= 0) ? (norm + effective_lowband) : NULL;
        if (dual_stereo) {
            x_cm = sc_enc_quant_band(&ctx, X, N, b >> 1, B, eff_lb, LM, lb_out, 1.0f, lb_scr, (int)x_cm);
            y_cm = sc_enc_quant_band(&ctx, Y, N, b >> 1, B,
                                     effective_lowband >= 0 ? (norm2 + effective_lowband) : NULL,
                                     LM, last ? NULL : (norm2 + M * eBands[i]), 1.0f, lb_scr, (int)y_cm);
        } else if (Y != NULL) {
            if (theta_rdo && i < intensity && N > 1) {
                int pcap = __ldg(&m->logN[i]) + (3 << BITRES);
                int off_q = (pcap >> 1) - ((N == 2) ? QTHETA_OFFSET_TWOPHASE : QTHETA_OFFSET);
                int qn_chk = compute_qn(N, b, off_q, pcap, 1);
                if (qn_chk > 1) {
                    x_cm = sc_enc_theta_rdo_band(&ctx, X, Y, N, b, B, eff_lb, lb_out, lb_scr, x_cm | y_cm, last);
                } else {
                    ctx.theta_round = 0;
                    x_cm = sc_enc_quant_band_stereo(&ctx, X, Y, N, b, B, eff_lb, LM, lb_out, lb_scr, (int)(x_cm | y_cm));
                }
            } else {
                ctx.theta_round = 0;
                x_cm = sc_enc_quant_band_stereo(&ctx, X, Y, N, b, B, eff_lb, LM, lb_out, lb_scr, (int)(x_cm | y_cm));
            }
            y_cm = x_cm;
        } else {
            x_cm = sc_enc_quant_band(&ctx, X, N, b, B, eff_lb, LM, lb_out, 1.0f, lb_scr, (int)(x_cm | y_cm));
            y_cm = x_cm;
        }
        if (lane == 0) {
            S->collapse_masks[i * C + 0]     = (uint8_t)x_cm;
            S->collapse_masks[i * C + C - 1] = (uint8_t)y_cm;
        }
        __syncwarp(mask);
        balance += S->pulses[i] + tell;
        update_lowband = (b > (N << BITRES));
        ctx.avoid_split_noise = 0;
    }
    if (lane == 0) S->rng = ctx.seed;
}

/* 21-Band Parallel Zero-ALLOC Time-Frequency Analysis (uses dead S->freq[0..1] + 2-reg bitmask Viterbi) */
__device__ __noinline__ static int sc_tf_analysis_coop(
    CuopusEncScratchSlot *S, const OpusCustomMode *m,
    int len, int isTransient, int lambda,
    int lane, int G, unsigned mask)
{
    const opus_int16 *eBands = m->eBands;
    const int LM = 3;
    float bias = 0.04f * fmaxf(-0.25f, 0.5f - S->tf_estimate);
    const float *Xch = S->u.p2.X[S->tf_chan];

    for (int i = lane; i < len; i += G) {
        int j0 = 8 * (int)eBands[i];
        int N  = 8 * (int)(eBands[i + 1] - eBands[i]);
        int narrow = ((eBands[i + 1] - eBands[i]) == 1);
        float *tmp   = &S->freq[0][j0];
        float *tmp_1 = &S->freq[1][j0];
        for (int j = 0; j < N; j++) tmp[j] = Xch[j0 + j];

        float L1 = l1_metric(tmp, N, isTransient ? LM : 0, bias);
        float best_L1 = L1;
        int best_level = 0;
        if (isTransient && !narrow) {
            for (int j = 0; j < N; j++) tmp_1[j] = tmp[j];
            haar1(tmp_1, N >> LM, 1 << LM);
            L1 = l1_metric(tmp_1, N, LM + 1, bias);
            if (L1 < best_L1) { best_L1 = L1; best_level = -1; }
        }
        int k_lim = LM + !(isTransient || narrow);
        for (int k = 0; k < k_lim; k++) {
            int B = isTransient ? (LM - k - 1) : (k + 1);
            haar1(tmp, N >> k, 1 << k);
            L1 = l1_metric(tmp, N, B, bias);
            if (L1 < best_L1) { best_L1 = L1; best_level = k + 1; }
        }
        int met = isTransient ? (2 * best_level) : (-2 * best_level);
        if (narrow && (met == 0 || met == -2 * LM)) met -= 1;
        S->tf_res[i] = met;
    }
    __syncwarp(mask);

    int tf_select = 0;
    if (lane == 0) {
        int selcost[2];
        const int *imp = S->importance;
        for (int sel = 0; sel < 2; sel++) {
            int t0 = 2 * (int)tf_select_table[LM][4 * isTransient + 2 * sel + 0];
            int t1 = 2 * (int)tf_select_table[LM][4 * isTransient + 2 * sel + 1];
            int m0 = S->tf_res[0];
            int c0 = imp[0] * abs(m0 - t0);
            int c1 = imp[0] * abs(m0 - t1) + (isTransient ? 0 : lambda);
            for (int i = 1; i < len; i++) {
                int mi = S->tf_res[i];
                int curr0 = IMIN(c0, c1 + lambda);
                int curr1 = IMIN(c0 + lambda, c1);
                c0 = curr0 + imp[i] * abs(mi - t0);
                c1 = curr1 + imp[i] * abs(mi - t1);
            }
            selcost[sel] = IMIN(c0, c1);
        }
        if (selcost[1] < selcost[0] && isTransient) tf_select = 1;
        int t0 = 2 * (int)tf_select_table[LM][4 * isTransient + 2 * tf_select + 0];
        int t1 = 2 * (int)tf_select_table[LM][4 * isTransient + 2 * tf_select + 1];
        int c0 = imp[0] * abs(S->tf_res[0] - t0);
        int c1 = imp[0] * abs(S->tf_res[0] - t1) + (isTransient ? 0 : lambda);
        uint32_t path0 = 0u, path1 = 0u;
        for (int i = 1; i < len; i++) {
            int mi = S->tf_res[i];
            int f0 = c0, f1 = c1 + lambda;
            int curr0 = (f0 < f1) ? f0 : f1;
            if (!(f0 < f1)) path0 |= (1u << i);
            f0 = c0 + lambda; f1 = c1;
            int curr1 = (f0 < f1) ? f0 : f1;
            if (!(f0 < f1)) path1 |= (1u << i);
            c0 = curr0 + imp[i] * abs(mi - t0);
            c1 = curr1 + imp[i] * abs(mi - t1);
        }
        int cur_st = (c0 < c1) ? 0 : 1;
        S->tf_res[len - 1] = cur_st;
        for (int i = len - 2; i >= 0; i--) {
            cur_st = (int)(((cur_st ? path1 : path0) >> (i + 1)) & 1u);
            S->tf_res[i] = cur_st;
        }
    }
    __syncwarp(mask);
    return tf_select;
}

/* Zero-ALLOC Dynamic Allocation Analysis (uses dead S->freq[0][0..125] as scratch, 0 B stack/arena) */
__device__ __noinline__ static float sc_dynalloc_analysis(
    CuopusEncScratchSlot *S, const OpusCustomMode *m,
    int end, int C, int isTransient, int vbr, int constrained_vbr,
    int effectiveBytes, int *tot_boost_out)
{
    const opus_int16 *eBands = m->eBands;
    const opus_int16 *logN   = m->logN;
    float *follower    = S->freq[0];        /* [42] */
    float *noise_floor = S->freq[0] + 42;   /* [21] */
    float *bandLogE3   = S->freq[0] + 63;   /* [21] */
    float *mask_arr    = S->freq[0] + 84;   /* [21] */
    float *sig_arr     = S->freq[0] + 105;  /* [21] */

    for (int i = 0; i < 21; i++) S->offsets[i] = 0;
    float maxDepth = -31.9f;
    for (int i = 0; i < end; i++) {
        noise_floor[i] = 0.0625f * (float)logN[i] + 0.5f + (float)(9 - 24) - eMeans[i]
                       + 0.0062f * (float)((i + 5) * (i + 5));
    }
    for (int c = 0; c < C; c++) {
        for (int i = 0; i < end; i++) {
            maxDepth = fmaxf(maxDepth, S->bandLogE[c * 21 + i] - noise_floor[i]);
        }
    }
    for (int i = 0; i < end; i++) {
        float mv = S->bandLogE[i] - noise_floor[i];
        if (C == 2) mv = fmaxf(mv, S->bandLogE[21 + i] - noise_floor[i]);
        mask_arr[i] = mv;
        sig_arr[i]  = mv;
    }
    for (int i = 1; i < end; i++)       mask_arr[i] = fmaxf(mask_arr[i], mask_arr[i - 1] - 2.0f);
    for (int i = end - 2; i >= 0; i--)  mask_arr[i] = fmaxf(mask_arr[i], mask_arr[i + 1] - 3.0f);
    float md_floor = fmaxf(0.0f, maxDepth - 12.0f);
    for (int i = 0; i < end; i++) {
        float smr = sig_arr[i] - fmaxf(md_floor, mask_arr[i]);
        int shift = IMIN(5, IMAX(0, -(int)floorf(0.5f + smr)));
        S->spread_weight[i] = 32 >> shift;
    }

    opus_int32 tot_boost = 0;
    if (effectiveBytes >= 45) {
        int last = 0;
        for (int c = 0; c < C; c++) {
            float *f = &follower[c * 21];
            for (int i = 0; i < end; i++) bandLogE3[i] = S->bandLogE2[c * 21 + i];
            f[0] = bandLogE3[0];
            for (int i = 1; i < end; i++) {
                if (bandLogE3[i] > bandLogE3[i - 1] + 0.5f) last = i;
                f[i] = fminf(f[i - 1] + 1.5f, bandLogE3[i]);
            }
            for (int i = last - 1; i >= 0; i--) {
                f[i] = fminf(f[i], fminf(f[i + 1] + 2.0f, bandLogE3[i]));
            }
            for (int i = 2; i < end - 2; i++) f[i] = fmaxf(f[i], median_of_5(&bandLogE3[i - 2]) - 1.0f);
            float tmp0 = median_of_3(&bandLogE3[0]) - 1.0f;
            f[0] = fmaxf(f[0], tmp0);
            f[1] = fmaxf(f[1], tmp0);
            float tmp1 = median_of_3(&bandLogE3[end - 3]) - 1.0f;
            f[end - 2] = fmaxf(f[end - 2], tmp1);
            f[end - 1] = fmaxf(f[end - 1], tmp1);
            for (int i = 0; i < end; i++) f[i] = fmaxf(f[i], noise_floor[i]);
        }
        if (C == 2) {
            for (int i = 0; i < end; i++) {
                follower[21 + i] = fmaxf(follower[21 + i], follower[i] - 4.0f);
                follower[i]      = fmaxf(follower[i], follower[21 + i] - 4.0f);
                follower[i]      = 0.5f * (fmaxf(0.0f, S->bandLogE[i] - follower[i])
                                         + fmaxf(0.0f, S->bandLogE[21 + i] - follower[21 + i]));
            }
        } else {
            for (int i = 0; i < end; i++) follower[i] = fmaxf(0.0f, S->bandLogE[i] - follower[i]);
        }
        for (int i = 0; i < end; i++) {
            S->importance[i] = (int)floorf(0.5f + 13.0f * celt_exp2(fminf(follower[i], 4.0f)));
        }
        if ((!vbr || constrained_vbr) && !isTransient) {
            for (int i = 0; i < end; i++) follower[i] *= 0.5f;
        }
        for (int i = 0; i < end; i++) {
            if (i < 8)       follower[i] *= 2.0f;
            if (i >= 12)     follower[i] *= 0.5f;
        }
        if (S->analysis.valid) {
            int lb_end = IMIN(LEAK_BANDS, end);
            for (int i = 0; i < lb_end; i++) {
                follower[i] += (1.0f / 64.0f) * (float)S->analysis.leak_boost[i];
            }
        }
        for (int i = 0; i < end; i++) {
            float fi = fminf(follower[i], 4.0f);
            int width = C * (eBands[i + 1] - eBands[i]) << 3;
            int boost, boost_bits;
            if (width < 6) {
                boost = (int)fi;
                boost_bits = boost * width << BITRES;
            } else if (width > 48) {
                boost = (int)(fi * 8.0f);
                boost_bits = (boost * width << BITRES) / 8;
            } else {
                boost = (int)(fi * (float)width / 6.0f);
                boost_bits = boost * 6 << BITRES;
            }
            if ((!vbr || (constrained_vbr && !isTransient))
                && ((tot_boost + boost_bits) >> BITRES >> 3) > 2 * effectiveBytes / 3) {
                opus_int32 cap = ((2 * effectiveBytes / 3) << BITRES << 3);
                S->offsets[i] = cap - tot_boost;
                tot_boost = cap;
                break;
            } else {
                S->offsets[i] = boost;
                tot_boost += boost_bits;
            }
        }
    } else {
        for (int i = 0; i < end; i++) S->importance[i] = 13;
    }
    *tot_boost_out = tot_boost;
    return maxDepth;
}

/* Zero-ALLOC Coarse Energy Quantizer with delta-only bitstream save */
__device__ static __forceinline__ int sc_quant_coarse_pass(
    int end, const float *__restrict__ eBands, float *__restrict__ oldEBands,
    opus_int32 budget, opus_int32 tell, const unsigned char *__restrict__ prob_model,
    float *__restrict__ error, ec_enc *enc, int C, int intra, float max_decay)
{
    static const unsigned char small_energy_icdf[3] = { 2, 1, 0 };
    int badness = 0;
    float prev[2] = { 0.0f, 0.0f };
    float coef = intra ? 0.0f : (29440.0f / 32768.0f); /* pred_coef[LM=3] = 16384/32768 = 0.5f! Wait: check LM=3! */
    float beta = intra ? (4915.0f / 32768.0f) : (6554.0f / 32768.0f);
    if (!intra) coef = 0.5f; /* pred_coef[3] = 16384/32768. = 0.5f */

    if (tell + 3 <= budget) ec_enc_bit_logp(enc, intra, 3);
    for (int i = 0; i < end; i++) {
        for (int c = 0; c < C; c++) {
            float x = eBands[i + c * 21];
            float oldE_raw = oldEBands[i + c * 21];
            float oldE = fmaxf(-9.0f, oldE_raw);
            float f = x - coef * oldE - prev[c];
            int qi = (int)floorf(0.5f + f);
            float decay_bound = fmaxf(-28.0f, oldE_raw) - max_decay;
            if (qi < 0 && x < decay_bound) {
                qi += (int)(decay_bound - x);
                if (qi > 0) qi = 0;
            }
            int qi0 = qi;
            tell = ec_tell(enc);
            int bits_left = budget - tell - 3 * C * (end - i);
            if (i != 0 && bits_left < 30) {
                if (bits_left < 24) qi = IMIN(1, qi);
                if (bits_left < 16) qi = IMAX(-1, qi);
            }
            if (budget - tell >= 15) {
                int pi = 2 * IMIN(i, 20);
                ec_laplace_encode(enc, &qi, (unsigned)prob_model[pi] << 7, (int)prob_model[pi + 1] << 6);
            } else if (budget - tell >= 2) {
                qi = IMAX(-1, IMIN(qi, 1));
                ec_enc_icdf(enc, (2 * qi) ^ -(qi < 0), small_energy_icdf, 2);
            } else if (budget - tell >= 1) {
                qi = IMIN(0, qi);
                ec_enc_bit_logp(enc, -qi, 1);
            } else {
                qi = -1;
            }
            error[i + c * 21] = f - (float)qi;
            badness += abs(qi0 - qi);
            float q = (float)qi;
            oldEBands[i + c * 21] = coef * oldE + prev[c] + q;
            prev[c] = prev[c] + (1.0f - beta) * q;
        }
    }
    return badness;
}

__device__ __noinline__ static void sc_quant_coarse_energy(
    CuopusEncScratchSlot *S, int end, opus_uint32 budget,
    ec_enc *enc, int C, int nbAvailableBytes, int two_pass)
{
    static const unsigned char e_prob_lm3[2][42] = {
        { 42, 121,  96,  66, 108,  43, 111,  40, 117,  44, 123,  32, 120,  36,
         119,  33, 127,  33, 134,  34, 139,  21, 147,  23, 152,  20, 158,  25,
         154,  26, 166,  21, 173,  16, 184,  13, 184,  10, 150,  13, 139,  15 },
        { 22, 178,  63, 114,  74,  82,  84,  83,  92,  82, 103,  62,  96,  72,
          96,  67, 101,  73, 107,  72, 113,  55, 118,  52, 125,  52, 118,  52,
         117,  55, 135,  49, 137,  39, 157,  32, 145,  29,  97,  33,  77,  40 }
    };
    int intra = (!two_pass && S->delayedIntra > (float)(2 * C * end) && nbAvailableBytes > end * C) ? 1 : 0;
    float dist = 0.0f;
    for (int c = 0; c < C; c++) {
        for (int i = 0; i < end; i++) {
            float d = S->bandLogE[i + c * 21] - S->oldBandE[i + c * 21];
            dist = fmaf(d, d, dist);
        }
    }
    float new_distortion = fminf(200.0f, dist);

    opus_uint32 tell = (opus_uint32)ec_tell(enc);
    if (tell + 3u > budget) two_pass = intra = 0;
    float max_decay = 16.0f;
    if (end > 10) max_decay = fminf(16.0f, 0.125f * (float)nbAvailableBytes);

    float *oldE_intra = S->freq[0];        /* [42] */
    float *err_intra  = S->freq[0] + 42;   /* [42] */
    uint8_t *ibytes   = S->u.p2.rdo_bytes; /* [512] */
    for (int i = 0; i < C * 21; i++) oldE_intra[i] = S->oldBandE[i];

    ec_enc enc_start = *enc;
    int badness1 = 0;
    if (two_pass || intra) {
        badness1 = sc_quant_coarse_pass(end, S->bandLogE, oldE_intra, (opus_int32)budget,
                                        (opus_int32)tell, e_prob_lm3[1], err_intra, enc, C, 1, max_decay);
    }
    if (!intra) {
        opus_int32 tell_intra = ec_tell_frac(enc);
        ec_enc enc_intra = *enc;
        int s_front = (int)(enc_intra.offs - enc_start.offs);
        int s_back  = (int)(enc_intra.end_offs - enc_start.end_offs);
        unsigned char *bbuf = enc_start.buf + enc_start.offs;
        unsigned char *ebuf = enc_start.buf + enc_start.storage - enc_intra.end_offs;
        if (two_pass) {
            for (int j = 0; j < s_front; j++) ibytes[j] = bbuf[j];
            for (int j = 0; j < s_back; j++)  ibytes[s_front + j] = ebuf[j];
        }
        *enc = enc_start;
        int badness2 = sc_quant_coarse_pass(end, S->bandLogE, S->oldBandE, (opus_int32)budget,
                                            (opus_int32)tell, e_prob_lm3[0], S->error, enc, C, 0, max_decay);
        if (two_pass && (badness1 < badness2 || (badness1 == badness2 && (opus_int32)ec_tell_frac(enc) > tell_intra))) {
            *enc = enc_intra;
            for (int j = 0; j < s_front; j++) bbuf[j] = ibytes[j];
            for (int j = 0; j < s_back; j++)  ebuf[j] = ibytes[s_front + j];
            for (int i = 0; i < C * 21; i++) {
                S->oldBandE[i] = oldE_intra[i];
                S->error[i]    = err_intra[i];
            }
            intra = 1;
        }
    } else {
        for (int i = 0; i < C * 21; i++) {
            S->oldBandE[i] = oldE_intra[i];
            S->error[i]    = err_intra[i];
        }
    }
    S->delayedIntra = intra ? new_distortion : (0.25f * S->delayedIntra + new_distortion);
}

/* Warp-Cooperative Spreading Decision (100% bit-exact integer reduction across all G lanes!) */
__device__ __noinline__ static void sc_spreading_decision_coop(
    CuopusEncScratchSlot *S, const OpusCustomMode *m,
    int end, int C, int update_hf,
    int lane, int G, unsigned mask)
{
    const opus_int16 *eBands = m->eBands;
    if (8 * (eBands[end] - eBands[end - 1]) <= 8) {
        if (lane == 0) S->spread_decision = SPREAD_NONE;
        return;
    }
    int l_sum = 0, l_nb = 0, l_hf = 0;
    int tot_pairs = C * end;
    for (int idx = lane; idx < tot_pairs; idx += G) {
        int c = (idx >= end) ? 1 : 0;
        int i = idx - c * end;
        int N = 8 * (int)(eBands[i + 1] - eBands[i]);
        if (N <= 8) continue;
        const float *x = S->u.p2.X[c] + 8 * (int)eBands[i];
        int t0 = 0, t1 = 0, t2 = 0;
        float fn = (float)N;
        for (int j = 0; j < N; j++) {
            float x2N = x[j] * x[j] * fn;
            if (x2N < 0.25f)     t0++;
            if (x2N < 0.0625f)   t1++;
            if (x2N < 0.015625f) t2++;
        }
        if (i > 17) l_hf += (int)celt_udiv((opus_uint32)(32 * (t1 + t0)), (opus_uint32)N);
        int tmp = (2 * t2 >= N) + (2 * t1 >= N) + (2 * t0 >= N);
        int sw = S->spread_weight[i];
        l_sum += tmp * sw;
        l_nb  += sw;
    }
    for (int d = G >> 1; d >= 1; d >>= 1) {
        l_sum += __shfl_xor_sync(mask, l_sum, d, G);
        l_nb  += __shfl_xor_sync(mask, l_nb,  d, G);
        l_hf  += __shfl_xor_sync(mask, l_hf,  d, G);
    }
    if (lane == 0) {
        if (update_hf) {
            if (l_hf) l_hf = (int)celt_udiv((opus_uint32)l_hf, (opus_uint32)(C * (end - 17)));
            S->hf_average = (S->hf_average + l_hf) >> 1;
            int hfs = S->hf_average;
            if (S->tapset_decision == 2)      hfs += 4;
            else if (S->tapset_decision == 0) hfs -= 4;
            S->tapset_decision = (hfs > 22) ? 2 : ((hfs > 18) ? 1 : 0);
        }
        int sum = (int)celt_udiv((opus_uint32)((opus_int32)l_sum << 8), (opus_uint32)l_nb);
        sum = (sum + S->tonal_average) >> 1;
        S->tonal_average = sum;
        sum = (3 * sum + (((3 - S->spread_decision) << 7) + 64) + 2) >> 2;
        S->spread_decision = (sum < 80) ? SPREAD_AGGRESSIVE : ((sum < 256) ? SPREAD_NORMAL : ((sum < 384) ? SPREAD_LIGHT : SPREAD_NONE));
    }
}

/* Warp-Cooperative Alloc Trim Analysis (parallel band inner products across G lanes, 0 ULP diff!) */
__device__ __noinline__ static int sc_alloc_trim_coop(
    CuopusEncScratchSlot *S, const OpusCustomMode *m,
    int end, int C, opus_int32 equiv_rate,
    int lane, int G, unsigned mask)
{
    if (C == 2) {
        const opus_int16 *eBands = m->eBands;
        int lim = IMAX(8, S->intensity);
        const float *X0 = S->u.p2.X[0], *X1 = S->u.p2.X[1];
        for (int i = lane; i < lim; i += G) {
            int j0 = 8 * (int)eBands[i];
            int N  = 8 * (int)(eBands[i + 1] - eBands[i]);
            float acc = 0.0f;
            for (int j = 0; j < N; j++) acc = fmaf(X0[j0 + j], X1[j0 + j], acc);
            S->freq[0][i] = acc;
        }
        __syncwarp(mask);
    }
    int trim_index = 5;
    if (lane == 0) {
        float trim = 5.0f;
        if (equiv_rate < 64000) {
            trim = 4.0f;
        } else if (equiv_rate < 80000) {
            opus_int32 frac = (equiv_rate - 64000) >> 10;
            trim = 4.0f + (1.0f / 16.0f) * (float)frac;
        }
        if (C == 2) {
            float sum = 0.0f;
            for (int i = 0; i < 8; i++) sum += S->freq[0][i];
            sum = fminf(1.0f, fabsf(0.125f * sum));
            float minXC = sum;
            for (int i = 8; i < S->intensity; i++) minXC = fminf(minXC, fabsf(S->freq[0][i]));
            minXC = fminf(1.0f, fabsf(minXC));
            float logXC  = celt_log2(1.001f - sum * sum);
            float logXC2 = fmaxf(0.5f * logXC, celt_log2(1.001f - minXC * minXC));
            trim += fmaxf(-4.0f, 0.75f * logXC);
            S->stereo_saving = fminf(S->stereo_saving + 0.25f, -0.5f * logXC2);
        }
        float diff = 0.0f;
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < end - 1; i++) {
                diff += S->bandLogE[i + c * 21] * (float)(2 + 2 * i - end);
            }
        }
        diff /= (float)(C * (end - 1));
        trim -= fmaxf(-2.0f, fminf(2.0f, (diff + 1.0f) / 6.0f));
        trim -= 2.0f * S->tf_estimate;
        if (S->analysis.valid) {
            trim -= fmaxf(-2.0f, fminf(2.0f, 2.0f * (S->analysis.tonality_slope + 0.05f)));
        }
        trim_index = IMAX(0, IMIN(10, (int)floorf(0.5f + trim)));
    }
    return trim_index;
}

/* Zero-ALLOC Rate Allocation (uses dead (int *)S->freq[0] as scratch, 0 B stack/arena) */
__device__ __noinline__ static int sc_compute_allocation_enc(
    CuopusEncScratchSlot *S, const OpusCustomMode *m,
    int end, int alloc_trim, int *dual_stereo,
    opus_int32 total, opus_int32 *balance_out,
    int C, ec_enc *ec, int signalBandwidth)
{
    const opus_int16 *eBands = m->eBands;
    int *iscr     = (int *)S->freq[0];
    int *bits1    = iscr;
    int *bits2    = iscr + 21;
    int *thresh   = iscr + 42;
    int *trim_off = iscr + 63;

    total = IMAX(total, 0);
    int skip_start = 0;
    int skip_rsv = (total >= (1 << BITRES)) ? (1 << BITRES) : 0;
    total -= skip_rsv;
    int intensity_rsv = 0, dual_stereo_rsv = 0;
    if (C == 2) {
        intensity_rsv = (int)LOG2_FRAC_TABLE[end];
        if (intensity_rsv > total) {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = (total >= (1 << BITRES)) ? (1 << BITRES) : 0;
            total -= dual_stereo_rsv;
        }
    }

    for (int j = 0; j < end; j++) {
        int nj = eBands[j + 1] - eBands[j];
        thresh[j]   = IMAX(C << BITRES, (3 * nj << 3 << BITRES) >> 4);
        trim_off[j] = (C * nj * (alloc_trim - 8) * (end - j - 1) * (1 << (3 + BITRES))) >> 6;
        if ((nj << 3) == 1) trim_off[j] -= C << BITRES;
    }

    int lo = 1, hi = m->nbAllocVectors - 1;
    do {
        int done = 0, psum = 0, mid = (lo + hi) >> 1;
        for (int j = end - 1; j >= 0; j--) {
            int nj = eBands[j + 1] - eBands[j];
            int bitsj = (C * nj * (int)m->allocVectors[mid * 21 + j] << 3) >> 2;
            if (bitsj > 0) bitsj = IMAX(0, bitsj + trim_off[j]);
            bitsj += S->offsets[j];
            if (bitsj >= thresh[j] || done) {
                done = 1;
                psum += IMIN(bitsj, S->cap[j]);
            } else if (bitsj >= (C << BITRES)) {
                psum += C << BITRES;
            }
        }
        if (psum > total) hi = mid - 1;
        else              lo = mid + 1;
    } while (lo <= hi);
    hi = lo--;

    for (int j = 0; j < end; j++) {
        int nj = eBands[j + 1] - eBands[j];
        int b1 = (C * nj * (int)m->allocVectors[lo * 21 + j] << 3) >> 2;
        int b2 = (hi >= m->nbAllocVectors) ? S->cap[j] : ((C * nj * (int)m->allocVectors[hi * 21 + j] << 3) >> 2);
        if (b1 > 0) b1 = IMAX(0, b1 + trim_off[j]);
        if (b2 > 0) b2 = IMAX(0, b2 + trim_off[j]);
        if (lo > 0) b1 += S->offsets[j];
        b2 += S->offsets[j];
        if (S->offsets[j] > 0) skip_start = j;
        bits1[j] = b1;
        bits2[j] = IMAX(0, b2 - b1);
    }

    int alloc_floor = C << BITRES;
    int stereo = (C > 1) ? 1 : 0;
    int ilo = 0, ihi = 1 << 6;
    for (int st = 0; st < 6; st++) {
        int mid = (ilo + ihi) >> 1;
        opus_int32 psum = 0;
        int done = 0;
        for (int j = end - 1; j >= 0; j--) {
            int tmp = bits1[j] + ((mid * (opus_int32)bits2[j]) >> 6);
            if (tmp >= thresh[j] || done) {
                done = 1;
                psum += IMIN(tmp, S->cap[j]);
            } else if (tmp >= alloc_floor) {
                psum += alloc_floor;
            }
        }
        if (psum > total) ihi = mid;
        else              ilo = mid;
    }

    opus_int32 psum = 0;
    int done = 0;
    int *bits = S->pulses;
    for (int j = end - 1; j >= 0; j--) {
        int tmp = bits1[j] + (((opus_int32)ilo * bits2[j]) >> 6);
        if (tmp < thresh[j] && !done) tmp = (tmp >= alloc_floor) ? alloc_floor : 0;
        else                          done = 1;
        tmp = IMIN(tmp, S->cap[j]);
        bits[j] = tmp;
        psum += tmp;
    }

    int codedBands = end;
    for (;; codedBands--) {
        int j = codedBands - 1;
        if (j <= skip_start) {
            total += skip_rsv;
            break;
        }
        opus_int32 left = total - psum;
        opus_int32 percoeff = celt_udiv((opus_uint32)left, (opus_uint32)eBands[codedBands]);
        left -= (opus_int32)eBands[codedBands] * percoeff;
        int rem = IMAX((int)(left - eBands[j]), 0);
        int bw = eBands[codedBands] - eBands[j];
        int band_bits = bits[j] + (int)percoeff * bw + rem;
        if (band_bits >= IMAX(thresh[j], alloc_floor + (1 << BITRES))) {
            int depth_thr = (codedBands > 17) ? ((j < S->lastCodedBands) ? 7 : 9) : 0;
            if (codedBands <= 2 || (band_bits > ((depth_thr * bw << 3 << BITRES) >> 4) && j <= signalBandwidth)) {
                ec_enc_bit_logp(ec, 1, 1);
                break;
            }
            ec_enc_bit_logp(ec, 0, 1);
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j] + intensity_rsv;
        if (intensity_rsv > 0) intensity_rsv = (int)LOG2_FRAC_TABLE[j];
        psum += intensity_rsv;
        if (band_bits >= alloc_floor) {
            psum += alloc_floor;
            bits[j] = alloc_floor;
        } else {
            bits[j] = 0;
        }
    }

    if (intensity_rsv > 0) {
        S->intensity = IMIN(S->intensity, codedBands);
        ec_enc_uint(ec, (unsigned)S->intensity, (unsigned)(codedBands + 1));
    } else {
        S->intensity = 0;
    }
    if (S->intensity <= 0) {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    if (dual_stereo_rsv > 0) ec_enc_bit_logp(ec, *dual_stereo, 1);
    else                     *dual_stereo = 0;

    opus_int32 left = total - psum;
    opus_int32 percoeff = celt_udiv((opus_uint32)left, (opus_uint32)eBands[codedBands]);
    left -= (opus_int32)eBands[codedBands] * percoeff;
    for (int j = 0; j < codedBands; j++) bits[j] += (int)percoeff * (eBands[j + 1] - eBands[j]);
    for (int j = 0; j < codedBands; j++) {
        int tmp = (int)IMIN(left, eBands[j + 1] - eBands[j]);
        bits[j] += tmp;
        left -= tmp;
    }

    opus_int32 balance = 0;
    const int logM = 3 << BITRES;
    for (int j = 0; j < codedBands; j++) {
        int N0 = eBands[j + 1] - eBands[j];
        int N  = N0 << 3;
        opus_int32 bit = (opus_int32)bits[j] + balance;
        opus_int32 excess;
        if (N > 1) {
            excess = IMAX(bit - S->cap[j], 0);
            bits[j] = bit - excess;
            int den = C * N + ((C == 2 && N > 2 && !*dual_stereo && j < S->intensity) ? 1 : 0);
            int NClogN = den * (m->logN[j] + logM);
            int offset = (NClogN >> 1) - den * FINE_OFFSET;
            if (N == 2) offset += (den << BITRES) >> 2;
            if (bits[j] + offset < (den * 2 << BITRES))      offset += NClogN >> 2;
            else if (bits[j] + offset < (den * 3 << BITRES)) offset += NClogN >> 3;
            int eb = IMAX(0, bits[j] + offset + (den << (BITRES - 1)));
            eb = (int)(celt_udiv((opus_uint32)eb, (opus_uint32)den) >> BITRES);
            if (C * eb > (bits[j] >> BITRES)) eb = bits[j] >> stereo >> BITRES;
            eb = IMIN(eb, MAX_FINE_BITS);
            S->fine_priority[j] = (eb * (den << BITRES) >= bits[j] + offset) ? 1 : 0;
            S->fine_quant[j] = eb;
            bits[j] -= C * eb << BITRES;
        } else {
            excess = IMAX(0, bit - (C << BITRES));
            bits[j] = bit - excess;
            S->fine_quant[j] = 0;
            S->fine_priority[j] = 1;
        }
        if (excess > 0) {
            int extra_fine = IMIN(excess >> (stereo + BITRES), MAX_FINE_BITS - S->fine_quant[j]);
            S->fine_quant[j] += extra_fine;
            int extra_bits = extra_fine * C << BITRES;
            S->fine_priority[j] = (extra_bits >= excess - balance) ? 1 : 0;
            excess -= extra_bits;
        }
        balance = excess;
    }
    *balance_out = balance;
    for (int j = codedBands; j < end; j++) {
        S->fine_quant[j]    = bits[j] >> stereo >> BITRES;
        bits[j]             = 0;
        S->fine_priority[j] = (S->fine_quant[j] < 1) ? 1 : 0;
    }
    return codedBands;
}

/* Single-PC Lockstep Phase 2: Rate/Energy/TF + Warp-Cooperative PVQ Band Quantization */
__device__ __noinline__ static int sc_enc_backend_coop(
    CuopusEncScratchSlot *S, const OpusCustomMode *m, const CuopusEncSram *sr,
    const cu_enc_chain *chn, int end, int target_bps,
    unsigned char *compressed, int nbCompressedBytes, int is_preroll,
    int lane, int G, unsigned mask)
{
    const int C = (int)chn->channels;
    const int LM = 3;
    const int complexity = (int)chn->complexity;
    const opus_int16 *eBands = m->eBands;

    ec_enc enc;
    int isTransient = 0, transient_got_disabled = 0, shortBlocks = 0;
    int silence = 0, pitch_change = 0;
    int nbAvailableBytes = 0, effectiveBytes = 0;
    opus_int32 total_bits = 0, vbr_rate = 0, equiv_rate = 0;
    int tot_boost = 0;
    float maxDepth = 0.0f, temporal_vbr = 0.0f;

    if (lane == 0) {
        const int vbr_on = (chn->vbr > 0) ? 1 : 0;
        const int cvbr_on = (chn->vbr == 1) ? 1 : 0;
        const int bitrate = vbr_on ? target_bps : OPUS_BITRATE_MAX;

        nbCompressedBytes = IMIN(nbCompressedBytes, 1275);
        nbAvailableBytes = nbCompressedBytes;
        if (vbr_on && bitrate != OPUS_BITRATE_MAX) {
            opus_int32 den = 48000 >> BITRES;
            vbr_rate = (bitrate * 960 + (den >> 1)) / den;
            effectiveBytes = vbr_rate >> (3 + BITRES);
        } else {
            if (bitrate != OPUS_BITRATE_MAX) {
                opus_int32 tmp = bitrate * 960;
                nbCompressedBytes = IMAX(2, IMIN(nbCompressedBytes, (tmp + 4 * 48000) / (8 * 48000)));
            }
            effectiveBytes = nbCompressedBytes;
        }

        equiv_rate = ((opus_int32)nbCompressedBytes * 8 * 50) - (40 * C + 20) * ((400 >> LM) - 50);
        if (bitrate != OPUS_BITRATE_MAX)
            equiv_rate = IMIN(equiv_rate, bitrate - (40 * C + 20) * ((400 >> LM) - 50));

        ec_enc_init(&enc, compressed, (opus_uint32)nbCompressedBytes);

        if (vbr_rate > 0 && cvbr_on) {
            opus_int32 max_allowed = IMIN(IMAX(2, (2 * vbr_rate - S->vbr_reservoir) >> (BITRES + 3)), nbAvailableBytes);
            if (max_allowed < nbAvailableBytes) {
                nbCompressedBytes = max_allowed;
                nbAvailableBytes  = max_allowed;
                ec_enc_shrink(&enc, (opus_uint32)nbCompressedBytes);
            }
        }
        total_bits = nbCompressedBytes * 8;

        silence = (S->sample_max <= (1.0f / (float)(1 << 24))) ? 1 : 0;
        ec_enc_bit_logp(&enc, silence, 15);
        if (silence) {
            if (vbr_rate > 0) {
                effectiveBytes = nbCompressedBytes = IMIN(nbCompressedBytes, 2);
                total_bits = nbCompressedBytes * 8;
                nbAvailableBytes = 2;
                ec_enc_shrink(&enc, (opus_uint32)nbCompressedBytes);
            }
            enc.nbits_total += total_bits - ec_tell(&enc);
        }

        if ((S->pf_gain1 > 0.4f || S->prefilter_gain > 0.4f)
            && (!S->analysis.valid || S->analysis.tonality > 0.3f)
            && ((float)S->pf_pitch_index > 1.26f * (float)S->prefilter_period
             || (float)S->pf_pitch_index < 0.79f * (float)S->prefilter_period)) {
            pitch_change = 1;
        }

        if (S->pf_on == 0) {
            if (ec_tell(&enc) + 16 <= total_bits) ec_enc_bit_logp(&enc, 0, 1);
        } else {
            ec_enc_bit_logp(&enc, 1, 1);
            int pi1 = S->pf_pitch_index + 1;
            int octave = EC_ILOG((opus_uint32)pi1) - 5;
            ec_enc_uint(&enc, (unsigned)octave, 6);
            ec_enc_bits(&enc, (unsigned)(pi1 - (16 << octave)), (unsigned)(4 + octave));
            ec_enc_bits(&enc, (unsigned)S->pf_qg, 3);
            ec_enc_icdf(&enc, S->tapset_decision, tapset_icdf, 2);
        }
        S->prefilter_period = S->pf_pitch_index;
        S->prefilter_gain   = S->pf_gain1;
        S->prefilter_tapset = S->tapset_decision;

        isTransient = S->isTransient;
        if (ec_tell(&enc) + 3 <= total_bits) {
            if (isTransient) shortBlocks = 8;
        } else {
            isTransient = 0;
            transient_got_disabled = 1;
        }

        float follow = -10.0f, frame_avg = 0.0f;
        float tv_off = shortBlocks ? 1.5f : 0.0f;
        for (int i = 0; i < end; i++) {
            follow = fmaxf(follow - 1.0f, S->bandLogE[i] - tv_off);
            if (C == 2) follow = fmaxf(follow, S->bandLogE[21 + i] - tv_off);
            frame_avg += follow;
        }
        frame_avg /= (float)end;
        temporal_vbr = fminf(3.0f, fmaxf(-1.5f, frame_avg - S->spec_avg));
        S->spec_avg += 0.02f * temporal_vbr;

        if (ec_tell(&enc) + 3 <= total_bits) ec_enc_bit_logp(&enc, isTransient, 3);

        maxDepth = sc_dynalloc_analysis(
            S, m, end, C, isTransient, vbr_on, cvbr_on, effectiveBytes, &tot_boost);
    }
    __syncwarp(mask);
    effectiveBytes = __shfl_sync(mask, effectiveBytes, 0, G);
    isTransient    = __shfl_sync(mask, isTransient,    0, G);

    int tf_select = 0;
    if (effectiveBytes >= 15 * C && complexity >= 2) {
        int lambda = IMAX(80, 20480 / effectiveBytes + 2);
        tf_select = sc_tf_analysis_coop(S, m, end, isTransient, lambda, lane, G, mask);
    } else if (lane == 0) {
        for (int i = 0; i < end; i++) S->tf_res[i] = isTransient;
    }

    int dual_stereo = 0;
    if (C == 2) {
        int n13 = 8 * (int)eBands[13];
        float l_lr = 0.0f, l_ms = 0.0f;
        const float *X0 = S->u.p2.X[0], *X1 = S->u.p2.X[1];
        for (int j = lane; j < n13; j += G) {
            float L = X0[j], R = X1[j];
            l_lr += fabsf(L) + fabsf(R);
            l_ms += fabsf(L + R) + fabsf(L - R);
        }
        float sumLR = EPSILON + sc_enc_warp_sum(l_lr, G, mask);
        float sumMS = 0.707107f * (EPSILON + sc_enc_warp_sum(l_ms, G, mask));
        dual_stereo = ((float)(2 * n13 + 13) * sumMS > (float)(2 * n13) * sumLR) ? 1 : 0;
    }

    int ac_rsv = 0, codedBands = 0;
    opus_int32 balance = 0;
    int run_spread = 0;
    if (lane == 0) {
        for (int c = 0; c < C; c++) {
            for (int i = 0; i < end; i++) {
                if (fabsf(S->bandLogE[c * 21 + i] - S->oldBandE[c * 21 + i]) < 2.0f)
                    S->bandLogE[c * 21 + i] -= 0.25f * S->energyError[c * 21 + i];
            }
        }
        sc_quant_coarse_energy(S, end, (opus_uint32)total_bits, &enc, C, nbAvailableBytes, complexity >= 4);

        tf_encode(0, end, isTransient, S->tf_res, LM, tf_select, &enc);

        if (ec_tell(&enc) + 4 <= total_bits) {
            if (shortBlocks || complexity < 3 || nbAvailableBytes < 10 * C) {
                S->spread_decision = (complexity == 0) ? SPREAD_NONE : SPREAD_NORMAL;
                ec_enc_icdf(&enc, S->spread_decision, spread_icdf, 5);
            } else {
                run_spread = 1;
            }
        }
    }
    run_spread = __shfl_sync(mask, run_spread, 0, G);
    if (run_spread) {
        __syncwarp(mask);
        sc_spreading_decision_coop(S, m, end, C, S->pf_on && !shortBlocks, lane, G, mask);
        if (lane == 0) ec_enc_icdf(&enc, S->spread_decision, spread_icdf, 5);
    }

    int run_trim = 0, total_boost = 0;
    opus_int32 tell = 0;
    if (lane == 0) {
        init_caps(m, S->cap, LM, C);
        int dyn_logp = 6;
        total_bits <<= BITRES;
        tell = ec_tell_frac(&enc);
        for (int i = 0; i < end; i++) {
            int width = C * (eBands[i + 1] - eBands[i]) << LM;
            int quanta = IMIN(width << BITRES, IMAX(6 << BITRES, width));
            int lp = dyn_logp, boost = 0, j = 0;
            for (; tell + (lp << BITRES) < total_bits - total_boost && boost < S->cap[i]; j++) {
                int flag = (j < S->offsets[i]);
                ec_enc_bit_logp(&enc, flag, lp);
                tell = ec_tell_frac(&enc);
                if (!flag) break;
                boost += quanta;
                total_boost += quanta;
                lp = 1;
            }
            if (j) dyn_logp = IMAX(2, dyn_logp - 1);
            S->offsets[i] = boost;
        }

        if (C == 2) {
            static const float int_thr[21] = { 1,2,3,4,5,6,7,8,16,24,36,44,50,56,62,67,72,79,88,106,134 };
            static const float int_hys[21] = { 1,1,1,1,1,1,1,2,2,2,2,2,2,2,3,3,4,5,6,8,8 };
            S->intensity = hysteresis_decision((float)(equiv_rate / 1000), int_thr, int_hys, 21, S->intensity);
            S->intensity = IMIN(end, IMAX(0, S->intensity));
        }
        if (tell + (6 << BITRES) <= total_bits - total_boost) run_trim = 1;
    }
    run_trim = __shfl_sync(mask, run_trim, 0, G);
    int alloc_trim = 5;
    if (run_trim) {
        __syncwarp(mask);
        alloc_trim = sc_alloc_trim_coop(S, m, end, C, equiv_rate, lane, G, mask);
        if (lane == 0) {
            ec_enc_icdf(&enc, alloc_trim, trim_icdf, 7);
            tell = ec_tell_frac(&enc);
        }
    }

    if (lane == 0) {
        const int cvbr_on = (chn->vbr == 1) ? 1 : 0;
        if (vbr_rate > 0) {
            nbCompressedBytes = IMIN(nbCompressedBytes, 1275);
            opus_int32 base_target = vbr_rate - ((40 * C + 20) << BITRES);
            if (cvbr_on) base_target += S->vbr_offset;
            opus_int32 target = compute_vbr(
                m, &S->analysis, base_target, LM, equiv_rate,
                S->lastCodedBands, C, S->intensity, cvbr_on,
                S->stereo_saving, tot_boost, S->tf_estimate, pitch_change, maxDepth,
                0, 0, 0.0f, temporal_vbr);
            target += tell;
            int min_allowed = ((tell + total_boost + (1 << (BITRES + 3)) - 1) >> (BITRES + 3)) + 2;
            nbAvailableBytes = (target + (1 << (BITRES + 2))) >> (BITRES + 3);
            nbAvailableBytes = IMAX(min_allowed, IMIN(nbCompressedBytes, nbAvailableBytes));
            opus_int32 delta = target - vbr_rate;
            target = nbAvailableBytes << (BITRES + 3);
            if (silence) { nbAvailableBytes = 2; target = 2 * 8 << BITRES; delta = 0; }
            float alpha = (S->vbr_count < 970) ? celt_rcp((float)(++S->vbr_count + 20)) : 0.001f;
            if (cvbr_on) {
                S->vbr_reservoir += target - vbr_rate;
                S->vbr_drift += (opus_int32)(alpha * (float)(delta - S->vbr_offset - S->vbr_drift));
                S->vbr_offset = -S->vbr_drift;
                if (S->vbr_reservoir < 0) {
                    int adjust = (-S->vbr_reservoir) / (8 << BITRES);
                    if (!silence) nbAvailableBytes += adjust;
                    S->vbr_reservoir = 0;
                }
            }
            nbCompressedBytes = IMIN(nbCompressedBytes, nbAvailableBytes);
            ec_enc_shrink(&enc, (opus_uint32)nbCompressedBytes);
        }

        opus_int32 bits = (((opus_int32)nbCompressedBytes * 8) << BITRES) - ec_tell_frac(&enc) - 1;
        ac_rsv = (isTransient && bits >= (5 << BITRES)) ? (1 << BITRES) : 0;
        bits -= ac_rsv;

        int signalBandwidth = end - 1;
        if (S->analysis.valid) {
            int min_bw = (equiv_rate < 32000 * C) ? 13 : ((equiv_rate < 48000 * C) ? 16 : ((equiv_rate < 60000 * C) ? 18 : ((equiv_rate < 80000 * C) ? 19 : 20)));
            signalBandwidth = IMAX(S->analysis.bandwidth, min_bw);
        }

        codedBands = sc_compute_allocation_enc(
            S, m, end, alloc_trim, &dual_stereo, bits, &balance, C, &enc, signalBandwidth);
        S->lastCodedBands = S->lastCodedBands ? IMIN(S->lastCodedBands + 1, IMAX(S->lastCodedBands - 1, codedBands)) : codedBands;

        quant_fine_energy(m, 0, end, S->oldBandE, S->error, S->fine_quant, &enc, C);
    }
    __syncwarp(mask);

    shortBlocks       = __shfl_sync(mask, shortBlocks,       0, G);
    dual_stereo       = __shfl_sync(mask, dual_stereo,       0, G);
    nbCompressedBytes = __shfl_sync(mask, nbCompressedBytes, 0, G);
    ac_rsv            = __shfl_sync(mask, ac_rsv,            0, G);
    balance           = __shfl_sync(mask, balance,           0, G);
    codedBands        = __shfl_sync(mask, codedBands,        0, G);

    if (!is_preroll) {
        sc_enc_quant_all_bands(
            S, m, sr, end, C, shortBlocks, S->spread_decision, dual_stereo, S->intensity,
            nbCompressedBytes * (8 << BITRES) - ac_rsv, balance, (lane == 0) ? &enc : NULL, codedBands,
            complexity, 0, lane, G, mask);
    }

    int ret_nb = nbCompressedBytes;
    if (lane == 0) {
        if (!is_preroll) {
            if (ac_rsv > 0) {
                int ac_on = (S->consec_transient < 2) ? 1 : 0;
                ec_enc_bits(&enc, (unsigned)ac_on, 1);
            }
            quant_energy_finalise(m, 0, end, S->oldBandE, S->error, S->fine_quant, S->fine_priority,
                                  nbCompressedBytes * 8 - ec_tell(&enc), &enc, C);
            ec_enc_done(&enc);
            S->rng = enc.rng;
            if (ec_get_error(&enc)) ret_nb = OPUS_INTERNAL_ERROR;
        }
        if (isTransient || transient_got_disabled) S->consec_transient++;
        else S->consec_transient = 0;
    }
    silence = __shfl_sync(mask, silence, 0, G);
    int n_c21 = C * 21;
    for (int i = lane; i < 42; i += G) {
        int band = (i >= 21) ? (i - 21) : i;
        if (i < n_c21 && band < end) {
            S->energyError[i] = fmaxf(-0.5f, fminf(0.5f, S->error[i]));
            float ob = silence ? -28.0f : S->oldBandE[i];
            if (silence) S->oldBandE[i] = -28.0f;
            if (!isTransient) { S->oldLogE2[i] = S->oldLogE[i]; S->oldLogE[i] = ob; }
            else              { S->oldLogE[i] = fminf(S->oldLogE[i], ob); }
        } else {
            S->energyError[i] = 0.0f;
            if (i < n_c21) {
                S->oldBandE[i] = 0.0f;
                S->oldLogE[i] = S->oldLogE2[i] = -28.0f;
            }
        }
    }
    __syncwarp(mask);
    return __shfl_sync(mask, ret_nb, 0, G);
}

/* ==================== Entry Kernel: <=128 Regs (16 warps/SM!) ==================== */

__global__ __launch_bounds__(64, 8) void cuopus_scratch_celt_enc_kernel(
    const cu_enc_chain *__restrict__ chains,
    int chain0, int n_batch,
    CuopusEncScratchSlot *__restrict__ d_slots,
    unsigned stride_in,
    const AnalysisInfo *__restrict__ d_analysis,
    const CuopusPitchPrecomp *__restrict__ d_pitch,
    uint8_t *__restrict__ d_pkt_buf,
    uint32_t max_pkt_stride,
    uint16_t *__restrict__ d_pkt_lens,
    cu_enc_res *__restrict__ d_res)
{
    if (!chains) return;
    __shared__ CuopusEncSram s_enc_sram;
    {
        int tx = (int)threadIdx.x;
        for (int i = tx; i < 1272; i += 64) s_enc_sram.pvq_u[i] = CELT_PVQ_U_DATA[i];
        if (tx < 15) s_enc_sram.pvq_off[tx] = (int16_t)(CELT_PVQ_U_ROW[tx] - CELT_PVQ_U_DATA);
    }
    __syncthreads();

    unsigned G = (stride_in > 0u) ? stride_in : 1u;
    unsigned tid = (unsigned)blockIdx.x * (unsigned)blockDim.x + (unsigned)threadIdx.x;
    int t = (int)(tid / G);
    int lane = (int)(tid & (G - 1u));
    if (t >= n_batch) return;
    unsigned w_off = ((unsigned)threadIdx.x & 31u) & ~(G - 1u);
    unsigned mask = (G == 32u) ? 0xFFFFFFFFu : (((1u << G) - 1u) << w_off);

    CuopusEncScratchSlot *S = &d_slots[t];

    /* Parallel zero-init of persistent state */
    int ci = chain0 + t;
    cu_enc_chain chn = chains[ci];
    int C = (int)chn.channels;
    for (int c = 0; c < C; c++) {
        for (int i = lane; i < 120;  i += (int)G) S->in_mem[c][i] = 0.0f;
        for (int i = lane; i < 1024; i += (int)G) S->prefilter_mem[c][i] = 0.0f;
    }
    for (int i = lane; i < 42; i += (int)G) {
        S->oldBandE[i] = 0.0f;
        S->oldLogE[i] = S->oldLogE2[i] = -28.0f;
        S->energyError[i] = 0.0f;
    }
    if (lane == 0) {
        S->preemph_memE[0] = S->preemph_memE[1] = 0.0f;
        S->hp_mem[0] = S->hp_mem[1] = 0.0f;
        S->prefilter_period = 0; S->prefilter_gain = 0.0f; S->prefilter_tapset = 0;
        S->overlap_max = 0.0f; S->delayedIntra = 1.0f;
        S->spread_decision = SPREAD_NORMAL; S->tonal_average = 256;
        S->hf_average = 0; S->tapset_decision = 0;
        S->vbr_reservoir = 0; S->vbr_drift = 0; S->vbr_offset = 0; S->vbr_count = 0;
        S->spec_avg = 0.0f; S->intensity = 0; S->stereo_saving = 0.0f;
        S->lastCodedBands = 0; S->consec_transient = 0; S->rng = 0u;
        S->analysis.valid = 0;
    }
    __syncwarp(mask);

    const OpusCustomMode *m = opus_custom_mode_create(48000, 960, NULL);
    int max_celt_bps = 260000 * C;
    int target_bps = (chn.bitrate_bps < max_celt_bps) ? chn.bitrate_bps : max_celt_bps;
    uint8_t base_toc = (C == 2) ? 0xFCu : 0xF8u;
    uint8_t *preroll_scratch = d_pkt_buf + (size_t)chn.chunk_pkt_idx0 * max_pkt_stride;
    int err_code = 0;

    /* Compute initial nbAvailableBytes estimate for Phase 1 prefilter threshold */
    int vbr_on = (chn.vbr > 0) ? 1 : 0;
    int cvbr_on = (chn.vbr == 1) ? 1 : 0;
    int bitrate = vbr_on ? target_bps : OPUS_BITRATE_MAX;
    opus_int32 vbr_rate = (vbr_on && bitrate != OPUS_BITRATE_MAX)
                        ? ((bitrate * 960 + ((48000 >> BITRES) >> 1)) / (48000 >> BITRES)) : 0;

    /* 1. Preroll warm-up frames */
    uint32_t f_begin = chn.start_f - chn.preroll_nf;
    for (uint32_t f = f_begin; f < chn.start_f; f++) {
        uint32_t step = f - f_begin;
        const CuopusPitchPrecomp *pfp = d_pitch ? &d_pitch[chn.chunk_exec_idx0 + step] : NULL;
        int nb_avail = IMIN((int)chn.payload_bytes, 1275);
        if (lane == 0) {
            S->analysis.valid = 0;
            if (vbr_rate > 0 && cvbr_on) {
                int ma = IMIN(IMAX(2, (2 * vbr_rate - S->vbr_reservoir) >> (BITRES + 3)), nb_avail);
                if (ma < nb_avail) nb_avail = ma;
            } else if (!vbr_on && bitrate != OPUS_BITRATE_MAX) {
                nb_avail = IMAX(2, IMIN(nb_avail, (bitrate * 960 + 4 * 48000) / (8 * 48000)));
            }
        }
        nb_avail = __shfl_sync(mask, nb_avail, 0, (int)G);

        sc_enc_frontend_coop(S, m, &chn, f, pfp, nb_avail, 21, 21, lane, (int)G, mask);

        int nb = sc_enc_backend_coop(S, m, &s_enc_sram, &chn, 21, target_bps,
                                     preroll_scratch + 1, (int)chn.payload_bytes, 1,
                                     lane, (int)G, mask);
        if (nb < 0) { err_code = nb; break; }
    }

    /* 2. Emit actual frames */
    if (err_code == 0) {
        for (uint32_t k = 0; k < chn.emit_nf; k++) {
            uint32_t f = chn.start_f + k;
            const CuopusPitchPrecomp *pfp = d_pitch ? &d_pitch[chn.chunk_exec_idx0 + chn.preroll_nf + k] : NULL;
            uint32_t pkt_idx = chn.chunk_pkt_idx0 + k;
            uint8_t *dst_pkt = d_pkt_buf + (size_t)pkt_idx * max_pkt_stride;

            int endb = 21;
            int nb_avail = IMIN((int)chn.payload_bytes, 1275);
            if (lane == 0) {
                uint8_t frame_toc = base_toc;
                if (d_analysis) {
                    S->analysis = d_analysis[pkt_idx];
                    int bw = S->analysis.bandwidth;
                    int cfg = 31;
                    if (bw == OPUS_BANDWIDTH_NARROWBAND)         { cfg = 19; endb = 13; }
                    else if (bw == OPUS_BANDWIDTH_MEDIUMBAND
                          || bw == OPUS_BANDWIDTH_WIDEBAND)      { cfg = 23; endb = 17; }
                    else if (bw == OPUS_BANDWIDTH_SUPERWIDEBAND) { cfg = 27; endb = 19; }
                    frame_toc = (uint8_t)((cfg << 3) | ((C == 2) ? 4u : 0u));
                } else {
                    S->analysis.valid = 0;
                }
                dst_pkt[0] = frame_toc;
                if (vbr_rate > 0 && cvbr_on) {
                    int ma = IMIN(IMAX(2, (2 * vbr_rate - S->vbr_reservoir) >> (BITRES + 3)), nb_avail);
                    if (ma < nb_avail) nb_avail = ma;
                } else if (!vbr_on && bitrate != OPUS_BITRATE_MAX) {
                    nb_avail = IMAX(2, IMIN(nb_avail, (bitrate * 960 + 4 * 48000) / (8 * 48000)));
                }
            }
            endb     = __shfl_sync(mask, endb,     0, (int)G);
            nb_avail = __shfl_sync(mask, nb_avail, 0, (int)G);

            sc_enc_frontend_coop(S, m, &chn, f, pfp, nb_avail, endb, endb, lane, (int)G, mask);

            int nb = sc_enc_backend_coop(S, m, &s_enc_sram, &chn, endb, target_bps,
                                         dst_pkt + 1, (int)chn.payload_bytes, 0,
                                         lane, (int)G, mask);
            if (nb < 0) { err_code = nb; break; }
            if (lane == 0) d_pkt_lens[pkt_idx] = (uint16_t)(1 + nb);
        }
    }

    if (lane == 0) {
        d_res[ci].err_code = err_code;
        d_res[ci].ovf = 0;
    }
}

#endif /* CUOPUS_CUDA */
#endif /* CUOPUS_CELT_SCRATCH_ENC_CUH */
