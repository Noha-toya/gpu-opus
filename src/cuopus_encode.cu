/* cuopus_encode.cu — Floating-point (!FIXED_POINT) CUDA & Host In-Process OGG-Opus (CELT Fullband 48 kHz, 1ch/2ch) Encoder.
 *
 * Key architecture features:
 *   - Official libopus 1.5.2 floating-point (!FIXED_POINT, lsb_depth=24) CELT encoder
 *   - Zero intermediate full-file PCM copy buffer in VRAM (reads planar float32 directly per 20ms frame)
 *   - Strictly bounded device packet buffer per max_batch chunk (constant VRAM regardless of total clip count)
 *   - Pinned host staging memory (cudaHostAlloc) + C++11 multi-threaded OGG page muxing & CRC32
 *   - Multi-GPU safe per-device workspaces (up to 16 CUDA devices in one process)
 */
#ifdef FIXED_POINT
#error "cuopus_encode.cu must be compiled without FIXED_POINT (floating-point CELT mode)"
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <thread>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

#ifdef CUOPUS_CUDA
#include "cuopus_stack.h"
#endif
#include "cuopus_device.h"

/* Shared Floating-Point CELT DSP + Entropy Encoder closure */
#include "gen_float/celt/entdec.c"
#include "gen_float/celt/entcode.c"
#include "gen_float/celt/entenc.c"
#undef QA
#define CELT_DECODER_C
#define CELT_ENCODER_C
#include "gen_float/celt/mathops.c"
#include "gen_float/celt/laplace.c"
#include "gen_float/celt/cwrs.c"
#include "gen_float/celt/vq.c"
#include "gen_float/celt/pitch.c"
#include "gen_float/celt/celt_lpc.c"
#include "gen_float/celt/kiss_fft.c"
#include "gen_float/celt/mdct.c"
#include "gen_float/celt/modes.c"
#include "gen_float/celt/quant_bands.c"
#define CUOPUS_BANDS_MODE 1
#include "gen_float/celt/rate.c"
#include "gen_float/celt/bands.c"
#include "gen_float/celt/celt.c"
#include "celt_encoder_float.cuh"

#define ENC_FRAME         960       /* 20 ms @ 48 kHz */
#define ENC_PRESKIP       120       /* CELT MDCT lookahead (2.5 ms @ 48 kHz) */
#define ENC_MAX_PKT       1276
#define MAX_ENC_CUDA_DEVS 16

#define CUOPUS_CELT_ENC_BLOB (sizeof(struct OpusCustomEncoder) \
    + (2 * 120) * sizeof(celt_sig) \
    + (2 * 1024) * sizeof(celt_sig) \
    + (4 * 2 * 21) * sizeof(opus_val16) + 128)

typedef struct {
    union {
        double align8;
        char blob[CUOPUS_CELT_ENC_BLOB];
    } u;
    float fr_buf[ENC_FRAME * 2];
} cu_celt_enc_state;

/* ---- Standard RFC 7845 OGG/Opus Muxer with lookup-table CRC32 ---- */
static uint32_t g_ogg_crc_tab[256];
static int g_ogg_crc_init = 0;

static void init_ogg_crc(void)
{
    if (g_ogg_crc_init) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t r = i << 24;
        for (int b = 0; b < 8; b++)
            r = (r & 0x80000000u) ? ((r << 1) ^ 0x04C11DB7u) : (r << 1);
        g_ogg_crc_tab[i] = r;
    }
    g_ogg_crc_init = 1;
}

static inline uint32_t ogg_crc_update(uint32_t crc, const uint8_t *buf, size_t len)
{
    for (size_t i = 0; i < len; i++)
        crc = (crc << 8) ^ g_ogg_crc_tab[((crc >> 24) ^ buf[i]) & 0xFFu];
    return crc;
}

static size_t write_ogg_page(
    uint8_t *dst, uint8_t header_type, int64_t granule, uint32_t serial, uint32_t seq,
    const uint8_t *seg_table, uint8_t nsegs, const uint8_t *body, size_t body_len)
{
    memcpy(dst + 0, "OggS", 4);
    dst[4] = 0;                 /* stream_structure_version */
    dst[5] = header_type;
    memcpy(dst + 6,  &granule, 8);
    memcpy(dst + 14, &serial,  4);
    memcpy(dst + 18, &seq,     4);
    memset(dst + 22, 0,        4);
    dst[26] = nsegs;
    memcpy(dst + 27, seg_table, nsegs);
    memcpy(dst + 27 + nsegs, body, body_len);

    size_t page_len = 27 + (size_t)nsegs + body_len;
    uint32_t crc = ogg_crc_update(0, dst, page_len);
    memcpy(dst + 22, &crc, 4);
    return page_len;
}

static size_t mux_ogg_opus_strided(
    const uint8_t *pkt_base,
    uint32_t pkt_stride,
    const uint16_t *pkt_lens,
    uint32_t n_pkts,
    int channels,
    int64_t orig_frames_48k,
    uint32_t serial,
    uint8_t *out_buf)
{
    size_t pos = 0;
    uint32_t seq = 0;

    /* Page 0: OpusHead (19 bytes) */
    uint8_t head[19];
    memcpy(head, "OpusHead", 8);
    head[8] = 1;
    head[9] = (uint8_t)channels;
    uint16_t preskip = ENC_PRESKIP;
    uint32_t sr = 48000;
    int16_t gain = 0;
    memcpy(head + 10, &preskip, 2);
    memcpy(head + 12, &sr, 4);
    memcpy(head + 16, &gain, 2);
    head[18] = 0;
    uint8_t seg_head[1] = { 19 };
    pos += write_ogg_page(out_buf + pos, 0x02, 0, serial, seq++, seg_head, 1, head, 19);

    /* Page 1: OpusTags (16 bytes) */
    uint8_t tags[16];
    memcpy(tags, "OpusTags", 8);
    memset(tags + 8, 0, 8);
    uint8_t seg_tags[1] = { 16 };
    pos += write_ogg_page(out_buf + pos, 0x00, 0, serial, seq++, seg_tags, 1, tags, 16);

    /* Audio pages: pack up to 50 packets (1.0s) or <= 250 lacing segments per page */
    uint8_t segs[255];
    uint8_t page_body[65536];
    uint32_t p = 0;
    while (p < n_pkts) {
        uint8_t nsegs = 0;
        size_t blen = 0;
        uint32_t pkts_in_page = 0;
        while (p < n_pkts && pkts_in_page < 50) {
            uint16_t L = pkt_lens[p];
            uint32_t need_segs = (L / 255) + 1;
            if ((uint32_t)nsegs + need_segs > 250) break;
            uint16_t rem = L;
            while (rem >= 255) { segs[nsegs++] = 255; rem -= 255; }
            segs[nsegs++] = (uint8_t)rem;
            memcpy(page_body + blen, pkt_base + (size_t)p * pkt_stride, L);
            blen += L;
            p++;
            pkts_in_page++;
        }
        int is_last = (p == n_pkts);
        int64_t gran = is_last ? (ENC_PRESKIP + orig_frames_48k) : ((int64_t)p * ENC_FRAME);
        uint8_t htype = is_last ? 0x04 : 0x00;
        pos += write_ogg_page(out_buf + pos, htype, gran, serial, seq++, segs, nsegs, page_body, blen);
    }
    return pos;
}

#ifdef CUOPUS_CUDA
/* ======================== CUDA GPU FLOAT OPUS ENCODER ======================== */
#define ENC_ARENA_BYTES   (64u * 1024u + 384u)
#define ENC_BLOCK         64
#define ENC_DEF_MAX_BATCH 2048

struct cu_enc_chain {
    const float *src_planar;      /* VRAM pointer to planar float32 (C, orig_frames) */
    int64_t      orig_frames;     /* unpadded 48kHz frame count */
    uint32_t     start_f;         /* first emitted 20ms frame index */
    uint32_t     emit_nf;         /* number of emitted 20ms frames */
    uint32_t     preroll_nf;      /* warm-up frames before start_f */
    uint32_t     chunk_pkt_idx0;  /* chunk-local packet index in EW->d_pkts / EW->d_lens */
    uint32_t     chunk_exec_idx0; /* chunk-local executed frame index (preroll + emit) in EW->d_pitch */
    uint16_t     payload_bytes;   /* max CELT bytes per 20ms packet (excluding TOC) */
    uint8_t      channels;
    uint8_t      complexity;
    uint8_t      dc_reject_on;    /* 1 = official 3 Hz DC reject filter, 0 = raw CELT */
    int          vbr;             /* 0 = CBR, 1 = CVBR, 2 = unconstrained VBR */
    int          bitrate_bps;
};

struct cu_enc_res {
    int err_code;
    int ovf;
};

__device__ static __forceinline__ float pf_raw_sample(
    const float *__restrict__ ch_ptr, int64_t orig_frames, int64_t t)
{
    if (t < 0 || t >= orig_frames) return 0.0f;
    float v = __ldg(&ch_ptr[t]);
    return isfinite(v) ? v : 0.0f;
}

__device__ static __forceinline__ float pf_preemph_sample(
    const float *__restrict__ ch_ptr, int64_t orig_frames, int64_t t_reset, int64_t t)
{
    if (t < t_reset) return 0.0f;
    float x0 = 32768.0f * pf_raw_sample(ch_ptr, orig_frames, t);
    float xm = (t > t_reset) ? (32768.0f * pf_raw_sample(ch_ptr, orig_frames, t - 1)) : 0.0f;
    return x0 - 0.85000610f * xm;
}

/* Fused 128-thread block-parallel Tonality + Pitch/75-lag Subharmonic Pre-Pass:
 *   - 1 block (128 threads, ~8.3 KiB shared SRAM) = 1 executed 20 ms frame (preroll + emitted)
 *   - Emitted frames load 960 mono samples ONCE into shared memory for HF check + 2x256-pt Radix-2 FFT
 *   - Reuses the exact same s_buf0/s_buf1 shared buffers for 2:1 downsample, 5-tap whitening FIR,
 *     coarse/fine pitch search, and 75-way parallel subharmonic xcorr (eliminates 1 grid launch + 2 DRAM passes!) */
__global__ void cuopus_enc_prepass_fused_kernel(
    const cu_enc_chain *__restrict__ chains,
    int chain0, int n_batch,
    uint32_t c_exec,
    AnalysisInfo *__restrict__ out_info,
    CuopusPitchPrecomp *__restrict__ out_pitch)
{
    uint32_t ef = blockIdx.x;
    if (ef >= c_exec) return;

    int lo = 0, hi = n_batch - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (chains[chain0 + mid].chunk_exec_idx0 <= ef) lo = mid;
        else hi = mid - 1;
    }
    cu_enc_chain chn = chains[chain0 + lo];
    int tid = threadIdx.x;

    uint32_t step = ef - chn.chunk_exec_idx0;
    uint32_t f_begin = chn.start_f - chn.preroll_nf;
    uint32_t f_idx = f_begin + step;
    int64_t orig_frames = chn.orig_frames;
    int64_t t_reset = (int64_t)f_begin * ENC_FRAME;
    int64_t frame_t0 = (int64_t)f_idx * ENC_FRAME;
    int CC = (int)chn.channels;
    const float *ch0 = chn.src_planar;
    const float *ch1 = (CC == 2) ? (chn.src_planar + orig_frames) : ch0;

    __shared__ float s_buf0[992];
    __shared__ float s_buf1[992];
    __shared__ float s_ac[5];
    __shared__ float s_lpc2[5];
    __shared__ int   s_best[2];
    __shared__ int   s_fine_lags[12];
    __shared__ int   s_nfine;
    __shared__ int   s_T0;
    __shared__ float s_xx;
    __shared__ float s_xy0;
    __shared__ float s_d1[14];
    __shared__ float s_d2[14];
    __shared__ float s_xc[45];

    /* ---- Part A: Emitted-frame single-load Tonality + Bandwidth + Activity pre-pass ---- */
    if (out_info != NULL && step >= chn.preroll_nf) {
        uint32_t pkt_idx = chn.chunk_pkt_idx0 + (step - chn.preroll_nf);
        float *s_re    = s_buf0;        /* [256] */
        float *s_im    = s_buf0 + 256;  /* [256] */
        float *s_pow   = s_buf0 + 512;  /* [128] */
        float *s_hf_e  = s_buf0 + 640;  /* [128] */
        float *s_tot_e = s_buf0 + 768;  /* [128] */

        /* Load 960 mono samples ONCE into s_buf1[0..959] while accumulating total & 12-24 kHz energy */
        float local_tot = 0.0f, local_hf = 0.0f;
        for (int k = tid; k < 480; k += 128) {
            int64_t t0 = frame_t0 + 2 * k;
            int64_t t1 = t0 + 1;
            float a = (t0 < orig_frames) ? ((CC == 2) ? 0.5f * (pf_raw_sample(ch0, orig_frames, t0) + pf_raw_sample(ch1, orig_frames, t0)) : pf_raw_sample(ch0, orig_frames, t0)) : 0.0f;
            float b = (t1 < orig_frames) ? ((CC == 2) ? 0.5f * (pf_raw_sample(ch0, orig_frames, t1) + pf_raw_sample(ch1, orig_frames, t1)) : pf_raw_sample(ch0, orig_frames, t1)) : 0.0f;
            s_buf1[k] = 0.5f * (a + b); /* 24 kHz 2:1 decimated sample ready in SRAM! */
            local_tot += a * a + b * b;
            float d = 0.5f * (a - b);
            local_hf += d * d;
        }
        s_tot_e[tid] = local_tot;
        s_hf_e[tid]  = local_hf;
        s_pow[tid]   = 0.0f;
        __syncthreads();

        const int win_starts[2] = { 0, 224 };
        for (int w = 0; w < 2; w++) {
            int w0 = win_starts[w];
            for (int p = 0; p < 2; p++) {
                int idx = tid + p * 128;
                float x = s_buf1[w0 + idx];
                float hann = 0.5f - 0.5f * __cosf(6.283185307179586f * (float)idx * (1.0f / 256.0f));
                unsigned rev = __brev((unsigned)idx) >> 24;
                s_re[rev] = x * hann;
                s_im[rev] = 0.0f;
            }
            __syncthreads();

            for (int stage = 0; stage < 8; stage++) {
                int half = 1 << stage;
                int grp = tid >> stage;
                int j = tid & (half - 1);
                int i0 = (grp << (stage + 1)) + j;
                int i1 = i0 + half;
                float ang = -3.141592653589793f * (float)j / (float)half;
                float wr, wi;
                __sincosf(ang, &wi, &wr);
                float ur = s_re[i0], ui = s_im[i0];
                float vr = s_re[i1] * wr - s_im[i1] * wi;
                float vi = s_re[i1] * wi + s_im[i1] * wr;
                s_re[i0] = ur + vr; s_im[i0] = ui + vi;
                s_re[i1] = ur - vr; s_im[i1] = ui - vi;
                __syncthreads();
            }
            float re = s_re[tid], im = s_im[tid];
            s_pow[tid] += re * re + im * im;
            __syncthreads();
        }

        if (tid == 0) {
            float tot_e = 0.0f, hf_e = 0.0f;
            for (int i = 0; i < 128; i++) { tot_e += s_tot_e[i]; hf_e += s_hf_e[i]; }
            float rms = sqrtf(tot_e * (1.0f / (float)ENC_FRAME));
            static const uint8_t b_edges[19] = {
                1, 2, 4, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 49, 60, 74, 90, 108, 128
            };
            float sum_ton_w = 0.0f, sum_w = 1e-12f;
            float low_ton = 0.0f, low_w = 1e-12f;
            float high_ton = 0.0f, high_w = 1e-12f;
            float e_nb = 0.0f, e_mb = 0.0f, e_wb = 0.0f, e_swb = 0.0f;
            AnalysisInfo info;
            memset(&info, 0, sizeof(info));
            for (int b = 0; b < 18; b++) {
                int k0 = b_edges[b], k1 = b_edges[b + 1];
                int nb = k1 - k0;
                float a_sum = 0.0f, log2_sum = 0.0f, p_max = 0.0f;
                for (int k = k0; k < k1; k++) {
                    float p = s_pow[k] + 1e-18f;
                    a_sum += p;
                    log2_sum += __log2f(p);
                    if (p > p_max) p_max = p;
                }
                float rcp_nb = 1.0f / (float)nb;
                float a_mean = a_sum * rcp_nb;
                float g_mean = __expf(0.69314718f * log2_sum * rcp_nb);
                float sfm = g_mean / (a_mean + 1e-18f);
                float t_b = (nb > 1) ? fminf(1.0f, fmaxf(0.0f, 1.0f - sfm)) : 0.5f;
                float w = fmaxf(0.0f, 0.69314718f * __log2f(a_sum + 1e-12f) + 12.0f);
                sum_ton_w += t_b * w;
                sum_w += w;
                if (b < 9) { low_ton += t_b * w; low_w += w; }
                else       { high_ton += t_b * w; high_w += w; }
                if (k1 <= 43)      e_nb  += a_sum;
                else if (k1 <= 64) e_mb  += a_sum;
                else if (k1 <= 86) e_wb  += a_sum;
                else               e_swb += a_sum;
                float peak_ratio = (nb > 1) ? (p_max / (a_mean + 1e-18f)) : 1.0f;
                float boost = (t_b > 0.65f && peak_ratio > 2.5f) ? fminf(96.0f, (t_b - 0.65f) * 200.0f) : 0.0f;
                info.leak_boost[b] = (unsigned char)(int)(boost + 0.5f);
            }
            info.leak_boost[18] = 0;
            float tonality = fminf(1.0f, fmaxf(0.0f, sum_ton_w / sum_w));
            float ton_slope = fminf(0.5f, fmaxf(-0.5f, (high_ton / high_w) - (low_ton / low_w)));
            float activity = fminf(1.0f, fmaxf(0.0f, (0.301029996f * __log2f(rms + 1e-7f) + 4.5f) * 0.4f));
            float spec_tot = e_nb + e_mb + e_wb + e_swb + 1e-18f;
            int bw = OPUS_BANDWIDTH_FULLBAND;
            if (hf_e < 1e-7f * (tot_e + 1e-18f)) {
                if (e_swb > 1e-7f * spec_tot)      bw = OPUS_BANDWIDTH_SUPERWIDEBAND;
                else if (e_wb > 1e-7f * spec_tot)  bw = OPUS_BANDWIDTH_WIDEBAND;
                else if (e_mb > 1e-7f * spec_tot)  bw = OPUS_BANDWIDTH_MEDIUMBAND;
                else                               bw = OPUS_BANDWIDTH_NARROWBAND;
            }
            info.valid                = 1;
            info.tonality             = tonality;
            info.tonality_slope       = ton_slope;
            info.noisiness            = 1.0f - tonality;
            info.activity             = activity;
            info.music_prob           = tonality;
            info.music_prob_min       = tonality;
            info.music_prob_max       = tonality;
            info.bandwidth            = bw;
            info.activity_probability = activity;
            info.max_pitch_ratio      = 1.0f;
            out_info[pkt_idx] = info;
        }
        __syncthreads();
    }

    /* ---- Part B: Pitch downsample + 5-tap whitening FIR + coarse/fine + 75-lag xcorr ---- */
    if (out_pitch == NULL) return;
    if (chn.dc_reject_on) {
        if (tid == 0) out_pitch[ef].valid = 0;
        return;
    }

    /* 1. Parallel 2:1 anti-alias downsample of pre-emphasized window (1024 + 960 = 1984 -> 992) */
    int64_t pre_t0 = frame_t0 - 1024;
    for (int i = tid; i < 992; i += 128) {
        float v;
        if (i == 0) {
            v = 0.5f * pf_preemph_sample(ch0, orig_frames, t_reset, pre_t0)
              + 0.25f * pf_preemph_sample(ch0, orig_frames, t_reset, pre_t0 + 1);
            if (CC == 2) {
                v += 0.5f * pf_preemph_sample(ch1, orig_frames, t_reset, pre_t0)
                   + 0.25f * pf_preemph_sample(ch1, orig_frames, t_reset, pre_t0 + 1);
            }
        } else {
            int64_t tc = pre_t0 + 2 * i;
            v = 0.25f * pf_preemph_sample(ch0, orig_frames, t_reset, tc - 1)
              + 0.5f  * pf_preemph_sample(ch0, orig_frames, t_reset, tc)
              + 0.25f * pf_preemph_sample(ch0, orig_frames, t_reset, tc + 1);
            if (CC == 2) {
                v += 0.25f * pf_preemph_sample(ch1, orig_frames, t_reset, tc - 1)
                   + 0.5f  * pf_preemph_sample(ch1, orig_frames, t_reset, tc)
                   + 0.25f * pf_preemph_sample(ch1, orig_frames, t_reset, tc + 1);
            }
        }
        s_buf0[i] = v;
    }
    __syncthreads();

    /* 2. 5-lag autocorrelation + Levinson-Durbin LPC + parallel 5-tap whitening FIR */
    if (tid < 5) {
        float acc = 0.0f;
        for (int i = tid; i < 992; i++) {
            acc = fmaf(s_buf0[i], s_buf0[i - tid], acc);
        }
        s_ac[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float ac[5];
        for (int k = 0; k < 5; k++) ac[k] = s_ac[k];
        ac[0] *= 1.0001f;
        for (int k = 1; k <= 4; k++) {
            ac[k] -= ac[k] * (0.008f * (float)k) * (0.008f * (float)k);
        }
        float lpc[4];
        _celt_lpc(lpc, ac, 4);
        float tmp = 1.0f;
        for (int k = 0; k < 4; k++) {
            tmp *= 0.9f;
            lpc[k] *= tmp;
        }
        s_lpc2[0] = lpc[0] + 0.8f;
        s_lpc2[1] = lpc[1] + 0.8f * lpc[0];
        s_lpc2[2] = lpc[2] + 0.8f * lpc[1];
        s_lpc2[3] = lpc[3] + 0.8f * lpc[2];
        s_lpc2[4] = 0.8f * lpc[3];
    }
    __syncthreads();

    float b0 = s_lpc2[0], b1 = s_lpc2[1], b2 = s_lpc2[2], b3 = s_lpc2[3], b4 = s_lpc2[4];
    for (int i = tid; i < 992; i += 128) {
        float sum = s_buf0[i];
        if (i >= 1) sum = fmaf(b0, s_buf0[i - 1], sum);
        if (i >= 2) sum = fmaf(b1, s_buf0[i - 2], sum);
        if (i >= 3) sum = fmaf(b2, s_buf0[i - 3], sum);
        if (i >= 4) sum = fmaf(b3, s_buf0[i - 4], sum);
        if (i >= 5) sum = fmaf(b4, s_buf0[i - 5], sum);
        s_buf1[i] = sum;
    }
    __syncthreads();

    /* 3. Coarse 4x decimated pitch search (244 lags of len=240 across 128 threads) */
    for (int j = tid; j < 496; j += 128) {
        s_buf0[j] = s_buf1[2 * j];
    }
    __syncthreads();

    const float *xp4 = &s_buf0[256];
    for (int lag = tid; lag < 244; lag += 128) {
        const float *yp4 = &s_buf0[lag];
        float sum = 0.0f;
        for (int j = 0; j < 240; j++) sum = fmaf(xp4[j], yp4[j], sum);
        s_buf0[496 + lag] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        s_best[0] = 0; s_best[1] = 0;
        find_best_pitch(&s_buf0[496], &s_buf0[0], 240, 244, s_best);
        int bp0 = s_best[0], bp1 = s_best[1];
        int nf = 0;
        for (int i = 0; i < 489; i++) {
            if (abs(i - 2 * bp0) <= 2 || abs(i - 2 * bp1) <= 2) {
                s_fine_lags[nf++] = i;
            }
        }
        s_nfine = nf;
    }
    __syncthreads();

    /* 4. Fine 2x decimated pitch search (<=10 candidate lags of len=480 in parallel) */
    for (int i = tid; i < 489; i += 128) {
        s_buf0[i] = 0.0f;
    }
    __syncthreads();

    if (tid < s_nfine) {
        int lag = s_fine_lags[tid];
        const float *xp2 = &s_buf1[512];
        const float *yp2 = &s_buf1[lag];
        float sum = 0.0f;
        for (int j = 0; j < 480; j++) sum = fmaf(xp2[j], yp2[j], sum);
        s_buf0[lag] = fmaxf(-1.0f, sum);
    }
    __syncthreads();

    if (tid == 0) {
        find_best_pitch(&s_buf0[0], &s_buf1[0], 480, 489, s_best);
        int bp0 = s_best[0];
        int offset = 0;
        if (bp0 > 0 && bp0 < 488) {
            float a = s_buf0[bp0 - 1], b = s_buf0[bp0], c = s_buf0[bp0 + 1];
            if ((c - a) > 0.7f * (b - a)) offset = 1;
            else if ((a - c) > 0.7f * (b - c)) offset = -1;
        }
        int p_idx = 1024 - (2 * bp0 - offset);
        int T0 = p_idx / 2;
        if (T0 >= 512) T0 = 511;
        s_T0 = T0;
    }
    __syncthreads();

    /* 5. Simultaneous 75-way subharmonic & neighbor correlation sweep (1 thread = 1 dot product) */
    const float *x = &s_buf1[512];
    int T0 = s_T0;

    if (tid == 0) {
        float xx = 0.0f;
        for (int j = 0; j < 480; j++) xx = fmaf(x[j], x[j], xx);
        s_buf0[0] = xx;
        float yy = xx;
        for (int i = 1; i <= 512; i++) {
            yy = yy + x[-i] * x[-i] - x[480 - i] * x[480 - i];
            s_buf0[i] = fmaxf(0.0f, yy);
        }
        s_xx = xx;
    } else if (tid == 1) {
        const float *y = x - T0;
        float sum = 0.0f;
        for (int j = 0; j < 480; j++) sum = fmaf(x[j], y[j], sum);
        s_xy0 = sum;
    } else if (tid >= 2 && tid <= 15) {
        int k = tid;
        int T1 = (2 * T0 + k) / (2 * k);
        float sum = 0.0f;
        if (T1 >= 7) {
            const float *y = x - T1;
            for (int j = 0; j < 480; j++) sum = fmaf(x[j], y[j], sum);
        }
        s_d1[k - 2] = sum;
    } else if (tid >= 16 && tid <= 29) {
        int k = tid - 14;
        int T1 = (2 * T0 + k) / (2 * k);
        float sum = 0.0f;
        if (T1 >= 7) {
            int sc = (k == 6 || k == 12) ? 5 : ((k & 1) ? 2 : 3);
            int T1b = (k == 2) ? ((T1 + T0 > 512) ? T0 : (T0 + T1)) : ((2 * sc * T0 + k) / (2 * k));
            const float *y = x - T1b;
            for (int j = 0; j < 480; j++) sum = fmaf(x[j], y[j], sum);
        }
        s_d2[k - 2] = sum;
    } else if (tid >= 30 && tid <= 74) {
        int idx = tid - 30;
        int k = (idx / 3) + 1;
        int d = (idx % 3) - 1;
        int Tk = (k == 1) ? T0 : ((2 * T0 + k) / (2 * k));
        float sum = 0.0f;
        if (Tk >= 7) {
            const float *y = x - (Tk + d);
            for (int j = 0; j < 480; j++) sum = fmaf(x[j], y[j], sum);
        }
        s_xc[idx] = sum;
    }
    __syncthreads();

    CuopusPitchPrecomp *out = &out_pitch[ef];
    if (tid == 0) {
        out->valid = 1;
        out->T0    = (int16_t)T0;
        out->xx    = s_xx;
        out->xy0   = s_xy0;
        out->yy0   = s_buf0[T0];
    }
    if (tid < 14) {
        int k = tid + 2;
        int T1 = (2 * T0 + k) / (2 * k);
        if (T1 >= 7) {
            int sc = (k == 6 || k == 12) ? 5 : ((k & 1) ? 2 : 3);
            int T1b = (k == 2) ? ((T1 + T0 > 512) ? T0 : (T0 + T1)) : ((2 * sc * T0 + k) / (2 * k));
            out->xy_cand[tid] = 0.5f * (s_d1[tid] + s_d2[tid]);
            out->yy_cand[tid] = 0.5f * (s_buf0[T1] + s_buf0[T1b]);
        } else {
            out->xy_cand[tid] = 0.0f;
            out->yy_cand[tid] = 0.0f;
        }
    }
    if (tid < 15) {
        out->xc_m1[tid] = s_xc[3 * tid + 0];
        out->xc_0[tid]  = s_xc[3 * tid + 1];
        out->xc_p1[tid] = s_xc[3 * tid + 2];
    }
}

#include "cuopus_celt_scratch_enc.cuh"

/* ==================== GPU-Native RFC 7845 OGG Page Muxer + 32-Lane Parallel GF(2) CRC32 ==================== */
#define GPU_OGG_PKTS_PER_PAGE 40u  /* 40 * 20ms = 0.8s; max 40 * 6 = 240 <= 255 lacing segments guaranteed! */

struct cu_ogg_item_desc {
    int64_t  orig_frames;
    uint32_t pkt0;
    uint32_t n_pkts;
    uint32_t apage0;
    uint32_t n_apages;
    uint32_t serial;
    uint8_t  channels;
    uint8_t  pad[3];
};

__device__ static __forceinline__ uint32_t dev_ogg_gf2_mul(uint32_t a, uint32_t b)
{
    uint32_t res = 0u;
    #pragma unroll
    for (int i = 31; i >= 0; i--) {
        res = (res & 0x80000000u) ? ((res << 1) ^ 0x04C11DB7u) : (res << 1);
        if ((b >> i) & 1u) res ^= a;
    }
    return res;
}

__device__ static __forceinline__ uint32_t dev_ogg_crc_shift_bytes(uint32_t crc, uint32_t n_bytes)
{
    if (crc == 0u || n_bytes == 0u) return crc;
    uint32_t base = 0x00000100u; /* x^8 mod P(x) = 1 zero byte */
    uint32_t n = n_bytes;
    while (n > 0u) {
        if (n & 1u) crc = dev_ogg_gf2_mul(crc, base);
        n >>= 1;
        if (n > 0u) base = dev_ogg_gf2_mul(base, base);
    }
    return crc;
}

__device__ static __forceinline__ void dev_write_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

__device__ static __forceinline__ void dev_write_le64(uint8_t *p, uint64_t v)
{
    dev_write_le32(p, (uint32_t)(v & 0xFFFFFFFFull));
    dev_write_le32(p + 4, (uint32_t)(v >> 32));
}

/* Step 1: Compute exact byte length of every audio OGG page across all items */
__global__ void cuopus_ogg_page_len_kernel(
    const cu_ogg_item_desc *__restrict__ items,
    int nitems,
    uint32_t tot_apages,
    const uint16_t *__restrict__ d_lens,
    uint32_t *__restrict__ d_apage_len)
{
    uint32_t apg = blockIdx.x * blockDim.x + threadIdx.x;
    if (apg >= tot_apages) return;

    int lo = 0, hi = nitems - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (items[mid].apage0 <= apg) lo = mid;
        else hi = mid - 1;
    }
    cu_ogg_item_desc it = items[lo];
    uint32_t pg_local = apg - it.apage0;
    uint32_t p0 = pg_local * GPU_OGG_PKTS_PER_PAGE;
    uint32_t p1 = p0 + GPU_OGG_PKTS_PER_PAGE;
    if (p1 > it.n_pkts) p1 = it.n_pkts;

    uint32_t nsegs = 0u, blen = 0u;
    for (uint32_t p = p0; p < p1; p++) {
        uint32_t L = (uint32_t)d_lens[it.pkt0 + p];
        nsegs += (L / 255u) + 1u;
        blen  += L;
    }
    d_apage_len[apg] = 27u + nsegs + blen;
}

__constant__ uint32_t c_ogg_crc_tab[256];

/* Step 2+3 Fused: Parallel per-item page offset scan + global item prefix sum in 1 kernel */
__global__ void cuopus_ogg_scan_fused_kernel(
    const cu_ogg_item_desc *__restrict__ items,
    int nitems,
    const uint32_t *__restrict__ d_apage_len,
    uint64_t *__restrict__ d_apage_rel_off,
    size_t *__restrict__ d_item_sizes,
    uint64_t *__restrict__ d_item_off)
{
    for (int idx = (int)threadIdx.x; idx < nitems; idx += (int)blockDim.x) {
        cu_ogg_item_desc it = items[idx];
        uint64_t off = 91ull; /* 47 B OpusHead page + 44 B OpusTags page */
        for (uint32_t pg = 0; pg < it.n_apages; pg++) {
            d_apage_rel_off[it.apage0 + pg] = off;
            off += (uint64_t)d_apage_len[it.apage0 + pg];
        }
        d_item_sizes[idx] = (size_t)off;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t acc = 0ull;
        for (int i = 0; i < nitems; i++) {
            d_item_off[i] = acc;
            acc += (uint64_t)d_item_sizes[i];
        }
        d_item_off[nitems] = acc;
    }
}

/* Step 4: 1 Warp (32 threads) = 1 OGG Page Mux + 32-Lane Parallel GF(2) CRC32 */
__global__ void cuopus_ogg_mux_kernel(
    const cu_ogg_item_desc *__restrict__ items,
    int nitems,
    uint32_t tot_apages,
    const uint8_t *__restrict__ d_pkts,
    uint32_t max_pkt_stride,
    const uint16_t *__restrict__ d_lens,
    const uint64_t *__restrict__ d_item_off,
    const uint64_t *__restrict__ d_apage_rel_off,
    uint8_t *__restrict__ d_ogg_out)
{
    __shared__ uint32_t s_crc_tab[256];
    int lane = (int)threadIdx.x; /* 0..31 */
    #pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
        s_crc_tab[idx] = c_ogg_crc_tab[idx];
    }
    __syncwarp();

    uint32_t apg = blockIdx.x;
    if (apg >= tot_apages) return;

    int lo = 0, hi = nitems - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (items[mid].apage0 <= apg) lo = mid;
        else hi = mid - 1;
    }
    cu_ogg_item_desc it = items[lo];
    uint8_t *item_base = d_ogg_out + d_item_off[lo];
    uint32_t pg_local = apg - it.apage0;

    /* First audio page of item also emits fixed 47 B OpusHead + 44 B OpusTags pages */
    if (pg_local == 0 && lane == 0) {
        uint8_t *p0 = item_base;
        for (int z = 0; z < 91; z++) p0[z] = 0u;
        p0[0] = 'O'; p0[1] = 'g'; p0[2] = 'g'; p0[3] = 'S';
        p0[5] = 0x02u; /* BOS */
        dev_write_le32(p0 + 14, it.serial);
        dev_write_le32(p0 + 18, 0u);
        p0[26] = 1u; p0[27] = 19u;
        p0[28] = 'O'; p0[29] = 'p'; p0[30] = 'u'; p0[31] = 's';
        p0[32] = 'H'; p0[33] = 'e'; p0[34] = 'a'; p0[35] = 'd';
        p0[36] = 1u;
        p0[37] = it.channels;
        p0[38] = (uint8_t)(ENC_PRESKIP & 0xFF); p0[39] = (uint8_t)(ENC_PRESKIP >> 8);
        dev_write_le32(p0 + 40, 48000u);
        uint32_t c0 = 0u;
        for (int z = 0; z < 47; z++) c0 = (c0 << 8) ^ s_crc_tab[((c0 >> 24) ^ p0[z]) & 0xFFu];
        dev_write_le32(p0 + 22, c0);

        uint8_t *p1 = item_base + 47;
        p1[0] = 'O'; p1[1] = 'g'; p1[2] = 'g'; p1[3] = 'S';
        dev_write_le32(p1 + 14, it.serial);
        dev_write_le32(p1 + 18, 1u);
        p1[26] = 1u; p1[27] = 16u;
        p1[28] = 'O'; p1[29] = 'p'; p1[30] = 'u'; p1[31] = 's';
        p1[32] = 'T'; p1[33] = 'a'; p1[34] = 'g'; p1[35] = 's';
        uint32_t c1 = 0u;
        for (int z = 0; z < 44; z++) c1 = (c1 << 8) ^ s_crc_tab[((c1 >> 24) ^ p1[z]) & 0xFFu];
        dev_write_le32(p1 + 22, c1);
    }

    uint8_t *dst = item_base + d_apage_rel_off[apg];
    uint32_t pkt_s = pg_local * GPU_OGG_PKTS_PER_PAGE;
    uint32_t pkt_e = pkt_s + GPU_OGG_PKTS_PER_PAGE;
    if (pkt_e > it.n_pkts) pkt_e = it.n_pkts;
    int is_last = (pkt_e == it.n_pkts);

    __shared__ uint32_t s_pkt_off[GPU_OGG_PKTS_PER_PAGE + 1];
    __shared__ uint16_t s_pkt_len[GPU_OGG_PKTS_PER_PAGE];
    __shared__ uint32_t s_hdr_len;

    uint32_t cnt = pkt_e - pkt_s;
    for (uint32_t k = (uint32_t)lane; k < cnt; k += 32u) {
        s_pkt_len[k] = d_lens[it.pkt0 + pkt_s + k];
    }
    __syncwarp();

    if (lane == 0) {
        dst[0] = 'O'; dst[1] = 'g'; dst[2] = 'g'; dst[3] = 'S';
        dst[4] = 0u;
        dst[5] = is_last ? 0x04u : 0x00u;
        int64_t gran = is_last ? (ENC_PRESKIP + it.orig_frames) : ((int64_t)pkt_e * ENC_FRAME);
        dev_write_le64(dst + 6, (uint64_t)gran);
        dev_write_le32(dst + 14, it.serial);
        dev_write_le32(dst + 18, 2u + pg_local);
        dst[22] = 0u; dst[23] = 0u; dst[24] = 0u; dst[25] = 0u;

        uint32_t nsegs = 0u, boff = 0u;
        for (uint32_t k = 0; k < cnt; k++) {
            s_pkt_off[k] = boff;
            uint16_t L = s_pkt_len[k];
            boff += (uint32_t)L;
            while (L >= 255u) { dst[27u + nsegs++] = 255u; L -= 255u; }
            dst[27u + nsegs++] = (uint8_t)L;
        }
        s_pkt_off[cnt] = boff;
        dst[26] = (uint8_t)nsegs;
        s_hdr_len = 27u + nsegs;
    }
    __syncwarp();

    /* Coalesced 32-lane copy of all packets in this page */
    uint32_t hdr_len  = s_hdr_len;
    uint32_t body_len = s_pkt_off[cnt];
    uint8_t *dst_body = dst + hdr_len;
    for (uint32_t k = 0; k < cnt; k++) {
        uint32_t L = (uint32_t)s_pkt_len[k];
        const uint8_t *src_p = d_pkts + (size_t)(it.pkt0 + pkt_s + k) * max_pkt_stride;
        uint8_t *dst_p = dst_body + s_pkt_off[k];
        for (uint32_t b = (uint32_t)lane; b < L; b += 32u) dst_p[b] = src_p[b];
    }
    __syncwarp();

    /* 32-lane Parallel OGG CRC32 + 5-step GF(2) tree combine */
    uint32_t page_len = hdr_len + body_len;
    uint32_t slice = (page_len + 31u) >> 5;
    uint32_t b0 = (uint32_t)lane * slice;
    uint32_t b1 = (b0 + slice < page_len) ? (b0 + slice) : page_len;
    uint32_t my_len = (b1 > b0) ? (b1 - b0) : 0u;
    uint32_t crc = 0u;
    for (uint32_t idx = b0; idx < b1; idx++) {
        crc = (crc << 8) ^ s_crc_tab[((crc >> 24) ^ dst[idx]) & 0xFFu];
    }

    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t r_crc = __shfl_down_sync(0xFFFFFFFFu, crc,    d);
        uint32_t r_len = __shfl_down_sync(0xFFFFFFFFu, my_len, d);
        if ((lane & ((d << 1) - 1)) == 0 && r_len > 0u) {
            crc     = dev_ogg_crc_shift_bytes(crc, r_len) ^ r_crc;
            my_len += r_len;
        }
    }
    if (lane == 0) dev_write_le32(dst + 22, crc);
}

struct EncodeWorkspace {
    cu_enc_chain *d_chains;           size_t cap_chains;
    CuopusEncScratchSlot *d_slots;    size_t cap_slots;
    AnalysisInfo *d_analysis;         size_t cap_analysis;
    CuopusPitchPrecomp *d_pitch;      size_t cap_pitch;
    uint8_t *d_pkts;                  size_t cap_pkts;
    uint16_t *d_lens;                 size_t cap_lens;
    cu_enc_res *d_res;                size_t cap_res;

    /* GPU OGG muxer buffers */
    cu_ogg_item_desc *d_ogg_items;    size_t cap_ogg_items;
    uint32_t *d_apage_len;            size_t cap_apage_len;
    uint64_t *d_apage_rel_off;        size_t cap_apage_rel_off;
    size_t   *d_item_sizes;           size_t cap_item_sizes;
    uint64_t *d_item_off;             size_t cap_item_off;
    uint8_t  *d_ogg_out;              size_t cap_ogg_out;

    /* Pinned host staging buffer */
    uint8_t *h_stage;                 size_t cap_stage;   int stage_pinned;
    long long dev_bytes;
    int crc_tab_ready;
};

static EncodeWorkspace EW_devs[MAX_ENC_CUDA_DEVS] = {{0}};

static int get_enc_dev(char *err, size_t errsz)
{
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess || dev < 0 || dev >= MAX_ENC_CUDA_DEVS) {
        snprintf(err, errsz, "invalid CUDA device %d (%s)", dev, cudaGetErrorString(e));
        return -1;
    }
    return dev;
}

static int egrow(EncodeWorkspace *EW, void **p, size_t *cap, size_t need, char *err, size_t errsz)
{
    if (need == 0) need = 16;
    if (need <= *cap) return 0;
    if (*p) { cudaFree(*p); EW->dev_bytes -= (long long)*cap; *p = NULL; *cap = 0; }
    cudaError_t e = cudaMalloc(p, need);
    if (e != cudaSuccess) { snprintf(err, errsz, "cudaMalloc(%zu): %s", need, cudaGetErrorString(e)); return 2; }
    *cap = need;
    EW->dev_bytes += (long long)need;
    return 0;
}

static int ehost_grow(EncodeWorkspace *EW, size_t need, char *err, size_t errsz)
{
    if (need == 0) need = 64;
    if (need <= EW->cap_stage) return 0;
    if (EW->h_stage) {
        if (EW->stage_pinned) cudaFreeHost(EW->h_stage);
        else free(EW->h_stage);
        EW->h_stage = NULL; EW->cap_stage = 0; EW->stage_pinned = 0;
    }
    if (cudaHostAlloc((void **)&EW->h_stage, need, cudaHostAllocDefault) == cudaSuccess) {
        EW->cap_stage = need;
        EW->stage_pinned = 1;
        return 0;
    }
    cudaGetLastError();
    EW->h_stage = (uint8_t *)malloc(need);
    if (!EW->h_stage) { snprintf(err, errsz, "host OOM (%zu)", need); return 1; }
    EW->cap_stage = need;
    EW->stage_pinned = 0;
    return 0;
}

static int esync_stream(cudaStream_t st, char *err, size_t errsz)
{
    cudaEvent_t ev = NULL;
    cudaError_t se = cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming);
    if (se == cudaSuccess) {
        se = cudaEventRecord(ev, st);
        if (se == cudaSuccess) se = cudaEventSynchronize(ev);
        cudaEventDestroy(ev);
    } else {
        se = cudaStreamSynchronize(st);
    }
    if (se != cudaSuccess) { snprintf(err, errsz, "sync: %s", cudaGetErrorString(se)); return 2; }
    return 0;
}

static size_t ealign16(size_t x) { return (x + 15u) & ~(size_t)15u; }

EXPORT int cuopus_enc_batch_f32_planar(
    const float *const *in_devs,
    const int64_t *in_frames_48k,
    const int *in_channels,
    const int *bitrates_bps,
    int nitems,
    int complexity,
    int vbr,
    int seg_frames,       /* e.g. 50 (=1.0s) for parallel chunking, or 1000000 for 1 chain/file */
    int preroll_frames,   /* e.g. 6 (=120ms) */
    unsigned stride,      /* default 16 */
    unsigned max_batch,   /* default 2048; caps both chain states and device packet buffer */
    int dc_reject_on,     /* 0 = raw CELT, 1 = 3 Hz DC reject matching OpusEncoder */
    uint8_t **out_oggs,
    const size_t *out_caps,
    size_t *out_sizes,
    void *cuda_stream,
    char *err, size_t errsz)
{
    if (nitems <= 0) return 0;
    if (max_batch == 0) max_batch = ENC_DEF_MAX_BATCH;
    if (preroll_frames < 0) preroll_frames = 6;

    int dev = get_enc_dev(err, errsz);
    if (dev < 0) return 2;
    EncodeWorkspace *EW = &EW_devs[dev];
    cudaStream_t st = (cudaStream_t)cuda_stream;

    int n_sms = 80;
    cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, dev);
    if (n_sms <= 0) n_sms = 80;

    init_ogg_crc();
    if (!EW->crc_tab_ready) {
        cudaMemcpyToSymbolAsync(c_ogg_crc_tab, g_ogg_crc_tab, sizeof(g_ogg_crc_tab), 0, cudaMemcpyHostToDevice, st);
        EW->crc_tab_ready = 1;
    }

    std::vector<uint32_t> f_nf20(nitems, 0);
    std::vector<uint32_t> f_pkt0(nitems, 0);
    uint32_t tot_pkts = 0, tot_chains = 0;
    uint32_t max_pkt_stride = 64;

    for (int i = 0; i < nitems; i++) {
        int ch = in_channels[i];
        if (ch != 1 && ch != 2) {
            snprintf(err, errsz, "item %d: unsupported channels=%d", i, ch);
            return 3;
        }
        int64_t nf = (in_frames_48k[i] + ENC_PRESKIP + ENC_FRAME - 1) / ENC_FRAME;
        if (nf <= 0) nf = 1;
        f_nf20[i] = (uint32_t)nf;
        f_pkt0[i] = tot_pkts;
        tot_pkts += (uint32_t)nf;

        int bps = bitrates_bps[i];
        if (bps > 260000 * ch) bps = 260000 * ch;
        uint32_t avg_total = (uint32_t)((bps * 20 + 4000) / 8000);
        if (avg_total < 3) avg_total = 3;
        uint32_t pmax = (vbr > 0) ? (avg_total * 2 + 64) : (avg_total + 8);
        if (pmax > ENC_MAX_PKT) pmax = ENC_MAX_PKT;
        if (pmax > max_pkt_stride) max_pkt_stride = pmax;
    }

    unsigned eff_stride = stride;
    if (seg_frames <= 0) {
        /* 16 warps/SM (512 active threads/SM): stride=32 fits 16*n_sms chains/wave; stride=16 fits 32*n_sms */
        uint64_t w32 = (uint64_t)n_sms * 16ull;
        uint64_t nc20 = 0;
        for (int i = 0; i < nitems; i++) nc20 += (f_nf20[i] + 19u) / 20u;
        unsigned target_st = (eff_stride > 0) ? eff_stride : ((nc20 <= w32) ? 32u : 16u);
        unsigned slots_per_sm = (target_st <= 512u) ? (512u / target_st) : 1u;
        uint64_t wave_cap = (uint64_t)n_sms * (uint64_t)slots_per_sm;
        if (wave_cap > max_batch) wave_cap = max_batch;
        seg_frames = 50;
        for (int sf_try = 16; sf_try <= 50; sf_try++) {
            uint64_t nc = 0;
            for (int i = 0; i < nitems; i++)
                nc += (f_nf20[i] + (uint32_t)sf_try - 1u) / (uint32_t)sf_try;
            if (nc <= wave_cap) { seg_frames = sf_try; break; }
        }
    }
    for (int i = 0; i < nitems; i++) {
        tot_chains += (f_nf20[i] + (uint32_t)seg_frames - 1u) / (uint32_t)seg_frames;
    }
    if (eff_stride == 0) {
        uint32_t bn_e = tot_chains < max_batch ? tot_chains : max_batch;
        eff_stride = (bn_e <= (uint32_t)n_sms * 16u) ? 32u : 16u;
    }
    stride = eff_stride;

    uint32_t bn_max = tot_chains < max_batch ? tot_chains : max_batch;

    bool use_gpu_ogg_mux = (tot_chains <= bn_max);
    uint32_t tot_apages = 0;
    size_t max_ogg_bound_sum = 0;
    for (int i = 0; i < nitems; i++) {
        size_t bound = 256 + (size_t)f_nf20[i] * (max_pkt_stride + 8);
        if (out_caps[i] < bound) {
            snprintf(err, errsz, "item %d out_cap %zu < bound %zu", i, out_caps[i], bound);
            return 3;
        }
        max_ogg_bound_sum += bound;
        tot_apages += (f_nf20[i] + GPU_OGG_PKTS_PER_PAGE - 1u) / GPU_OGG_PKTS_PER_PAGE;
    }

    size_t sz_chains     = ealign16((size_t)tot_chains * sizeof(cu_enc_chain));
    size_t sz_res        = ealign16((size_t)tot_chains * sizeof(cu_enc_res));
    size_t sz_ogg_items  = use_gpu_ogg_mux ? ealign16((size_t)nitems * sizeof(cu_ogg_item_desc)) : 0;
    size_t sz_item_sizes = use_gpu_ogg_mux ? ealign16((size_t)nitems * sizeof(size_t)) : 0;
    size_t sz_item_off   = use_gpu_ogg_mux ? ealign16((size_t)(nitems + 1) * sizeof(uint64_t)) : 0;
    size_t sz_ogg_stage  = use_gpu_ogg_mux ? ealign16(max_ogg_bound_sum) : 0;
    size_t sz_pkts       = use_gpu_ogg_mux ? 0 : ealign16((size_t)tot_pkts * max_pkt_stride);
    size_t sz_lens       = use_gpu_ogg_mux ? 0 : ealign16((size_t)tot_pkts * sizeof(uint16_t));
    int rc = 0;
    if ((rc = ehost_grow(EW, sz_chains + sz_res + sz_ogg_items + sz_item_sizes + sz_item_off + sz_ogg_stage + sz_pkts + sz_lens, err, errsz)) != 0)
        return rc;

    uint8_t *hp = EW->h_stage;
    cu_enc_chain     *h_chains     = (cu_enc_chain *)hp;     hp += sz_chains;
    cu_enc_res       *h_res        = (cu_enc_res *)hp;       hp += sz_res;
    cu_ogg_item_desc *h_ogg_items  = (cu_ogg_item_desc *)hp; hp += sz_ogg_items;
    size_t           *h_item_sizes = (size_t *)hp;           hp += sz_item_sizes;
    uint64_t         *h_item_off   = (uint64_t *)hp;         hp += sz_item_off;
    uint8_t          *h_ogg_stage  = (uint8_t *)hp;          hp += sz_ogg_stage;
    uint8_t          *h_pkts       = (uint8_t *)hp;          hp += sz_pkts;
    uint16_t         *h_lens       = (uint16_t *)hp;

    std::vector<uint32_t> chain_global_pkt0(tot_chains, 0);
    {
        uint32_t ci = 0, apg_cur = 0;
        for (int i = 0; i < nitems; i++) {
            int ch = in_channels[i];
            uint32_t nf = f_nf20[i];
            if (use_gpu_ogg_mux) {
                uint32_t nap = (nf + GPU_OGG_PKTS_PER_PAGE - 1u) / GPU_OGG_PKTS_PER_PAGE;
                h_ogg_items[i].orig_frames = in_frames_48k[i];
                h_ogg_items[i].pkt0        = f_pkt0[i];
                h_ogg_items[i].n_pkts      = nf;
                h_ogg_items[i].apage0      = apg_cur;
                h_ogg_items[i].n_apages    = nap;
                h_ogg_items[i].serial      = 0x43554F50u + (uint32_t)i;
                h_ogg_items[i].channels    = (uint8_t)ch;
                apg_cur += nap;
            }
            int bps = bitrates_bps[i];
            if (bps > 260000 * ch) bps = 260000 * ch;
            uint32_t avg_total = (uint32_t)((bps * 20 + 4000) / 8000);
            if (avg_total < 3) avg_total = 3;
            uint32_t pay = (vbr > 0) ? (max_pkt_stride - 1) : (avg_total - 1);
            if (pay < 2) pay = 2;
            if (pay > 1275) pay = 1275;
            if (pay > max_pkt_stride - 1) pay = max_pkt_stride - 1;

            for (uint32_t f0 = 0; f0 < nf; f0 += (uint32_t)seg_frames, ci++) {
                uint32_t fn = (nf - f0 < (uint32_t)seg_frames) ? (nf - f0) : (uint32_t)seg_frames;
                uint32_t pre = (f0 >= (uint32_t)preroll_frames) ? (uint32_t)preroll_frames : f0;
                chain_global_pkt0[ci] = f_pkt0[i] + f0;
                h_chains[ci].src_planar     = in_devs[i];
                h_chains[ci].orig_frames    = in_frames_48k[i];
                h_chains[ci].start_f        = f0;
                h_chains[ci].emit_nf        = fn;
                h_chains[ci].preroll_nf     = pre;
                h_chains[ci].chunk_pkt_idx0 = 0;
                h_chains[ci].payload_bytes  = (uint16_t)pay;
                h_chains[ci].channels       = (uint8_t)ch;
                h_chains[ci].complexity     = (uint8_t)complexity;
                h_chains[ci].dc_reject_on   = (uint8_t)(dc_reject_on ? 1 : 0);
                h_chains[ci].vbr            = vbr;
                h_chains[ci].bitrate_bps    = bps;
            }
        }
    }

    /* Compute chunk-local packet & executed-frame indices per bn_max launch to bound VRAM */
    uint32_t max_chunk_pkts = 1;
    uint32_t max_chunk_exec = 1;
    for (uint32_t i0 = 0; i0 < tot_chains; i0 += bn_max) {
        uint32_t bn = (tot_chains - i0 < bn_max) ? (tot_chains - i0) : bn_max;
        uint32_t c_pkts = 0, c_exec = 0;
        for (uint32_t k = 0; k < bn; k++) {
            h_chains[i0 + k].chunk_pkt_idx0  = c_pkts;
            h_chains[i0 + k].chunk_exec_idx0 = c_exec;
            c_pkts += h_chains[i0 + k].emit_nf;
            c_exec += h_chains[i0 + k].preroll_nf + h_chains[i0 + k].emit_nf;
        }
        if (c_pkts > max_chunk_pkts) max_chunk_pkts = c_pkts;
        if (c_exec > max_chunk_exec) max_chunk_exec = c_exec;
    }

    unsigned n_launch_max = ((bn_max * stride + ENC_BLOCK - 1) / ENC_BLOCK) * ENC_BLOCK;
    unsigned n_slots = n_launch_max / stride + 1;

    if ((rc = egrow(EW, (void **)&EW->d_chains, &EW->cap_chains, (size_t)tot_chains * sizeof(cu_enc_chain), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_slots,  &EW->cap_slots,  (size_t)n_slots * sizeof(CuopusEncScratchSlot), err, errsz)) != 0) return rc;
    if (complexity >= 5) {
        if ((rc = egrow(EW, (void **)&EW->d_analysis, &EW->cap_analysis, (size_t)max_chunk_pkts * sizeof(AnalysisInfo), err, errsz)) != 0) return rc;
        if ((rc = egrow(EW, (void **)&EW->d_pitch,    &EW->cap_pitch,    (size_t)max_chunk_exec * sizeof(CuopusPitchPrecomp), err, errsz)) != 0) return rc;
    }
    if ((rc = egrow(EW, (void **)&EW->d_pkts, &EW->cap_pkts, (size_t)max_chunk_pkts * max_pkt_stride, err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_lens, &EW->cap_lens, (size_t)max_chunk_pkts * sizeof(uint16_t), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_res,  &EW->cap_res,  (size_t)tot_chains * sizeof(cu_enc_res), err, errsz)) != 0) return rc;

    if (use_gpu_ogg_mux) {
        if ((rc = egrow(EW, (void **)&EW->d_ogg_items,     &EW->cap_ogg_items,     (size_t)nitems * sizeof(cu_ogg_item_desc), err, errsz)) != 0) return rc;
        if ((rc = egrow(EW, (void **)&EW->d_apage_len,     &EW->cap_apage_len,     (size_t)tot_apages * sizeof(uint32_t), err, errsz)) != 0) return rc;
        if ((rc = egrow(EW, (void **)&EW->d_apage_rel_off, &EW->cap_apage_rel_off, (size_t)tot_apages * sizeof(uint64_t), err, errsz)) != 0) return rc;
        if ((rc = egrow(EW, (void **)&EW->d_item_sizes,    &EW->cap_item_sizes,    (size_t)nitems * sizeof(size_t), err, errsz)) != 0) return rc;
        if ((rc = egrow(EW, (void **)&EW->d_item_off,      &EW->cap_item_off,      (size_t)(nitems + 1) * sizeof(uint64_t), err, errsz)) != 0) return rc;
        if ((rc = egrow(EW, (void **)&EW->d_ogg_out,       &EW->cap_ogg_out,       max_ogg_bound_sum, err, errsz)) != 0) return rc;
        cudaMemcpyAsync(EW->d_ogg_items, h_ogg_items, (size_t)nitems * sizeof(cu_ogg_item_desc), cudaMemcpyHostToDevice, st);
    }

    cudaMemcpyAsync(EW->d_chains, h_chains, (size_t)tot_chains * sizeof(cu_enc_chain), cudaMemcpyHostToDevice, st);

    for (uint32_t i0 = 0; i0 < tot_chains; i0 += bn_max) {
        uint32_t bn = (tot_chains - i0 < bn_max) ? (tot_chains - i0) : bn_max;
        uint32_t gp0 = chain_global_pkt0[i0];
        const cu_enc_chain &last_c = h_chains[i0 + bn - 1];
        uint32_t c_pkts = last_c.chunk_pkt_idx0 + last_c.emit_nf;
        uint32_t c_exec = last_c.chunk_exec_idx0 + last_c.preroll_nf + last_c.emit_nf;
        unsigned nl = ((bn * stride + ENC_BLOCK - 1) / ENC_BLOCK) * ENC_BLOCK;
        const AnalysisInfo *ana_ptr = NULL;
        const CuopusPitchPrecomp *pf_ptr = NULL;
        if (complexity >= 5 && c_exec > 0) {
            AnalysisInfo *ana_out = (c_pkts > 0) ? EW->d_analysis : NULL;
            CuopusPitchPrecomp *pf_out = (!dc_reject_on) ? EW->d_pitch : NULL;
            cuopus_enc_prepass_fused_kernel<<<c_exec, 128, 0, st>>>(
                EW->d_chains, (int)i0, (int)bn, c_exec, ana_out, pf_out);
            ana_ptr = ana_out;
            pf_ptr  = pf_out;
        }
        cuopus_scratch_celt_enc_kernel<<<nl / ENC_BLOCK, ENC_BLOCK, 0, st>>>(
            EW->d_chains, (int)i0, (int)bn, EW->d_slots, stride, ana_ptr, pf_ptr,
            EW->d_pkts, max_pkt_stride, EW->d_lens, EW->d_res);
        if (!use_gpu_ogg_mux) {
            cudaMemcpyAsync(h_pkts + (size_t)gp0 * max_pkt_stride, EW->d_pkts,
                            (size_t)c_pkts * max_pkt_stride, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_lens + gp0, EW->d_lens,
                            (size_t)c_pkts * sizeof(uint16_t), cudaMemcpyDeviceToHost, st);
        }
    }

    if (use_gpu_ogg_mux) {
        cuopus_ogg_page_len_kernel<<<(tot_apages + 127u) / 128u, 128, 0, st>>>(
            EW->d_ogg_items, nitems, tot_apages, EW->d_lens, EW->d_apage_len);
        cuopus_ogg_scan_fused_kernel<<<1, 256, 0, st>>>(
            EW->d_ogg_items, nitems, EW->d_apage_len, EW->d_apage_rel_off,
            EW->d_item_sizes, EW->d_item_off);
        cuopus_ogg_mux_kernel<<<tot_apages, 32, 0, st>>>(
            EW->d_ogg_items, nitems, tot_apages, EW->d_pkts, max_pkt_stride, EW->d_lens,
            EW->d_item_off, EW->d_apage_rel_off, EW->d_ogg_out);

        cudaMemcpyAsync(h_res, EW->d_res, (size_t)tot_chains * sizeof(cu_enc_res), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_item_sizes, EW->d_item_sizes, (size_t)nitems * sizeof(size_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_item_off, EW->d_item_off, (size_t)(nitems + 1) * sizeof(uint64_t), cudaMemcpyDeviceToHost, st);
        if ((rc = esync_stream(st, err, errsz)) != 0) return rc;

        for (uint32_t k = 0; k < tot_chains; k++) {
            if (h_res[k].ovf || h_res[k].err_code != 0) {
                snprintf(err, errsz, "enc chain %u err=%d ovf=%d", k, h_res[k].err_code, h_res[k].ovf);
                return 1;
            }
        }
        size_t tot_ogg_bytes = (size_t)h_item_off[nitems];
        if (tot_ogg_bytes > 0) {
            cudaMemcpyAsync(h_ogg_stage, EW->d_ogg_out, tot_ogg_bytes, cudaMemcpyDeviceToHost, st);
            if ((rc = esync_stream(st, err, errsz)) != 0) return rc;
        }
        for (int i = 0; i < nitems; i++) {
            size_t sz = h_item_sizes[i];
            out_sizes[i] = sz;
            memcpy(out_oggs[i], h_ogg_stage + (size_t)h_item_off[i], sz);
        }
        return 0;
    }

    cudaMemcpyAsync(h_res, EW->d_res, (size_t)tot_chains * sizeof(cu_enc_res), cudaMemcpyDeviceToHost, st);
    if ((rc = esync_stream(st, err, errsz)) != 0) return rc;

    for (uint32_t k = 0; k < tot_chains; k++) {
        if (h_res[k].ovf || h_res[k].err_code != 0) {
            snprintf(err, errsz, "enc chain %u err=%d ovf=%d", k, h_res[k].err_code, h_res[k].ovf);
            return 1;
        }
    }

    auto mux_worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; i++) {
            uint32_t p0 = f_pkt0[i], nf = f_nf20[i];
            out_sizes[i] = mux_ogg_opus_strided(
                h_pkts + (size_t)p0 * max_pkt_stride, max_pkt_stride, h_lens + p0, nf,
                in_channels[i], in_frames_48k[i], 0x43554F50u + (uint32_t)i, out_oggs[i]);
        }
    };

    unsigned hw = std::thread::hardware_concurrency();
    int n_threads = (nitems >= 12) ? (int)(hw > 0 ? (hw < 8 ? hw : 8) : 4) : 1;
    if (n_threads > nitems) n_threads = nitems;
    if (n_threads <= 1) {
        mux_worker(0, nitems);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        int base = 0;
        for (int t = 0; t < n_threads; t++) {
            int cnt = (nitems - base) / (n_threads - t);
            pool.emplace_back(mux_worker, base, base + cnt);
            base += cnt;
        }
        for (auto &th : pool) th.join();
    }
    return 0;
}

EXPORT int cuopus_enc_warmup(char *err, size_t errsz)
{
    int dev = get_enc_dev(err, errsz);
    if (dev < 0) return 2;
    cuopus_scratch_celt_enc_kernel<<<1, ENC_BLOCK>>>(NULL, 0, 0, NULL, 16u, NULL, NULL, NULL, 0, NULL, NULL);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { snprintf(err, errsz, "enc warmup: %s", cudaGetErrorString(e)); return 2; }
    return 0;
}

EXPORT long long cuopus_enc_stack_limit_bytes(void)
{
    size_t lim = 0;
    if (cudaDeviceGetLimit(&lim, cudaLimitStackSize) != cudaSuccess) return -1;
    return (long long)lim;
}

EXPORT long long cuopus_enc_workspace_bytes(void)
{
    long long total = 0;
    for (int d = 0; d < MAX_ENC_CUDA_DEVS; d++) total += EW_devs[d].dev_bytes;
    return total;
}

static void release_one_enc_ws(int d)
{
    EncodeWorkspace *EW = &EW_devs[d];
#define EF(p, c) do { if (EW->p) { cudaFree(EW->p); EW->p = NULL; } EW->c = 0; } while (0)
    EF(d_chains, cap_chains); EF(d_slots, cap_slots); EF(d_analysis, cap_analysis); EF(d_pitch, cap_pitch);
    EF(d_pkts, cap_pkts); EF(d_lens, cap_lens); EF(d_res, cap_res);
    EF(d_ogg_items, cap_ogg_items); EF(d_apage_len, cap_apage_len); EF(d_apage_rel_off, cap_apage_rel_off);
    EF(d_item_sizes, cap_item_sizes); EF(d_item_off, cap_item_off); EF(d_ogg_out, cap_ogg_out);
#undef EF
    if (EW->h_stage) {
        if (EW->stage_pinned) cudaFreeHost(EW->h_stage); else free(EW->h_stage);
        EW->h_stage = NULL; EW->cap_stage = 0; EW->stage_pinned = 0;
    }
    EW->dev_bytes = 0;
}

EXPORT void cuopus_enc_release(void)
{
    int orig_dev = 0;
    int has_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
    for (int d = 0; d < MAX_ENC_CUDA_DEVS; d++) {
        if (EW_devs[d].dev_bytes > 0 || EW_devs[d].h_stage) {
            cudaSetDevice(d);
            release_one_enc_ws(d);
        }
    }
    if (has_orig) cudaSetDevice(orig_dev);
}

#else
/* ======================== HOST IN-PROCESS FLOAT CELT ENCODER ======================== */
EXPORT int cpu_celt_encode_f32_to_ogg(
    const float *pcm_interleaved,
    int64_t frames_48k,
    int channels,
    int bitrate_bps,
    int complexity,
    int vbr,
    int dc_reject_on,
    uint8_t *out_ogg,
    size_t out_cap,
    size_t *out_size,
    char *err, size_t errsz)
{
    init_ogg_crc();
    int64_t nf = (frames_48k + ENC_PRESKIP + ENC_FRAME - 1) / ENC_FRAME;
    if (nf <= 0) nf = 1;
    int bps = bitrate_bps;
    if (bps > 260000 * channels) bps = 260000 * channels;
    uint32_t avg_total = (uint32_t)((bps * 20 + 4000) / 8000);
    if (avg_total < 3) avg_total = 3;
    uint32_t stride_b = (vbr > 0) ? (avg_total * 2 + 64) : (avg_total + 8);
    if (stride_b > ENC_MAX_PKT) stride_b = ENC_MAX_PKT;
    uint32_t pay = (vbr > 0) ? (stride_b - 1) : (avg_total - 1);
    if (pay < 2) pay = 2;
    if (pay > 1275) pay = 1275;

    if (out_cap < 256 + (size_t)nf * (stride_b + 8)) {
        snprintf(err, errsz, "out_cap too small");
        return 3;
    }

    cu_celt_enc_state *st_box = (cu_celt_enc_state *)malloc(sizeof(cu_celt_enc_state));
    uint8_t *pkts = (uint8_t *)malloc((size_t)nf * stride_b);
    uint16_t *lens = (uint16_t *)malloc((size_t)nf * 2);
    if (!st_box || !pkts || !lens) {
        free(st_box); free(pkts); free(lens);
        snprintf(err, errsz, "host OOM");
        return 1;
    }
    float *fr = st_box->fr_buf;

    CELTEncoder *st = (CELTEncoder *)st_box->u.blob;
    celt_encoder_init(st, 48000, channels, 0);
    st->signalling = 0;
    st->complexity = complexity;
    st->lsb_depth  = 24;
    st->vbr        = (vbr > 0) ? 1 : 0;
    st->constrained_vbr = (vbr == 1) ? 1 : 0;
    st->bitrate    = (vbr > 0) ? bps : OPUS_BITRATE_MAX;

    const float coef = (6.3f * 3.0f) / 48000.0f;
    const float coef2 = 1.0f - coef;
    float m0 = 0.0f, m1 = 0.0f;

    uint8_t toc = (channels == 2) ? 0xFCu : 0xF8u;
    for (int64_t f = 0; f < nf; f++) {
        int64_t s0 = f * ENC_FRAME;
        memset(fr, 0, sizeof(float) * ENC_FRAME * channels);
        int64_t avail = frames_48k - s0;
        if (avail > ENC_FRAME) avail = ENC_FRAME;
        if (avail > 0) {
            memcpy(fr, pcm_interleaved + s0 * channels, (size_t)(avail * channels) * sizeof(float));
        }
        if (dc_reject_on) {
            if (channels == 2) {
                for (int i = 0; i < ENC_FRAME; i++) {
                    float x0 = fr[2 * i + 0], x1 = fr[2 * i + 1];
                    float y0 = x0 - m0, y1 = x1 - m1;
                    m0 = coef * x0 + VERY_SMALL + coef2 * m0;
                    m1 = coef * x1 + VERY_SMALL + coef2 * m1;
                    fr[2 * i + 0] = y0; fr[2 * i + 1] = y1;
                }
            } else {
                for (int i = 0; i < ENC_FRAME; i++) {
                    float x0 = fr[i];
                    float y0 = x0 - m0;
                    m0 = coef * x0 + VERY_SMALL + coef2 * m0;
                    fr[i] = y0;
                }
            }
        }
        uint8_t *dst = pkts + (size_t)f * stride_b;
        dst[0] = toc;
        int nb = celt_encode_with_ec(st, fr, ENC_FRAME, dst + 1, (int)pay, NULL);
        if (nb < 0) {
            snprintf(err, errsz, "celt_encode err %d", nb);
            free(st_box); free(pkts); free(lens);
            return 1;
        }
        lens[f] = (uint16_t)(1 + nb);
    }

    *out_size = mux_ogg_opus_strided(pkts, stride_b, lens, (uint32_t)nf, channels, frames_48k, 0x43554F99u, out_ogg);
    free(st_box); free(pkts); free(lens);
    return 0;
}

EXPORT int cpu_opus_encode_s16_to_ogg(
    const int16_t *pcm_interleaved,
    int64_t frames_48k,
    int channels,
    int bitrate_bps,
    int complexity,
    int vbr,
    uint8_t *out_ogg,
    size_t out_cap,
    size_t *out_size,
    char *err, size_t errsz)
{
    float *fbuf = (float *)malloc((size_t)(frames_48k > 0 ? frames_48k : 1) * (size_t)channels * sizeof(float));
    if (!fbuf) { snprintf(err, errsz, "host OOM"); return 2; }
    int64_t tot = frames_48k * channels;
    for (int64_t i = 0; i < tot; i++) fbuf[i] = (float)pcm_interleaved[i] * (1.0f / 32768.0f);
    int rc = cpu_celt_encode_f32_to_ogg(fbuf, frames_48k, channels, bitrate_bps, complexity, vbr, 0, out_ogg, out_cap, out_size, err, errsz);
    free(fbuf);
    return rc;
}
#endif
