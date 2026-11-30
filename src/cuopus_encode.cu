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
#define ENC_ARENA_BYTES   (96u * 1024u)
#define ENC_BLOCK         64
#define ENC_DEF_MAX_BATCH 2048

__device__ char     *cuopus_arena_base;
__device__ size_t    cuopus_arena_per_thread;
__device__ char    **cuopus_arena_tops;
__device__ int      *cuopus_arena_ovf;
__device__ size_t    cuopus_arena_stride;

struct cu_enc_chain {
    const float *src_planar;      /* VRAM pointer to planar float32 (C, orig_frames) */
    int64_t      orig_frames;     /* unpadded 48kHz frame count */
    uint32_t     start_f;         /* first emitted 20ms frame index */
    uint32_t     emit_nf;         /* number of emitted 20ms frames */
    uint32_t     preroll_nf;      /* warm-up frames before start_f */
    uint32_t     chunk_pkt_idx0;  /* chunk-local packet index in EW->d_pkts / EW->d_lens */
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

__device__ static __forceinline__ void load_frame_f32_interleaved(
    const float *__restrict__ src_planar,
    int64_t orig_frames,
    int channels,
    uint32_t frame_idx,
    uint8_t dc_reject_on,
    float *__restrict__ hp_m0,
    float *__restrict__ hp_m1,
    float *__restrict__ dst_interleaved)
{
    const float coef = (6.3f * 3.0f) / 48000.0f;
    const float coef2 = 1.0f - coef;
    const int64_t base_t = (int64_t)frame_idx * ENC_FRAME;

    if (channels == 2) {
        const float *ch0 = src_planar;
        const float *ch1 = src_planar + orig_frames;
        float m0 = *hp_m0;
        float m1 = *hp_m1;
        for (int i = 0; i < ENC_FRAME; i++) {
            int64_t t = base_t + i;
            float x0 = 0.0f, x1 = 0.0f;
            if (t < orig_frames) {
                x0 = ch0[t];
                x1 = ch1[t];
                if (!isfinite(x0)) x0 = 0.0f;
                if (!isfinite(x1)) x1 = 0.0f;
            }
            if (dc_reject_on) {
                float y0 = x0 - m0;
                float y1 = x1 - m1;
                m0 = coef * x0 + VERY_SMALL + coef2 * m0;
                m1 = coef * x1 + VERY_SMALL + coef2 * m1;
                x0 = y0;
                x1 = y1;
            }
            dst_interleaved[2 * i + 0] = x0;
            dst_interleaved[2 * i + 1] = x1;
        }
        *hp_m0 = m0;
        *hp_m1 = m1;
    } else {
        const float *ch0 = src_planar;
        float m0 = *hp_m0;
        for (int i = 0; i < ENC_FRAME; i++) {
            int64_t t = base_t + i;
            float x0 = 0.0f;
            if (t < orig_frames) {
                x0 = ch0[t];
                if (!isfinite(x0)) x0 = 0.0f;
            }
            if (dc_reject_on) {
                float y0 = x0 - m0;
                m0 = coef * x0 + VERY_SMALL + coef2 * m0;
                x0 = y0;
            }
            dst_interleaved[i] = x0;
        }
        *hp_m0 = m0;
    }
}

__global__ void cuopus_celt_encode_float_kernel(
    const cu_enc_chain *__restrict__ chains,
    int chain0, int n_batch,
    cu_celt_enc_state *states,
    uint8_t *__restrict__ d_pkt_buf,
    uint32_t max_pkt_stride,
    uint16_t *__restrict__ d_pkt_lens,
    cu_enc_res *__restrict__ d_res)
{
    if (!chains) return;  /* warmup no-op */
    size_t gt = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gt % cuopus_arena_stride != 0) return;
    int t = (int)(gt / cuopus_arena_stride);
    if (t >= n_batch) return;

    cuopus_stack_reset();
    int ci = chain0 + t;
    cu_enc_chain chn = chains[ci];
    CELTEncoder *st = (CELTEncoder *)states[t].u.blob;
    float *fr_buf = states[t].fr_buf;

    int rc = celt_encoder_init(st, 48000, (int)chn.channels, 0);
    if (rc != OPUS_OK) {
        d_res[ci].err_code = rc;
        d_res[ci].ovf = 0;
        return;
    }
    int max_celt_bps = 260000 * (int)chn.channels;
    int target_bps = (chn.bitrate_bps < max_celt_bps) ? chn.bitrate_bps : max_celt_bps;

    st->signalling = 0;
    st->complexity = (int)chn.complexity;
    st->lsb_depth  = 24;
    st->vbr        = (chn.vbr > 0) ? 1 : 0;
    st->constrained_vbr = (chn.vbr == 1) ? 1 : 0;
    st->bitrate    = (chn.vbr > 0) ? target_bps : OPUS_BITRATE_MAX;

    uint8_t toc = (chn.channels == 2) ? 0xFCu : 0xF8u;
    uint8_t *preroll_scratch = d_pkt_buf + (size_t)chn.chunk_pkt_idx0 * max_pkt_stride;
    float hp_m0 = 0.0f, hp_m1 = 0.0f;

    /* 1. Preroll warm-up frames */
    uint32_t f_begin = chn.start_f - chn.preroll_nf;
    for (uint32_t f = f_begin; f < chn.start_f; f++) {
        load_frame_f32_interleaved(
            chn.src_planar, chn.orig_frames, (int)chn.channels, f,
            chn.dc_reject_on, &hp_m0, &hp_m1, fr_buf);
        int nb = celt_encode_with_ec(st, fr_buf, ENC_FRAME, preroll_scratch + 1, (int)chn.payload_bytes, NULL);
        if (nb < 0) { d_res[ci].err_code = nb; d_res[ci].ovf = cuopus_arena_ovf[cuopus_tid()]; return; }
    }

    /* 2. Emit actual frames into bounded chunk packet buffer */
    for (uint32_t k = 0; k < chn.emit_nf; k++) {
        uint32_t f = chn.start_f + k;
        load_frame_f32_interleaved(
            chn.src_planar, chn.orig_frames, (int)chn.channels, f,
            chn.dc_reject_on, &hp_m0, &hp_m1, fr_buf);
        uint32_t pkt_idx = chn.chunk_pkt_idx0 + k;
        uint8_t *dst_pkt = d_pkt_buf + (size_t)pkt_idx * max_pkt_stride;
        dst_pkt[0] = toc;
        int nb = celt_encode_with_ec(st, fr_buf, ENC_FRAME, dst_pkt + 1, (int)chn.payload_bytes, NULL);
        if (nb < 0) { d_res[ci].err_code = nb; d_res[ci].ovf = cuopus_arena_ovf[cuopus_tid()]; return; }
        d_pkt_lens[pkt_idx] = (uint16_t)(1 + nb);
    }
    d_res[ci].err_code = 0;
    d_res[ci].ovf = cuopus_arena_ovf[cuopus_tid()];
}

struct EncodeWorkspace {
    cu_enc_chain *d_chains;     size_t cap_chains;
    cu_celt_enc_state *d_st;    size_t cap_st;
    uint8_t *d_pkts;            size_t cap_pkts;
    uint16_t *d_lens;           size_t cap_lens;
    cu_enc_res *d_res;          size_t cap_res;
    char *d_arena;              size_t cap_arena;
    char **d_tops;              size_t cap_tops;
    int *d_ovf;                 size_t cap_ovf;

    /* Pinned host staging buffer */
    uint8_t *h_stage;           size_t cap_stage;   int stage_pinned;
    long long dev_bytes;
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
    if (stride == 0) stride = 16;
    if (max_batch == 0) max_batch = ENC_DEF_MAX_BATCH;
    if (seg_frames <= 0) seg_frames = 50;
    if (preroll_frames < 0) preroll_frames = 6;

    int dev = get_enc_dev(err, errsz);
    if (dev < 0) return 2;
    EncodeWorkspace *EW = &EW_devs[dev];
    cudaStream_t st = (cudaStream_t)cuda_stream;

    init_ogg_crc();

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
        tot_chains += (uint32_t)((nf + seg_frames - 1) / seg_frames);

        int bps = bitrates_bps[i];
        if (bps > 260000 * ch) bps = 260000 * ch;
        uint32_t avg_total = (uint32_t)((bps * 20 + 4000) / 8000);
        if (avg_total < 3) avg_total = 3;
        uint32_t pmax = (vbr > 0) ? (avg_total * 2 + 64) : (avg_total + 8);
        if (pmax > ENC_MAX_PKT) pmax = ENC_MAX_PKT;
        if (pmax > max_pkt_stride) max_pkt_stride = pmax;
    }

    uint32_t bn_max = tot_chains < max_batch ? tot_chains : max_batch;

    size_t sz_chains = ealign16((size_t)tot_chains * sizeof(cu_enc_chain));
    size_t sz_pkts   = ealign16((size_t)tot_pkts * max_pkt_stride);
    size_t sz_lens   = ealign16((size_t)tot_pkts * sizeof(uint16_t));
    size_t sz_res    = ealign16((size_t)tot_chains * sizeof(cu_enc_res));
    int rc = 0;
    if ((rc = ehost_grow(EW, sz_chains + sz_pkts + sz_lens + sz_res, err, errsz)) != 0)
        return rc;

    uint8_t *hp = EW->h_stage;
    cu_enc_chain *h_chains = (cu_enc_chain *)hp; hp += sz_chains;
    uint8_t      *h_pkts   = (uint8_t *)hp;      hp += sz_pkts;
    uint16_t     *h_lens   = (uint16_t *)hp;     hp += sz_lens;
    cu_enc_res   *h_res    = (cu_enc_res *)hp;

    std::vector<uint32_t> chain_global_pkt0(tot_chains, 0);
    {
        uint32_t ci = 0;
        for (int i = 0; i < nitems; i++) {
            int ch = in_channels[i];
            uint32_t nf = f_nf20[i];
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
                h_chains[ci].chunk_pkt_idx0 = 0; /* assigned per bn_max chunk below */
                h_chains[ci].payload_bytes  = (uint16_t)pay;
                h_chains[ci].channels       = (uint8_t)ch;
                h_chains[ci].complexity     = (uint8_t)complexity;
                h_chains[ci].dc_reject_on   = (uint8_t)(dc_reject_on ? 1 : 0);
                h_chains[ci].vbr            = vbr;
                h_chains[ci].bitrate_bps    = bps;
            }
        }
    }

    /* Compute chunk-local packet indices & max packets per bn_max launch to bound VRAM */
    uint32_t max_chunk_pkts = 1;
    for (uint32_t i0 = 0; i0 < tot_chains; i0 += bn_max) {
        uint32_t bn = (tot_chains - i0 < bn_max) ? (tot_chains - i0) : bn_max;
        uint32_t c_pkts = 0;
        for (uint32_t k = 0; k < bn; k++) {
            h_chains[i0 + k].chunk_pkt_idx0 = c_pkts;
            c_pkts += h_chains[i0 + k].emit_nf;
        }
        if (c_pkts > max_chunk_pkts) max_chunk_pkts = c_pkts;
    }

    unsigned n_launch_max = ((bn_max * stride + ENC_BLOCK - 1) / ENC_BLOCK) * ENC_BLOCK;
    unsigned n_slots = n_launch_max / stride + 1;

    if ((rc = egrow(EW, (void **)&EW->d_chains, &EW->cap_chains, (size_t)tot_chains * sizeof(cu_enc_chain), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_st,     &EW->cap_st,     (size_t)bn_max * sizeof(cu_celt_enc_state), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_pkts,   &EW->cap_pkts,   (size_t)max_chunk_pkts * max_pkt_stride, err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_lens,   &EW->cap_lens,   (size_t)max_chunk_pkts * sizeof(uint16_t), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_res,    &EW->cap_res,    (size_t)tot_chains * sizeof(cu_enc_res), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_arena,  &EW->cap_arena,  (size_t)n_slots * ENC_ARENA_BYTES, err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_tops,   &EW->cap_tops,   (size_t)n_slots * sizeof(char *), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_ovf,    &EW->cap_ovf,    (size_t)n_slots * sizeof(int), err, errsz)) != 0) return rc;

    size_t apt = ENC_ARENA_BYTES, str_sz = (size_t)stride;
    cudaMemcpyToSymbolAsync(cuopus_arena_stride, &str_sz, sizeof(str_sz), 0, cudaMemcpyHostToDevice, st);
    cudaMemcpyToSymbolAsync(cuopus_arena_base, &EW->d_arena, sizeof(EW->d_arena), 0, cudaMemcpyHostToDevice, st);
    cudaMemcpyToSymbolAsync(cuopus_arena_per_thread, &apt, sizeof(apt), 0, cudaMemcpyHostToDevice, st);
    cudaMemcpyToSymbolAsync(cuopus_arena_tops, &EW->d_tops, sizeof(EW->d_tops), 0, cudaMemcpyHostToDevice, st);
    cudaMemcpyToSymbolAsync(cuopus_arena_ovf, &EW->d_ovf, sizeof(EW->d_ovf), 0, cudaMemcpyHostToDevice, st);

    cudaMemcpyAsync(EW->d_chains, h_chains, (size_t)tot_chains * sizeof(cu_enc_chain), cudaMemcpyHostToDevice, st);

    for (uint32_t i0 = 0; i0 < tot_chains; i0 += bn_max) {
        uint32_t bn = (tot_chains - i0 < bn_max) ? (tot_chains - i0) : bn_max;
        uint32_t gp0 = chain_global_pkt0[i0];
        uint32_t c_pkts = h_chains[i0 + bn - 1].chunk_pkt_idx0 + h_chains[i0 + bn - 1].emit_nf;
        unsigned nl = ((bn * stride + ENC_BLOCK - 1) / ENC_BLOCK) * ENC_BLOCK;
        cuopus_celt_encode_float_kernel<<<nl / ENC_BLOCK, ENC_BLOCK, 0, st>>>(
            EW->d_chains, (int)i0, (int)bn, EW->d_st,
            EW->d_pkts, max_pkt_stride, EW->d_lens, EW->d_res);
        cudaMemcpyAsync(h_pkts + (size_t)gp0 * max_pkt_stride, EW->d_pkts,
                        (size_t)c_pkts * max_pkt_stride, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_lens + gp0, EW->d_lens,
                        (size_t)c_pkts * sizeof(uint16_t), cudaMemcpyDeviceToHost, st);
    }

    cudaMemcpyAsync(h_res, EW->d_res, (size_t)tot_chains * sizeof(cu_enc_res), cudaMemcpyDeviceToHost, st);
    if ((rc = esync_stream(st, err, errsz)) != 0) return rc;

    for (uint32_t k = 0; k < tot_chains; k++) {
        if (h_res[k].ovf || h_res[k].err_code != 0) {
            snprintf(err, errsz, "enc chain %u err=%d ovf=%d", k, h_res[k].err_code, h_res[k].ovf);
            return 1;
        }
    }

    for (int i = 0; i < nitems; i++) {
        size_t bound = 256 + (size_t)f_nf20[i] * (max_pkt_stride + 8);
        if (out_caps[i] < bound) {
            snprintf(err, errsz, "item %d out_cap %zu < bound %zu", i, out_caps[i], bound);
            return 3;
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
    EncodeWorkspace *EW = &EW_devs[dev];
    int rc = 0;
    if ((rc = egrow(EW, (void **)&EW->d_arena, &EW->cap_arena, 4ull * ENC_ARENA_BYTES, err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_tops,  &EW->cap_tops,  4ull * sizeof(char *), err, errsz)) != 0) return rc;
    if ((rc = egrow(EW, (void **)&EW->d_ovf,   &EW->cap_ovf,   4ull * sizeof(int), err, errsz)) != 0) return rc;
    size_t apt = ENC_ARENA_BYTES, str_sz = 16;
    cudaMemcpyToSymbol(cuopus_arena_stride, &str_sz, sizeof(str_sz));
    cudaMemcpyToSymbol(cuopus_arena_base, &EW->d_arena, sizeof(EW->d_arena));
    cudaMemcpyToSymbol(cuopus_arena_per_thread, &apt, sizeof(apt));
    cudaMemcpyToSymbol(cuopus_arena_tops, &EW->d_tops, sizeof(EW->d_tops));
    cudaMemcpyToSymbol(cuopus_arena_ovf, &EW->d_ovf, sizeof(EW->d_ovf));
    cuopus_celt_encode_float_kernel<<<1, ENC_BLOCK>>>(NULL, 0, 0, NULL, NULL, 0, NULL, NULL);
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
    EF(d_chains, cap_chains); EF(d_st, cap_st);
    EF(d_pkts, cap_pkts); EF(d_lens, cap_lens); EF(d_res, cap_res);
    EF(d_arena, cap_arena); EF(d_tops, cap_tops); EF(d_ovf, cap_ovf);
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
