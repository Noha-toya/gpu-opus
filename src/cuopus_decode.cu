/* cuopus_decode.cu — Floating-point (!FIXED_POINT) CUDA OGG-Opus batch & slice decoder.
 *
 * Key architecture features:
 *   - Official libopus 1.5.2 floating-point decode path (opus_decode_float, !FIXED_POINT)
 *   - Single-pass zero-copy OGG demux + C++11 multi-threaded header/chain planning
 *   - Pinned host staging memory (cudaHostAlloc) for full-bandwidth H2D/D2H DMA
 *   - Multi-GPU safe per-device workspaces (up to 16 CUDA devices in one process)
 *   - Strictly bounded workspace VRAM across ALL output sample rates (48k, 44.1k, 24k, 16k)
 *   - Single-launch batched Kaiser FIR resamplers (44.1 kHz, 24 kHz, 16 kHz)
 *   - Tolerates Vorbis/WMA-transcoded OGG granule_position offsets & isolates per-item errors
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <thread>
#include <vector>
#include <atomic>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
static const void *win_memmem(const void *haystack, size_t hlen, const void *needle, size_t nlen)
{
    if (nlen == 0) return haystack;
    if (hlen < nlen) return NULL;
    const unsigned char *h = (const unsigned char *)haystack;
    const unsigned char *n = (const unsigned char *)needle;
    size_t limit = hlen - nlen;
    for (size_t i = 0; i <= limit; i++) {
        if (h[i] == n[0] && memcmp(h + i, n, nlen) == 0)
            return h + i;
    }
    return NULL;
}
#define memmem win_memmem
#else
#define EXPORT extern "C"
#endif

#include "cuopus_stack.h"
#include "cuopus_device.h"
#include "cuopus_silk_float.cuh"
#include "cuopus_celt_float.cuh"
#include "cuopus_opus_float.cuh"
#include "cuopus_demux.h"

#define MAX_CUDA_DEVS    16
#define ARENA_BYTES      (128u * 1024u)
#define BLOCK_DEC        64
#define MAX_PKT_SAMPLES  5760
#define DEF_MAX_BATCH    2048
#define DEF_PREROLL_MS   500.0
#define DEF_STRIDE       16

/* 48k -> 16k (1/3) 49-tap Kaiser filter */
#define RS16_TAPS        49
#define RS16_PAD         24
#define RS16_BETA        8.6

/* 48k -> 24k (1/2) 49-tap Kaiser filter */
#define RS24_TAPS        49
#define RS24_PAD         24
#define RS24_BETA        10.0
#define RS24_ROLLOFF     0.945

/* 48k -> 44.1k (147/160) polyphase Kaiser filter */
#define RS44_UP          147
#define RS44_DOWN        160
#define RS44_HALF        19
#define RS44_TAPS        (2 * RS44_HALF)
#define RS44_NZERO       16.0
#define RS44_ROLLOFF     0.945
#define RS44_BETA        14.769656459379492

enum {
    MODE_S16_48K  = 0,
    MODE_F32_48K  = 1,
    MODE_F32_44K1 = 2,
    MODE_F32_16K  = 3,
    MODE_F32_24K  = 4
};

__device__ char     *cuopus_arena_base;
__device__ size_t    cuopus_arena_per_thread;
__device__ char    **cuopus_arena_tops;
__device__ int      *cuopus_arena_ovf;
__device__ size_t    cuopus_arena_stride;

__constant__ float cuopus_rs16_taps[RS16_TAPS];
__constant__ float cuopus_rs24_taps[RS24_TAPS];
__constant__ float cuopus_rs44_taps[RS44_UP][RS44_TAPS];

struct cu_chain_res {
    int stop_reason;
    int ovf;
    unsigned frames;
};

struct cu_rs_job {
    uint64_t src_elem_off;
    float   *out_ptr;
    int64_t  in_frames;
    int64_t  out_frames;
    uint64_t elem_start;
    uint64_t elem_end;
    int      ch;
    int      pad;
};

/* Floating-point multi-channel (1ch or 2ch per chain) decode kernel */
__global__ void cuopus_tts_decode_kernel(
    const unsigned char *__restrict__ data,
    const unsigned *__restrict__ off,
    const unsigned *__restrict__ len,
    const unsigned *__restrict__ first,
    const unsigned *__restrict__ npkts,
    const uint8_t *__restrict__ chans,
    const int16_t *__restrict__ gains,
    int soft_clip,
    int chain0, int n_batch,
    cu_opus_decoder *states,
    float *pcm,
    const unsigned long long *__restrict__ pcm_elem_off,
    cu_chain_res *res)
{
    size_t gt = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gt % cuopus_arena_stride != 0) return;
    int t = (int)(gt / cuopus_arena_stride);
    if (t >= n_batch) return;

    cuopus_stack_reset();
    int c = chain0 + t;
    int ch = (int)chans[c];
    int gain = (int)gains[c];
    cu_opus_decoder *st = &states[t];
    int init_rc = cu_opus_decoder_init(st, 48000, ch, gain);
    if (init_rc != OPUS_OK) {
        res[c].stop_reason = init_rc;
        res[c].frames = 0;
        res[c].ovf = 0;
        return;
    }

    float *out = pcm + pcm_elem_off[t];
    unsigned frames = 0;
    int stop = 0, n = (int)npkts[c];
    for (int k = 0; k < n; k++) {
        unsigned p = first[c] + (unsigned)k;
        int ret = cu_opus_decode_float(
            st,
            data + off[p],
            (int)len[p],
            out + (size_t)frames * (size_t)ch,
            MAX_PKT_SAMPLES,
            soft_clip);
        if (ret < 0) { stop = ret; break; }
        frames += (unsigned)ret;
    }
    res[c].stop_reason = stop;
    res[c].frames = frames;
    res[c].ovf = cuopus_arena_ovf[cuopus_tid()];
}

/* Trim preroll/preskip and compact interleaved float32 samples per chain into chunk d_cat */
__global__ void cuopus_tts_compact_kernel(
    const float *__restrict__ pcm,
    const unsigned long long *__restrict__ pcm_elem_off,
    const unsigned *__restrict__ trim_frames,
    const unsigned *__restrict__ keep_frames,
    const uint8_t *__restrict__ chans,
    const unsigned long long *__restrict__ dst_elem_off,
    float *__restrict__ dst,
    int chain0, int n_batch)
{
    int t = blockIdx.x;
    if (t >= n_batch) return;
    int c = chain0 + t;
    unsigned ch = (unsigned)chans[c];
    const float *src = pcm + pcm_elem_off[t] + (size_t)trim_frames[c] * ch;
    float *d = dst + dst_elem_off[c];
    size_t elems = (size_t)keep_frames[c] * ch;
    for (size_t i = threadIdx.x; i < elems; i += blockDim.x) {
        d[i] = src[i];
    }
}

/* Zero-d_cat direct emitter for 48 kHz modes (MODE_S16_48K & MODE_F32_48K) */
__global__ void cuopus_tts_emit_direct_48k_kernel(
    const float *__restrict__ pcm,
    const unsigned long long *__restrict__ pcm_elem_off,
    const unsigned *__restrict__ trim_frames,
    const unsigned *__restrict__ keep_frames,
    const uint8_t *__restrict__ chans,
    void *const *__restrict__ chain_out_ptr,
    const unsigned long long *__restrict__ chain_item_frames,
    const unsigned long long *__restrict__ chain_f0,
    int mode,
    int chain0, int n_batch)
{
    int t = blockIdx.x;
    if (t >= n_batch) return;
    int c = chain0 + t;
    unsigned ch = (unsigned)chans[c];
    unsigned keep = keep_frames[c];
    const float *src = pcm + pcm_elem_off[t] + (size_t)trim_frames[c] * ch;
    unsigned long long f0 = chain_f0[c];

    if (mode == MODE_S16_48K) {
        int16_t *dst = (int16_t *)chain_out_ptr[c] + (size_t)(f0 * ch);
        size_t elems = (size_t)keep * ch;
        for (size_t i = threadIdx.x; i < elems; i += blockDim.x) {
            dst[i] = FLOAT2INT16(src[i]);
        }
    } else {
        float *dst = (float *)chain_out_ptr[c];
        unsigned long long tot_f = chain_item_frames[c];
        size_t elems = (size_t)keep * ch;
        for (size_t i = threadIdx.x; i < elems; i += blockDim.x) {
            size_t k = i / ch;
            unsigned ci = (unsigned)(i % ch);
            dst[(size_t)ci * (size_t)tot_f + (size_t)f0 + k] = src[i];
        }
    }
}

/* Single-launch batched planar resampler across all items in a chunk (44.1 kHz, 24 kHz, 16 kHz) */
__global__ void cuopus_tts_resample_batch_planar_kernel(
    const float *__restrict__ d_cat,
    const cu_rs_job *__restrict__ jobs,
    int n_jobs,
    uint64_t total_elems,
    int mode)
{
    uint64_t gidx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx >= total_elems) return;

    int lo = 0, hi = n_jobs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (gidx >= jobs[mid].elem_end) lo = mid + 1;
        else hi = mid;
    }
    const cu_rs_job jb = jobs[lo];
    uint64_t local = gidx - jb.elem_start;
    int64_t out_frames = jb.out_frames;
    int64_t in_frames = jb.in_frames;
    int ch = jb.ch;
    int c = (int)(local / (uint64_t)out_frames);
    int64_t m = (int64_t)(local % (uint64_t)out_frames);
    const float *src = d_cat + jb.src_elem_off;

    float acc = 0.0f;
    if (mode == MODE_F32_44K1) {
        int64_t num = m * RS44_DOWN;
        int64_t q = num / RS44_UP;
        int r = (int)(num % RS44_UP);
        int64_t base_in = q - RS44_HALF + 1;
#pragma unroll
        for (int j = 0; j < RS44_TAPS; j++) {
            int64_t t = base_in + j;
            float v = (t >= 0 && t < in_frames) ? src[t * ch + c] : 0.0f;
            acc = fmaf(cuopus_rs44_taps[r][j], v, acc);
        }
    } else if (mode == MODE_F32_24K) {
        int64_t center = 2 * m;
#pragma unroll
        for (int j = 0; j < RS24_TAPS; j++) {
            int64_t t = center - RS24_PAD + j;
            float v = (t >= 0 && t < in_frames) ? src[t * ch + c] : 0.0f;
            acc = fmaf(cuopus_rs24_taps[j], v, acc);
        }
    } else {
        int64_t center = 3 * m;
#pragma unroll
        for (int j = 0; j < RS16_TAPS; j++) {
            int64_t t = center - RS16_PAD + j;
            float v = (t >= 0 && t < in_frames) ? src[t * ch + c] : 0.0f;
            acc = fmaf(cuopus_rs16_taps[j], v, acc);
        }
    }
    jb.out_ptr[local] = acc;
}

static double bessel_i0(double x)
{
    double s = 1.0, t = 1.0, x2 = x * x / 4.0;
    for (int k = 1; k < 64; k++) {
        t *= x2 / ((double)k * k);
        s += t;
        if (t < 1e-18 * s) break;
    }
    return s;
}

static void make_kaiser_lowpass_taps(float *out, int ntaps, double cutoff, double beta)
{
    double h[64], sum = 0.0;
    double i0b = bessel_i0(beta);
    for (int i = 0; i < ntaps; i++) {
        double n = i - (ntaps - 1) / 2.0;
        double v = (n == 0.0) ? cutoff : sin(M_PI * cutoff * n) / (M_PI * n);
        double r = 2.0 * i / (ntaps - 1) - 1.0;
        double w = bessel_i0(beta * sqrt(fmax(0.0, 1.0 - r * r))) / i0b;
        h[i] = v * w;
        sum += h[i];
    }
    for (int i = 0; i < ntaps; i++) out[i] = (float)(h[i] / sum);
}

static void make_rs44_taps(float out[RS44_UP][RS44_TAPS])
{
    const double scale = ((double)RS44_UP / (double)RS44_DOWN) * RS44_ROLLOFF;
    const double i0b = bessel_i0(RS44_BETA);
    for (int r = 0; r < RS44_UP; r++) {
        double frac = (double)r / (double)RS44_UP;
        double row[RS44_TAPS];
        double sum = 0.0;
        for (int j = 0; j < RS44_TAPS; j++) {
            double delta_in = (double)(j - RS44_HALF + 1) - frac;
            double z = delta_in * scale;
            double val = 0.0;
            if (fabs(z) < RS44_NZERO) {
                double sinc = (fabs(z) < 1e-12) ? 1.0 : sin(M_PI * z) / (M_PI * z);
                double u = z / RS44_NZERO;
                double win = bessel_i0(RS44_BETA * sqrt(fmax(0.0, 1.0 - u * u))) / i0b;
                val = sinc * win * scale;
            }
            row[j] = val;
            sum += val;
        }
        double inv = (sum != 0.0) ? (1.0 / sum) : 1.0;
        for (int j = 0; j < RS44_TAPS; j++) {
            out[r][j] = (float)(row[j] * inv);
        }
    }
}

/* Uses d->sample_off + d->toc_total directly without allocating a duplicate cumulative table. */
static int build_chains_slice(
    const cu_demux_t *d,
    int64_t slice_start_48k,
    int64_t slice_len_48k,
    double seg_s,
    double preroll_ms,
    cu_chains2_t *c,
    uint32_t *out_pkt_lo,
    uint32_t *out_pkt_hi,
    char *err, size_t errsz)
{
    memset(c, 0, sizeof(*c));
    int64_t total_play = d->pcm_samples_48k;
    if (total_play <= 0) { snprintf(err, errsz, "no playable samples"); return 0; }
    if (slice_start_48k < 0) slice_start_48k = 0;
    if (slice_start_48k >= total_play) {
        *out_pkt_lo = 0; *out_pkt_hi = 0;
        return 1;
    }
    int64_t slice_end = (slice_len_48k < 0) ? total_play : (slice_start_48k + slice_len_48k);
    if (slice_end > total_play) slice_end = total_play;
    int64_t req_play = slice_end - slice_start_48k;
    if (req_play <= 0) {
        *out_pkt_lo = 0; *out_pkt_hi = 0;
        return 1;
    }

    int64_t step = (seg_s >= 1e7) ? req_play : (int64_t)(seg_s * 48000.0);
    if (step <= 0) step = 48000;
    int64_t preroll = (int64_t)(preroll_ms * 48.0);
    int64_t preskip = d->preskip;
    uint32_t n_pk = d->blob.n_packets;
    if (n_pk == 0) { snprintf(err, errsz, "0 audio packets"); return 0; }

    uint32_t cap = (uint32_t)((req_play + step - 1) / step) + 2;
    c->first = (uint32_t *)malloc(4ull * cap);
    c->npkts = (uint32_t *)malloc(4ull * cap);
    c->trim  = (uint32_t *)malloc(4ull * cap);
    c->keep  = (uint32_t *)malloc(4ull * cap);
    if (!c->first || !c->npkts || !c->trim || !c->keep) {
        cu_chains2_free(c);
        snprintf(err, errsz, "host OOM chains");
        return 0;
    }

    const int64_t *so = d->sample_off;
    const int64_t toc_tot = d->toc_total;
    uint32_t nc = 0;
    uint32_t pkt_min = n_pk, pkt_max = 0;
    for (int64_t p0 = slice_start_48k; p0 < slice_end; p0 += step) {
        int64_t p1 = (p0 + step < slice_end) ? (p0 + step) : slice_end;
        int64_t toc_start = p0 + preskip;
        int64_t toc_end   = p1 + preskip;
        int64_t start_target = (p0 == 0 && preroll <= preskip) ? 0 : (toc_start - preroll);
        if (start_target < 0) start_target = 0;

        int64_t lo = 0, hi = n_pk;
        while (lo < hi) {
            int64_t mid = (lo + hi) / 2;
            if (so[mid] <= start_target) lo = mid + 1; else hi = mid;
        }
        int64_t first = lo - 1;
        if (first < 0) first = 0;
        int64_t first_end = ((uint32_t)(first + 1) < n_pk) ? so[first + 1] : toc_tot;
        if (first_end <= start_target && (uint32_t)(first + 1) < n_pk) first++;

        lo = 0; hi = n_pk;
        while (lo < hi) {
            int64_t mid = (lo + hi) / 2;
            if (so[mid] < toc_end) lo = mid + 1; else hi = mid;
        }
        int64_t last = lo - 1;
        if (last < first) last = first;

        int64_t last_end = ((uint32_t)(last + 1) < n_pk) ? so[last + 1] : toc_tot;
        int64_t trim = toc_start - so[first];
        int64_t keep = p1 - p0;
        int64_t capn = last_end - so[first];
        if (trim < 0 || capn < trim + keep) {
            cu_chains2_free(c);
            snprintf(err, errsz, "slice chain bounds invalid (trim=%lld keep=%lld cap=%lld)",
                     (long long)trim, (long long)keep, (long long)capn);
            return 0;
        }
        c->first[nc] = (uint32_t)first;
        c->npkts[nc] = (uint32_t)(last - first + 1);
        c->trim[nc]  = (uint32_t)trim;
        c->keep[nc]  = (uint32_t)keep;
        if ((uint32_t)first < pkt_min) pkt_min = (uint32_t)first;
        if ((uint32_t)(last + 1) > pkt_max) pkt_max = (uint32_t)(last + 1);
        nc++;
    }
    c->n_chains = nc;
    *out_pkt_lo = (nc > 0) ? pkt_min : 0;
    *out_pkt_hi = (nc > 0) ? pkt_max : 0;
    return 1;
}

static int64_t mode_out_frames(int64_t frames48, int mode)
{
    if (frames48 <= 0) return 0;
    if (mode == MODE_S16_48K || mode == MODE_F32_48K) return frames48;
    if (mode == MODE_F32_44K1) return (frames48 * RS44_UP + (RS44_DOWN - 1)) / RS44_DOWN;
    if (mode == MODE_F32_24K)  return (frames48 + 1) / 2;
    if (mode == MODE_F32_16K)  return (frames48 + 2) / 3;
    return 0;
}

struct DecodeWorkspace {
    unsigned char *d_data;            size_t cap_data;
    unsigned *d_off;                  size_t cap_off;
    unsigned *d_len;                  size_t cap_len;
    unsigned *d_first;                size_t cap_first;
    unsigned *d_npkts;                size_t cap_npkts;
    unsigned *d_trim;                 size_t cap_trim;
    unsigned *d_keep;                 size_t cap_keep;
    uint8_t  *d_chans;                size_t cap_chans;
    int16_t  *d_gains;                size_t cap_gains;
    unsigned long long *d_pcm_off;    size_t cap_pcm_off;
    unsigned long long *d_dst_off;    size_t cap_dst_off;
    void **d_out_ptr;                 size_t cap_out_ptr;
    unsigned long long *d_item_frm;   size_t cap_item_frm;
    unsigned long long *d_chain_f0;   size_t cap_chain_f0;
    cu_opus_decoder *d_states;        size_t cap_states;
    float *d_pcm;                     size_t cap_pcm;
    float *d_cat;                     size_t cap_cat;
    cu_rs_job *d_rs_jobs;             size_t cap_rs_jobs;
    cu_chain_res *d_res;              size_t cap_res;
    char *d_arena;                    size_t cap_arena;
    char **d_tops;                    size_t cap_tops;
    int *d_ovf;                       size_t cap_ovf;

    /* Pinned host staging buffers */
    uint8_t *h_stage;                 size_t cap_stage;    int stage_pinned;
    cu_chain_res *h_res;              size_t hcap_res;     int res_pinned;

    long long dev_bytes;
    int taps_ready;
};

static DecodeWorkspace W_devs[MAX_CUDA_DEVS] = {{0}};

static int get_cur_dev(char *err, size_t errsz)
{
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess || dev < 0 || dev >= MAX_CUDA_DEVS) {
        snprintf(err, errsz, "invalid CUDA device %d (%s)", dev, cudaGetErrorString(e));
        return -1;
    }
    return dev;
}

static int gpu_grow(DecodeWorkspace *W, void **p, size_t *cap, size_t need, char *err, size_t errsz)
{
    if (need == 0) need = 16;
    if (need <= *cap) return 0;
    if (*p) { cudaFree(*p); W->dev_bytes -= (long long)*cap; *p = NULL; *cap = 0; }
    cudaError_t e = cudaMalloc(p, need);
    if (e != cudaSuccess) {
        snprintf(err, errsz, "cudaMalloc(%zu): %s", need, cudaGetErrorString(e));
        return 2;
    }
    *cap = need;
    W->dev_bytes += (long long)need;
    return 0;
}

static int host_grow_pinned(void **p, size_t *cap, int *is_pinned, size_t need, char *err, size_t errsz)
{
    if (need == 0) need = 64;
    if (need <= *cap) return 0;
    if (*p) {
        if (*is_pinned) cudaFreeHost(*p);
        else free(*p);
        *p = NULL; *cap = 0; *is_pinned = 0;
    }
    if (cudaHostAlloc(p, need, cudaHostAllocDefault) == cudaSuccess) {
        *cap = need;
        *is_pinned = 1;
        return 0;
    }
    cudaGetLastError(); /* clear non-fatal pinned alloc failure and fall back to malloc */
    *p = malloc(need);
    if (!*p) {
        snprintf(err, errsz, "host OOM (%zu)", need);
        return 1;
    }
    *cap = need;
    *is_pinned = 0;
    return 0;
}

static int ensure_taps(DecodeWorkspace *W, cudaStream_t st, char *err, size_t errsz)
{
    if (W->taps_ready) return 0;
    float t16[RS16_TAPS];
    float t24[RS24_TAPS];
    static float t44[RS44_UP][RS44_TAPS];
    make_kaiser_lowpass_taps(t16, RS16_TAPS, 1.0 / 3.0, RS16_BETA);
    make_kaiser_lowpass_taps(t24, RS24_TAPS, 0.5 * RS24_ROLLOFF, RS24_BETA);
    make_rs44_taps(t44);
    cudaError_t e;
    e = cudaMemcpyToSymbolAsync(cuopus_rs16_taps, t16, sizeof(t16), 0, cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { snprintf(err, errsz, "taps16: %s", cudaGetErrorString(e)); return 2; }
    e = cudaMemcpyToSymbolAsync(cuopus_rs24_taps, t24, sizeof(t24), 0, cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { snprintf(err, errsz, "taps24: %s", cudaGetErrorString(e)); return 2; }
    e = cudaMemcpyToSymbolAsync(cuopus_rs44_taps, t44, sizeof(t44), 0, cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { snprintf(err, errsz, "taps44: %s", cudaGetErrorString(e)); return 2; }
    W->taps_ready = 1;
    return 0;
}

static int sync_stream_blocking(cudaStream_t st, char *err, size_t errsz)
{
    cudaEvent_t ev = NULL;
    cudaError_t e = cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming);
    if (e != cudaSuccess) {
        e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) { snprintf(err, errsz, "sync: %s", cudaGetErrorString(e)); return 2; }
        return 0;
    }
    e = cudaEventRecord(ev, st);
    if (e == cudaSuccess) e = cudaEventSynchronize(ev);
    cudaEventDestroy(ev);
    if (e != cudaSuccess) { snprintf(err, errsz, "event sync: %s", cudaGetErrorString(e)); return 2; }
    return 0;
}

/* ======================== Single-Pass Decode Plan ======================== */

struct cu_decode_plan_t {
    int nitems;
    int mode;
    int ignore_item_errors;
    cu_demux_t  *dd;
    uint8_t     *dd_owned;
    uint8_t     *item_ok;
    int         *item_rc;
    cu_chains2_t *cc;
    uint32_t    *pkt_lo;
    uint32_t    *pkt_hi;
    int64_t     *item_keep48;
    int64_t     *item_outf;
};

EXPORT void cuopus_tts_plan_destroy(void *plan_ptr)
{
    if (!plan_ptr) return;
    cu_decode_plan_t *P = (cu_decode_plan_t *)plan_ptr;
    for (int f = 0; f < P->nitems; f++) {
        if (P->cc) cu_chains2_free(&P->cc[f]);
        if (P->dd && P->dd_owned && P->dd_owned[f]) cu_demux_free(&P->dd[f]);
    }
    free(P->dd); free(P->dd_owned); free(P->item_ok); free(P->item_rc);
    free(P->cc); free(P->pkt_lo); free(P->pkt_hi);
    free(P->item_keep48); free(P->item_outf);
    free(P);
}

EXPORT void *cuopus_tts_plan_create(
    const uint8_t *const *oggs,
    const size_t *lens,
    const int64_t *starts_48k,
    const int64_t *req_lens_48k,
    int nitems,
    int mode,
    double seg_s,
    double preroll_ms,
    int strict_granule,
    int ignore_item_errors,
    int64_t *out_frames,
    int *out_channels,
    int *out_granule_ok,
    int *out_item_rc,
    char *errbuf, size_t errcap)
{
    char scratch[16];
    char *err = errbuf ? errbuf : scratch;
    size_t errsz = (errbuf && errcap) ? errcap : sizeof(scratch);
    err[0] = 0;

    if (nitems <= 0) return NULL;
    if (seg_s <= 0.0) seg_s = 1.0;
    if (preroll_ms < 0.0) preroll_ms = DEF_PREROLL_MS;

    cu_decode_plan_t *P = (cu_decode_plan_t *)calloc(1, sizeof(cu_decode_plan_t));
    if (!P) { snprintf(err, errsz, "host OOM plan"); return NULL; }
    P->nitems = nitems;
    P->mode = mode;
    P->ignore_item_errors = ignore_item_errors;
    P->dd          = (cu_demux_t *)calloc((size_t)nitems, sizeof(cu_demux_t));
    P->dd_owned    = (uint8_t *)calloc((size_t)nitems, 1);
    P->item_ok     = (uint8_t *)calloc((size_t)nitems, 1);
    P->item_rc     = (int *)calloc((size_t)nitems, sizeof(int));
    P->cc          = (cu_chains2_t *)calloc((size_t)nitems, sizeof(cu_chains2_t));
    P->pkt_lo      = (uint32_t *)calloc((size_t)nitems, sizeof(uint32_t));
    P->pkt_hi      = (uint32_t *)calloc((size_t)nitems, sizeof(uint32_t));
    P->item_keep48 = (int64_t *)calloc((size_t)nitems, sizeof(int64_t));
    P->item_outf   = (int64_t *)calloc((size_t)nitems, sizeof(int64_t));
    if (!P->dd || !P->dd_owned || !P->item_ok || !P->item_rc || !P->cc
        || !P->pkt_lo || !P->pkt_hi || !P->item_keep48 || !P->item_outf) {
        snprintf(err, errsz, "host OOM plan arrays");
        cuopus_tts_plan_destroy(P);
        return NULL;
    }

    /* Deduplicate identical buffer pointers (e.g., multiple slices from the same long recording) */
    std::vector<int> canon_of(nitems, -1);
    std::vector<int> unique_indices;
    unique_indices.reserve(nitems);
    for (int f = 0; f < nitems; f++) {
        if (!oggs[f] || !lens[f]) continue;
        int found = -1;
        for (int j = f - 1; j >= 0; j--) {
            if (oggs[j] == oggs[f] && lens[j] == lens[f] && canon_of[j] >= 0) {
                found = canon_of[j];
                break;
            }
        }
        if (found >= 0) {
            canon_of[f] = found;
        } else {
            canon_of[f] = f;
            unique_indices.push_back(f);
        }
    }

    /* Parallel zero-copy OGG demux across unique items */
    int n_uniq = (int)unique_indices.size();
    std::vector<int> dmx_ok(nitems, 0);
    std::vector<char> dmx_errs((size_t)nitems * 256, 0);

    auto demux_worker = [&](int u0, int u1) {
        for (int u = u0; u < u1; u++) {
            int f = unique_indices[u];
            char *ierr = &dmx_errs[(size_t)f * 256];
            if (cu_demux_view(oggs[f], (uint64_t)lens[f], &P->dd[f], ierr, 256)) {
                P->dd_owned[f] = 1;
                dmx_ok[f] = 1;
            }
        }
    };

    unsigned hw = std::thread::hardware_concurrency();
    int n_threads = (n_uniq >= 12) ? (int)(hw > 0 ? (hw < 8 ? hw : 8) : 4) : 1;
    if (n_threads > n_uniq) n_threads = n_uniq;
    if (n_threads <= 1) {
        demux_worker(0, n_uniq);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        int base = 0;
        for (int t = 0; t < n_threads; t++) {
            int cnt = (n_uniq - base) / (n_threads - t);
            pool.emplace_back(demux_worker, base, base + cnt);
            base += cnt;
        }
        for (auto &th : pool) th.join();
    }

    /* Build slice chains & validate all items */
    int first_err_rc = 0;
    for (int f = 0; f < nitems; f++) {
        if (out_item_rc) out_item_rc[f] = 0;
        if (out_frames) out_frames[f] = 0;
        if (out_channels) out_channels[f] = 0;
        if (out_granule_ok) out_granule_ok[f] = 0;

        if (!oggs[f] || !lens[f]) {
            P->item_rc[f] = 3;
            if (out_item_rc) out_item_rc[f] = 3;
            if (!first_err_rc) { first_err_rc = 3; snprintf(err, errsz, "item %d: empty input", f); }
            if (!ignore_item_errors) { cuopus_tts_plan_destroy(P); return NULL; }
            continue;
        }

        int src = canon_of[f];
        if (!dmx_ok[src]) {
            P->item_rc[f] = 1;
            if (out_item_rc) out_item_rc[f] = 1;
            if (!first_err_rc) { first_err_rc = 1; snprintf(err, errsz, "item %d: %s", f, &dmx_errs[(size_t)src * 256]); }
            if (!ignore_item_errors) { cuopus_tts_plan_destroy(P); return NULL; }
            continue;
        }
        if (src != f) {
            P->dd[f] = P->dd[src];
            P->dd_owned[f] = 0;
        }

        const cu_demux_t *d = &P->dd[f];
        if (d->channels != 1 && d->channels != 2) {
            P->item_rc[f] = 1;
            if (out_item_rc) out_item_rc[f] = 1;
            if (!first_err_rc) { first_err_rc = 1; snprintf(err, errsz, "item %d: unsupported channels=%d (only 1 or 2)", f, d->channels); }
            if (!ignore_item_errors) { cuopus_tts_plan_destroy(P); return NULL; }
            continue;
        }
        int g_ok = (d->granule_match == d->granule_checked) ? 1 : 0;
        if (strict_granule && !g_ok) {
            P->item_rc[f] = 4;
            if (out_item_rc) out_item_rc[f] = 4;
            if (!first_err_rc) { first_err_rc = 1; snprintf(err, errsz, "item %d: granule mismatch (%u/%u)", f, d->granule_match, d->granule_checked); }
            if (!ignore_item_errors) { cuopus_tts_plan_destroy(P); return NULL; }
            continue;
        }
        if (d->pcm_samples_48k <= 0 || d->blob.n_packets == 0) {
            P->item_rc[f] = 1;
            if (out_item_rc) out_item_rc[f] = 1;
            if (!first_err_rc) { first_err_rc = 1; snprintf(err, errsz, "item %d: no playable samples (%lld)", f, (long long)d->pcm_samples_48k); }
            if (!ignore_item_errors) { cuopus_tts_plan_destroy(P); return NULL; }
            continue;
        }

        int64_t s0 = starts_48k ? starts_48k[f] : 0;
        int64_t rl = req_lens_48k ? req_lens_48k[f] : -1;
        char cerr[256] = {0};
        if (!build_chains_slice(d, s0, rl, seg_s, preroll_ms, &P->cc[f], &P->pkt_lo[f], &P->pkt_hi[f], cerr, sizeof(cerr))) {
            P->item_rc[f] = 1;
            if (out_item_rc) out_item_rc[f] = 1;
            if (!first_err_rc) { first_err_rc = 1; snprintf(err, errsz, "item %d: %s", f, cerr); }
            if (!ignore_item_errors) { cuopus_tts_plan_destroy(P); return NULL; }
            continue;
        }

        int64_t ksum = 0;
        for (uint32_t i = 0; i < P->cc[f].n_chains; i++) ksum += P->cc[f].keep[i];
        P->item_keep48[f] = ksum;
        P->item_outf[f]   = mode_out_frames(ksum, mode);
        P->item_ok[f]     = 1;

        if (out_frames) out_frames[f] = P->item_outf[f];
        if (out_channels) out_channels[f] = d->channels;
        if (out_granule_ok) out_granule_ok[f] = g_ok;
    }

    return P;
}

static size_t align16(size_t x) { return (x + 15u) & ~(size_t)15u; }

/* Execute a chunk of items [f_begin .. f_end) on the active CUDA device */
static int execute_item_chunk(
    cu_decode_plan_t *P,
    int f_begin, int f_end,
    void *const *out_devs,
    const size_t *out_cap_elems,
    int64_t *out_frames,
    int *out_item_rc,
    unsigned stride,
    unsigned max_batch,
    DecodeWorkspace *W,
    cudaStream_t st,
    char *err, size_t errsz)
{
    int mode = P->mode;
    int ignore_item_errors = P->ignore_item_errors;
    int soft_clip = (mode == MODE_S16_48K) ? 1 : 0;
    int direct_48k = (mode == MODE_S16_48K || mode == MODE_F32_48K);

    uint64_t tot_bytes = 0, tot_pkts = 0, cat_elems = 0;
    uint32_t nch_all = 0;
    int n_valid_items = 0;

    std::vector<uint64_t> item_cat_off(f_end - f_begin, 0);
    std::vector<uint8_t>  chunk_ok(f_end - f_begin, 0);

    for (int f = f_begin; f < f_end; f++) {
        int li = f - f_begin;
        if (!P->item_ok[f]) continue;
        size_t need_elems = (size_t)P->item_outf[f] * (size_t)P->dd[f].channels;
        if (need_elems > out_cap_elems[f]) {
            snprintf(err, errsz, "item %d: out_cap %zu < required %zu elems", f, out_cap_elems[f], need_elems);
            if (ignore_item_errors) { if (out_item_rc) out_item_rc[f] = 3; continue; }
            return 3;
        }
        if (need_elems > 0 && !out_devs[f]) {
            snprintf(err, errsz, "item %d: out_dev is NULL", f);
            if (ignore_item_errors) { if (out_item_rc) out_item_rc[f] = 3; continue; }
            return 3;
        }
        chunk_ok[li] = 1;
        item_cat_off[li] = cat_elems;
        cat_elems += (uint64_t)P->item_keep48[f] * (uint64_t)P->dd[f].channels;
        if (P->pkt_hi[f] > P->pkt_lo[f]) {
            uint32_t p0 = P->pkt_lo[f], p1 = P->pkt_hi[f] - 1;
            uint64_t b0 = P->dd[f].blob.off[p0];
            uint64_t b1 = (uint64_t)P->dd[f].blob.off[p1] + P->dd[f].blob.len[p1];
            tot_bytes += (b1 - b0);
            tot_pkts  += (P->pkt_hi[f] - P->pkt_lo[f]);
        }
        nch_all += P->cc[f].n_chains;
        if (P->item_outf[f] > 0) n_valid_items++;
    }

    if (nch_all == 0) return 0;

    uint32_t bn_max = nch_all < max_batch ? nch_all : max_batch;

    /* Pack host staging buffer (pinned when available) */
    size_t sz_data     = align16((size_t)(tot_bytes ? tot_bytes : 16));
    size_t sz_off      = align16(4ull * (size_t)(tot_pkts ? tot_pkts : 1));
    size_t sz_len      = align16(4ull * (size_t)(tot_pkts ? tot_pkts : 1));
    size_t sz_first    = align16(4ull * nch_all);
    size_t sz_npkts    = align16(4ull * nch_all);
    size_t sz_trim     = align16(4ull * nch_all);
    size_t sz_keep     = align16(4ull * nch_all);
    size_t sz_chans    = align16(nch_all);
    size_t sz_gains    = align16(2ull * nch_all);
    size_t sz_out_ptr  = align16(sizeof(void *) * (size_t)nch_all);
    size_t sz_item_frm = align16(8ull * nch_all);
    size_t sz_chain_f0 = align16(8ull * nch_all);
    size_t sz_dst_off  = align16(8ull * nch_all);
    size_t sz_pcm_off  = align16(8ull * bn_max);
    size_t sz_rs_jobs  = align16(sizeof(cu_rs_job) * (size_t)(n_valid_items ? n_valid_items : 1));

    size_t stage_need = sz_data + sz_off + sz_len + sz_first + sz_npkts + sz_trim + sz_keep
                      + sz_chans + sz_gains + sz_out_ptr + sz_item_frm + sz_chain_f0
                      + sz_dst_off + sz_pcm_off + sz_rs_jobs;

    int rc = 0;
    if ((rc = host_grow_pinned((void **)&W->h_stage, &W->cap_stage, &W->stage_pinned, stage_need, err, errsz)) != 0)
        return rc;

    uint8_t *cur_p = W->h_stage;
    auto take = [&](size_t nb) -> void * { void *r = cur_p; cur_p += nb; return r; };

    uint8_t *m_data                 = (uint8_t *)take(sz_data);
    uint32_t *m_off                 = (uint32_t *)take(sz_off);
    uint32_t *m_len                 = (uint32_t *)take(sz_len);
    uint32_t *m_first               = (uint32_t *)take(sz_first);
    uint32_t *m_npkts               = (uint32_t *)take(sz_npkts);
    uint32_t *m_trim                = (uint32_t *)take(sz_trim);
    uint32_t *m_keep                = (uint32_t *)take(sz_keep);
    uint8_t *m_chans                = (uint8_t *)take(sz_chans);
    int16_t *m_gains                = (int16_t *)take(sz_gains);
    void **m_out_ptr                = (void **)take(sz_out_ptr);
    unsigned long long *m_item_frm  = (unsigned long long *)take(sz_item_frm);
    unsigned long long *m_chain_f0  = (unsigned long long *)take(sz_chain_f0);
    unsigned long long *m_dst_off   = (unsigned long long *)take(sz_dst_off);
    unsigned long long *h_pcm_off   = (unsigned long long *)take(sz_pcm_off);
    cu_rs_job *h_rs_jobs            = (cu_rs_job *)take(sz_rs_jobs);

    std::vector<int>      m_chain_item(nch_all);
    std::vector<uint64_t> m_cap_frames(nch_all);

    uint64_t d_cur = 0, p_cur = 0, rs_elem_cum = 0;
    uint32_t ci = 0;
    int n_rs = 0;

    for (int f = f_begin; f < f_end; f++) {
        int li = f - f_begin;
        if (!chunk_ok[li] || P->cc[f].n_chains == 0) continue;
        const cu_demux_t *d = &P->dd[f];
        const cu_blob *b = &d->blob;
        uint32_t plo = P->pkt_lo[f], phi = P->pkt_hi[f];
        uint64_t b0 = b->off[plo];
        uint64_t b1 = (uint64_t)b->off[phi - 1] + b->len[phi - 1];
        uint64_t slice_bytes = b1 - b0;
        memcpy(m_data + d_cur, b->data + b0, (size_t)slice_bytes);
        for (uint32_t p = plo; p < phi; p++) {
            m_off[p_cur + (p - plo)] = (uint32_t)(d_cur + (b->off[p] - b0));
            m_len[p_cur + (p - plo)] = b->len[p];
        }
        uint64_t f_dst = item_cat_off[li];
        uint64_t f_frm0 = 0;
        uint8_t ch = (uint8_t)d->channels;
        int16_t gn = (int16_t)d->output_gain;
        const int64_t *so = d->sample_off;
        uint32_t n_pk = b->n_packets;
        int64_t toc_tot = d->toc_total;

        for (uint32_t i = 0; i < P->cc[f].n_chains; i++, ci++) {
            uint32_t fp = P->cc[f].first[i];
            uint32_t lp = fp + P->cc[f].npkts[i];
            int64_t s_end = (lp < n_pk) ? so[lp] : toc_tot;
            uint64_t sf = (uint64_t)(s_end - so[fp]);

            m_first[ci]      = (fp - plo) + (uint32_t)p_cur;
            m_npkts[ci]      = P->cc[f].npkts[i];
            m_trim[ci]       = P->cc[f].trim[i];
            m_keep[ci]       = P->cc[f].keep[i];
            m_chain_item[ci] = f;
            m_chans[ci]      = ch;
            m_gains[ci]      = gn;
            m_cap_frames[ci] = sf;
            m_dst_off[ci]    = f_dst;
            m_out_ptr[ci]    = out_devs[f];
            m_item_frm[ci]   = (unsigned long long)P->item_keep48[f];
            m_chain_f0[ci]   = f_frm0;
            f_dst  += (uint64_t)P->cc[f].keep[i] * ch;
            f_frm0 += (uint64_t)P->cc[f].keep[i];
        }
        if (!direct_48k && P->item_outf[f] > 0) {
            uint64_t oe = (uint64_t)P->item_outf[f] * (uint64_t)ch;
            h_rs_jobs[n_rs].src_elem_off = item_cat_off[li];
            h_rs_jobs[n_rs].out_ptr      = (float *)out_devs[f];
            h_rs_jobs[n_rs].in_frames    = P->item_keep48[f];
            h_rs_jobs[n_rs].out_frames   = P->item_outf[f];
            h_rs_jobs[n_rs].elem_start   = rs_elem_cum;
            h_rs_jobs[n_rs].elem_end     = rs_elem_cum + oe;
            h_rs_jobs[n_rs].ch           = d->channels;
            h_rs_jobs[n_rs].pad          = 0;
            rs_elem_cum += oe;
            n_rs++;
        }
        d_cur += slice_bytes;
        p_cur += (phi - plo);
    }

    uint64_t max_batch_pcm_elems = 0;
    for (uint32_t i0 = 0; i0 < nch_all; i0 += bn_max) {
        uint32_t bn = (nch_all - i0) < bn_max ? (nch_all - i0) : bn_max;
        uint64_t elems = 0;
        for (uint32_t i = 0; i < bn; i++) {
            elems += m_cap_frames[i0 + i] * (uint64_t)m_chans[i0 + i];
        }
        if (elems > max_batch_pcm_elems) max_batch_pcm_elems = elems;
    }

    unsigned n_launch_max = ((bn_max * stride + BLOCK_DEC - 1) / BLOCK_DEC) * BLOCK_DEC;
    unsigned n_slots = n_launch_max / stride + 1;

    if ((rc = gpu_grow(W, (void **)&W->d_data,    &W->cap_data,    tot_bytes, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_off,     &W->cap_off,     4ull * tot_pkts, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_len,     &W->cap_len,     4ull * tot_pkts, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_first,   &W->cap_first,   4ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_npkts,   &W->cap_npkts,   4ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_trim,    &W->cap_trim,    4ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_keep,    &W->cap_keep,    4ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_chans,   &W->cap_chans,   nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_gains,   &W->cap_gains,   2ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_pcm_off, &W->cap_pcm_off, 8ull * bn_max, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_states,  &W->cap_states,  sizeof(cu_opus_decoder) * (size_t)bn_max, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_pcm,     &W->cap_pcm,     sizeof(float) * max_batch_pcm_elems, err, errsz)) != 0) return rc;
    if (direct_48k) {
        if ((rc = gpu_grow(W, (void **)&W->d_out_ptr,  &W->cap_out_ptr,  sizeof(void *) * (size_t)nch_all, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_item_frm, &W->cap_item_frm, 8ull * nch_all, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_chain_f0, &W->cap_chain_f0, 8ull * nch_all, err, errsz)) != 0) return rc;
    } else {
        if ((rc = gpu_grow(W, (void **)&W->d_dst_off,  &W->cap_dst_off,  8ull * nch_all, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_cat,      &W->cap_cat,      sizeof(float) * cat_elems, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_rs_jobs,  &W->cap_rs_jobs,  sizeof(cu_rs_job) * (size_t)(n_rs ? n_rs : 1), err, errsz)) != 0) return rc;
    }
    if ((rc = gpu_grow(W, (void **)&W->d_res,     &W->cap_res,     sizeof(cu_chain_res) * (size_t)nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_arena,   &W->cap_arena,   (size_t)n_slots * ARENA_BYTES, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_tops,    &W->cap_tops,    sizeof(char *) * (size_t)n_slots, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_ovf,     &W->cap_ovf,     sizeof(int) * (size_t)n_slots, err, errsz)) != 0) return rc;

    if ((rc = host_grow_pinned((void **)&W->h_res, &W->hcap_res, &W->res_pinned, sizeof(cu_chain_res) * (size_t)nch_all, err, errsz)) != 0)
        return rc;

    if ((rc = ensure_taps(W, st, err, errsz)) != 0) return rc;

    size_t arena_pt = ARENA_BYTES, stride_sz = (size_t)stride;
#define CCHK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    snprintf(err, errsz, "CUDA line %d: %s", __LINE__, cudaGetErrorString(_e)); \
    return 2; } } while (0)

    CCHK(cudaMemcpyToSymbolAsync(cuopus_arena_stride, &stride_sz, sizeof(stride_sz), 0, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyToSymbolAsync(cuopus_arena_base, &W->d_arena, sizeof(W->d_arena), 0, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyToSymbolAsync(cuopus_arena_per_thread, &arena_pt, sizeof(arena_pt), 0, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyToSymbolAsync(cuopus_arena_tops, &W->d_tops, sizeof(W->d_tops), 0, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyToSymbolAsync(cuopus_arena_ovf, &W->d_ovf, sizeof(W->d_ovf), 0, cudaMemcpyHostToDevice, st));

    if (tot_bytes > 0) CCHK(cudaMemcpyAsync(W->d_data, m_data, tot_bytes, cudaMemcpyHostToDevice, st));
    if (tot_pkts > 0) {
        CCHK(cudaMemcpyAsync(W->d_off, m_off, 4ull * tot_pkts, cudaMemcpyHostToDevice, st));
        CCHK(cudaMemcpyAsync(W->d_len, m_len, 4ull * tot_pkts, cudaMemcpyHostToDevice, st));
    }
    CCHK(cudaMemcpyAsync(W->d_first,   m_first,   4ull * nch_all, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_npkts,   m_npkts,   4ull * nch_all, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_trim,    m_trim,    4ull * nch_all, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_keep,    m_keep,    4ull * nch_all, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_chans,   m_chans,   nch_all,        cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_gains,   m_gains,   2ull * nch_all, cudaMemcpyHostToDevice, st));
    if (direct_48k) {
        CCHK(cudaMemcpyAsync(W->d_out_ptr,  m_out_ptr,  sizeof(void *) * (size_t)nch_all, cudaMemcpyHostToDevice, st));
        CCHK(cudaMemcpyAsync(W->d_item_frm, m_item_frm, 8ull * nch_all, cudaMemcpyHostToDevice, st));
        CCHK(cudaMemcpyAsync(W->d_chain_f0, m_chain_f0, 8ull * nch_all, cudaMemcpyHostToDevice, st));
    } else {
        CCHK(cudaMemcpyAsync(W->d_dst_off,  m_dst_off,  8ull * nch_all, cudaMemcpyHostToDevice, st));
        if (n_rs > 0) {
            CCHK(cudaMemcpyAsync(W->d_rs_jobs, h_rs_jobs, sizeof(cu_rs_job) * (size_t)n_rs, cudaMemcpyHostToDevice, st));
        }
    }

    for (uint32_t i0 = 0; i0 < nch_all; i0 += bn_max) {
        uint32_t bn = (nch_all - i0) < bn_max ? (nch_all - i0) : bn_max;
        uint64_t cur = 0;
        for (uint32_t i = 0; i < bn; i++) {
            h_pcm_off[i] = cur;
            cur += m_cap_frames[i0 + i] * (uint64_t)m_chans[i0 + i];
        }
        CCHK(cudaMemcpyAsync(W->d_pcm_off, h_pcm_off, 8ull * bn, cudaMemcpyHostToDevice, st));

        unsigned n_launch = ((bn * stride + BLOCK_DEC - 1) / BLOCK_DEC) * BLOCK_DEC;
        cuopus_tts_decode_kernel<<<n_launch / BLOCK_DEC, BLOCK_DEC, 0, st>>>(
            W->d_data, W->d_off, W->d_len, W->d_first, W->d_npkts, W->d_chans, W->d_gains,
            soft_clip, (int)i0, (int)bn, W->d_states, W->d_pcm, W->d_pcm_off, W->d_res);
        CCHK(cudaGetLastError());

        if (direct_48k) {
            cuopus_tts_emit_direct_48k_kernel<<<bn, 256, 0, st>>>(
                W->d_pcm, W->d_pcm_off, W->d_trim, W->d_keep, W->d_chans,
                W->d_out_ptr, W->d_item_frm, W->d_chain_f0, mode, (int)i0, (int)bn);
            CCHK(cudaGetLastError());
        } else {
            cuopus_tts_compact_kernel<<<bn, 256, 0, st>>>(
                W->d_pcm, W->d_pcm_off, W->d_trim, W->d_keep, W->d_chans, W->d_dst_off,
                W->d_cat, (int)i0, (int)bn);
            CCHK(cudaGetLastError());
        }

        if (i0 + bn_max < nch_all) {
            if ((rc = sync_stream_blocking(st, err, errsz)) != 0) return rc;
        }
    }

    if (!direct_48k && n_rs > 0 && rs_elem_cum > 0) {
        unsigned grid = (unsigned)((rs_elem_cum + 255) / 256);
        cuopus_tts_resample_batch_planar_kernel<<<grid, 256, 0, st>>>(
            W->d_cat, W->d_rs_jobs, n_rs, rs_elem_cum, mode);
        CCHK(cudaGetLastError());
    }

    CCHK(cudaMemcpyAsync(W->h_res, W->d_res, sizeof(cu_chain_res) * (size_t)nch_all,
                         cudaMemcpyDeviceToHost, st));
    if ((rc = sync_stream_blocking(st, err, errsz)) != 0) return rc;
#undef CCHK

    for (uint32_t k = 0; k < nch_all; k++) {
        int f_idx = m_chain_item[k];
        if (W->h_res[k].ovf) {
            snprintf(err, errsz, "item %d (chain %u): device arena overflow", f_idx, k);
            if (ignore_item_errors) {
                if (out_item_rc && out_item_rc[f_idx] == 0) out_item_rc[f_idx] = 2;
                if (out_frames) out_frames[f_idx] = 0;
                continue;
            }
            return 1;
        }
        if (W->h_res[k].stop_reason != 0) {
            snprintf(err, errsz, "item %d (chain %u): opus decode error %d", f_idx, k, W->h_res[k].stop_reason);
            if (ignore_item_errors) {
                if (out_item_rc && out_item_rc[f_idx] == 0) out_item_rc[f_idx] = W->h_res[k].stop_reason;
                if (out_frames) out_frames[f_idx] = 0;
                continue;
            }
            return 1;
        }
        if (W->h_res[k].frames != m_cap_frames[k]) {
            snprintf(err, errsz, "item %d (chain %u): decoded %u frames != expected %llu",
                     f_idx, k, W->h_res[k].frames, (unsigned long long)m_cap_frames[k]);
            if (ignore_item_errors) {
                if (out_item_rc && out_item_rc[f_idx] == 0) out_item_rc[f_idx] = 5;
                if (out_frames) out_frames[f_idx] = 0;
                continue;
            }
            return 1;
        }
    }
    return 0;
}

EXPORT int cuopus_tts_plan_execute(
    void *plan_ptr,
    void *const *out_devs,
    const size_t *out_cap_elems,
    int64_t *out_frames,
    int *out_channels,
    int *out_item_rc,
    unsigned stride,
    unsigned max_batch,
    void *cuda_stream,
    char *errbuf, size_t errcap)
{
    char scratch[16];
    char *err = errbuf ? errbuf : scratch;
    size_t errsz = (errbuf && errcap) ? errcap : sizeof(scratch);
    err[0] = 0;
    if (!plan_ptr) return 0;

    cu_decode_plan_t *P = (cu_decode_plan_t *)plan_ptr;
    if (stride == 0) stride = DEF_STRIDE;
    if (max_batch == 0) max_batch = DEF_MAX_BATCH;

    int dev = get_cur_dev(err, errsz);
    if (dev < 0) return 2;
    DecodeWorkspace *W = &W_devs[dev];
    cudaStream_t st = (cudaStream_t)cuda_stream;

    for (int f = 0; f < P->nitems; f++) {
        if (out_item_rc) out_item_rc[f] = P->item_rc[f];
        if (out_frames) out_frames[f] = P->item_ok[f] ? P->item_outf[f] : 0;
        if (out_channels) out_channels[f] = P->item_ok[f] ? P->dd[f].channels : 0;
    }

    int direct_48k = (P->mode == MODE_S16_48K || P->mode == MODE_F32_48K);
    if (direct_48k) {
        /* 48 kHz modes write directly to out_devs with 0 MiB d_cat, so execute in 1 pass */
        return execute_item_chunk(
            P, 0, P->nitems, out_devs, out_cap_elems, out_frames, out_item_rc,
            stride, max_batch, W, st, err, errsz);
    }

    /* Resampled modes (44.1k, 24k, 16k): group items so each chunk's d_cat <= max_batch chains */
    int f0 = 0;
    while (f0 < P->nitems) {
        uint64_t acc_chains = 0;
        int f1 = f0;
        while (f1 < P->nitems) {
            uint32_t c_i = P->item_ok[f1] ? P->cc[f1].n_chains : 0;
            if (f1 > f0 && acc_chains + c_i > max_batch) break;
            acc_chains += c_i;
            f1++;
        }
        int rc = execute_item_chunk(
            P, f0, f1, out_devs, out_cap_elems, out_frames, out_item_rc,
            stride, max_batch, W, st, err, errsz);
        if (rc != 0) return rc;
        f0 = f1;
    }
    return 0;
}

/* ======================== Backward-Compatible C Exports ======================== */

EXPORT int cuopus_tts_probe_batch_ex(
    const uint8_t *const *oggs,
    const size_t *lens,
    const int64_t *starts_48k,
    const int64_t *req_lens_48k,
    int nitems,
    int mode,
    int strict_granule,
    int ignore_item_errors,
    int64_t *out_frames,
    int *out_channels,
    int *out_granule_ok,
    int *out_item_rc,
    char *errbuf, size_t errcap)
{
    if (nitems <= 0) return 0;
    void *plan = cuopus_tts_plan_create(
        oggs, lens, starts_48k, req_lens_48k, nitems, mode, 1.0, DEF_PREROLL_MS,
        strict_granule, ignore_item_errors, out_frames, out_channels, out_granule_ok, out_item_rc,
        errbuf, errcap);
    if (!plan) return (errbuf && strstr(errbuf, "empty input")) ? 3 : 1;
    cuopus_tts_plan_destroy(plan);
    return 0;
}

EXPORT int cuopus_tts_probe_batch(
    const uint8_t *const *oggs,
    const size_t *lens,
    const int64_t *starts_48k,
    const int64_t *req_lens_48k,
    int nitems,
    int mode,
    int strict_granule,
    int64_t *out_frames,
    int *out_channels,
    int *out_granule_ok,
    char *errbuf, size_t errcap)
{
    return cuopus_tts_probe_batch_ex(
        oggs, lens, starts_48k, req_lens_48k, nitems, mode, strict_granule,
        0, out_frames, out_channels, out_granule_ok, NULL, errbuf, errcap);
}

EXPORT int cuopus_tts_decode_batch_ex(
    const uint8_t *const *oggs,
    const size_t *lens,
    const int64_t *starts_48k,
    const int64_t *req_lens_48k,
    int nitems,
    void *const *out_devs,
    const size_t *out_cap_elems,
    int64_t *out_frames,
    int *out_channels,
    int *out_item_rc,
    int mode,
    double seg_s,
    double preroll_ms,
    unsigned stride,
    unsigned max_batch,
    int strict_granule,
    int ignore_item_errors,
    void *cuda_stream,
    char *errbuf, size_t errcap)
{
    if (nitems <= 0) return 0;
    void *plan = cuopus_tts_plan_create(
        oggs, lens, starts_48k, req_lens_48k, nitems, mode, seg_s, preroll_ms,
        strict_granule, ignore_item_errors, out_frames, out_channels, NULL, out_item_rc,
        errbuf, errcap);
    if (!plan) return (errbuf && strstr(errbuf, "empty input")) ? 3 : 1;
    int rc = cuopus_tts_plan_execute(
        plan, out_devs, out_cap_elems, out_frames, out_channels, out_item_rc,
        stride, max_batch, cuda_stream, errbuf, errcap);
    cuopus_tts_plan_destroy(plan);
    return rc;
}

EXPORT int cuopus_tts_decode_batch(
    const uint8_t *const *oggs,
    const size_t *lens,
    const int64_t *starts_48k,
    const int64_t *req_lens_48k,
    int nitems,
    void *const *out_devs,
    const size_t *out_cap_elems,
    int64_t *out_frames,
    int *out_channels,
    int mode,
    double seg_s,
    double preroll_ms,
    unsigned stride,
    unsigned max_batch,
    int strict_granule,
    void *cuda_stream,
    char *errbuf, size_t errcap)
{
    return cuopus_tts_decode_batch_ex(
        oggs, lens, starts_48k, req_lens_48k, nitems,
        out_devs, out_cap_elems, out_frames, out_channels, NULL,
        mode, seg_s, preroll_ms, stride, max_batch, strict_granule, 0,
        cuda_stream, errbuf, errcap);
}

EXPORT int cuopus_tts_warmup(char *errbuf, size_t errcap)
{
    char scratch[16];
    char *err = errbuf ? errbuf : scratch;
    size_t errsz = (errbuf && errcap) ? errcap : sizeof(scratch);
    err[0] = 0;
    int dev = get_cur_dev(err, errsz);
    if (dev < 0) return 2;
    DecodeWorkspace *W = &W_devs[dev];
    int rc = 0;
    if ((rc = gpu_grow(W, (void **)&W->d_arena, &W->cap_arena, 4ull * ARENA_BYTES, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_tops,  &W->cap_tops,  sizeof(char *) * 4, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_ovf,   &W->cap_ovf,   sizeof(int) * 4, err, errsz)) != 0) return rc;
    size_t apt = ARENA_BYTES, stride_sz = DEF_STRIDE;
    cudaMemcpyToSymbol(cuopus_arena_stride, &stride_sz, sizeof(stride_sz));
    cudaMemcpyToSymbol(cuopus_arena_base, &W->d_arena, sizeof(W->d_arena));
    cudaMemcpyToSymbol(cuopus_arena_per_thread, &apt, sizeof(apt));
    cudaMemcpyToSymbol(cuopus_arena_tops, &W->d_tops, sizeof(W->d_tops));
    cudaMemcpyToSymbol(cuopus_arena_ovf, &W->d_ovf, sizeof(W->d_ovf));
    cuopus_tts_decode_kernel<<<1, BLOCK_DEC>>>(NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, NULL, NULL, NULL, NULL);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { snprintf(err, errsz, "warmup: %s", cudaGetErrorString(e)); return 2; }
    return ensure_taps(W, (cudaStream_t)0, err, errsz);
}

EXPORT long long cuopus_tts_workspace_bytes(void)
{
    long long total = 0;
    for (int d = 0; d < MAX_CUDA_DEVS; d++) total += W_devs[d].dev_bytes;
    return total;
}

EXPORT long long cuopus_tts_stack_limit_bytes(void)
{
    size_t lim = 0;
    if (cudaDeviceGetLimit(&lim, cudaLimitStackSize) != cudaSuccess) return -1;
    return (long long)lim;
}

static void release_one_decode_ws(int d)
{
    DecodeWorkspace *W = &W_devs[d];
#define FD(p, c) do { if (W->p) { cudaFree(W->p); W->p = NULL; } W->c = 0; } while (0)
    FD(d_data, cap_data); FD(d_off, cap_off); FD(d_len, cap_len);
    FD(d_first, cap_first); FD(d_npkts, cap_npkts);
    FD(d_trim, cap_trim); FD(d_keep, cap_keep); FD(d_chans, cap_chans); FD(d_gains, cap_gains);
    FD(d_pcm_off, cap_pcm_off); FD(d_dst_off, cap_dst_off);
    FD(d_out_ptr, cap_out_ptr); FD(d_item_frm, cap_item_frm); FD(d_chain_f0, cap_chain_f0);
    FD(d_states, cap_states); FD(d_pcm, cap_pcm); FD(d_cat, cap_cat); FD(d_rs_jobs, cap_rs_jobs);
    FD(d_res, cap_res); FD(d_arena, cap_arena); FD(d_tops, cap_tops); FD(d_ovf, cap_ovf);
#undef FD
    if (W->h_stage) {
        if (W->stage_pinned) cudaFreeHost(W->h_stage); else free(W->h_stage);
        W->h_stage = NULL; W->cap_stage = 0; W->stage_pinned = 0;
    }
    if (W->h_res) {
        if (W->res_pinned) cudaFreeHost(W->h_res); else free(W->h_res);
        W->h_res = NULL; W->hcap_res = 0; W->res_pinned = 0;
    }
    W->taps_ready = 0;
    W->dev_bytes = 0;
}

EXPORT void cuopus_tts_release_workspaces(void)
{
    int orig_dev = 0;
    int has_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
    for (int d = 0; d < MAX_CUDA_DEVS; d++) {
        if (W_devs[d].dev_bytes > 0 || W_devs[d].h_stage || W_devs[d].h_res) {
            cudaSetDevice(d);
            release_one_decode_ws(d);
        }
    }
    if (has_orig) cudaSetDevice(orig_dev);
}
