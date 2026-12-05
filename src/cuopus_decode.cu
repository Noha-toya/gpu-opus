/* cuopus_decode.cu — Floating-point (!FIXED_POINT) CUDA OGG-Opus batch & slice decoder
 * with zero-ALLOC full-scratch pure-CELT kernel (all frame sizes 2.5..20 ms, code 0..3)
 * and online fused Kaiser FIR resampling (48k / 44.1k / 24k / 16k -> 0 B intermediate d_cat!).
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
/* 64 KiB + 384B (3-cacheline odd skew) for fallback SILK/Hybrid/PLC arena */
#define ARENA_BYTES      (64u * 1024u + 384u)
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

__constant__ float cuopus_rs16_taps[RS16_TAPS];
__constant__ float cuopus_rs24_taps[RS24_TAPS];
/* Transposed [RS44_TAPS][RS44_UP] in global read-only memory (L1/__ldg) */
__device__ const float *cuopus_rs44_taps_ptr;

/* Per-slot scratch for SILK/Hybrid/PLC: pkt_buf[5760*2] + rs_win[2][1024] + 96 skew */
#define PKT_SCRATCH_FLOATS (MAX_PKT_SAMPLES * 2 + 2048 + 96)

struct cu_chain_res {
    int stop_reason;
    int ovf;
    unsigned frames;
};

struct cu_chain_out_desc {
    void    *dst_ptr;     /* Direct output tensor out_devs[f] for ALL modes (0 B d_cat!) */
    uint64_t tot_frames;  /* item_keep48 (total 48 kHz frames of the item/slice) */
    uint64_t out_frames;  /* item_outf (total output frames in target sr) */
    uint64_t chain_f0;    /* chain start 48 kHz frame in item/slice */
    uint64_t rs_m0;       /* first output frame owned by this chain (44.1k/24k/16k) */
    uint64_t rs_m1;       /* end output frame owned by this chain (44.1k/24k/16k) */
    uint32_t trim;
    uint32_t keep;
};

#include "cuopus_celt_scratch_dec.cuh"

/* Stream kept 48 kHz samples from SILK/Hybrid/PLC packet buffer directly to destination */
__device__ __noinline__ static void cuopus_emit_packet_48k_scalar(
    const float *__restrict__ pkt_buf,
    unsigned pkt_f0,
    unsigned pkt_nf,
    int ch,
    int mode,
    const cu_chain_out_desc *__restrict__ desc)
{
    unsigned trim = desc->trim;
    unsigned keep = desc->keep;
    unsigned pkt_f1 = pkt_f0 + pkt_nf;
    unsigned keep_end = trim + keep;
    if (keep == 0u || pkt_f1 <= trim || pkt_f0 >= keep_end) return;

    unsigned ov0 = (pkt_f0 > trim) ? pkt_f0 : trim;
    unsigned ov1 = (pkt_f1 < keep_end) ? pkt_f1 : keep_end;
    unsigned k0  = ov0 - pkt_f0;
    unsigned cnt = ov1 - ov0;
    size_t local_f0 = (size_t)(ov0 - trim);
    const float *src = pkt_buf + (size_t)k0 * (size_t)ch;

    if (mode == MODE_S16_48K) {
        size_t out_f = (size_t)desc->chain_f0 + local_f0;
        int16_t *dst = (int16_t *)desc->dst_ptr + out_f * (size_t)ch;
        size_t n_el = (size_t)cnt * (size_t)ch;
        for (size_t i = 0; i < n_el; i++) dst[i] = FLOAT2INT16(src[i]);
    } else {
        size_t out_f = (size_t)desc->chain_f0 + local_f0;
        size_t tot_f = (size_t)desc->tot_frames;
        float *dst = (float *)desc->dst_ptr;
        if (ch == 2) {
            float *d0 = dst + out_f;
            float *d1 = dst + tot_f + out_f;
            for (unsigned i = 0; i < cnt; i++) {
                d0[i] = src[2u * i + 0u];
                d1[i] = src[2u * i + 1u];
            }
        } else {
            float *d0 = dst + out_f;
            for (unsigned i = 0; i < cnt; i++) d0[i] = src[i];
        }
    }
}

/* Pure-scalar online Kaiser FIR resampler for SILK/Hybrid/PLC chains (0 warp-sync, 0 B d_cat!) */
__device__ __noinline__ static void cuopus_emit_packet_resampled_scalar(
    CuopusOnlineRsState *rs,
    float (*rs_win)[1024],
    const float *__restrict__ pkt_buf,
    unsigned pkt_f0,
    unsigned pkt_nf,
    int ch,
    int mode,
    const cu_chain_out_desc *__restrict__ desc)
{
    if (!rs->active || rs->m_cur >= rs->m_end || pkt_nf == 0u) return;

    int64_t f_t0  = (int64_t)desc->chain_f0 + (int64_t)pkt_f0 - (int64_t)desc->trim;
    int64_t f_t1  = f_t0 + (int64_t)pkt_nf;
    int64_t lo_in = rs->lo_in;
    int64_t hi_in = rs->hi_in;
    int64_t ov0   = (f_t0 > lo_in) ? f_t0 : lo_in;
    int64_t ov1   = (f_t1 < hi_in) ? f_t1 : hi_in;
    if (ov1 <= ov0) return;

    int64_t in_frames  = (int64_t)desc->tot_frames;
    int64_t out_frames = (int64_t)desc->out_frames;
    float *dst_base    = (float *)desc->dst_ptr;
    const float *__restrict__ taps44 = cuopus_rs44_taps_ptr;

    int total_push = (int)(ov1 - ov0);
    int src_off    = (int)(ov0 - f_t0);

    for (int p_off = 0; p_off < total_push; p_off += 960) {
        int chunk = (total_push - p_off < 960) ? (total_push - p_off) : 960;
        int w_pos = rs->win_len;
        const float *s_inter = pkt_buf + (size_t)(src_off + p_off) * (size_t)ch;
        if (ch == 2) {
            for (int i = 0; i < chunk; i++) {
                rs_win[0][w_pos + i] = s_inter[2 * i + 0];
                rs_win[1][w_pos + i] = s_inter[2 * i + 1];
            }
        } else {
            for (int i = 0; i < chunk; i++) rs_win[0][w_pos + i] = s_inter[i];
        }
        int     win_len = w_pos + chunk;
        int64_t win_t0  = rs->win_t0;
        int64_t cur_end = win_t0 + (int64_t)win_len;
        int64_t m_cur   = rs->m_cur;
        int64_t m_end   = rs->m_end;

        int64_t m_ready = m_cur;
        if (cur_end >= hi_in) {
            m_ready = m_end;
        } else if (mode == MODE_F32_44K1) {
            if (cur_end >= 20) {
                int64_t mr = ((cur_end - 20) * 147 + 146) / 160 + 1;
                m_ready = (mr < m_cur) ? m_cur : ((mr < m_end) ? mr : m_end);
            }
        } else if (mode == MODE_F32_24K) {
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

        if (m_ready > m_cur) {
            for (int c = 0; c < ch; c++) {
                const float *__restrict__ sw = rs_win[c];
                float *__restrict__ dst_ch = dst_base + (size_t)c * (size_t)out_frames;
                if (mode == MODE_F32_44K1) {
                    for (int64_t m = m_cur; m < m_ready; m++) {
                        uint64_t unum = (uint64_t)m * (uint64_t)RS44_DOWN;
                        uint64_t uq   = __umul64hi(unum, 0xDEE95C4CA037BA58ULL) >> 7;
                        int r         = (int)(unum - uq * (uint64_t)RS44_UP);
                        int64_t b_in  = (int64_t)uq - RS44_HALF + 1;
                        float acc = 0.0f;
                        if (b_in >= 0 && b_in + RS44_TAPS <= in_frames) {
                            const float *s = sw + (b_in - win_t0);
                            #pragma unroll
                            for (int j = 0; j < RS44_TAPS; j++) acc = fmaf(__ldg(&taps44[j * RS44_UP + r]), s[j], acc);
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
                } else if (mode == MODE_F32_24K) {
                    for (int64_t m = m_cur; m < m_ready; m++) {
                        int64_t b_in = 2 * m - RS24_PAD;
                        float acc = 0.0f;
                        for (int j = 0; j < RS24_TAPS; j++) {
                            int64_t t = b_in + j;
                            float v = (t >= 0 && t < in_frames) ? sw[t - win_t0] : 0.0f;
                            acc = fmaf(cuopus_rs24_taps[j], v, acc);
                        }
                        dst_ch[m] = acc;
                    }
                } else {
                    for (int64_t m = m_cur; m < m_ready; m++) {
                        int64_t b_in = 3 * m - RS16_PAD;
                        float acc = 0.0f;
                        for (int j = 0; j < RS16_TAPS; j++) {
                            int64_t t = b_in + j;
                            float v = (t >= 0 && t < in_frames) ? sw[t - win_t0] : 0.0f;
                            acc = fmaf(cuopus_rs16_taps[j], v, acc);
                        }
                        dst_ch[m] = acc;
                    }
                }
            }

            if (m_ready < m_end) {
                int64_t u_next;
                int pad_l;
                if (mode == MODE_F32_44K1) {
                    uint64_t unum = (uint64_t)m_ready * (uint64_t)RS44_DOWN;
                    u_next = (int64_t)(__umul64hi(unum, 0xDEE95C4CA037BA58ULL) >> 7);
                    pad_l  = RS44_HALF - 1;
                } else if (mode == MODE_F32_24K) {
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
                    for (int c = 0; c < ch; c++) {
                        for (int i = 0; i < rem_w; i++) rs_win[c][i] = rs_win[c][i + drop];
                    }
                    win_t0  = need_lo;
                    win_len = rem_w;
                }
            }
            rs->m_cur = m_ready;
        }
        rs->win_t0  = win_t0;
        rs->win_len = win_len;
        if (rs->m_cur >= m_end) break;
    }
}

/* Floating-point SILK + Hybrid + PLC/DTX fallback decode kernel */
__global__ void cuopus_tts_decode_kernel(
    const unsigned char *__restrict__ data,
    const unsigned *__restrict__ off,
    const unsigned *__restrict__ len,
    const unsigned *__restrict__ first,
    const unsigned *__restrict__ npkts,
    const uint8_t *__restrict__ chans,
    const int16_t *__restrict__ gains,
    int soft_clip,
    int mode,
    int chain0, int n_batch,
    cu_opus_decoder *states,
    float *pcm_scratch,
    const cu_chain_out_desc *__restrict__ out_desc,
    cu_chain_res *res)
{
    if (!data) return;
    int t = 0;
    if (!cuopus_lane_slot(&t)) return;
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

    float *slot_base = pcm_scratch + (size_t)t * (size_t)PKT_SCRATCH_FLOATS;
    float *pkt_buf   = slot_base;
    float (*rs_win)[1024] = (float (*)[1024])(slot_base + MAX_PKT_SAMPLES * 2);
    const cu_chain_out_desc *desc = &out_desc[c];

    int direct_48k = (mode == MODE_S16_48K || mode == MODE_F32_48K);
    CuopusOnlineRsState rs;
    rs.active  = (!direct_48k && desc->rs_m0 < desc->rs_m1) ? 1 : 0;
    rs.m_cur   = (int64_t)desc->rs_m0;
    rs.m_end   = (int64_t)desc->rs_m1;
    int64_t cf0   = (int64_t)desc->chain_f0;
    int64_t cend  = cf0 + (int64_t)desc->keep;
    int64_t in_f  = (int64_t)desc->tot_frames;
    rs.lo_in   = (cf0 > 24) ? (cf0 - 24) : 0;
    rs.hi_in   = (cend + 24 < in_f) ? (cend + 24) : in_f;
    rs.win_t0  = rs.lo_in;
    rs.win_len = 0;

    unsigned frames = 0;
    int stop = 0, n = (int)npkts[c];
    for (int k = 0; k < n; k++) {
        unsigned p = first[c] + (unsigned)k;
        int ret = cu_opus_decode_float(
            st,
            data + off[p],
            (int)len[p],
            pkt_buf,
            MAX_PKT_SAMPLES,
            soft_clip);
        if (ret < 0) { stop = ret; break; }
        if (direct_48k) {
            cuopus_emit_packet_48k_scalar(pkt_buf, frames, (unsigned)ret, ch, mode, desc);
        } else {
            cuopus_emit_packet_resampled_scalar(&rs, rs_win, pkt_buf, frames, (unsigned)ret, ch, mode, desc);
        }
        frames += (unsigned)ret;
    }
    res[c].stop_reason = stop;
    res[c].frames = frames;
    res[c].ovf = cuopus_get_ovf();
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

/* Host RFC 6716 pure-CELT non-DTX packet check (routes ALL valid 2.5..20ms code=0..3 CELT to scratch kernel) */
static inline int host_parse_opus_size(const uint8_t *d, int32_t rem, int32_t *out_sz)
{
    if (rem < 1) { *out_sz = -1; return -1; }
    if (d[0] < 252u) { *out_sz = (int32_t)d[0]; return 1; }
    if (rem < 2) { *out_sz = -1; return -1; }
    *out_sz = 4 * (int32_t)d[1] + (int32_t)d[0];
    return 2;
}

static inline int host_is_fast_celt_pkt(const uint8_t *pkt, uint32_t plen, int soft_clip)
{
    if (plen < 3u) return 0;
    uint8_t toc = pkt[0];
    uint8_t cfg = toc >> 3;
    if (cfg < 16u) return 0; /* SILK or Hybrid */
    uint8_t code = toc & 3u;
    if (code == 0u) {
        return (plen - 1u <= 1275u) ? 1 : 0;
    }
    if (soft_clip) return 0; /* Multi-frame int16 soft-clip runs packet-wide in fallback */
    int32_t rem = (int32_t)plen - 1;
    const uint8_t *p = pkt + 1;
    if (code == 1u) {
        if (rem & 1) return 0;
        int32_t fl = rem >> 1;
        return (fl >= 2 && fl <= 1275) ? 1 : 0;
    }
    if (code == 2u) {
        int32_t s0 = 0;
        int nb = host_parse_opus_size(p, rem, &s0);
        if (nb < 0) return 0;
        rem -= nb;
        if (s0 < 2 || s0 > 1275 || s0 > rem) return 0;
        int32_t s1 = rem - s0;
        return (s1 >= 2 && s1 <= 1275) ? 1 : 0;
    }
    /* code == 3 */
    if (rem < 1) return 0;
    uint8_t ch = *p++;
    rem--;
    int count = (int)(ch & 0x3Fu);
    int fsize = 120 << (cfg & 3u);
    if (count <= 0 || count * fsize > 5760) return 0;
    if (ch & 0x40u) {
        int pv = 0;
        do {
            if (rem <= 0) return 0;
            pv = (int)(*p++);
            rem--;
            int tmp = (pv == 255) ? 254 : pv;
            rem -= tmp;
        } while (pv == 255);
        if (rem < 0) return 0;
    }
    if (!(ch & 0x80u)) {
        /* CBR */
        int32_t fl = rem / count;
        if (fl * count != rem || fl < 2 || fl > 1275) return 0;
        return 1;
    }
    /* VBR */
    int32_t last_sz = rem;
    for (int i = 0; i < count - 1; i++) {
        int32_t si = 0;
        int nb = host_parse_opus_size(p, rem, &si);
        if (nb < 0) return 0;
        rem -= nb;
        p   += nb;
        if (si < 2 || si > 1275 || si > rem) return 0;
        last_sz -= nb + si;
    }
    return (last_sz >= 2 && last_sz <= 1275) ? 1 : 0;
}

static int build_chains_slice(
    const cu_demux_t *d,
    int64_t slice_start_48k,
    int64_t slice_len_48k,
    double seg_s,
    double preroll_ms,
    int need_rs_pad,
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
        int64_t eff_pre   = (need_rs_pad && p0 > slice_start_48k && preroll < 24) ? 24 : preroll;
        int64_t start_target = (p0 == 0 && eff_pre <= preskip) ? 0 : (toc_start - eff_pre);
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

        int64_t toc_end_fetch = toc_end;
        if (need_rs_pad && p1 < slice_end) {
            int64_t p1_pad = (p1 + 24 < slice_end) ? (p1 + 24) : slice_end;
            toc_end_fetch = p1_pad + preskip;
        }

        lo = 0; hi = n_pk;
        while (lo < hi) {
            int64_t mid = (lo + hi) / 2;
            if (so[mid] < toc_end_fetch) lo = mid + 1; else hi = mid;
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
    uint8_t  *d_chans;                size_t cap_chans;
    int16_t  *d_gains;                size_t cap_gains;
    cu_chain_out_desc *d_out_desc;    size_t cap_out_desc;
    CuopusScratchSlot *d_celt_slots;  size_t cap_celt_slots;
    cu_opus_decoder *d_states;        size_t cap_states;
    float *d_pcm;                     size_t cap_pcm;
    cu_chain_res *d_res;              size_t cap_res;
    char *d_arena;                    size_t cap_arena;
    char **d_tops;                    size_t cap_tops;
    int *d_ovf;                       size_t cap_ovf;
    float *d_rs44_taps;               size_t cap_rs44_taps;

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
    cudaGetLastError();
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
    static float t44_T[RS44_TAPS][RS44_UP];
    make_kaiser_lowpass_taps(t16, RS16_TAPS, 1.0 / 3.0, RS16_BETA);
    make_kaiser_lowpass_taps(t24, RS24_TAPS, 0.5 * RS24_ROLLOFF, RS24_BETA);
    make_rs44_taps(t44);
    for (int r = 0; r < RS44_UP; r++)
        for (int j = 0; j < RS44_TAPS; j++)
            t44_T[j][r] = t44[r][j];
    int rc = gpu_grow(W, (void **)&W->d_rs44_taps, &W->cap_rs44_taps, sizeof(t44_T), err, errsz);
    if (rc != 0) return rc;
    cudaError_t e;
    e = cudaMemcpyToSymbolAsync(cuopus_rs16_taps, t16, sizeof(t16), 0, cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { snprintf(err, errsz, "taps16: %s", cudaGetErrorString(e)); return 2; }
    e = cudaMemcpyToSymbolAsync(cuopus_rs24_taps, t24, sizeof(t24), 0, cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { snprintf(err, errsz, "taps24: %s", cudaGetErrorString(e)); return 2; }
    e = cudaMemcpyAsync(W->d_rs44_taps, t44_T, sizeof(t44_T), cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { snprintf(err, errsz, "taps44: %s", cudaGetErrorString(e)); return 2; }
    const float *ptr44 = W->d_rs44_taps;
    e = cudaMemcpyToSymbolAsync(cuopus_rs44_taps_ptr, &ptr44, sizeof(ptr44), 0, cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { snprintf(err, errsz, "taps44_ptr: %s", cudaGetErrorString(e)); return 2; }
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

    int soft_clip_plan = (mode == MODE_S16_48K) ? 1 : 0;
    if (seg_s <= 0.0) {
        int dev_id = 0, n_sms = 80;
        if (cudaGetDevice(&dev_id) == cudaSuccess)
            cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, dev_id);
        std::vector<int64_t> item_req(nitems, 0);
        int64_t tot_req = 0;
        uint64_t nc_1s = 0;
        int all_fast_celt = 1;
        for (int f = 0; f < nitems; f++) {
            if (!oggs[f] || !lens[f]) continue;
            int src = canon_of[f];
            if (src < 0 || !dmx_ok[src]) continue;
            const cu_blob *b = &P->dd[src].blob;
            if (all_fast_celt && b->n_packets > 0) {
                if (!host_is_fast_celt_pkt(b->data + b->off[0], b->len[0], soft_clip_plan))
                    all_fast_celt = 0;
            }
            int64_t tp = P->dd[src].pcm_samples_48k;
            if (tp <= 0) continue;
            int64_t s0 = starts_48k ? (starts_48k[f] < 0 ? 0 : starts_48k[f]) : 0;
            if (s0 >= tp) continue;
            int64_t rl = req_lens_48k ? req_lens_48k[f] : -1;
            int64_t se = (rl < 0 || s0 + rl > tp) ? tp : (s0 + rl);
            if (se > s0) {
                item_req[f] = se - s0;
                tot_req += (se - s0);
                nc_1s += (uint64_t)((item_req[f] + 48000 - 1) / 48000);
            }
        }
        uint64_t wps = all_fast_celt ? 16ull : 8ull;
        uint64_t w32 = (uint64_t)(n_sms > 0 ? n_sms : 80) * wps;
        uint64_t w16 = (uint64_t)(n_sms > 0 ? n_sms : 80) * (wps * 2ull);
        if (w32 > DEF_MAX_BATCH) w32 = DEF_MAX_BATCH;
        if (w16 > DEF_MAX_BATCH) w16 = DEF_MAX_BATCH;
        uint64_t wave_chains = (nc_1s <= w32) ? w32 : w16;
        seg_s = 1.0;
        if (tot_req > 0) {
            for (int f20 = 15; f20 <= 50; f20++) {
                int64_t stp = (int64_t)f20 * 960;
                uint64_t nc = 0;
                for (int f = 0; f < nitems; f++) {
                    if (item_req[f] > 0) nc += (uint64_t)((item_req[f] + stp - 1) / stp);
                }
                if (nc <= wave_chains) { seg_s = (double)f20 * 0.02; break; }
            }
        }
    }

    int need_rs_pad = (mode != MODE_S16_48K && mode != MODE_F32_48K) ? 1 : 0;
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
        if (!build_chains_slice(d, s0, rl, seg_s, preroll_ms, need_rs_pad,
                                &P->cc[f], &P->pkt_lo[f], &P->pkt_hi[f], cerr, sizeof(cerr))) {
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

/* Execute all valid items [f_begin .. f_end) in one zero-d_cat pass on the active CUDA device */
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

    uint64_t tot_bytes = 0, tot_pkts = 0;
    uint32_t nch_all = 0;
    std::vector<uint8_t> chunk_ok(f_end - f_begin, 0);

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
        if (P->pkt_hi[f] > P->pkt_lo[f]) {
            uint32_t p0 = P->pkt_lo[f], p1 = P->pkt_hi[f] - 1;
            uint64_t b0 = P->dd[f].blob.off[p0];
            uint64_t b1 = (uint64_t)P->dd[f].blob.off[p1] + P->dd[f].blob.len[p1];
            tot_bytes += (b1 - b0);
            tot_pkts  += (P->pkt_hi[f] - P->pkt_lo[f]);
        }
        nch_all += P->cc[f].n_chains;
    }

    if (nch_all == 0) return 0;

    uint32_t bn_max = nch_all < max_batch ? nch_all : max_batch;

    size_t sz_data     = align16((size_t)(tot_bytes ? tot_bytes : 16));
    size_t sz_off      = align16(4ull * (size_t)(tot_pkts ? tot_pkts : 1));
    size_t sz_len      = align16(4ull * (size_t)(tot_pkts ? tot_pkts : 1));
    size_t sz_first    = align16(4ull * nch_all);
    size_t sz_npkts    = align16(4ull * nch_all);
    size_t sz_chans    = align16(nch_all);
    size_t sz_gains    = align16(2ull * nch_all);
    size_t sz_out_desc = align16(sizeof(cu_chain_out_desc) * (size_t)nch_all);

    size_t stage_need = sz_data + sz_off + sz_len + sz_first + sz_npkts
                      + sz_chans + sz_gains + sz_out_desc;

    int rc = 0;
    if ((rc = host_grow_pinned((void **)&W->h_stage, &W->cap_stage, &W->stage_pinned, stage_need, err, errsz)) != 0)
        return rc;

    uint8_t *cur_p = W->h_stage;
    auto take = [&](size_t nb) -> void * { void *r = cur_p; cur_p += nb; return r; };

    uint8_t *m_data               = (uint8_t *)take(sz_data);
    uint32_t *m_off               = (uint32_t *)take(sz_off);
    uint32_t *m_len               = (uint32_t *)take(sz_len);
    uint32_t *m_first             = (uint32_t *)take(sz_first);
    uint32_t *m_npkts             = (uint32_t *)take(sz_npkts);
    uint8_t *m_chans              = (uint8_t *)take(sz_chans);
    int16_t *m_gains              = (int16_t *)take(sz_gains);
    cu_chain_out_desc *m_out_desc = (cu_chain_out_desc *)take(sz_out_desc);

    std::vector<int>      m_chain_item(nch_all);
    std::vector<uint64_t> m_cap_frames(nch_all);

    /* 2-way TOC partitioning:
     *   cls == 2: non-DTX pure CELT (any frame size 2.5/5/10/20 ms, code=0..3 -> zero-ALLOC scratch kernel!)
     *   cls == 0: SILK / Hybrid / PLC / DTX (full libopus fallback kernel) */
    struct tmp_chain_rec {
        uint32_t first, npkts, trim, keep;
        int      item_idx;
        uint8_t  ch;
        uint8_t  cls;
        int16_t  gain;
        uint64_t cap_frames;
        void    *out_ptr;
        uint64_t item_frm;
        uint64_t item_outf;
        uint64_t chain_f0;
        uint64_t rs_m0;
        uint64_t rs_m1;
    };
    std::vector<tmp_chain_rec> tmp_chains;
    tmp_chains.reserve(nch_all);

    uint64_t d_cur = 0, p_cur = 0;
    uint32_t n_fast = 0;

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
        uint64_t f_frm0 = 0;
        uint8_t ch = (uint8_t)d->channels;
        int16_t gn = (int16_t)d->output_gain;
        const int64_t *so = d->sample_off;
        uint32_t n_pk = b->n_packets;
        int64_t toc_tot = d->toc_total;

        for (uint32_t i = 0; i < P->cc[f].n_chains; i++) {
            uint32_t fp = P->cc[f].first[i];
            uint32_t lp = fp + P->cc[f].npkts[i];
            int64_t s_end = (lp < n_pk) ? so[lp] : toc_tot;
            uint64_t sf = (uint64_t)(s_end - so[fp]);

            uint8_t cls = 2;
            for (uint32_t p = fp; p < lp; p++) {
                if (!host_is_fast_celt_pkt(b->data + b->off[p], b->len[p], soft_clip)) {
                    cls = 0;
                    break;
                }
            }
            if (cls == 2) n_fast++;

            uint64_t kp = (uint64_t)P->cc[f].keep[i];
            tmp_chain_rec rec;
            rec.first      = (fp - plo) + (uint32_t)p_cur;
            rec.npkts      = P->cc[f].npkts[i];
            rec.trim       = P->cc[f].trim[i];
            rec.keep       = P->cc[f].keep[i];
            rec.item_idx   = f;
            rec.ch         = ch;
            rec.cls        = cls;
            rec.gain       = gn;
            rec.cap_frames = sf;
            rec.out_ptr    = out_devs[f];
            rec.item_frm   = (uint64_t)P->item_keep48[f];
            rec.item_outf  = (uint64_t)P->item_outf[f];
            rec.chain_f0   = f_frm0;
            rec.rs_m0      = direct_48k ? 0ull : (uint64_t)mode_out_frames((int64_t)f_frm0, mode);
            rec.rs_m1      = direct_48k ? 0ull : (uint64_t)mode_out_frames((int64_t)(f_frm0 + kp), mode);
            tmp_chains.push_back(rec);

            f_frm0 += kp;
        }
        d_cur += slice_bytes;
        p_cur += (phi - plo);
    }

    int dev_id = 0, n_sms = 80;
    if (cudaGetDevice(&dev_id) == cudaSuccess)
        cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, dev_id);
    if (n_sms <= 0) n_sms = 80;

    auto pick_stride = [&](uint32_t n_range, unsigned warps_per_sm) -> unsigned {
        if (stride > 0) return stride;
        uint32_t bn_r = n_range < bn_max ? n_range : bn_max;
        if (bn_r <= (uint32_t)n_sms * warps_per_sm)        return 32u;
        if (bn_r <= (uint32_t)n_sms * (warps_per_sm * 2u)) return 16u;
        if (bn_r <= (uint32_t)n_sms * (warps_per_sm * 4u)) return 8u;
        return 4u;
    };

    if ((rc = gpu_grow(W, (void **)&W->d_data,     &W->cap_data,     tot_bytes, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_off,      &W->cap_off,      4ull * tot_pkts, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_len,      &W->cap_len,      4ull * tot_pkts, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_first,    &W->cap_first,    4ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_npkts,    &W->cap_npkts,    4ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_chans,    &W->cap_chans,    nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_gains,    &W->cap_gains,    2ull * nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_out_desc, &W->cap_out_desc, sizeof(cu_chain_out_desc) * (size_t)nch_all, err, errsz)) != 0) return rc;
    if ((rc = gpu_grow(W, (void **)&W->d_res,      &W->cap_res,      sizeof(cu_chain_res) * (size_t)nch_all, err, errsz)) != 0) return rc;

    if (n_fast > 0) {
        uint32_t celt_bn = n_fast < bn_max ? n_fast : bn_max;
        if ((rc = gpu_grow(W, (void **)&W->d_celt_slots, &W->cap_celt_slots,
                           sizeof(CuopusScratchSlot) * (size_t)(celt_bn + 2u), err, errsz)) != 0)
            return rc;
    }
    uint32_t n_silk_hyb = nch_all - n_fast;
    if (n_silk_hyb > 0) {
        uint32_t rem_bn = n_silk_hyb < bn_max ? n_silk_hyb : bn_max;
        unsigned rem_slots = rem_bn + 2u;
        if ((rc = gpu_grow(W, (void **)&W->d_states, &W->cap_states, sizeof(cu_opus_decoder) * (size_t)rem_bn, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_pcm,    &W->cap_pcm,    sizeof(float) * (size_t)rem_bn * (size_t)PKT_SCRATCH_FLOATS, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_arena,  &W->cap_arena,  (size_t)rem_slots * ARENA_BYTES, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_tops,   &W->cap_tops,   sizeof(char *) * (size_t)rem_slots, err, errsz)) != 0) return rc;
        if ((rc = gpu_grow(W, (void **)&W->d_ovf,    &W->cap_ovf,    sizeof(int) * (size_t)rem_slots, err, errsz)) != 0) return rc;
    }

    if ((rc = host_grow_pinned((void **)&W->h_res, &W->hcap_res, &W->res_pinned, sizeof(cu_chain_res) * (size_t)nch_all, err, errsz)) != 0)
        return rc;

    uint32_t f_pos = 0, s_pos = n_fast;
    for (uint32_t k = 0; k < nch_all; k++) {
        const tmp_chain_rec &r = tmp_chains[k];
        uint32_t ci = (r.cls == 2) ? (f_pos++) : (s_pos++);
        m_first[ci]      = r.first;
        m_npkts[ci]      = r.npkts;
        m_chain_item[ci] = r.item_idx;
        m_chans[ci]      = r.ch;
        m_gains[ci]      = r.gain;
        m_cap_frames[ci] = r.cap_frames;
        m_out_desc[ci].dst_ptr    = r.out_ptr;
        m_out_desc[ci].tot_frames = r.item_frm;
        m_out_desc[ci].out_frames = r.item_outf;
        m_out_desc[ci].chain_f0   = r.chain_f0;
        m_out_desc[ci].rs_m0      = r.rs_m0;
        m_out_desc[ci].rs_m1      = r.rs_m1;
        m_out_desc[ci].trim       = r.trim;
        m_out_desc[ci].keep       = r.keep;
    }

    if (!direct_48k) {
        if ((rc = ensure_taps(W, st, err, errsz)) != 0) return rc;
    }

#define CCHK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    snprintf(err, errsz, "CUDA line %d: %s", __LINE__, cudaGetErrorString(_e)); \
    return 2; } } while (0)

    if (tot_bytes > 0) CCHK(cudaMemcpyAsync(W->d_data, m_data, tot_bytes, cudaMemcpyHostToDevice, st));
    if (tot_pkts > 0) {
        CCHK(cudaMemcpyAsync(W->d_off, m_off, 4ull * tot_pkts, cudaMemcpyHostToDevice, st));
        CCHK(cudaMemcpyAsync(W->d_len, m_len, 4ull * tot_pkts, cudaMemcpyHostToDevice, st));
    }
    CCHK(cudaMemcpyAsync(W->d_first,    m_first,    4ull * nch_all, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_npkts,    m_npkts,    4ull * nch_all, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_chans,    m_chans,    nch_all,        cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_gains,    m_gains,    2ull * nch_all, cudaMemcpyHostToDevice, st));
    CCHK(cudaMemcpyAsync(W->d_out_desc, m_out_desc, sizeof(cu_chain_out_desc) * (size_t)nch_all, cudaMemcpyHostToDevice, st));

    if (n_fast > 0) {
        unsigned eff_st = pick_stride(n_fast, 16u);
        for (uint32_t i0 = 0; i0 < n_fast; i0 += bn_max) {
            uint32_t bn = (n_fast - i0) < bn_max ? (n_fast - i0) : bn_max;
            unsigned n_launch = ((bn * eff_st + BLOCK_DEC - 1) / BLOCK_DEC) * BLOCK_DEC;
            cuopus_scratch_celt_kernel<<<n_launch / BLOCK_DEC, BLOCK_DEC, 0, st>>>(
                W->d_data, W->d_off, W->d_len, W->d_first, W->d_npkts, W->d_chans, W->d_gains,
                soft_clip, mode, (int)i0, (int)bn, eff_st, W->d_celt_slots, W->d_out_desc, W->d_res);
            CCHK(cudaGetLastError());
        }
    }
    if (n_silk_hyb > 0) {
        unsigned eff_st = pick_stride(n_silk_hyb, 8u);
        CuopusArenaCfg acfg = cuopus_make_arena_cfg(W->d_arena, W->d_tops, W->d_ovf, ARENA_BYTES, eff_st);
        CCHK(cudaMemcpyToSymbolAsync(cuopus_arena_cfg, &acfg, sizeof(acfg), 0, cudaMemcpyHostToDevice, st));
        for (uint32_t i0 = n_fast; i0 < nch_all; i0 += bn_max) {
            uint32_t bn = (nch_all - i0) < bn_max ? (nch_all - i0) : bn_max;
            unsigned n_launch = ((bn * eff_st + BLOCK_DEC - 1) / BLOCK_DEC) * BLOCK_DEC;
            cuopus_tts_decode_kernel<<<n_launch / BLOCK_DEC, BLOCK_DEC, 0, st>>>(
                W->d_data, W->d_off, W->d_len, W->d_first, W->d_npkts, W->d_chans, W->d_gains,
                soft_clip, mode, (int)i0, (int)bn, W->d_states,
                W->d_pcm, W->d_out_desc, W->d_res);
            CCHK(cudaGetLastError());
        }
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

    /* ALL sample rates (48k, 44.1k, 24k, 16k) now stream directly into out_devs with 0 B d_cat! */
    return execute_item_chunk(
        P, 0, P->nitems, out_devs, out_cap_elems, out_frames, out_item_rc,
        stride, max_batch, W, st, err, errsz);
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
    /* Warm up zero-stack-frame scratch CELT kernel so pure-CELT processes keep
     * cudaLimitStackSize at hardware default (~1.0 KiB/thread instead of ~3.8 KiB/thread!) */
    cuopus_scratch_celt_kernel<<<1, BLOCK_DEC>>>(
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, DEF_STRIDE, NULL, NULL, NULL);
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
    FD(d_chans, cap_chans); FD(d_gains, cap_gains); FD(d_out_desc, cap_out_desc);
    FD(d_celt_slots, cap_celt_slots);
    FD(d_states, cap_states); FD(d_pcm, cap_pcm);
    FD(d_res, cap_res); FD(d_arena, cap_arena); FD(d_tops, cap_tops); FD(d_ovf, cap_ovf); FD(d_rs44_taps, cap_rs44_taps);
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
