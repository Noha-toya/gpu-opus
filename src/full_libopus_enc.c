/* full_libopus_enc.c — In-process official libopus 1.5.2 FLOAT encoder (SILK + Hybrid + CELT + analysis)
 * + RFC 7845 OGG/Opus muxer. Zero subprocess spawn, releases Python GIL via ctypes CDLL. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "opus.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static uint32_t g_crc_tab[256];
static int g_crc_ready = 0;

static void init_crc(void)
{
    if (g_crc_ready) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t r = i << 24;
        for (int b = 0; b < 8; b++)
            r = (r & 0x80000000u) ? ((r << 1) ^ 0x04C11DB7u) : (r << 1);
        g_crc_tab[i] = r;
    }
    g_crc_ready = 1;
}

static uint32_t update_crc(uint32_t crc, const uint8_t *buf, size_t len)
{
    for (size_t i = 0; i < len; i++)
        crc = (crc << 8) ^ g_crc_tab[((crc >> 24) ^ buf[i]) & 0xFFu];
    return crc;
}

static size_t write_page(
    uint8_t *dst, uint8_t htype, int64_t granule, uint32_t serial, uint32_t seq,
    const uint8_t *segs, uint8_t nsegs, const uint8_t *body, size_t blen)
{
    memcpy(dst + 0, "OggS", 4);
    dst[4] = 0;
    dst[5] = htype;
    memcpy(dst + 6,  &granule, 8);
    memcpy(dst + 14, &serial,  4);
    memcpy(dst + 18, &seq,     4);
    memset(dst + 22, 0,        4);
    dst[26] = nsegs;
    memcpy(dst + 27, segs, nsegs);
    memcpy(dst + 27 + nsegs, body, blen);
    size_t plen = 27 + (size_t)nsegs + blen;
    uint32_t crc = update_crc(0, dst, plen);
    memcpy(dst + 22, &crc, 4);
    return plen;
}

EXPORT int full_opus_encode_f32_to_ogg(
    const float *pcm_interleaved,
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
    init_crc();
    int oerr = 0;
    OpusEncoder *enc = opus_encoder_create(48000, channels, OPUS_APPLICATION_AUDIO, &oerr);
    if (!enc || oerr != OPUS_OK) {
        snprintf(err, errsz, "opus_encoder_create err=%d", oerr);
        return 1;
    }
    opus_encoder_ctl(enc, OPUS_SET_BITRATE(bitrate_bps));
    opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY(complexity));
    opus_encoder_ctl(enc, OPUS_SET_VBR(vbr > 0 ? 1 : 0));
    opus_encoder_ctl(enc, OPUS_SET_VBR_CONSTRAINT(vbr == 1 ? 1 : 0));

    opus_int32 lookahead = 312;
    opus_encoder_ctl(enc, OPUS_GET_LOOKAHEAD(&lookahead));

    const int F = 960;
    int64_t nf = (frames_48k + lookahead + F - 1) / F;
    if (nf <= 0) nf = 1;
    const uint32_t max_pkt = 1276;

    if (out_cap < 512 + (size_t)nf * (max_pkt + 16)) {
        opus_encoder_destroy(enc);
        snprintf(err, errsz, "out_cap too small");
        return 3;
    }

    uint8_t *pkts = (uint8_t *)malloc((size_t)nf * max_pkt);
    uint16_t *lens = (uint16_t *)malloc((size_t)nf * 2);
    float tail[960 * 2];
    if (!pkts || !lens) {
        free(pkts); free(lens); opus_encoder_destroy(enc);
        snprintf(err, errsz, "host OOM");
        return 2;
    }

    for (int64_t f = 0; f < nf; f++) {
        int64_t s0 = f * F;
        const float *fp = NULL;
        if (s0 + F <= frames_48k) {
            fp = pcm_interleaved + s0 * channels;
        } else {
            memset(tail, 0, sizeof(tail));
            int64_t avail = frames_48k - s0;
            if (avail > 0) memcpy(tail, pcm_interleaved + s0 * channels, (size_t)(avail * channels) * sizeof(float));
            fp = tail;
        }
        int nb = opus_encode_float(enc, fp, F, pkts + (size_t)f * max_pkt, (opus_int32)max_pkt);
        if (nb < 0) {
            free(pkts); free(lens); opus_encoder_destroy(enc);
            snprintf(err, errsz, "opus_encode_float err=%d", nb);
            return 1;
        }
        lens[f] = (uint16_t)nb;
    }
    opus_encoder_destroy(enc);

    /* Mux OGG/Opus */
    size_t pos = 0;
    uint32_t seq = 0, serial = 0x54545377u;
    uint8_t head[19];
    memcpy(head, "OpusHead", 8);
    head[8] = 1;
    head[9] = (uint8_t)channels;
    uint16_t preskip = (uint16_t)lookahead;
    uint32_t sr = 48000;
    int16_t gain = 0;
    memcpy(head + 10, &preskip, 2);
    memcpy(head + 12, &sr, 4);
    memcpy(head + 16, &gain, 2);
    head[18] = 0;
    uint8_t seg19[1] = { 19 };
    pos += write_page(out_ogg + pos, 0x02, 0, serial, seq++, seg19, 1, head, 19);

    uint8_t tags[16];
    memcpy(tags, "OpusTags", 8);
    memset(tags + 8, 0, 8);
    uint8_t seg16[1] = { 16 };
    pos += write_page(out_ogg + pos, 0x00, 0, serial, seq++, seg16, 1, tags, 16);

    uint8_t segs[255];
    uint8_t body[65536];
    int64_t p = 0;
    while (p < nf) {
        uint8_t nsegs = 0;
        size_t blen = 0;
        int pkts_in_page = 0;
        while (p < nf && pkts_in_page < 50) {
            uint16_t L = lens[p];
            uint32_t need = (L / 255) + 1;
            if ((uint32_t)nsegs + need > 250) break;
            uint16_t rem = L;
            while (rem >= 255) { segs[nsegs++] = 255; rem -= 255; }
            segs[nsegs++] = (uint8_t)rem;
            memcpy(body + blen, pkts + (size_t)p * max_pkt, L);
            blen += L;
            p++;
            pkts_in_page++;
        }
        int is_last = (p == nf);
        int64_t gran = is_last ? ((int64_t)lookahead + frames_48k) : (p * F);
        pos += write_page(out_ogg + pos, is_last ? 0x04 : 0x00, gran, serial, seq++, segs, nsegs, body, blen);
    }
    *out_size = pos;
    free(pkts);
    free(lens);
    return 0;
}
