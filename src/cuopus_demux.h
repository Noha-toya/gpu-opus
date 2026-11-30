/* cuopus_demux.h — Zero-copy OGG-Opus demux + RFC 7845 OpusHead output_gain & granule handling. */
#ifndef CUOPUS_DEMUX_H
#define CUOPUS_DEMUX_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuopus_io.h"

typedef struct {
    uint32_t n_chains;
    uint32_t *first, *npkts, *trim, *keep;
} cu_chains2_t;

typedef struct {
    unsigned char *data;
    int owns_data;
    uint64_t file_bytes;
    cu_blob blob;
    uint32_t *pkt_page;
    int64_t *sample_off;
    int64_t toc_total;
    int channels;
    int preskip;
    int output_gain;          /* signed 16-bit Q8 dB from OpusHead bytes 16..17 */
    int64_t last_granule;
    int64_t pcm_samples_48k;
    int64_t end_trim;
    uint32_t n_pages;
    uint32_t granule_checked, granule_match;
} cu_demux_t;

static const int cu_dmx_qms[32] = {
    40, 80, 160, 240,  40, 80, 160, 240,  40, 80, 160, 240,
    40, 80,  40, 80,
    10, 20, 40, 80,  10, 20, 40, 80,  10, 20, 40, 80,  10, 20, 40, 80
};

static inline int cu_dmx_pkt_samples48(const unsigned char *p, uint32_t len)
{
    if (!len) return 0;
    int config = p[0] >> 3, code = p[0] & 0x3, nf;
    if (code == 0) nf = 1;
    else if (code < 3) nf = 2;
    else { if (len < 2) return 0; nf = p[1] & 0x3F; }
    return cu_dmx_qms[config] * 12 * nf;
}

#define CU_DMX_ERR(...) do { snprintf(err, errsz, __VA_ARGS__); goto fail; } while (0)

static void cu_demux_free(cu_demux_t *d)
{
    if (d->owns_data) free(d->data);
    free(d->blob.len); free(d->blob.off); free(d->blob.data);
    free(d->pkt_page); free(d->sample_off);
    memset(d, 0, sizeof(*d));
}

static void cu_chains2_free(cu_chains2_t *c)
{
    free(c->first); free(c->npkts); free(c->trim); free(c->keep);
    memset(c, 0, sizeof(*c));
}

/* Parse OGG-Opus stream from a non-owning memory view (zero full-file copy). */
static int cu_demux_view(const unsigned char *data, uint64_t fsz, cu_demux_t *d,
                         char *err, size_t errsz)
{
    memset(d, 0, sizeof(*d));
    uint64_t *span_off = NULL; uint32_t *span_len = NULL; uint8_t *span_done = NULL;
    uint32_t *span_page = NULL;
    int64_t *page_granule = NULL; int64_t *page_pkt_end = NULL;
    uint32_t n_spans = 0, cap_spans = 0, n_pages = 0, cap_pages = 0;

    if (fsz == 0 || !data) { snprintf(err, errsz, "empty stream"); return 0; }
    d->data = (unsigned char *)data;
    d->owns_data = 0;
    d->file_bytes = fsz;

    uint64_t pos = 0, n = fsz;
    while (pos + 27 <= n) {
        uint64_t idx;
        /* Fast path: consecutive valid OGG pages start right at `pos` */
        if (data[pos] == 'O' && data[pos + 1] == 'g' && data[pos + 2] == 'g' && data[pos + 3] == 'S') {
            idx = pos;
        } else {
            const unsigned char *hit = (const unsigned char *)memmem(data + pos, (size_t)(n - pos), "OggS", 4);
            if (!hit) break;
            idx = (uint64_t)(hit - data);
            if (idx + 27 > n) break;
        }
        int64_t granule; memcpy(&granule, data + idx + 6, 8);
        uint8_t nsegs = data[idx + 26];
        const unsigned char *seg_table = data + idx + 27;
        uint64_t body_start = idx + 27 + nsegs;
        if (body_start > n) break;
        uint32_t body_len = 0;
        for (int i = 0; i < nsegs; i++) body_len += seg_table[i];
        if (body_start + body_len > n) break;

        if (n_pages == cap_pages) {
            cap_pages = cap_pages ? cap_pages * 2 : 256;
            page_granule = (int64_t *)realloc(page_granule, 8ull * cap_pages);
            page_pkt_end = (int64_t *)realloc(page_pkt_end, 8ull * cap_pages);
        }
        page_granule[n_pages] = granule;
        page_pkt_end[n_pages] = -1;

        uint64_t off = body_start, run_start = off;
        uint32_t run_len = 0;
        int last_lacing = 0;
        for (int i = 0; i < nsegs; i++) {
            uint8_t lac = seg_table[i];
            run_len += lac;
            last_lacing = lac;
            if (lac < 255) {
                if (n_spans == cap_spans) {
                    cap_spans = cap_spans ? cap_spans * 2 : 1024;
                    span_off = (uint64_t *)realloc(span_off, 8ull * cap_spans);
                    span_len = (uint32_t *)realloc(span_len, 4ull * cap_spans);
                    span_done = (uint8_t *)realloc(span_done, cap_spans);
                    span_page = (uint32_t *)realloc(span_page, 4ull * cap_spans);
                }
                span_off[n_spans] = run_start; span_len[n_spans] = run_len;
                span_done[n_spans] = 1; span_page[n_spans] = n_pages;
                n_spans++;
                run_start += run_len;
                run_len = 0;
            }
        }
        if (run_len > 0 || (nsegs > 0 && last_lacing == 255)) {
            if (n_spans == cap_spans) {
                cap_spans = cap_spans ? cap_spans * 2 : 1024;
                span_off = (uint64_t *)realloc(span_off, 8ull * cap_spans);
                span_len = (uint32_t *)realloc(span_len, 4ull * cap_spans);
                span_done = (uint8_t *)realloc(span_done, cap_spans);
                span_page = (uint32_t *)realloc(span_page, 4ull * cap_spans);
            }
            span_off[n_spans] = run_start; span_len[n_spans] = run_len;
            span_done[n_spans] = 0; span_page[n_spans] = n_pages;
            n_spans++;
        }
        n_pages++;
        pos = body_start + body_len;
    }
    if (n_pages == 0) CU_DMX_ERR("no OGG pages found");
    d->n_pages = n_pages;

    {
        uint32_t n_packets = 0;
        for (uint32_t i = 0; i < n_spans; i++) {
            if (span_done[i]) n_packets++;
        }
        if (n_packets < 2) CU_DMX_ERR("not an OGG Opus stream (fewer than 2 packets)");

        uint32_t *plen = (uint32_t *)malloc(4ull * n_packets);
        uint32_t *ppage = (uint32_t *)malloc(4ull * n_packets);
        uint32_t pi = 0;
        uint64_t acc = 0;
        for (uint32_t i = 0; i < n_spans; i++) {
            acc += span_len[i];
            if (span_done[i]) { plen[pi] = (uint32_t)acc; ppage[pi] = span_page[i]; pi++; acc = 0; }
        }

        if (plen[0] < 19 || span_len[0] < 19 || memcmp(data + span_off[0], "OpusHead", 8) != 0) {
            free(plen); free(ppage);
            CU_DMX_ERR("not an OGG Opus stream (no OpusHead)");
        }
        d->channels = data[span_off[0] + 9];
        d->preskip = data[span_off[0] + 10] | (data[span_off[0] + 11] << 8);
        {
            uint16_t ug = (uint16_t)data[span_off[0] + 16] | ((uint16_t)data[span_off[0] + 17] << 8);
            d->output_gain = (int)(int16_t)ug;
        }

        uint32_t n_audio = n_packets - 2;
        uint64_t audio_bytes = 0;
        for (uint32_t i = 2; i < n_packets; i++) audio_bytes += plen[i];

        d->blob.n_packets = n_audio;
        d->blob.len = (uint32_t *)malloc(4ull * (n_audio ? n_audio : 1));
        d->blob.off = (uint32_t *)malloc(4ull * (n_audio ? n_audio : 1));
        d->blob.data = (unsigned char *)malloc(audio_bytes ? audio_bytes : 1);
        d->blob.data_bytes = audio_bytes;
        d->pkt_page = (uint32_t *)malloc(4ull * (n_audio ? n_audio : 1));
        d->sample_off = (int64_t *)malloc(8ull * (n_audio ? n_audio : 1));

        uint64_t w = 0;
        pi = 0;
        uint64_t pkt_start_w = 0;
        for (uint32_t i = 0; i < n_spans && pi < n_packets; i++) {
            if (pi >= 2) {
                memcpy(d->blob.data + w, data + span_off[i], span_len[i]);
                w += span_len[i];
            }
            if (span_done[i]) {
                if (pi >= 2) {
                    uint32_t ai = pi - 2;
                    d->blob.off[ai] = (uint32_t)pkt_start_w;
                    d->blob.len[ai] = plen[pi];
                    d->pkt_page[ai] = ppage[pi];
                    pkt_start_w = w;
                }
                pi++;
            }
        }
        if (w != audio_bytes) { free(plen); free(ppage); CU_DMX_ERR("internal: blob size mismatch"); }
        free(plen); free(ppage);
    }

    {
        uint32_t n_audio = d->blob.n_packets;
        int64_t cum = 0;
        for (uint32_t k = 0; k < n_audio; k++) {
            d->sample_off[k] = cum;
            cum += cu_dmx_pkt_samples48(d->blob.data + d->blob.off[k], d->blob.len[k]);
        }
        d->toc_total = cum;

        int64_t final_data_page = -1;
        for (uint32_t k = 0; k < n_audio; k++) {
            uint32_t pg = d->pkt_page[k];
            page_pkt_end[pg] = d->sample_off[k]
                + cu_dmx_pkt_samples48(d->blob.data + d->blob.off[k], d->blob.len[k]);
            if ((int64_t)pg > final_data_page) final_data_page = (int64_t)pg;
        }
        int last_dur = n_audio ? cu_dmx_pkt_samples48(
            d->blob.data + d->blob.off[n_audio - 1], d->blob.len[n_audio - 1]) : 0;
        uint32_t checked = 0, match = 0;
        int64_t last_granule = 0;
        int64_t last_gran_page = -1, prev_gran_page = -1;
        for (uint32_t pg = 0; pg < n_pages; pg++) {
            if (page_granule[pg] != -1 && page_granule[pg] > last_granule)
                last_granule = page_granule[pg];
            if (page_granule[pg] == -1 || page_pkt_end[pg] < 0) continue;
            prev_gran_page = last_gran_page;
            last_gran_page = (int64_t)pg;
            checked++;
            if (page_granule[pg] == page_pkt_end[pg]) match++;
            else if ((int64_t)pg == final_data_page
                     && page_pkt_end[pg] - page_granule[pg] >= 0
                     && page_pkt_end[pg] - page_granule[pg] < last_dur)
                match++;
        }
        d->granule_checked = checked;
        d->granule_match = match;
        d->last_granule = last_granule;

        /* Compute end_trim from the final granule-bearing page's local delta
         * (matching ffmpeg libavformat/oggparseopus.c). */
        int64_t end_trim = 0;
        if (last_gran_page >= 0) {
            int64_t lg = page_granule[last_gran_page];
            int64_t prev_g = (prev_gran_page >= 0) ? page_granule[prev_gran_page] : 0;
            int64_t prev_toc = (prev_gran_page >= 0) ? page_pkt_end[prev_gran_page] : 0;
            int64_t tail_toc = d->toc_total - prev_toc;
            int64_t delta_g = lg - prev_g;
            if (delta_g >= 0 && delta_g < tail_toc) {
                end_trim = tail_toc - delta_g;
            }
        }
        if (end_trim < 0 || end_trim > d->toc_total) end_trim = 0;
        d->end_trim = end_trim;
        d->pcm_samples_48k = (d->toc_total - end_trim) - d->preskip;
    }

    free(span_off); free(span_len); free(span_done); free(span_page);
    free(page_granule); free(page_pkt_end);
    return 1;

fail:
    free(span_off); free(span_len); free(span_done); free(span_page);
    free(page_granule); free(page_pkt_end);
    cu_demux_free(d);
    return 0;
}

static int cu_demux_mem(unsigned char *data, uint64_t fsz, cu_demux_t *d,
                        char *err, size_t errsz)
{
    if (!data || fsz == 0) { free(data); snprintf(err, errsz, "empty stream"); return 0; }
    if (!cu_demux_view(data, fsz, d, err, errsz)) {
        free(data);
        return 0;
    }
    d->data = data;
    d->owns_data = 1;
    return 1;
}

#undef CU_DMX_ERR
#endif /* CUOPUS_DEMUX_H */
