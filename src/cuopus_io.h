/* cuopus shared packet/chain structs (from upstream Kaption-AI/cuopus, BSD 3-Clause). */
#ifndef CUOPUS_IO_H
#define CUOPUS_IO_H

#include <stdint.h>

#define CUOPUS_SKIPPED 0xFFFFFFFFu

typedef struct {
    uint32_t n_packets;
    uint32_t *len;
    uint32_t *off;          /* byte offset of each packet within data */
    unsigned char *data;    /* concatenated packet bytes */
    uint64_t data_bytes;
} cu_blob;

typedef struct {
    uint32_t n_chains;
    uint32_t *first;
    uint32_t *npkts;
} cu_chains;

#endif /* CUOPUS_IO_H */
