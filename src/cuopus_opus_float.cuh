/* cuopus_opus_float.cuh — Floating-point (!FIXED_POINT) libopus 1.5.2 device decoder
 * (SILK + Hybrid + CELT + transition + redundancy + OpusHead output_gain + optional soft_clip).
 *
 * Matches CPU libsndfile / soundfile.read(dtype="float32") which calls opus_decode_float
 * (opus_decode_native with soft_clip=0), avoiding 16-bit integer rounding of quiet tails (< -96.3 dBFS)
 * and avoiding [-1, +1] saturation clipping of inter-sample peaks.
 */
#ifndef CUOPUS_OPUS_FLOAT_CUH
#define CUOPUS_OPUS_FLOAT_CUH

#ifdef FIXED_POINT
#error "cuopus_opus_float.cuh must be compiled WITHOUT FIXED_POINT defined"
#endif

#define MODE_SILK_ONLY 1000
#define MODE_HYBRID    1001
#define MODE_CELT_ONLY 1002

#include "gen_float/opus_parse_gen.inc"

CUOPUS_DEVFN static int cu_celt_set_start_band(CELTDecoder *cst, opus_int32 value)
{
    if (value < 0 || value >= cst->mode->nbEBands) return OPUS_BAD_ARG;
    cst->start = value;
    return OPUS_OK;
}

CUOPUS_DEVFN static int cu_celt_set_end_band(CELTDecoder *cst, opus_int32 value)
{
    if (value < 1 || value > cst->mode->nbEBands) return OPUS_BAD_ARG;
    cst->end = value;
    return OPUS_OK;
}

CUOPUS_DEVFN static int cu_celt_set_channels(CELTDecoder *cst, opus_int32 value)
{
    if (value < 1 || value > 2) return OPUS_BAD_ARG;
    cst->stream_channels = value;
    return OPUS_OK;
}

CUOPUS_DEVFN static int cu_celt_set_signalling(CELTDecoder *cst, opus_int32 value)
{
    cst->signalling = value;
    return OPUS_OK;
}

CUOPUS_DEVFN static opus_uint32 cu_celt_get_final_range(const CELTDecoder *cst)
{
    return cst->rng;
}

CUOPUS_DEVFN static const CELTMode *cu_celt_get_mode(const CELTDecoder *cst)
{
    return cst->mode;
}

#define CUOPUS_CELT_OVERLAP 120
#define CUOPUS_CELT_NBEBANDS 21
/* Note: in !FIXED_POINT, celt_sig and opus_val16 are both float (4 bytes). */
#define CUOPUS_CELT_DEC_BLOB (sizeof(struct OpusCustomDecoder) \
      + (2*(DECODE_BUFFER_SIZE+CUOPUS_CELT_OVERLAP)-1)*sizeof(celt_sig) \
      + 2*CELT_LPC_ORDER*sizeof(opus_val16) \
      + 4*2*CUOPUS_CELT_NBEBANDS*sizeof(opus_val16))

typedef struct {
    silk_decoder          silk;
    silk_DecControlStruct DecControl;
    int          channels;
    opus_int32   Fs;
    int          decode_gain;
    int          complexity;
    int          arch;
    int          stream_channels;
    int          bandwidth;
    int          mode;
    int          prev_mode;
    int          frame_size;
    int          prev_redundancy;
    int          last_packet_duration;
    opus_val16   softclip_mem[2];
    opus_uint32  rangeFinal;
    union { double align8; char blob[CUOPUS_CELT_DEC_BLOB]; } celt;
} cu_opus_decoder;

CUOPUS_DEVFN_NOINL static int cu_opus_decoder_init(cu_opus_decoder *st, opus_int32 Fs, int channels, int decode_gain)
{
    if ((Fs != 48000 && Fs != 24000 && Fs != 16000 && Fs != 12000 && Fs != 8000)
        || (channels != 1 && channels != 2))
        return OPUS_BAD_ARG;
    memset(st, 0, sizeof(*st));
    st->stream_channels = st->channels = channels;
    st->complexity = 0;
    st->Fs = Fs;
    st->decode_gain = decode_gain;
    st->DecControl.API_sampleRate = st->Fs;
    st->DecControl.nChannelsAPI = st->channels;
    if (silk_InitDecoder(&st->silk))
        return OPUS_INTERNAL_ERROR;
    {
        const CELTMode *mode = opus_custom_mode_create(48000, 960, NULL);
        CELTDecoder *celt_dec = (CELTDecoder *)st->celt.blob;
        if (mode == NULL || opus_custom_decoder_get_size(mode, channels) > (int)sizeof(st->celt))
            return OPUS_INTERNAL_ERROR;
        if (celt_decoder_init(celt_dec, Fs, channels) != OPUS_OK)
            return OPUS_INTERNAL_ERROR;
        cu_celt_set_signalling(celt_dec, 0);
    }
    st->prev_mode = 0;
    st->frame_size = Fs / 400;
    st->arch = 0;
    return OPUS_OK;
}

/* PLC / transition specialization (data == NULL) for !FIXED_POINT */
CUOPUS_DEVFN_NOINL static int cu_opus_plc_frame_float(cu_opus_decoder *st, float *pcm, int frame_size)
{
    void *silk_dec;
    CELTDecoder *celt_dec;
    int i, silk_ret = 0, celt_ret = 0;
    ec_dec dec;
    opus_int32 silk_frame_size;
    int pcm_silk_size;
    VARDECL(opus_int16, pcm_silk);
    int audiosize;
    int mode;
    int start_band;
    int redundancy = 0;
    int celt_to_silk = 0;
    int F2_5, F5, F10, F20;
    const int celt_accum = 0;
    ALLOC_STACK;

    silk_dec = &st->silk;
    celt_dec = (CELTDecoder *)st->celt.blob;
    F20 = st->Fs / 50;
    F10 = F20 >> 1;
    F5 = F10 >> 1;
    F2_5 = F5 >> 1;
    if (frame_size < F2_5) {
        RESTORE_STACK;
        return OPUS_BUFFER_TOO_SMALL;
    }

    audiosize = frame_size;
    mode = st->prev_redundancy ? MODE_CELT_ONLY : st->prev_mode;
    if (mode == 0) {
        for (i = 0; i < audiosize * st->channels; i++)
            pcm[i] = 0.0f;
        RESTORE_STACK;
        return audiosize;
    }
    if (audiosize > F20) {
        RESTORE_STACK;
        return OPUS_INTERNAL_ERROR;
    } else if (audiosize < F20) {
        if (audiosize > F10)
            audiosize = F10;
        else if (mode != MODE_SILK_ONLY && audiosize > F5 && audiosize < F10)
            audiosize = F5;
    }

    frame_size = audiosize;
    pcm_silk_size = (mode != MODE_CELT_ONLY) ? IMAX(F10, frame_size) * st->channels : ALLOC_NONE;
    ALLOC(pcm_silk, pcm_silk_size, opus_int16);

    if (mode != MODE_CELT_ONLY) {
        int lost_flag = 1, decoded_samples = 0;
        opus_int16 *pcm_ptr = pcm_silk;
        if (st->prev_mode == MODE_CELT_ONLY)
            silk_ResetDecoder(silk_dec);
        st->DecControl.payloadSize_ms = IMAX(10, 1000 * audiosize / st->Fs);
        st->DecControl.enable_deep_plc = st->complexity >= 5;
        do {
            int first_frame = decoded_samples == 0;
            silk_ret = silk_Decode(silk_dec, &st->DecControl, lost_flag, first_frame, &dec, pcm_ptr, &silk_frame_size, st->arch);
            if (silk_ret) {
                silk_frame_size = frame_size;
                for (i = 0; i < frame_size * st->channels; i++)
                    pcm_ptr[i] = 0;
            }
            pcm_ptr += silk_frame_size * st->channels;
            decoded_samples += silk_frame_size;
        } while (decoded_samples < frame_size);
    }

    start_band = (mode != MODE_CELT_ONLY) ? 17 : 0;
    cu_celt_set_channels(celt_dec, st->stream_channels);
    cu_celt_set_start_band(celt_dec, start_band);

    if (mode != MODE_SILK_ONLY) {
        int celt_frame_size = IMIN(F20, frame_size);
        if (mode != st->prev_mode && st->prev_mode > 0 && !st->prev_redundancy)
            cuopus_celt_reset_state(celt_dec);
        celt_ret = celt_decode_with_ec(celt_dec, NULL, 0, pcm, celt_frame_size, &dec, celt_accum);
    } else {
        unsigned char silence[2] = {0xFF, 0xFF};
        for (i = 0; i < frame_size * st->channels; i++)
            pcm[i] = 0.0f;
        if (st->prev_mode == MODE_HYBRID && !(redundancy && celt_to_silk && st->prev_redundancy)) {
            cu_celt_set_start_band(celt_dec, 0);
            celt_decode_with_ec(celt_dec, silence, 2, pcm, F2_5, NULL, celt_accum);
        }
    }

    if (mode != MODE_CELT_ONLY) {
        for (i = 0; i < frame_size * st->channels; i++)
            pcm[i] = pcm[i] + (1.f / 32768.f) * (float)pcm_silk[i];
    }

    if (st->decode_gain) {
        float gain = celt_exp2(6.48814081e-4f * (float)st->decode_gain);
        for (i = 0; i < frame_size * st->channels; i++)
            pcm[i] *= gain;
    }

    st->rangeFinal = 0;
    st->prev_mode = mode;
    st->prev_redundancy = 0;

    RESTORE_STACK;
    return celt_ret < 0 ? celt_ret : audiosize;
}

/* [opus_decoder.c opus_decode_frame] for !FIXED_POINT */
CUOPUS_DEVFN_NOINL static int cu_opus_decode_frame_float(
    cu_opus_decoder *st, const unsigned char *data, opus_int32 len,
    float *pcm, int frame_size, int decode_fec)
{
    void *silk_dec;
    CELTDecoder *celt_dec;
    int i, silk_ret = 0, celt_ret = 0;
    ec_dec dec;
    opus_int32 silk_frame_size;
    int pcm_silk_size;
    VARDECL(opus_int16, pcm_silk);
    int pcm_transition_silk_size;
    VARDECL(float, pcm_transition_silk);
    int pcm_transition_celt_size;
    VARDECL(float, pcm_transition_celt);
    float *pcm_transition = NULL;
    int redundant_audio_size;
    VARDECL(float, redundant_audio);

    int audiosize;
    int mode;
    int bandwidth;
    int transition = 0;
    int start_band;
    int redundancy = 0;
    int redundancy_bytes = 0;
    int celt_to_silk = 0;
    int c;
    int F2_5, F5, F10, F20;
    const opus_val16 *window;
    opus_uint32 redundant_rng = 0;
    const int celt_accum = 0;
    ALLOC_STACK;

    silk_dec = &st->silk;
    celt_dec = (CELTDecoder *)st->celt.blob;
    F20 = st->Fs / 50;
    F10 = F20 >> 1;
    F5 = F10 >> 1;
    F2_5 = F5 >> 1;
    if (frame_size < F2_5) {
        RESTORE_STACK;
        return OPUS_BUFFER_TOO_SMALL;
    }
    frame_size = IMIN(frame_size, st->Fs / 25 * 3);
    if (len <= 1) {
        data = NULL;
        frame_size = IMIN(frame_size, st->frame_size);
    }
    if (data == NULL) {
        audiosize = frame_size;
        if (audiosize > F20) {
            do {
                int ret = cu_opus_plc_frame_float(st, pcm, IMIN(audiosize, F20));
                if (ret < 0) { RESTORE_STACK; return ret; }
                pcm += ret * st->channels;
                audiosize -= ret;
            } while (audiosize > 0);
            RESTORE_STACK;
            return frame_size;
        }
        {
            int ret = cu_opus_plc_frame_float(st, pcm, audiosize);
            RESTORE_STACK;
            return ret;
        }
    }

    audiosize = st->frame_size;
    mode = st->mode;
    bandwidth = st->bandwidth;
    ec_dec_init(&dec, (unsigned char *)data, len);

    pcm_transition_silk_size = ALLOC_NONE;
    pcm_transition_celt_size = ALLOC_NONE;
    if (data != NULL && st->prev_mode > 0 && (
        (mode == MODE_CELT_ONLY && st->prev_mode != MODE_CELT_ONLY && !st->prev_redundancy)
     || (mode != MODE_CELT_ONLY && st->prev_mode == MODE_CELT_ONLY)))
    {
        transition = 1;
        if (mode == MODE_CELT_ONLY)
            pcm_transition_celt_size = F5 * st->channels;
        else
            pcm_transition_silk_size = F5 * st->channels;
    }
    ALLOC(pcm_transition_celt, pcm_transition_celt_size, float);
    if (transition && mode == MODE_CELT_ONLY) {
        pcm_transition = pcm_transition_celt;
        cu_opus_plc_frame_float(st, pcm_transition, IMIN(F5, audiosize));
    }
    if (audiosize > frame_size) {
        RESTORE_STACK;
        return OPUS_BAD_ARG;
    } else {
        frame_size = audiosize;
    }

    pcm_silk_size = (mode != MODE_CELT_ONLY) ? IMAX(F10, frame_size) * st->channels : ALLOC_NONE;
    ALLOC(pcm_silk, pcm_silk_size, opus_int16);

    /* SILK processing */
    if (mode != MODE_CELT_ONLY) {
        int lost_flag, decoded_samples;
        opus_int16 *pcm_ptr = pcm_silk;
        if (st->prev_mode == MODE_CELT_ONLY)
            silk_ResetDecoder(silk_dec);
        st->DecControl.payloadSize_ms = IMAX(10, 1000 * audiosize / st->Fs);
        if (data != NULL) {
            st->DecControl.nChannelsInternal = st->stream_channels;
            if (mode == MODE_SILK_ONLY) {
                if (bandwidth == OPUS_BANDWIDTH_NARROWBAND) st->DecControl.internalSampleRate = 8000;
                else if (bandwidth == OPUS_BANDWIDTH_MEDIUMBAND) st->DecControl.internalSampleRate = 12000;
                else st->DecControl.internalSampleRate = 16000;
            } else {
                st->DecControl.internalSampleRate = 16000;
            }
        }
        st->DecControl.enable_deep_plc = st->complexity >= 5;
        lost_flag = data == NULL ? 1 : 2 * !!decode_fec;
        decoded_samples = 0;
        do {
            int first_frame = decoded_samples == 0;
            silk_ret = silk_Decode(silk_dec, &st->DecControl, lost_flag, first_frame, &dec, pcm_ptr, &silk_frame_size, st->arch);
            if (silk_ret) {
                if (lost_flag) {
                    silk_frame_size = frame_size;
                    for (i = 0; i < frame_size * st->channels; i++) pcm_ptr[i] = 0;
                } else {
                    RESTORE_STACK;
                    return OPUS_INTERNAL_ERROR;
                }
            }
            pcm_ptr += silk_frame_size * st->channels;
            decoded_samples += silk_frame_size;
        } while (decoded_samples < frame_size);
    }

    start_band = 0;
    if (!decode_fec && mode != MODE_CELT_ONLY && data != NULL
        && ec_tell(&dec) + 17 + 20 * (mode == MODE_HYBRID) <= 8 * len)
    {
        if (mode == MODE_HYBRID)
            redundancy = ec_dec_bit_logp(&dec, 12);
        else
            redundancy = 1;
        if (redundancy) {
            celt_to_silk = ec_dec_bit_logp(&dec, 1);
            redundancy_bytes = mode == MODE_HYBRID ?
                (opus_int32)ec_dec_uint(&dec, 256) + 2 :
                len - ((ec_tell(&dec) + 7) >> 3);
            len -= redundancy_bytes;
            if (len * 8 < ec_tell(&dec)) {
                len = 0;
                redundancy_bytes = 0;
                redundancy = 0;
            }
            dec.storage -= redundancy_bytes;
        }
    }
    if (mode != MODE_CELT_ONLY)
        start_band = 17;

    if (redundancy) {
        transition = 0;
        pcm_transition_silk_size = ALLOC_NONE;
    }
    ALLOC(pcm_transition_silk, pcm_transition_silk_size, float);
    if (transition && mode != MODE_CELT_ONLY) {
        pcm_transition = pcm_transition_silk;
        cu_opus_plc_frame_float(st, pcm_transition, IMIN(F5, audiosize));
    }

    if (bandwidth) {
        int endband = 21;
        switch (bandwidth) {
        case OPUS_BANDWIDTH_NARROWBAND: endband = 13; break;
        case OPUS_BANDWIDTH_MEDIUMBAND:
        case OPUS_BANDWIDTH_WIDEBAND: endband = 17; break;
        case OPUS_BANDWIDTH_SUPERWIDEBAND: endband = 19; break;
        case OPUS_BANDWIDTH_FULLBAND: endband = 21; break;
        default: break;
        }
        cu_celt_set_end_band(celt_dec, endband);
    }
    cu_celt_set_channels(celt_dec, st->stream_channels);

    redundant_audio_size = redundancy ? F5 * st->channels : ALLOC_NONE;
    ALLOC(redundant_audio, redundant_audio_size, float);

    if (redundancy && celt_to_silk) {
        cu_celt_set_start_band(celt_dec, 0);
        celt_decode_with_ec(celt_dec, data + len, redundancy_bytes, redundant_audio, F5, NULL, 0);
        redundant_rng = cu_celt_get_final_range(celt_dec);
    }

    cu_celt_set_start_band(celt_dec, start_band);

    if (mode != MODE_SILK_ONLY) {
        int celt_frame_size = IMIN(F20, frame_size);
        if (mode != st->prev_mode && st->prev_mode > 0 && !st->prev_redundancy)
            cuopus_celt_reset_state(celt_dec);
        celt_ret = celt_decode_with_ec(celt_dec, decode_fec ? NULL : data, len, pcm, celt_frame_size, &dec, celt_accum);
    } else {
        unsigned char silence[2] = {0xFF, 0xFF};
        for (i = 0; i < frame_size * st->channels; i++)
            pcm[i] = 0.0f;
        if (st->prev_mode == MODE_HYBRID && !(redundancy && celt_to_silk && st->prev_redundancy)) {
            cu_celt_set_start_band(celt_dec, 0);
            celt_decode_with_ec(celt_dec, silence, 2, pcm, F2_5, NULL, celt_accum);
        }
    }

    if (mode != MODE_CELT_ONLY) {
        for (i = 0; i < frame_size * st->channels; i++)
            pcm[i] = pcm[i] + (1.f / 32768.f) * (float)pcm_silk[i];
    }

    {
        const CELTMode *celt_mode = cu_celt_get_mode(celt_dec);
        window = celt_mode->window;
    }

    if (redundancy && !celt_to_silk) {
        cuopus_celt_reset_state(celt_dec);
        cu_celt_set_start_band(celt_dec, 0);
        celt_decode_with_ec(celt_dec, data + len, redundancy_bytes, redundant_audio, F5, NULL, 0);
        redundant_rng = cu_celt_get_final_range(celt_dec);
        smooth_fade(pcm + st->channels * (frame_size - F2_5), redundant_audio + st->channels * F2_5,
                    pcm + st->channels * (frame_size - F2_5), F2_5, st->channels, window, st->Fs);
    }
    if (redundancy && celt_to_silk && (st->prev_mode != MODE_SILK_ONLY || st->prev_redundancy)) {
        for (c = 0; c < st->channels; c++) {
            for (i = 0; i < F2_5; i++)
                pcm[st->channels * i + c] = redundant_audio[st->channels * i + c];
        }
        smooth_fade(redundant_audio + st->channels * F2_5, pcm + st->channels * F2_5,
                    pcm + st->channels * F2_5, F2_5, st->channels, window, st->Fs);
    }
    if (transition) {
        if (audiosize >= F5) {
            for (i = 0; i < st->channels * F2_5; i++)
                pcm[i] = pcm_transition[i];
            smooth_fade(pcm_transition + st->channels * F2_5, pcm + st->channels * F2_5,
                        pcm + st->channels * F2_5, F2_5, st->channels, window, st->Fs);
        } else {
            smooth_fade(pcm_transition, pcm, pcm, F2_5, st->channels, window, st->Fs);
        }
    }

    if (st->decode_gain) {
        float gain = celt_exp2(6.48814081e-4f * (float)st->decode_gain);
        for (i = 0; i < frame_size * st->channels; i++)
            pcm[i] *= gain;
    }

    if (len <= 1)
        st->rangeFinal = 0;
    else
        st->rangeFinal = dec.rng ^ redundant_rng;

    st->prev_mode = mode;
    st->prev_redundancy = redundancy && !celt_to_silk;

    RESTORE_STACK;
    return celt_ret < 0 ? celt_ret : audiosize;
}

/* [opus_decoder.c opus_decode_native] with decode_fec==0, self_delimited==0 */
CUOPUS_DEVFN_NOINL static int cu_opus_decode_float(
    cu_opus_decoder *st, const unsigned char *data,
    opus_int32 len, float *pcm, int frame_size, int soft_clip)
{
    int i, nb_samples;
    int count, offset;
    unsigned char toc;
    int packet_frame_size, packet_bandwidth, packet_mode, packet_stream_channels;
    opus_int16 size[48];

    if (len == 0 || data == NULL) {
        int pcm_count = 0;
        int F20 = st->Fs / 50;
        if (frame_size % (st->Fs / 400) != 0)
            return OPUS_BAD_ARG;
        do {
            int ret = cu_opus_decode_frame_float(st, NULL, 0, pcm + pcm_count * st->channels, IMIN(frame_size - pcm_count, F20), 0);
            if (ret < 0) return ret;
            pcm_count += ret;
        } while (pcm_count < frame_size);
        st->last_packet_duration = pcm_count;
        return pcm_count;
    } else if (len < 0) {
        return OPUS_BAD_ARG;
    }

    packet_mode = opus_packet_get_mode(data);
    packet_bandwidth = opus_packet_get_bandwidth(data);
    packet_frame_size = opus_packet_get_samples_per_frame(data, st->Fs);
    packet_stream_channels = opus_packet_get_nb_channels(data);

    count = opus_packet_parse_impl(data, len, 0, &toc, NULL, size, &offset, NULL, NULL, NULL);
    if (count < 0) return count;

    data += offset;
    if (count * packet_frame_size > frame_size)
        return OPUS_BUFFER_TOO_SMALL;

    st->mode = packet_mode;
    st->bandwidth = packet_bandwidth;
    st->frame_size = packet_frame_size;
    st->stream_channels = packet_stream_channels;

    nb_samples = 0;
    for (i = 0; i < count; i++) {
        int ret = cu_opus_decode_frame_float(st, data, size[i], pcm + nb_samples * st->channels, frame_size - nb_samples, 0);
        if (ret < 0) return ret;
        data += size[i];
        nb_samples += ret;
    }
    st->last_packet_duration = nb_samples;
    if (soft_clip)
        opus_pcm_soft_clip(pcm, nb_samples, st->channels, st->softclip_mem);
    else
        st->softclip_mem[0] = st->softclip_mem[1] = 0.0f;
    return nb_samples;
}

#endif /* CUOPUS_OPUS_FLOAT_CUH */
