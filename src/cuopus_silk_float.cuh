/* cuopus_silk_float.cuh — single-TU include of SILK decode path under !FIXED_POINT */
#ifndef CUOPUS_SILK_FLOAT_CUH
#define CUOPUS_SILK_FLOAT_CUH

#if !defined(CUOPUS_CUDA) && !defined(CUOPUS_HOSTPORT)
#error "compile with -DCUOPUS_CUDA or -DCUOPUS_HOSTPORT"
#endif

#include "gen_float/celt/entdec.c"
#include "gen_float/celt/entcode.c"
#include "gen_float/celt/entenc.c"

#include "gen_float/silk/tables_gain.c"
#include "gen_float/silk/tables_LTP.c"
#include "gen_float/silk/tables_NLSF_CB_NB_MB.c"
#include "gen_float/silk/tables_NLSF_CB_WB.c"
#include "gen_float/silk/tables_other.c"
#include "gen_float/silk/tables_pitch_lag.c"
#include "gen_float/silk/tables_pulses_per_block.c"
#include "gen_float/silk/pitch_est_tables.c"
#include "gen_float/silk/table_LSF_cos.c"
#include "gen_float/silk/resampler_rom.c"

#include "gen_float/silk/lin2log.c"
#include "gen_float/silk/log2lin.c"
#include "gen_float/silk/sort.c"
#include "gen_float/silk/sum_sqr_shift.c"
#include "gen_float/silk/bwexpander.c"
#include "gen_float/silk/bwexpander_32.c"
#include "gen_float/silk/LPC_analysis_filter.c"
#include "gen_float/silk/LPC_fit.c"
#include "gen_float/silk/LPC_inv_pred_gain.c"

#include "gen_float/silk/NLSF_unpack.c"
#include "gen_float/silk/NLSF_stabilize.c"
#include "gen_float/silk/NLSF_decode.c"
#undef QA
#include "gen_float/silk/NLSF2A.c"

#include "gen_float/silk/resampler.c"
#include "gen_float/silk/resampler_down2.c"
#include "gen_float/silk/resampler_down2_3.c"
#include "gen_float/silk/resampler_private_AR2.c"
#include "gen_float/silk/resampler_private_down_FIR.c"
#include "gen_float/silk/resampler_private_IIR_FIR.c"
#include "gen_float/silk/resampler_private_up2_HQ.c"

#include "gen_float/silk/gain_quant.c"
#include "gen_float/silk/shell_coder.c"
#include "gen_float/silk/code_signs.c"
#include "gen_float/silk/decode_pitch.c"
#include "gen_float/silk/decode_indices.c"
#include "gen_float/silk/decode_parameters.c"
#include "gen_float/silk/decode_pulses.c"
#include "gen_float/silk/decode_core.c"
#include "gen_float/silk/CNG.c"
#include "gen_float/silk/PLC.c"
#include "gen_float/silk/decoder_set_fs.c"
#include "gen_float/silk/init_decoder.c"
#include "gen_float/silk/decode_frame.c"
#include "gen_float/silk/stereo_decode_pred.c"
#include "gen_float/silk/stereo_MS_to_LR.c"
#include "gen_float/silk/dec_API.c"

#endif /* CUOPUS_SILK_FLOAT_CUH */
