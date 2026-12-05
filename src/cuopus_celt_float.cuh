/* cuopus_celt_float.cuh — single-TU include of CELT decode path under !FIXED_POINT */
#ifndef CUOPUS_CELT_FLOAT_CUH
#define CUOPUS_CELT_FLOAT_CUH

#ifndef CUOPUS_SILK_FLOAT_CUH
#error "include cuopus_silk_float.cuh first"
#endif

#undef QA
#define CELT_DECODER_C

#include "gen_float/celt/mathops.c"
#include "gen_float/celt/laplace.c"
#include "gen_float/celt/cwrs.c"
#include "gen_float/celt/vq.c"
#include "gen_float/celt/pitch.c"
#include "gen_float/celt/celt_lpc.c"
#include "gen_float/celt/kiss_fft.c"
#include "gen_float/celt/mdct.c"
#include "gen_float/celt/modes.c"          /* pulls static_modes_float.h */
#include "gen_float/celt/quant_bands.c"
#define CUOPUS_BANDS_MODE 0
#include "gen_float/celt/rate.c"
#include "gen_float/celt/bands.c"
#include "gen_float/celt/celt.c"
#include "gen_float/celt/celt_decoder.c"

#endif /* CUOPUS_CELT_FLOAT_CUH */
