#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_celt_enc_float.py — Mechanical generator for the floating-point (!FIXED_POINT)
CUDA CELT Fullband encoder (`build_gen/celt_encoder_float.cuh`) from vendor/opus-1.5.2.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import port_silk as PS  # noqa: E402

VENDOR = os.path.join(ROOT, "vendor", "opus-1.5.2")
SRC = os.path.join(VENDOR, "celt", "celt_encoder.c")
DST_DIR = os.path.join(ROOT, "build_gen")
DST = os.path.join(DST_DIR, "celt_encoder_float.cuh")

ENC_RESET_HELPER = r"""
int cuopus_celt_enc_reset_state(CELTEncoder * OPUS_RESTRICT st)
{
   int i;
   opus_val16 *oldBandE, *oldLogE, *oldLogE2;
   oldBandE = (opus_val16*)(st->in_mem+st->channels*(st->mode->overlap+COMBFILTER_MAXPERIOD));
   oldLogE = oldBandE + st->channels*st->mode->nbEBands;
   oldLogE2 = oldLogE + st->channels*st->mode->nbEBands;
   OPUS_CLEAR((char*)&st->ENCODER_RESET_START,
         opus_custom_encoder_get_size(st->mode, st->channels)-
         ((char*)&st->ENCODER_RESET_START - (char*)st));
   for (i=0;i<st->channels*st->mode->nbEBands;i++)
      oldLogE[i]=oldLogE2[i]=-QCONST16(28.f,DB_SHIFT);
   st->vbr_offset = 0;
   st->delayedIntra = 1;
   st->spread_decision = SPREAD_NORMAL;
   st->tonal_average = 256;
   st->hf_average = 0;
   st->tapset_decision = 0;
   return OPUS_OK;
}
"""


def main():
    os.makedirs(DST_DIR, exist_ok=True)
    with open(SRC, encoding="utf-8") as f:
        text = f.read()

    a = "static int opus_custom_encoder_init_arch("
    assert a in text
    text = text.replace(a, ENC_RESET_HELPER + "\n" + a, 1)

    b = "   opus_custom_encoder_ctl(st, OPUS_RESET_STATE);"
    assert b in text
    text = text.replace(b, "   cuopus_celt_enc_reset_state(st);", 1)

    c = "int opus_custom_encoder_ctl(CELTEncoder * OPUS_RESTRICT st, int request, ...)"
    assert c in text
    text = text.replace(c, "#ifndef CUOPUS_CUDA\n" + c, 1)

    d = "   return OPUS_UNIMPLEMENTED;\n}"
    assert d in text
    text = text.replace(d, d + "\n#endif /* !CUOPUS_CUDA */", 1)

    pf_field_anchor = "   int arch;\n"
    assert pf_field_anchor in text
    text = text.replace(
        pf_field_anchor,
        "   int arch;\n   const struct CuopusPitchPrecomp *cuopus_pf_pre;\n",
        1,
    )

    pf_orig = """   ALLOC(_pre, CC*(N+COMBFILTER_MAXPERIOD), celt_sig);

   pre[0] = _pre;
   pre[1] = _pre + (N+COMBFILTER_MAXPERIOD);


   c=0; do {
      OPUS_COPY(pre[c], prefilter_mem+c*COMBFILTER_MAXPERIOD, COMBFILTER_MAXPERIOD);
      OPUS_COPY(pre[c]+COMBFILTER_MAXPERIOD, in+c*(N+overlap)+overlap, N);
   } while (++c<CC);

   if (enabled)
   {
      VARDECL(opus_val16, pitch_buf);
      ALLOC(pitch_buf, (COMBFILTER_MAXPERIOD+N)>>1, opus_val16);

      pitch_downsample(pre, pitch_buf, COMBFILTER_MAXPERIOD+N, CC, st->arch);
      /* Don't search for the fir last 1.5 octave of the range because
         there's too many false-positives due to short-term correlation */
      pitch_search(pitch_buf+(COMBFILTER_MAXPERIOD>>1), pitch_buf, N,
            COMBFILTER_MAXPERIOD-3*COMBFILTER_MINPERIOD, &pitch_index,
            st->arch);
      pitch_index = COMBFILTER_MAXPERIOD-pitch_index;

      gain1 = remove_doubling(pitch_buf, COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD,
            N, &pitch_index, st->prefilter_period, st->prefilter_gain, st->arch);
      if (pitch_index > COMBFILTER_MAXPERIOD-2)
         pitch_index = COMBFILTER_MAXPERIOD-2;"""

    pf_fast = """   int pre_ready = 0;
   pre[0] = NULL;
   pre[1] = NULL;

   if (enabled)
   {
      if (st->cuopus_pf_pre != NULL && st->cuopus_pf_pre->valid)
      {
         const struct CuopusPitchPrecomp *pfp = st->cuopus_pf_pre;
         int T0 = (int)pfp->T0;
         int T = T0;
         int best_k = 1;
         int prev_p = st->prefilter_period / 2;
         opus_val16 prev_g = st->prefilter_gain;
         opus_val32 xx = pfp->xx;
         opus_val32 best_xy = pfp->xy0;
         opus_val32 best_yy = pfp->yy0;
         opus_val16 g0 = best_xy / celt_sqrt(1.f + xx * best_yy);
         opus_val16 g = g0;
         int k;
         for (k = 2; k <= 15; k++)
         {
            int T1 = (2 * T0 + k) / (2 * k);
            opus_val32 xy, yy;
            opus_val16 g1, cont, thresh;
            if (T1 < COMBFILTER_MINPERIOD / 2)
               break;
            xy = pfp->xy_cand[k - 2];
            yy = pfp->yy_cand[k - 2];
            g1 = xy / celt_sqrt(1.f + xx * yy);
            if (abs(T1 - prev_p) <= 1)
               cont = prev_g;
            else if (abs(T1 - prev_p) <= 2 && 5 * k * k < T0)
               cont = .5f * prev_g;
            else
               cont = 0.f;
            thresh = MAX16(.3f, .7f * g0 - cont);
            if (T1 < 3 * (COMBFILTER_MINPERIOD / 2))
               thresh = MAX16(.4f, .85f * g0 - cont);
            else if (T1 < 2 * (COMBFILTER_MINPERIOD / 2))
               thresh = MAX16(.5f, .9f * g0 - cont);
            if (g1 > thresh)
            {
               best_xy = xy;
               best_yy = yy;
               T = T1;
               best_k = k;
               g = g1;
            }
         }
         best_xy = MAX32(0.f, best_xy);
         gain1 = (best_yy <= best_xy) ? Q15ONE : (best_xy / (best_yy + 1.f));
         {
            opus_val32 xc0 = pfp->xc_m1[best_k - 1];
            opus_val32 xc1 = pfp->xc_0[best_k - 1];
            opus_val32 xc2 = pfp->xc_p1[best_k - 1];
            int offset = 0;
            if ((xc2 - xc0) > .7f * (xc1 - xc0))
               offset = 1;
            else if ((xc0 - xc2) > .7f * (xc1 - xc2))
               offset = -1;
            if (gain1 > g)
               gain1 = g;
            pitch_index = 2 * T + offset;
            if (pitch_index < COMBFILTER_MINPERIOD)
               pitch_index = COMBFILTER_MINPERIOD;
         }
      } else {
         VARDECL(opus_val16, pitch_buf);
         ALLOC(_pre, CC*(N+COMBFILTER_MAXPERIOD), celt_sig);
         pre[0] = _pre;
         pre[1] = _pre + (N+COMBFILTER_MAXPERIOD);
         c=0; do {
            OPUS_COPY(pre[c], prefilter_mem+c*COMBFILTER_MAXPERIOD, COMBFILTER_MAXPERIOD);
            OPUS_COPY(pre[c]+COMBFILTER_MAXPERIOD, in+c*(N+overlap)+overlap, N);
         } while (++c<CC);
         pre_ready = 1;

         ALLOC(pitch_buf, (COMBFILTER_MAXPERIOD+N)>>1, opus_val16);
         pitch_downsample(pre, pitch_buf, COMBFILTER_MAXPERIOD+N, CC, st->arch);
         pitch_search(pitch_buf+(COMBFILTER_MAXPERIOD>>1), pitch_buf, N,
               COMBFILTER_MAXPERIOD-3*COMBFILTER_MINPERIOD, &pitch_index,
               st->arch);
         pitch_index = COMBFILTER_MAXPERIOD-pitch_index;

         gain1 = remove_doubling(pitch_buf, COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD,
               N, &pitch_index, st->prefilter_period, st->prefilter_gain, st->arch);
      }
      if (pitch_index > COMBFILTER_MAXPERIOD-2)
         pitch_index = COMBFILTER_MAXPERIOD-2;"""
    assert pf_orig in text
    text = text.replace(pf_orig, pf_fast, 1)

    comb_orig = """   c=0; do {
      int offset = mode->shortMdctSize-overlap;"""
    comb_fast = """   if (!pre_ready && (pf_on || st->prefilter_gain != 0.f || N > COMBFILTER_MAXPERIOD))
   {
      ALLOC(_pre, CC*(N+COMBFILTER_MAXPERIOD), celt_sig);
      pre[0] = _pre;
      pre[1] = _pre + (N+COMBFILTER_MAXPERIOD);
      c=0; do {
         OPUS_COPY(pre[c], prefilter_mem+c*COMBFILTER_MAXPERIOD, COMBFILTER_MAXPERIOD);
         OPUS_COPY(pre[c]+COMBFILTER_MAXPERIOD, in+c*(N+overlap)+overlap, N);
      } while (++c<CC);
      pre_ready = 1;
   }
   if (!pre_ready)
   {
      c=0; do {
         st->prefilter_period=IMAX(st->prefilter_period, COMBFILTER_MINPERIOD);
         OPUS_COPY(in+c*(N+overlap), st->in_mem+c*(overlap), overlap);
         OPUS_COPY(st->in_mem+c*(overlap), in+c*(N+overlap)+N, overlap);
         OPUS_MOVE(prefilter_mem+c*COMBFILTER_MAXPERIOD, prefilter_mem+c*COMBFILTER_MAXPERIOD+N, COMBFILTER_MAXPERIOD-N);
         OPUS_COPY(prefilter_mem+c*COMBFILTER_MAXPERIOD+COMBFILTER_MAXPERIOD-N, in+c*(N+overlap)+overlap, N);
      } while (++c<CC);
      RESTORE_STACK;
      *gain = gain1;
      *pitch = pitch_index;
      *qgain = qg;
      return pf_on;
   }
   c=0; do {
      int offset = mode->shortMdctSize-overlap;"""
    assert comb_orig in text
    text = text.replace(comb_orig, comb_fast, 1)

    fp32_repls = [
        ("mean = celt_sqrt(mean * maxE*.5*len2);", "mean = celt_sqrt(mean * maxE*.5f*len2);"),
        ("floor(64*norm*(tmp[i]+EPSILON))", "floorf(64.f*norm*(tmp[i]+EPSILON))"),
        ("QCONST16(0.0069,14)", "QCONST16(0.0069f,14)"),
        ("QCONST32(0.139,28)", "QCONST32(0.139f,28)"),
        ("floor(.5f+trim)", "floorf(.5f+trim)"),
        ("QCONST16(.0062,DB_SHIFT)", "QCONST16(.0062f,DB_SHIFT)"),
        ("floor(.5f + smr)", "floorf(.5f + smr)"),
        ("floor(.5f+13*celt_exp2(", "floorf(.5f+13.f*celt_exp2("),
        ("floor(.5f+gain1*32/3)", "floorf(.5f+gain1*(32.f/3.f))"),
        ("analysis->activity<.4", "analysis->activity<.4f"),
        ("st->analysis.tonality > .3", "st->analysis.tonality > .3f"),
        ("1.26*st->prefilter_period", "1.26f*st->prefilter_period"),
        (".79*st->prefilter_period", ".79f*st->prefilter_period"),
    ]
    for old, new in fp32_repls:
        assert old in text, f"missing anchor: {old}"
        text = text.replace(old, new)

    PS.HOT_FNS.update({
        "ec_write_byte", "ec_write_byte_at_end", "ec_enc_carry_out", "ec_enc_normalize",
        "ec_encode", "ec_encode_bin", "ec_enc_bit_logp", "ec_enc_icdf", "ec_enc_icdf16",
        "ec_enc_bits", "ec_enc_uint", "ec_laplace_encode",
        "isqrt32", "exp_rotation1", "renormalise_vector",
    })

    body = PS.transform(text, "celt/celt_encoder.c")
    lines_fixed = []
    for ln in body.splitlines():
        if "static const " in ln and not ln.startswith("CUOPUS_DEVDATA") and not ln.startswith("static const"):
            ln = ln.replace("static const ", "const ", 1)
        lines_fixed.append(ln)
    body = "\n".join(lines_fixed) + "\n"

    header = (
        "#ifdef FIXED_POINT\n"
        "#error \"celt_encoder_float.cuh requires !FIXED_POINT\"\n"
        "#endif\n"
        "#define CUSTOM_MODES_ONLY_DECL 0\n"
    )
    with open(DST, "w", encoding="utf-8", newline="\n") as f:
        f.write(header + body)

    rem_floor = re.findall(r"\bfloor\s*\(", body)
    assert not rem_floor, f"Remaining double floor(): {rem_floor}"
    print(f"gen_celt_enc_float.py: generated {DST} ({len(body.splitlines())} lines)")


if __name__ == "__main__":
    main()
