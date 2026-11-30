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
