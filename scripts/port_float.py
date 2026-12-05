#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""port_float.py — Mechanical generator for the floating-point (!FIXED_POINT)
SILK + Hybrid + CELT CUDA device decoder sources from vendor/opus-1.5.2.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import port_silk as PS  # noqa: E402

VENDOR = os.path.join(ROOT, "vendor", "opus-1.5.2")
GEN = os.path.join(ROOT, "build_gen", "gen_float")

CELT_H_FLOAT = list(PS.CELT_H) + ["static_modes_float.h"]

FLOAT_PATCHES = {
    "celt/float_cast.h": [(
        "#if defined(__GNUC__) && defined(__SSE__)",
        "#if defined(CUOPUS_CUDA) && defined(__CUDACC__)\n"
        "CUOPUS_DEVFN static OPUS_INLINE opus_int32 float2int(float value) { return __float2int_rn(value); }\n"
        "#elif defined(__GNUC__) && defined(__SSE__)",
    )],
    "celt/arch.h": [(
        "#define ABS16(x) ((float)fabs(x))\n#define ABS32(x) ((float)fabs(x))",
        "#if defined(CUOPUS_CUDA) && defined(__CUDACC__)\n"
        "#define ABS16(x) fabsf(x)\n"
        "#define ABS32(x) fabsf(x)\n"
        "#else\n"
        "#define ABS16(x) ((float)fabs(x))\n"
        "#define ABS32(x) ((float)fabs(x))\n"
        "#endif",
    )],
    "celt/mathops.h": [
        (
            "#define celt_sqrt(x) ((float)sqrt(x))\n"
            "#define celt_rsqrt(x) (1.f/celt_sqrt(x))\n"
            "#define celt_rsqrt_norm(x) (celt_rsqrt(x))\n"
            "#define celt_cos_norm(x) ((float)cos((.5f*PI)*(x)))",
            "#if defined(CUOPUS_CUDA) && defined(__CUDACC__)\n"
            "#define celt_sqrt(x) sqrtf(x)\n"
            "#define celt_rsqrt(x) rsqrtf(x)\n"
            "#define celt_rsqrt_norm(x) rsqrtf(x)\n"
            "#define celt_cos_norm(x) __cosf((.5f*PI)*(x))\n"
            "#else\n"
            "#define celt_sqrt(x) ((float)sqrt(x))\n"
            "#define celt_rsqrt(x) (1.f/celt_sqrt(x))\n"
            "#define celt_rsqrt_norm(x) (celt_rsqrt(x))\n"
            "#define celt_cos_norm(x) ((float)cos((.5f*PI)*(x)))\n"
            "#endif",
        ),
        (
            "#define celt_log2(x) ((float)(1.442695040888963387*log(x)))\n"
            "#define celt_exp2(x) ((float)exp(0.6931471805599453094*(x)))",
            "#if defined(CUOPUS_CUDA) && defined(__CUDACC__)\n"
            "#define celt_log2(x) __log2f(x)\n"
            "#define celt_exp2(x) cuopus_exp2f(x)\n"
            "#else\n"
            "#define celt_log2(x) ((float)(1.442695040888963387*log(x)))\n"
            "#define celt_exp2(x) exp2f(x)\n"
            "#endif",
        ),
        (
            "   integer = (int)floor(x);",
            "   integer = (int)floorf(x);",
        ),
    ],
    "celt/vq.c": [
        (
            "         iy[j] = (int)floor(rcp*X[j]);",
            "         iy[j] = (int)floorf(rcp*X[j]);",
        ),
        (
            "   itheta = (int)floor(.5f+16384*0.63662f*fast_atan2f(side,mid));",
            "   itheta = (int)floorf(.5f+16384.f*0.63662f*fast_atan2f(side,mid));",
        ),
    ],
    "celt/quant_bands.c": [
        (
            "         qi = (int)floor(.5f+f);",
            "         qi = (int)floorf(.5f+f);",
        ),
        (
            "         q2 = (int)floor((error[i+c*m->nbEBands]+.5f)*frac);",
            "         q2 = (int)floorf((error[i+c*m->nbEBands]+.5f)*frac);",
        ),
    ],
    "celt/celt_decoder.c": [
        (
            "         buf48k[i] = .5*(decode_mem[0][i] + decode_mem[1][i]);",
            "         buf48k[i] = .5f*(decode_mem[0][i] + decode_mem[1][i]);",
        ),
    ],
    "celt/bands.c": [
        (
            "   encode = ctx->encode;",
            "#ifdef CUOPUS_BANDS_MODE\n"
            "   encode = CUOPUS_BANDS_MODE;\n"
            "#else\n"
            "   encode = ctx->encode;\n"
            "#endif",
        ),
        (
            "   int theta_rdo = encode && Y_!=NULL && !dual_stereo && complexity>=8;",
            "#ifdef CUOPUS_BANDS_MODE\n"
            "   encode = CUOPUS_BANDS_MODE;\n"
            "#endif\n"
            "   int theta_rdo = encode && Y_!=NULL && !dual_stereo && complexity>=8;",
        ),
        (
            "               nstart_bytes = ec_save.offs;\n"
            "               nend_bytes = ec_save.storage;\n"
            "               bytes_buf = ec_save.buf+nstart_bytes;\n"
            "               save_bytes = nend_bytes-nstart_bytes;\n"
            "               OPUS_COPY(bytes_save, bytes_buf, save_bytes);",
            "               nstart_bytes = (int)ec_save.offs;\n"
            "               nend_bytes   = (int)(ec_save2.offs - ec_save.offs);\n"
            "               save_bytes   = (int)(ec_save2.end_offs - ec_save.end_offs);\n"
            "               bytes_buf = ec_save.buf + nstart_bytes;\n"
            "               if (nend_bytes > 0) OPUS_COPY(bytes_save, bytes_buf, nend_bytes);\n"
            "               if (save_bytes > 0) OPUS_COPY(bytes_save + nend_bytes, ec_save.buf + ec_save.storage - ec_save2.end_offs, save_bytes);",
        ),
        (
            "                  OPUS_COPY(bytes_buf, bytes_save, save_bytes);",
            "                  if (nend_bytes > 0) OPUS_COPY(bytes_buf, bytes_save, nend_bytes);\n"
            "                  if (save_bytes > 0) OPUS_COPY(ec_save.buf + ec_save.storage - ec_save2.end_offs, bytes_save + nend_bytes, save_bytes);",
        ),
    ],
    "celt/rate.c": [
        (
            "   alloc_floor = C<<BITRES;",
            "#ifdef CUOPUS_BANDS_MODE\n"
            "   encode = CUOPUS_BANDS_MODE;\n"
            "#endif\n"
            "   alloc_floor = C<<BITRES;",
        ),
    ],
    "celt/cwrs.c": [
        (
            "# define CELT_PVQ_U(_n,_k) (CELT_PVQ_U_ROW[IMIN(_n,_k)][IMAX(_n,_k)])",
            "#if defined(CUOPUS_CUDA) && defined(__CUDACC__)\n"
            "# define CELT_PVQ_U(_n,_k) (__ldg(&CELT_PVQ_U_ROW[IMIN(_n,_k)][IMAX(_n,_k)]))\n"
            "#else\n"
            "# define CELT_PVQ_U(_n,_k) (CELT_PVQ_U_ROW[IMIN(_n,_k)][IMAX(_n,_k)])\n"
            "#endif",
        ),
        (
            "      else for(p=row[_k];p>_i;p=row[_k])_k--;",
            "      else { while(_k-8>=_n && row[_k-8]>_i) _k-=8; for(p=row[_k];p>_i;p=row[_k])_k--; }",
        ),
    ],
    "celt/pitch.c": [
        (
            "   celt_assert(max_pitch>0);\n   celt_sig_assert(((size_t)_x&3)==0);",
            "#if defined(CUOPUS_CUDA) && defined(__CUDACC__) && !defined(FIXED_POINT)\n"
            "   (void)i;\n"
            "   {\n"
            "      int k0 = 0;\n"
            "      for (; k0 <= max_pitch - 16; k0 += 16) {\n"
            "         float s0=0.f, s1=0.f, s2=0.f, s3=0.f, s4=0.f, s5=0.f, s6=0.f, s7=0.f;\n"
            "         float s8=0.f, s9=0.f, s10=0.f, s11=0.f, s12=0.f, s13=0.f, s14=0.f, s15=0.f;\n"
            "         const float *yp = _y + k0;\n"
            "         float y0=yp[0], y1=yp[1], y2=yp[2], y3=yp[3], y4=yp[4], y5=yp[5], y6=yp[6], y7=yp[7];\n"
            "         float y8=yp[8], y9=yp[9], y10=yp[10], y11=yp[11], y12=yp[12], y13=yp[13], y14=yp[14];\n"
            "         for (int j = 0; j < len; j++) {\n"
            "            float xj = _x[j];\n"
            "            float y15 = yp[j + 15];\n"
            "            s0  = fmaf(xj, y0,  s0);  s1  = fmaf(xj, y1,  s1);\n"
            "            s2  = fmaf(xj, y2,  s2);  s3  = fmaf(xj, y3,  s3);\n"
            "            s4  = fmaf(xj, y4,  s4);  s5  = fmaf(xj, y5,  s5);\n"
            "            s6  = fmaf(xj, y6,  s6);  s7  = fmaf(xj, y7,  s7);\n"
            "            s8  = fmaf(xj, y8,  s8);  s9  = fmaf(xj, y9,  s9);\n"
            "            s10 = fmaf(xj, y10, s10); s11 = fmaf(xj, y11, s11);\n"
            "            s12 = fmaf(xj, y12, s12); s13 = fmaf(xj, y13, s13);\n"
            "            s14 = fmaf(xj, y14, s14); s15 = fmaf(xj, y15, s15);\n"
            "            y0=y1; y1=y2; y2=y3; y3=y4; y4=y5; y5=y6; y6=y7; y7=y8;\n"
            "            y8=y9; y9=y10; y10=y11; y11=y12; y12=y13; y13=y14; y14=y15;\n"
            "         }\n"
            "         xcorr[k0+0]=s0;   xcorr[k0+1]=s1;   xcorr[k0+2]=s2;   xcorr[k0+3]=s3;\n"
            "         xcorr[k0+4]=s4;   xcorr[k0+5]=s5;   xcorr[k0+6]=s6;   xcorr[k0+7]=s7;\n"
            "         xcorr[k0+8]=s8;   xcorr[k0+9]=s9;   xcorr[k0+10]=s10; xcorr[k0+11]=s11;\n"
            "         xcorr[k0+12]=s12; xcorr[k0+13]=s13; xcorr[k0+14]=s14; xcorr[k0+15]=s15;\n"
            "      }\n"
            "      for (; k0 < max_pitch; k0++) {\n"
            "         float s = 0.f;\n"
            "         for (int j = 0; j < len; j++) s = fmaf(_x[j], _y[k0 + j], s);\n"
            "         xcorr[k0] = s;\n"
            "      }\n"
            "   }\n"
            "#else\n"
            "   celt_assert(max_pitch>0);\n   celt_sig_assert(((size_t)_x&3)==0);",
        ),
        (
            "#ifdef FIXED_POINT\n   return maxcorr;\n#endif\n#endif\n}",
            "#ifdef FIXED_POINT\n   return maxcorr;\n#endif\n#endif /* !CUOPUS_CUDA 16-lag */\n#endif\n}",
        ),
    ],
}

PS.HOT_FNS.update({
    "isqrt32", "exp_rotation1", "renormalise_vector",
})


def emit_float(rel, wrap=None):
    src = os.path.join(VENDOR, rel)
    dst = os.path.join(GEN, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, encoding="utf-8") as f:
        text = f.read()
    key = rel.replace(os.sep, "/")
    sp = PS.STRUCT_PATCHES.get(key)
    if sp is not None:
        text = sp(text)
    if wrap is not None:
        body = PS.HEADER + wrap + text + ("\n" if not text.endswith("\n") else "") + PS.WRAP_BOT
    else:
        body = PS.transform(text, rel)
    for old, new in PS.PATCHES.get(key, []):
        assert old in body, f"PS patch anchor missing in {rel}"
        body = body.replace(old, new)
    for old, new in FLOAT_PATCHES.get(key, []):
        assert old in body, f"FLOAT patch anchor missing in {rel}"
        body = body.replace(old, new)
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    return dst


def main():
    if not os.path.isdir(VENDOR):
        raise SystemExit(f"Missing {VENDOR}; run `python scripts/fetch_opus.py` first.")
    for rel in PS.INCLUDE_H:
        emit_float(os.path.join("include", rel))
    for rel in CELT_H_FLOAT:
        if rel == "stack_alloc.h":
            emit_float(os.path.join("celt", rel), wrap=PS.STACK_WRAP_TOP)
        elif rel == "ecintrin.h":
            emit_float(os.path.join("celt", rel), wrap=PS.ECINTRIN_WRAP_TOP)
        else:
            emit_float(os.path.join("celt", rel))
    for src in sorted(glob.glob(os.path.join(VENDOR, "silk", "*.h"))):
        emit_float(os.path.join("silk", os.path.basename(src)))
    for base in PS.CELT_C:
        emit_float(os.path.join("celt", base + ".c"))
    for base in PS.CELT_DEC_C:
        emit_float(os.path.join("celt", base + ".c"))
    for base in PS.SILK_C:
        emit_float(os.path.join("silk", base + ".c"))

    parts = [
        "/* GENERATED by scripts/port_float.py — verbatim functions from libopus 1.5.2\n"
        "   src/opus.c and src/opus_decoder.c for !FIXED_POINT device compilation. */\n"
    ]
    for path, names in (
        (
            os.path.join(VENDOR, "src", "opus.c"),
            [
                "opus_pcm_soft_clip",
                "parse_size",
                "opus_packet_get_samples_per_frame",
                "opus_packet_get_nb_frames",
                "opus_packet_parse_impl",
            ],
        ),
        (
            os.path.join(VENDOR, "src", "opus_decoder.c"),
            [
                "opus_packet_get_mode",
                "opus_packet_get_bandwidth",
                "opus_packet_get_nb_channels",
                "smooth_fade",
            ],
        ),
    ):
        for _nm, chunk in PS.extract_functions(path, names):
            chunk = re.sub(r"^(OPUS_EXPORT\s+)?(static\s+)?", "CUOPUS_DEVFN static ", chunk, count=1)
            parts.append(f"/* from {os.path.relpath(path, VENDOR).replace(os.sep, '/')} */\n{chunk}\n")
    with open(os.path.join(GEN, "opus_parse_gen.inc"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts))

    n = sum(len(files) for _, _, files in os.walk(GEN))
    print(f"port_float.py: generated {n} files under {GEN}")


if __name__ == "__main__":
    main()
