#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p out

CUOPUS_GENCODE="${CUOPUS_GENCODE:--gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90}"
PY="${PYTHON:-python3}"

echo "=== [1/5] Generating floating-point CUDA device sources from vendor/opus-1.5.2 ==="
"$PY" scripts/fetch_opus.py
"$PY" scripts/port_float.py
"$PY" scripts/gen_celt_enc_float.py

INCS="-Isrc -Ibuild_gen -Ibuild_gen/gen_float -Ibuild_gen/gen_float/silk -Ibuild_gen/gen_float/celt -Ibuild_gen/gen_float/include"

echo "=== [2/5] Building CUDA Floating-Point OGG/Opus Decoder (out/libcuopus_decode.so) ==="
nvcc -O2 -diag-suppress 20039 $CUOPUS_GENCODE -rdc=true \
  -DCUOPUS_CUDA -DOPUS_BUILD \
  -Xcompiler "-fPIC -pthread -Wno-unused-function" \
  $INCS -shared src/cuopus_decode.cu -o out/libcuopus_decode.so

echo "=== [3/5] Building CUDA Floating-Point CELT Fullband Encoder (out/libcuopus_encode.so) ==="
nvcc -O2 -diag-suppress 20039 $CUOPUS_GENCODE -rdc=true \
  -DCUOPUS_CUDA -DOPUS_BUILD \
  -Xcompiler "-fPIC -pthread -Wno-unused-function" \
  $INCS -shared src/cuopus_encode.cu -o out/libcuopus_encode.so

echo "=== [4/5] Building Host In-Process Float CELT Encoder (out/libcpu_celt_encode.so) ==="
g++ -O3 -fPIC -pthread -shared -x c++ \
  -DCUOPUS_HOSTPORT -DOPUS_BUILD -DUSE_ALLOCA \
  $INCS src/cuopus_encode.cu -o out/libcpu_celt_encode.so -lm

echo "=== [5/5] Building Host In-Process Official FLOAT libopus 1.5.2 Encoder (out/libfull_libopus_encode.so) ==="
V="vendor/opus-1.5.2"
gcc -O3 -mavx2 -mfma -fPIC -shared \
  -DOPUS_BUILD -DUSE_ALLOCA \
  -I"$V/include" -I"$V/celt" -I"$V/silk" -I"$V/silk/float" -I"$V/src" \
  src/full_libopus_enc.c \
  "$V"/src/opus.c "$V"/src/opus_encoder.c "$V"/src/opus_decoder.c \
  "$V"/src/opus_multistream.c "$V"/src/opus_multistream_encoder.c "$V"/src/opus_multistream_decoder.c \
  "$V"/src/repacketizer.c "$V"/src/analysis.c "$V"/src/mlp.c "$V"/src/mlp_data.c "$V"/src/extensions.c "$V"/src/mapping_matrix.c \
  "$V"/celt/bands.c "$V"/celt/celt.c "$V"/celt/celt_encoder.c "$V"/celt/celt_decoder.c "$V"/celt/celt_lpc.c \
  "$V"/celt/cwrs.c "$V"/celt/entcode.c "$V"/celt/entdec.c "$V"/celt/entenc.c "$V"/celt/kiss_fft.c \
  "$V"/celt/laplace.c "$V"/celt/mathops.c "$V"/celt/mdct.c "$V"/celt/modes.c "$V"/celt/pitch.c \
  "$V"/celt/quant_bands.c "$V"/celt/rate.c "$V"/celt/vq.c \
  "$V"/silk/*.c "$V"/silk/float/*.c \
  -o out/libfull_libopus_encode.so -lm

echo "=== ALL BUILDS SUCCEEDED ==="
ls -lh out/*.so
