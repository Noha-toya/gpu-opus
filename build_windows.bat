@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Auto-detect Visual Studio C++ x64 environment if INCLUDE/VCINSTALLDIR are not initialized
if not defined VCINSTALLDIR (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
            set "VSINSTALL=%%i"
        )
    )
    if defined VSINSTALL (
        call "!VSINSTALL!\Common7\Tools\VsDevCmd.bat" -arch=x64 -no_logo
        if errorlevel 1 exit /b 1
    ) else (
        where cl.exe >nul 2>&1
        if errorlevel 1 (
            echo ERROR: Visual Studio C++ Build Tools could not be located via vswhere and cl.exe is not in PATH.
            exit /b 1
        )
    )
)

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: python not found in PATH.
    exit /b 1
)

if not exist out mkdir out

REM Default GPU architectures: Ampere (sm_80, sm_86) + Ada (sm_89) + PTX forward-compat
if not defined CUOPUS_GENCODE (
    set "CUOPUS_GENCODE=-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89"
)

echo === [1/5] Generating floating-point CUDA device sources from vendor/opus-1.5.2 ===
python -X utf8 scripts\fetch_opus.py
if errorlevel 1 exit /b 1
python -X utf8 scripts\port_float.py
if errorlevel 1 exit /b 1
python -X utf8 scripts\gen_celt_enc_float.py
if errorlevel 1 exit /b 1

echo === [2/5] Building CUDA Floating-Point OGG/Opus Decoder (out\cuopus_decode.dll) ===
nvcc -O2 -diag-suppress 20039 -allow-unsupported-compiler %CUOPUS_GENCODE% -rdc=true ^
  -DCUOPUS_CUDA -DOPUS_BUILD -D_CRT_SECURE_NO_WARNINGS ^
  -Xcompiler "/utf-8 /MD /wd4244 /wd4267 /wd4305 /wd4018 /wd4804" ^
  -Isrc -Ibuild_gen -Ibuild_gen\gen_float -Ibuild_gen\gen_float\silk -Ibuild_gen\gen_float\celt -Ibuild_gen\gen_float\include ^
  -shared src\cuopus_decode.cu -o out\cuopus_decode.dll
if errorlevel 1 exit /b 1

echo === [3/5] Building CUDA Floating-Point CELT Fullband Encoder (out\cuopus_encode.dll) ===
nvcc -O2 -diag-suppress 20039 -allow-unsupported-compiler %CUOPUS_GENCODE% -rdc=true ^
  -DCUOPUS_CUDA -DOPUS_BUILD -D_CRT_SECURE_NO_WARNINGS ^
  -Xcompiler "/utf-8 /MD /wd4244 /wd4267 /wd4305 /wd4018 /wd4804" ^
  -Isrc -Ibuild_gen -Ibuild_gen\gen_float -Ibuild_gen\gen_float\silk -Ibuild_gen\gen_float\celt -Ibuild_gen\gen_float\include ^
  -shared src\cuopus_encode.cu -o out\cuopus_encode.dll
if errorlevel 1 exit /b 1

echo === [4/5] Building Host In-Process Float CELT Encoder (out\cpu_celt_encode.dll) ===
cl /nologo /utf-8 /O2 /EHsc /LD /TP ^
  /DCUOPUS_HOSTPORT /DOPUS_BUILD /DUSE_ALLOCA /D_CRT_SECURE_NO_WARNINGS ^
  /Isrc /Ibuild_gen /Ibuild_gen\gen_float /Ibuild_gen\gen_float\silk /Ibuild_gen\gen_float\celt /Ibuild_gen\gen_float\include ^
  src\cuopus_encode.cu /Fe:out\cpu_celt_encode.dll
if errorlevel 1 exit /b 1

echo === [5/5] Building Host In-Process Official FLOAT libopus 1.5.2 Encoder (out\full_libopus_encode.dll) ===
set "V=vendor\opus-1.5.2"
cl /nologo /utf-8 /O2 /arch:AVX2 /LD /MP ^
  /DOPUS_BUILD /DUSE_ALLOCA /D_CRT_SECURE_NO_WARNINGS ^
  /I%V%\include /I%V%\celt /I%V%\silk /I%V%\silk\float /I%V%\src ^
  src\full_libopus_enc.c ^
  %V%\src\opus.c %V%\src\opus_encoder.c %V%\src\opus_decoder.c ^
  %V%\src\opus_multistream.c %V%\src\opus_multistream_encoder.c %V%\src\opus_multistream_decoder.c ^
  %V%\src\repacketizer.c %V%\src\analysis.c %V%\src\mlp.c %V%\src\mlp_data.c %V%\src\extensions.c %V%\src\mapping_matrix.c ^
  %V%\celt\bands.c %V%\celt\celt.c %V%\celt\celt_encoder.c %V%\celt\celt_decoder.c %V%\celt\celt_lpc.c ^
  %V%\celt\cwrs.c %V%\celt\entcode.c %V%\celt\entdec.c %V%\celt\entenc.c %V%\celt\kiss_fft.c ^
  %V%\celt\laplace.c %V%\celt\mathops.c %V%\celt\mdct.c %V%\celt\modes.c %V%\celt\pitch.c ^
  %V%\celt\quant_bands.c %V%\celt\rate.c %V%\celt\vq.c ^
  %V%\silk\*.c %V%\silk\float\*.c ^
  /Fe:out\full_libopus_encode.dll
if errorlevel 1 exit /b 1

del *.obj *.exp *.lib out\*.exp out\*.lib >nul 2>&1
echo === ALL BUILDS SUCCEEDED ===
dir out\*.dll
