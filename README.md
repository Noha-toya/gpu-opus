# gpu-opus — GPU OGG/Opus Audio Decoder & Encoder for PyTorch (CUDA)

**GPU-accelerated floating-point OGG/Opus batch audio decoder, fused Kaiser FIR resampler (`48k` / `44.1k` / `24k` / `16k`), and parallel CELT encoder on NVIDIA CUDA for PyTorch (Windows & Linux)**

[日本語ドキュメント (README_JA.md)](README_JA.md)

> **Project Status / Maintenance Notice**
>
> This repository is released **as-is** as an open-source research byproduct under the BSD 3-Clause License. **No active maintenance, feature roadmap, or individual Issue / Pull Request support is promised.** Feel free to fork, vendor, or adapt it for your own pipelines.

---

## Why `gpu-opus`? (GPU Opus Decoding & Encoding)

Unlike video (`NVDEC` / `NVENC`) or images (`nvJPEG`), NVIDIA GPUs have no dedicated hardware circuit for Opus audio, so standard data loaders (`NVIDIA DALI`, `TorchCodec`, `torchaudio`, `FFmpeg`) decode `.opus` files on the **CPU**. In large-scale speech, music, and audio ML pipelines (TTS, ASR, SSL, dataset preprocessing), decoding or encoding thousands of `.opus` files on CPU often saturates every CPU core while GPUs sit waiting—or steals CPU threads from concurrent training jobs.

`gpu-opus` extends the 1-second parallel chain architecture of [Kaption-AI/cuopus](https://github.com/Kaption-AI/cuopus) and official [Xiph.Org `libopus 1.5.2`](https://opus-codec.org/) from a fixed-point mono 16 kHz speech decoder into a **full IEEE-754 single-precision (`!FIXED_POINT`) stereo/mono GPU audio pipeline** in CUDA that writes and reads PyTorch GPU tensors directly on the caller's stream:

- **CPU `soundfile`-grade `float32` accuracy (~3 ULP)**:
  - Uses official `libopus 1.5.2` `!FIXED_POINT` (`opus_decode_float`) on the GPU across **SILK, Hybrid, and CELT** at all bitrates, **1ch (mono) and 2ch (stereo)**.
  - With the default 500 ms convergence preroll, 1-second GPU parallel decoding matches single-threaded CPU `libsndfile` (`soundfile.read(..., dtype="float32")`) within `max |GPU - CPU| <= 3.58e-7` (RMS diff `-165` to `-186 dBFS`), preserving sub-16-bit quiet tails (`< -96 dBFS`) and unclipped `> 1.0` float32 peaks.
- **Direct-to-VRAM GPU decoding & fused Kaiser FIR resampling (`48k`, `44.1k`, `24k`, `16k`)**:
  - Zero device-to-host roundtrips; outputs `(C, T)` or `(T, C)` PyTorch CUDA tensors directly on the target GPU (`cuda:0`, `cuda:1`, ...):
    - `sr=48000` (`float32` or `int16`) — Direct write with `0 MiB` intermediate concat buffer.
    - `sr=44100` (`float32`) — Batched `147/160` polyphase Kaiser FIR resampler (38 taps/phase, `rolloff=0.945`).
    - `sr=24000` (`float32`) — Batched `1/2` 49-tap Kaiser FIR resampler (ideal for 24 kHz TTS / neural audio codecs).
    - `sr=16000` (`float32`) — Batched `1/3` 49-tap Kaiser FIR resampler (ideal for ASR / SSL pipelines).
- **Hardened against real-world messy corpora**:
  - **Transcoded OGG `granule_position` tolerance**: Handles Vorbis/WMA/ASF-remuxed `.opus` files carrying positive start-PTS offsets or mid-stream rounding jitter (where `libsndfile` / `soundfile` aborts or truncates) via `ffmpeg`-style page-local delta trimming, matching `ffmpeg` sample counts to the exact sample.
  - **Per-item batch error isolation (`on_error="none"`)**: Empty files, non-OGG headers, or mid-stream corrupt Opus packets return `None` (plus diagnostic metadata) at the failed index without aborting or perturbing valid items in the batch.
  - **Sample-accurate sub-range slicing (`starts_48k`, `lens_48k`)**: Decodes sub-windows on GPU without decoding full multi-minute recordings.
- **Floating-point GPU Opus encoder (`encode_opus_gpu` / `encode_opus`)**:
  - Encodes `(C, T)` or `(T, C)` waveforms (`48k`, `44.1k`, `24k`, `16k`, zero `torchaudio` dependency) directly into RFC 7845 `.opus` bytes on GPU (`!FIXED_POINT` CELT, `lsb_depth=24`, `0 MiB` extra CUDA stack) with multi-threaded C++ OGG muxing.
  - Unified `encode_opus(..., backend="auto")` uses GPU CELT for `>= 64 kbps` and automatically dispatches `< 64 kbps` speech bitrates to the bundled GIL-free AVX2 CPU `libopus 1.5.2` encoder (SILK/Hybrid + tonality analysis).

---

## Feature Comparison

| Feature | Upstream `Kaption-AI/cuopus` | CPU `soundfile` / `DALI` / `TorchCodec` | `gpu-opus` (this repo) |
|---|---|---|---|
| Execution device | NVIDIA GPU (CUDA) | CPU (`libsndfile` / `FFmpeg`) | **NVIDIA GPU (CUDA)** |
| Arithmetic path | `FIXED_POINT` (`int16`) | Floating-point (`!FIXED_POINT`) | **Floating-point (`!FIXED_POINT`)** |
| Channels | 1ch only (2ch downmixed) | 1ch / 2ch / Multi | **1ch (Mono) & 2ch (Stereo)** |
| Output sample rates | 16 kHz (`int16`) | 48 kHz (resample separate) | **48k (`f32`/`i16`), 44.1k, 24k, 16k (`f32`) in VRAM** |
| `< -96 dBFS` quiet signals & `> 1.0` float peaks | Truncated / clipped | Preserved | **Preserved (both GPU decode & GPU encode)** |
| Vorbis/WMA remuxed OGG `granule_position` offset | Not targeted | Fails mid-stream in `soundfile` | **Exact sample match with `ffmpeg`** |
| Corrupt item in a batch | Aborts entire call | Manual Python try/except loop | **`on_error="none"` isolates item as `None`** |
| Strictly bounded VRAM via `max_batch` | Fixed-point 16k only | CPU RAM | **All sample rates (`48k`/`44.1k`/`24k`/`16k`) & encode** |
| Multi-GPU (`cuda:0`, `cuda:1`) in one process | Single global state | N/A | **Per-device workspaces (up to 16 GPUs)** |
| GPU Opus Encoder | None | None (CPU `libopus`) | **Float GPU CELT (`>= 64 kbps`) + auto CPU SILK fallback** |
| OS Support | Linux (`Makefile`) | Windows / Linux / macOS | **Windows (`cl` + `nvcc`) & Linux (`gcc` + `nvcc`)** |

---

## Reference GPU Benchmarks

> *Reference measurements on Windows 11 with a **power-limited** NVIDIA GeForce RTX 4070 Ti SUPER (~96 W average draw during benchmark) while host CPU cores were ~95% utilized by background workloads (and RTX 3090 on corpus scan). Numbers are provided as order-of-magnitude guidance rather than peak-TDP limits.*

| Workload | CPU Baseline | `gpu-opus` (GPU) | Speedup / Notes |
|---|---|---|---|
| **17.0 min stereo** (256 kbps) -> `48 kHz` `f32` | `2,323 ms` (`soundfile` 1T) | **`260 ms`** (~0.4 CPU core) | **8.9x faster**, direct to VRAM |
| **17.0 min stereo** (256 kbps) -> `24 kHz` `f32` | `2,323 ms` + resample | **`257 ms`** (~0.4 CPU core) | **9.0x+ faster** (fused 1/2 Kaiser FIR) |
| **17.0 min stereo** (256 kbps) -> `44.1 kHz` `f32` | `2,323 ms` + resample | **`548 ms`** (~0.4 CPU core) | **4.2x+ faster** (fused 147/160 Kaiser FIR) |
| **64 x 15 s (16 min) stereo** -> `48 kHz` `f32` | `384 ms` (`soundfile` 8T, ~6.6 cores) | **`253 ms`** (~0.4 CPU core) | **3,790x realtime**, frees ~6 CPU cores |
| **256 x 15 s (64 min) mono** -> `24 kHz` `f32` | — | **`281–342 ms`** (`stride=4..16`) | **> 11,000x realtime** |
| **9,590 files (16.9 h) mixed corpus scan** (`48 kHz`) | Fails on 163/9,590 in `soundfile` | **`30.6 s`** on RTX 3090 (0.21 core) | **0 failures**, exact sample match w/ `ffmpeg` |
| **Encode 64 x 15 s (16 min) stereo** -> `256 kbps` | `1,130 ms` (`ffmpeg` x8) / `880 ms` (`full_cpu` 8T) | **`530 ms`** (`c=10`) / **`416 ms`** (`c=5`) | **1,810–2,305x realtime**, ~0.4–0.9 CPU core |

---

## When to Use GPU vs CPU / SSD Cache (Scope & Limitations)

Opus packets are sequentially range-coded every 20 ms. `gpu-opus` achieves GPU parallelism by splitting audio into **1-second independent chains** (each warmed up by a short preroll so decoder/encoder states converge) and running hundreds to thousands of chains concurrently across CUDA threads:

1. **Batch multiple short files together**:
   - Decoding **1 short clip (`< 10 s`) alone** only launches a handful of chains and takes ~50–140 ms (slower than CPU `soundfile`'s ~15 ms). Always pass a batch (e.g., 32–512 files/buffers) in a single `decode_opus(items)` call.
2. **Multi-epoch deep learning training**:
   - If a training loop reads the exact same dataset for many epochs and fast NVMe SSD space is available, pre-decoding once to uncompressed shards/memmap avoids repeated codec decoding altogether. `gpu-opus` is ideal for **creating** those shards on GPU, **1-pass corpus scanning/filtering**, **GPU-accelerated Opus dataset archiving**, or **on-the-fly streaming** when CPU cores are saturated or disk space requires keeping `.opus`.
3. **GPU Encoder (`encode_opus_gpu`) scope**:
   - Targets **`>= 64 kbps` (recommended `96–256 kbps`) CELT Fullband** (1ch/2ch, 20 ms frames). Because it bypasses `OpusEncoder`'s sequential CPU lookahead tonality pre-analysis (`tonality_analysis`), 256 kbps voiced speech SNR is ~`0.9 dB` lower than full CPU `libopus` (`26.9 dB` vs `27.8 dB`, high-band spectral diff `< 0.16 dB`).
   - Passing `< 64000` bps to `encode_opus_gpu` raises a `ValueError` by default; use `encode_opus(..., backend="auto")` (or `full_cpu_encode_f32_to_ogg`) to automatically encode low-bitrate speech with official SILK/Hybrid.
4. **`DataLoader` multiprocessing caution**:
   - Loading the GPU decoder (`cuopus_decode`) sets `cudaLimitStackSize = 4,432 B/thread` (`330 MiB` one-time CUDA stack pool on RTX 4070 Ti SUPER [66 SMs], `410 MiB` on RTX 3090 [82 SMs]). Do **not** initialize `gpu_opus` inside multiple `DataLoader(num_workers > 0)` worker processes; call it from a single parent/producer process.

---

## Requirements & Build

### Prerequisites
- **NVIDIA GPU**: Compute Capability `>= 8.0` by default (Ampere, Ada, Hopper; override `CUOPUS_GENCODE` for Turing `sm_75` or newer).
- **CUDA Toolkit**: `nvcc` 11.8 or 12.x.
- **C/C++ Compiler**:
  - **Windows**: Visual Studio 2019 / 2022 C++ Build Tools (`build_windows.bat` auto-detects `VsDevCmd.bat` via `vswhere.exe`).
  - **Linux**: `gcc` / `g++` with AVX2 and `-pthread`.
- **Python**: 3.9+ with `numpy` and `torch` (CUDA build; **no `torchaudio` or `libsndfile` required**).

### Build & Run Self-Test

**Windows (Command Prompt or PowerShell):**
```bat
build_windows.bat
pip install -e .
python -X utf8 tests\self_test.py
```

**Linux:**
```bash
chmod +x build_linux.sh
./build_linux.sh
pip install -e .
python3 tests/self_test.py
```

*(Running `pip install -e .` is optional; you can also `import gpu_opus` directly from the repository directory. Minimal unmodified `Xiph.Org libopus 1.5.2` sources are vendored in `vendor/opus-1.5.2/`.)*

---

## Quickstart (Python API)

```python
import gpu_opus as co

# 1. Batch-decode OGG/Opus paths or byte buffers on GPU directly into PyTorch CUDA tensors
tensors, metas = co.decode_opus(
    ["utt_001.opus", "utt_002.opus"],
    sr=24000,              # 48000, 44100, 24000, or 16000
    dtype="float32",       # "float32" or "int16" (int16 at sr=48000)
    layout="CT",           # "CT" -> (channels, samples) or "TC" -> (samples, channels)
    max_batch=256,         # strictly caps temporary workspace VRAM (~210-280 MiB)
    on_error="none",       # isolates corrupt items as None instead of raising
    device="cuda:0",       # multi-GPU safe ("cuda:0", "cuda:1", ...)
    return_meta=True,
)

# 2. Sample-accurate sub-range slicing (in 48 kHz sample units: 2.0s starting at 1.5s)
clips = co.decode_opus(
    ["long_recording.opus"],
    sr=44100,
    starts_48k=[72000],
    lens_48k=[96000],
)

# 3. Batch-encode CUDA/CPU tensors or NumPy arrays to .opus bytes (and optionally save to disk)
#    backend="auto" uses GPU CELT for >= 64 kbps and multi-threaded CPU SILK/Hybrid for < 64 kbps
opus_blobs = co.encode_opus(
    tensors,
    sr=24000,              # 48000, 44100, 24000, or 16000
    bitrates_bps=192000,
    layout="CT",
    complexity=10,         # 5 for faster throughput, 10 for highest quality
    backend="auto",        # "auto", "gpu", or "cpu"
    max_batch=256,
    out_paths=["out_001.opus", "out_002.opus"],
)

# 4. Optional: release reusable device + pinned host workspaces between pipeline phases
co.release_workspaces()
co.release_enc_workspaces()
```

---

## GPU VRAM Usage Accounting

| Component | Per-Process CUDA Stack Pool | Reusable Workspace (`max_batch=256`) | Reusable Workspace (`max_batch=512`) |
|---|---|---|---|
| **GPU Decoder (`cuopus_decode`)** | `330 MiB` (RTX 4070 TiS) / `410 MiB` (RTX 3090) | ~`210 MiB` (`48k`) / ~`279 MiB` (`44.1k`/`24k`/`16k`) | ~`374 MiB` (`48k`) / ~`520 MiB` (`44.1k`/`24k`/`16k`) |
| **GPU Encoder (`cuopus_encode`)** | **`0 MiB`** (`1,024 B` default stack) | **`43 MiB`** | **`86 MiB`** |

Calling `co.release_workspaces()` and `co.release_enc_workspaces()` frees all reusable device and pinned host buffers back to `0 B`.

---

## License & Credits

Released under the **BSD 3-Clause License** ([LICENSE](LICENSE)).

- **Opus Audio Codec (`libopus 1.5.2`)**: Copyright (c) 2001–2023 Xiph.Org, Skype Limited, Octasic, Jean-Marc Valin, Timothy B. Terriberry, CSIRO, Gregory Maxwell, Mark Borgerding, Erik de Castro Lopo, Mozilla, Amazon (`vendor/opus-1.5.2/COPYING`, BSD 3-Clause).
- **Original GPU Decoder Architecture (`cuopus`)**: Copyright (c) 2026 Kaption AI ([Kaption-AI/cuopus](https://github.com/Kaption-AI/cuopus), BSD 3-Clause).

*NVIDIA and CUDA are registered trademarks of NVIDIA Corporation. Windows is a registered trademark of Microsoft Corporation. PyTorch is a trademark of the Linux Foundation. This is an independent project and is not affiliated with or endorsed by NVIDIA, Microsoft, or the Linux Foundation.*
