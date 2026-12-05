# -*- coding: utf-8 -*-
"""gpu_opus.py — Cross-platform (Windows/Linux) PyTorch GPU / CUDA library for
floating-point OGG/Opus batch audio decoding, fused Kaiser FIR resampling, and parallel CELT encoding.

Features:
  - Official libopus 1.5.2 floating-point (!FIXED_POINT) decode path (SILK + Hybrid + CELT, 1ch/2ch)
  - Single-pass zero-copy OGG demux + multi-threaded planning & pinned host DMA
  - Multi-GPU safe per-device workspaces (cuda:0, cuda:1, ...)
  - Direct-to-VRAM output modes (zero D2H copy, runs on caller's PyTorch CUDA stream):
      * sr=48000, dtype="float32" -> (C, T_48k)   [zero intermediate buffer]
      * sr=48000, dtype="int16"   -> (T_48k, C)   [with opus_pcm_soft_clip]
      * sr=44100, dtype="float32" -> (C, T_44k1)  [fused 147/160 Kaiser polyphase FIR]
      * sr=24000, dtype="float32" -> (C, T_24k)   [fused 1/2 Kaiser 49-tap FIR]
      * sr=16000, dtype="float32" -> (C, T_16k)   [fused 1/3 Kaiser 49-tap FIR]
  - Strictly bounded workspace VRAM across all sample rates via `max_batch`
  - Tolerates Vorbis/WMA-transcoded OGG granule_position offsets via page-local delta end_trim
  - Per-item batch error isolation (`on_error="none"` returns None at failed indices)
  - Sample-accurate sub-range slicing (`starts_48k`, `lens_48k`)
  - Floating-point (!FIXED_POINT, lsb_depth=24) GPU parallel CELT Fullband encoder (`encode_opus_gpu`, 64-512 kbps)
  - Unified `encode_opus(..., backend="auto")` with automatic CPU SILK/Hybrid fallback for < 64 kbps
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import glob
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

__version__ = "0.2.0"

MODE_S16_48K  = 0
MODE_F32_48K  = 1
MODE_F32_44K1 = 2
MODE_F32_16K  = 3
MODE_F32_24K  = 4

DEFAULT_DEC_STRIDE = 0   # 0 = SM-aware adaptive auto-stride (32/16/8/4, 100% bit-exact)
DEFAULT_ENC_STRIDE = 0   # 0 = SM-aware adaptive auto-stride (32/16/8)

_ERRCAP = 512
_HERE = os.path.dirname(os.path.abspath(__file__))
_IS_WIN = (os.name == "nt")


class GpuOpusError(RuntimeError):
    def __init__(self, rc, msg):
        super().__init__(f"gpu_opus[rc={rc}]: {msg}")
        self.rc = rc


# Backward-compatible alias
CuopusError = GpuOpusError

_lib = None
_enc_lib = None
_enc_lib_path = None
_cpu_enc_lib = None
_full_enc_lib = None
_dll_dirs_added = False


def _shared_lib_path(env_key: str, win_name: str, nix_name: str) -> str:
    override = os.environ.get(env_key)
    if override:
        return os.path.abspath(override)
    fname = win_name if _IS_WIN else nix_name
    return os.path.join(_HERE, "out", fname)


def _ensure_dll_dirs():
    global _dll_dirs_added
    if _dll_dirs_added or not _IS_WIN or not hasattr(os, "add_dll_directory"):
        return
    _dll_dirs_added = True
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(torch_lib):
        os.add_dll_directory(torch_lib)
    cuda_env = os.environ.get("CUDA_PATH")
    if cuda_env and os.path.isdir(os.path.join(cuda_env, "bin")):
        os.add_dll_directory(os.path.join(cuda_env, "bin"))
    else:
        prog = os.environ.get("ProgramFiles", r"C:\Program Files")
        for cand in sorted(glob.glob(os.path.join(prog, "NVIDIA GPU Computing Toolkit", "CUDA", "v*", "bin")), reverse=True):
            if os.path.isdir(cand):
                os.add_dll_directory(cand)
                break


def _load_lib():
    global _lib
    if _lib is not None:
        return _lib
    _ensure_dll_dirs()
    dll_path = _shared_lib_path("CUOPUS_DECODE_LIB", "cuopus_decode.dll", "libcuopus_decode.so")
    lib = ctypes.CDLL(dll_path)

    lib.cuopus_tts_plan_create.restype = ctypes.c_void_p
    lib.cuopus_tts_plan_create.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]

    lib.cuopus_tts_plan_execute.restype = ctypes.c_int
    lib.cuopus_tts_plan_execute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]

    lib.cuopus_tts_plan_destroy.restype = None
    lib.cuopus_tts_plan_destroy.argtypes = [ctypes.c_void_p]

    lib.cuopus_tts_probe_batch.restype = ctypes.c_int
    lib.cuopus_tts_probe_batch.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]

    lib.cuopus_tts_probe_batch_ex.restype = ctypes.c_int
    lib.cuopus_tts_probe_batch_ex.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]

    lib.cuopus_tts_decode_batch_ex.restype = ctypes.c_int
    lib.cuopus_tts_decode_batch_ex.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]

    lib.cuopus_tts_warmup.restype = ctypes.c_int
    lib.cuopus_tts_warmup.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.cuopus_tts_workspace_bytes.restype = ctypes.c_longlong
    lib.cuopus_tts_workspace_bytes.argtypes = []
    lib.cuopus_tts_stack_limit_bytes.restype = ctypes.c_longlong
    lib.cuopus_tts_stack_limit_bytes.argtypes = []
    lib.cuopus_tts_release_workspaces.restype = None
    lib.cuopus_tts_release_workspaces.argtypes = []
    _lib = lib
    return lib


def _read_one_file(path):
    with open(path, "rb") as f:
        return f.read()


def warmup(device="cuda"):
    lib = _load_lib()
    err = ctypes.create_string_buffer(_ERRCAP)
    with torch.cuda.device(torch.device(device)):
        rc = lib.cuopus_tts_warmup(err, _ERRCAP)
    if rc:
        raise CuopusError(rc, err.value.decode("utf-8", errors="replace"))


def workspace_bytes() -> int:
    return int(_load_lib().cuopus_tts_workspace_bytes())


def stack_limit_bytes() -> int:
    return int(_load_lib().cuopus_tts_stack_limit_bytes())


def release_workspaces():
    if _lib is not None:
        _lib.cuopus_tts_release_workspaces()


def _blobs_and_ptrs(items, ignore_errors=False):
    n = len(items)
    blobs = [b""] * n
    read_errs = {}
    path_jobs = []

    for idx, x in enumerate(items):
        if isinstance(x, bytes):
            blobs[idx] = x
        elif isinstance(x, (bytearray, memoryview)):
            blobs[idx] = bytes(x)
        else:
            path_jobs.append((idx, x))

    if len(path_jobs) >= 8:
        max_w = min(8, os.cpu_count() or 4)
        def _safe_read(job):
            idx, p = job
            try:
                return idx, _read_one_file(p), None
            except Exception as e:
                return idx, b"", e
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            for idx, data, exc in ex.map(_safe_read, path_jobs):
                if exc is not None:
                    if not ignore_errors:
                        raise exc
                    read_errs[idx] = f"read error: {exc}"
                else:
                    blobs[idx] = data
    elif path_jobs:
        for idx, p in path_jobs:
            try:
                blobs[idx] = _read_one_file(p)
            except Exception as e:
                if not ignore_errors:
                    raise
                read_errs[idx] = f"read error: {e}"

    ptrs = []
    keep = []
    seen = {}
    for idx, b in enumerate(blobs):
        if idx in read_errs or len(b) == 0:
            keep.append(None)
            ptrs.append(0)
            continue
        key = id(b)
        if key in seen:
            cb, p = seen[key]
        else:
            cb = ctypes.c_char_p(b)
            p = ctypes.cast(cb, ctypes.c_void_p).value
            seen[key] = (cb, p)
        keep.append(cb)
        ptrs.append(p)
    return blobs, keep, (ctypes.c_void_p * n)(*ptrs), read_errs


def _probe_single_error(lib, b: bytes, mode: int, s0: int, l0: int, strict_granule: bool) -> str:
    if not b:
        return "empty input"
    cb = ctypes.c_char_p(b)
    ptrs = (ctypes.c_void_p * 1)(ctypes.cast(cb, ctypes.c_void_p).value)
    szs = (ctypes.c_size_t * 1)(len(b))
    s48 = (ctypes.c_int64 * 1)(int(s0))
    l48 = (ctypes.c_int64 * 1)(int(l0))
    out_f = (ctypes.c_int64 * 1)()
    out_c = (ctypes.c_int * 1)()
    out_g = (ctypes.c_int * 1)()
    err = ctypes.create_string_buffer(_ERRCAP)
    rc = lib.cuopus_tts_probe_batch(
        ptrs, szs, s48, l48, 1, int(mode), int(bool(strict_granule)),
        out_f, out_c, out_g, err, _ERRCAP
    )
    if rc:
        msg = err.value.decode("utf-8", errors="replace")
        return msg.split(": ", 1)[1] if msg.startswith("item 0: ") else msg
    return ""


def probe_batch(
    items,
    mode=MODE_F32_44K1,
    starts_48k=None,
    lens_48k=None,
    strict_granule=False,
    on_error: str = "raise",
    return_rc: bool = False,
):
    if on_error not in ("raise", "none"):
        raise ValueError(f"on_error must be 'raise' or 'none', got {on_error!r}")
    ignore = (on_error == "none")
    lib = _load_lib()
    if len(items) == 0:
        return ([], [], [], [], [], {}) if return_rc else ([], [], [], [])
    blobs, _keep, ptrs, read_errs = _blobs_and_ptrs(items, ignore_errors=ignore)
    n = len(blobs)
    szs = (ctypes.c_size_t * n)(*[0 if i in read_errs else len(blobs[i]) for i in range(n)])
    s48 = (ctypes.c_int64 * n)(*(starts_48k if starts_48k is not None else [0] * n))
    l48 = (ctypes.c_int64 * n)(*(lens_48k if lens_48k is not None else [-1] * n))
    out_f = (ctypes.c_int64 * n)()
    out_c = (ctypes.c_int * n)()
    out_g = (ctypes.c_int * n)()
    out_rc = (ctypes.c_int * n)()
    err = ctypes.create_string_buffer(_ERRCAP)
    rc = lib.cuopus_tts_probe_batch_ex(
        ptrs, szs, s48, l48, n, int(mode), int(bool(strict_granule)), int(ignore),
        out_f, out_c, out_g, out_rc, err, _ERRCAP
    )
    if rc and not ignore:
        raise CuopusError(rc, err.value.decode("utf-8", errors="replace"))
    rcs = [int(out_rc[i]) for i in range(n)]
    for idx in read_errs:
        if rcs[idx] == 0:
            rcs[idx] = 3
    frames = [int(out_f[i]) for i in range(n)]
    chans = [int(out_c[i]) for i in range(n)]
    gran_ok = [bool(out_g[i]) for i in range(n)]
    if return_rc:
        return frames, chans, gran_ok, blobs, rcs, read_errs
    return frames, chans, gran_ok, blobs


def decode_batch(
    items,
    mode=MODE_F32_44K1,
    starts_48k=None,
    lens_48k=None,
    seg_s=1.0,
    preroll_ms=500.0,
    stride=DEFAULT_DEC_STRIDE,
    max_batch=2048,
    strict_granule=False,
    device="cuda",
    on_error: str = "raise",
    return_rc: bool = False,
):
    if on_error not in ("raise", "none"):
        raise ValueError(f"on_error must be 'raise' or 'none', got {on_error!r}")
    ignore = (on_error == "none")
    lib = _load_lib()
    if len(items) == 0:
        return ([], [], [], [], {}) if return_rc else []

    blobs, _keep, ptrs, read_errs = _blobs_and_ptrs(items, ignore_errors=ignore)
    n = len(blobs)
    szs = (ctypes.c_size_t * n)(*[0 if i in read_errs else len(blobs[i]) for i in range(n)])
    s48 = (ctypes.c_int64 * n)(*(starts_48k if starts_48k is not None else [0] * n))
    l48 = (ctypes.c_int64 * n)(*(lens_48k if lens_48k is not None else [-1] * n))
    out_f = (ctypes.c_int64 * n)()
    out_c = (ctypes.c_int * n)()
    out_g = (ctypes.c_int * n)()
    probe_rc_arr = (ctypes.c_int * n)()
    err = ctypes.create_string_buffer(_ERRCAP)

    # Single-pass OGG demux + chain plan creation (seg_s="auto" or <=0 selects 1-wave auto sizing)
    seg_s_val = 0.0 if (isinstance(seg_s, str) and seg_s == "auto") else float(seg_s)
    plan = lib.cuopus_tts_plan_create(
        ptrs, szs, s48, l48, n, int(mode), seg_s_val, float(preroll_ms),
        int(bool(strict_granule)), int(ignore),
        out_f, out_c, out_g, probe_rc_arr, err, _ERRCAP
    )
    if not plan:
        msg = err.value.decode("utf-8", errors="replace")
        rc_fail = 3 if "empty input" in msg else 1
        raise CuopusError(rc_fail, msg)

    try:
        probe_rcs = [int(probe_rc_arr[i]) for i in range(n)]
        for idx in read_errs:
            if probe_rcs[idx] == 0:
                probe_rcs[idx] = 3
        frames = [int(out_f[i]) for i in range(n)]
        chans = [int(out_c[i]) for i in range(n)]
        gran_ok = [bool(out_g[i]) for i in range(n)]

        dev = torch.device(device)
        with torch.cuda.device(dev):
            dtype = torch.int16 if mode == MODE_S16_48K else torch.float32
            outs = []
            odevs_list = []
            ocaps_list = []
            for i in range(n):
                if probe_rcs[i] != 0:
                    outs.append(None)
                    odevs_list.append(0)
                    ocaps_list.append(0)
                else:
                    shape = (frames[i], chans[i]) if mode == MODE_S16_48K else (chans[i], frames[i])
                    t = torch.empty(shape, dtype=dtype, device=dev)
                    outs.append(t)
                    odevs_list.append(t.data_ptr())
                    ocaps_list.append(t.numel())

            if all(r != 0 for r in probe_rcs):
                return (outs, probe_rcs, gran_ok, blobs, read_errs) if return_rc else outs

            odevs = (ctypes.c_void_p * n)(*odevs_list)
            ocaps = (ctypes.c_size_t * n)(*ocaps_list)
            exec_f = (ctypes.c_int64 * n)()
            exec_c = (ctypes.c_int * n)()
            exec_rc = (ctypes.c_int * n)()
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.cuopus_tts_plan_execute(
                plan, odevs, ocaps, exec_f, exec_c, exec_rc,
                int(stride), int(max_batch), ctypes.c_void_p(stream),
                err, _ERRCAP
            )
            if rc:
                raise CuopusError(rc, err.value.decode("utf-8", errors="replace"))

            final_rcs = []
            for i in range(n):
                r = probe_rcs[i] if probe_rcs[i] != 0 else int(exec_rc[i])
                final_rcs.append(r)
                if r != 0:
                    outs[i] = None
            if return_rc:
                return outs, final_rcs, gran_ok, blobs, read_errs
            return outs
    finally:
        lib.cuopus_tts_plan_destroy(plan)


def _load_cpu_enc():
    global _cpu_enc_lib
    if _cpu_enc_lib is not None:
        return _cpu_enc_lib
    dll_path = _shared_lib_path("CUOPUS_CPU_CELT_LIB", "cpu_celt_encode.dll", "libcpu_celt_encode.so")
    lib = ctypes.CDLL(dll_path)
    lib.cpu_celt_encode_f32_to_ogg.restype = ctypes.c_int
    lib.cpu_celt_encode_f32_to_ogg.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    _cpu_enc_lib = lib
    return lib


def _load_gpu_enc(dll_override: str = None):
    global _enc_lib, _enc_lib_path
    target = os.path.abspath(dll_override) if dll_override else _shared_lib_path(
        "CUOPUS_ENCODE_LIB", "cuopus_encode.dll", "libcuopus_encode.so"
    )
    if _enc_lib is not None and _enc_lib_path == target:
        return _enc_lib
    _ensure_dll_dirs()
    lib = ctypes.CDLL(target)
    lib.cuopus_enc_batch_f32_planar.restype = ctypes.c_int
    lib.cuopus_enc_batch_f32_planar.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.cuopus_enc_warmup.restype = ctypes.c_int
    lib.cuopus_enc_warmup.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.cuopus_enc_stack_limit_bytes.restype = ctypes.c_longlong
    lib.cuopus_enc_stack_limit_bytes.argtypes = []
    lib.cuopus_enc_workspace_bytes.restype = ctypes.c_longlong
    lib.cuopus_enc_workspace_bytes.argtypes = []
    lib.cuopus_enc_release.restype = None
    lib.cuopus_enc_release.argtypes = []
    _enc_lib = lib
    _enc_lib_path = target
    return lib


def cpu_celt_encode_f32_to_ogg(
    pcm_f32: np.ndarray,
    bitrate_bps: int = 256000,
    complexity: int = 10,
    vbr: int = 1,
    dc_reject: bool = False,
) -> bytes:
    """In-process C floating-point CELT Fullband encoder (`!FIXED_POINT`, `lsb_depth=24`).
    pcm_f32: contiguous float32 ndarray of shape (T_48k, C) or (T_48k,)."""
    lib = _load_cpu_enc()
    if pcm_f32.ndim == 1:
        pcm_f32 = pcm_f32[:, None]
    pcm_f32 = np.ascontiguousarray(pcm_f32, dtype=np.float32)
    frames, ch = pcm_f32.shape
    nf = max(1, (frames + 120 + 959) // 960)
    cap = 512 + nf * (1276 + 16)
    out_buf = ctypes.create_string_buffer(cap)
    out_sz = ctypes.c_size_t(0)
    err = ctypes.create_string_buffer(_ERRCAP)
    rc = lib.cpu_celt_encode_f32_to_ogg(
        pcm_f32.ctypes.data_as(ctypes.c_void_p),
        int(frames), int(ch), int(bitrate_bps), int(complexity), int(vbr), int(bool(dc_reject)),
        ctypes.cast(out_buf, ctypes.c_void_p), cap, ctypes.byref(out_sz),
        err, _ERRCAP,
    )
    if rc:
        raise CuopusError(rc, err.value.decode("utf-8", errors="replace"))
    return out_buf.raw[:out_sz.value]


def gpu_encode_batch_f32(
    tensors_ct,
    bitrates_bps=256000,
    complexity: int = 10,
    vbr: int = 1,
    seg_frames: int = 0,
    preroll_frames: int = 6,
    stride: int = DEFAULT_ENC_STRIDE,
    max_batch: int = 2048,
    dc_reject: bool = False,
    dll_override: str = None,
):
    """CUDA parallel floating-point CELT Fullband Opus encoder (`!FIXED_POINT`, `lsb_depth=24`).
    tensors_ct: list of contiguous float32 CUDA tensors on the same device, each shape (C, T_48k).
    Returns: list of RFC 7845 .opus byte strings."""
    lib = _load_gpu_enc(dll_override=dll_override)
    n = len(tensors_ct)
    if n == 0:
        return []
    if isinstance(bitrates_bps, int):
        bitrates_bps = [bitrates_bps] * n

    dev = tensors_ct[0].device
    max_pkt_stride = 64
    for i, t in enumerate(tensors_ct):
        c = 1 if t.ndim == 1 else int(t.shape[0])
        bps = min(int(bitrates_bps[i]), 260000 * c)
        avg_total = max(3, (bps * 20 + 4000) // 8000)
        pmax = min(1276, (avg_total * 2 + 64) if vbr > 0 else (avg_total + 8))
        if pmax > max_pkt_stride:
            max_pkt_stride = pmax

    devs = []
    frames = []
    chans = []
    out_bufs = []
    out_ptrs = []
    out_caps = []
    for i, t in enumerate(tensors_ct):
        if not (t.is_cuda and t.dtype == torch.float32 and t.is_contiguous() and t.device == dev):
            raise ValueError("gpu_encode_batch_f32 expects contiguous float32 CUDA tensors on the same device")
        if t.ndim == 1:
            t = t.unsqueeze(0)
        c, f = t.shape
        devs.append(t.data_ptr())
        frames.append(int(f))
        chans.append(int(c))
        nf = max(1, (f + 120 + 959) // 960)
        cap = 512 + nf * (max_pkt_stride + 16)
        buf = ctypes.create_string_buffer(cap)
        out_bufs.append(buf)
        out_ptrs.append(ctypes.cast(buf, ctypes.c_void_p))
        out_caps.append(cap)

    c_devs = (ctypes.c_void_p * n)(*devs)
    c_frms = (ctypes.c_int64 * n)(*frames)
    c_chns = (ctypes.c_int * n)(*chans)
    c_brs  = (ctypes.c_int * n)(*[int(b) for b in bitrates_bps])
    c_optr = (ctypes.c_void_p * n)(*out_ptrs)
    c_ocap = (ctypes.c_size_t * n)(*out_caps)
    c_oszs = (ctypes.c_size_t * n)()
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        err = ctypes.create_string_buffer(_ERRCAP)
        rc = lib.cuopus_enc_batch_f32_planar(
            c_devs, c_frms, c_chns, c_brs, n,
            int(complexity), int(vbr), int(seg_frames), int(preroll_frames),
            int(stride), int(max_batch), int(bool(dc_reject)),
            c_optr, c_ocap, c_oszs, ctypes.c_void_p(stream),
            err, _ERRCAP,
        )
    if rc:
        raise CuopusError(rc, err.value.decode("utf-8", errors="replace"))
    return [out_bufs[i].raw[:c_oszs[i]] for i in range(n)]


def enc_warmup(device="cuda", dll_override: str = None):
    lib = _load_gpu_enc(dll_override=dll_override)
    err = ctypes.create_string_buffer(_ERRCAP)
    with torch.cuda.device(torch.device(device)):
        rc = lib.cuopus_enc_warmup(err, _ERRCAP)
    if rc:
        raise CuopusError(rc, err.value.decode("utf-8", errors="replace"))


def enc_stack_limit_bytes(dll_override: str = None) -> int:
    return int(_load_gpu_enc(dll_override=dll_override).cuopus_enc_stack_limit_bytes())


def enc_workspace_bytes(dll_override: str = None) -> int:
    return int(_load_gpu_enc(dll_override=dll_override).cuopus_enc_workspace_bytes())


_ENC_PIN_STAGE = None


def release_enc_workspaces(dll_override: str = None):
    global _ENC_PIN_STAGE
    _ENC_PIN_STAGE = None
    if dll_override is not None:
        _load_gpu_enc(dll_override=dll_override).cuopus_enc_release()
    elif _enc_lib is not None:
        _enc_lib.cuopus_enc_release()


def _load_full_enc():
    global _full_enc_lib
    if _full_enc_lib is not None:
        return _full_enc_lib
    dll_path = _shared_lib_path("CUOPUS_FULL_CPU_LIB", "full_libopus_encode.dll", "libfull_libopus_encode.so")
    lib = ctypes.CDLL(dll_path)
    lib.full_opus_encode_f32_to_ogg.restype = ctypes.c_int
    lib.full_opus_encode_f32_to_ogg.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    _full_enc_lib = lib
    return lib


def full_cpu_encode_f32_to_ogg(
    pcm_f32: np.ndarray,
    bitrate_bps: int = 256000,
    complexity: int = 10,
    vbr: int = 1,
) -> bytes:
    """In-process official FLOAT libopus 1.5.2 encoder (SILK/Hybrid/CELT + tonality analysis, AVX2, GIL-free).
    pcm_f32: contiguous float32 ndarray of shape (T_48k, C) or (T_48k,)."""
    lib = _load_full_enc()
    if pcm_f32.ndim == 1:
        pcm_f32 = pcm_f32[:, None]
    pcm_f32 = np.ascontiguousarray(pcm_f32, dtype=np.float32)
    frames, ch = pcm_f32.shape
    nf = max(1, (frames + 312 + 959) // 960)
    cap = 512 + nf * (1276 + 16)
    out_buf = ctypes.create_string_buffer(cap)
    out_sz = ctypes.c_size_t(0)
    err = ctypes.create_string_buffer(_ERRCAP)
    rc = lib.full_opus_encode_f32_to_ogg(
        pcm_f32.ctypes.data_as(ctypes.c_void_p),
        int(frames), int(ch), int(bitrate_bps), int(complexity), int(vbr),
        ctypes.cast(out_buf, ctypes.c_void_p), cap, ctypes.byref(out_sz),
        err, _ERRCAP,
    )
    if rc:
        raise CuopusError(rc, err.value.decode("utf-8", errors="replace"))
    return out_buf.raw[:out_sz.value]


# ---- Dependency-free Kaiser polyphase FIR resampler (44.1k / 24k / 16k -> 48k) ----
_up_kernel_cache = {}


def _build_polyphase_kaiser_kernel(orig_sr: int, new_sr: int, dev: torch.device):
    key = (orig_sr, new_sr, dev.type, dev.index or 0)
    cached = _up_kernel_cache.get(key)
    if cached is not None:
        return cached
    g = math.gcd(orig_sr, new_sr)
    down = orig_sr // g
    up = new_sr // g
    rolloff = 0.945
    beta = 14.769656459379492
    nzero = 16
    scale = min(1.0, float(up) / float(down)) * rolloff
    half = int(math.ceil(nzero / scale))
    width = down + 2 * half
    i0_beta = float(np.i0(beta))

    weight = np.zeros((up, 1, width), dtype=np.float32)
    j_idx = np.arange(width, dtype=np.float64)
    for p in range(up):
        pos = (p * down) / float(up)
        q_p = int(math.floor(pos))
        frac = pos - q_p
        delta_in = (j_idx - (half - 1) - q_p) - frac
        z = delta_in * scale
        mask = np.abs(z) < nzero
        zm = z[mask]
        sinc = np.sinc(zm)
        u = zm / float(nzero)
        win = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / i0_beta
        row = np.zeros(width, dtype=np.float64)
        row[mask] = sinc * win * scale
        s = row.sum()
        if s != 0.0:
            row /= s
        weight[p, 0, :] = row.astype(np.float32)

    w_dev = torch.from_numpy(weight).to(dev)
    info = (w_dev, up, down, half - 1, width)
    _up_kernel_cache[key] = info
    return info


def _resample_planar_gpu(x: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
    """Resample (C, T) or (B, C, T) float32 tensor on GPU/CPU with Kaiser polyphase FIR."""
    if orig_sr == new_sr:
        return x
    squeeze = (x.ndim == 2)
    if squeeze:
        x = x.unsqueeze(0)
    bsz, ch, t_in = x.shape
    if t_in == 0:
        return x.squeeze(0) if squeeze else x
    w_dev, up, down, left_pad, width = _build_polyphase_kaiser_kernel(orig_sr, new_sr, x.device)
    out_len = (t_in * up + down - 1) // down
    n_steps = (out_len + up - 1) // up
    need_in = (n_steps - 1) * down + width
    right_pad = max(0, need_in - (t_in + left_pad))
    flat = x.reshape(bsz * ch, 1, t_in)
    padded = F.pad(flat, (left_pad, right_pad))
    y = F.conv1d(padded, w_dev, stride=down)  # (B*C, up, n_steps)
    y = y.transpose(1, 2).reshape(bsz, ch, n_steps * up)[:, :, :out_len].contiguous()
    return y.squeeze(0) if squeeze else y


def _write_opus_files(blobs, out_paths):
    if len(blobs) != len(out_paths):
        raise ValueError(f"len(out_paths)={len(out_paths)} != len(waveforms)={len(blobs)}")
    def _w(pair):
        b, p = pair
        parent = os.path.dirname(os.path.abspath(p))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(p, "wb") as f:
            f.write(b)
    if len(blobs) >= 8:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            list(ex.map(_w, zip(blobs, out_paths)))
    else:
        for pair in zip(blobs, out_paths):
            _w(pair)


def decode_opus(
    items,
    sr: int = 48000,
    dtype: str = "float32",
    layout: str = "CT",
    starts_48k=None,
    lens_48k=None,
    seg_s: float = 1.0,
    preroll_ms: float = 500.0,
    stride: int = DEFAULT_DEC_STRIDE,
    max_batch: int = 2048,
    strict_granule: bool = False,
    on_error: str = "raise",
    device="cuda",
    return_meta: bool = False,
):
    """Batch-decode OGG/Opus paths or byte buffers directly into CUDA tensors.

    Args:
        items: Sequence of file paths or bytes-like OGG/Opus payloads.
        sr: Target sample rate (48000, 44100, 24000, or 16000).
        dtype: "float32" or "int16" (int16 supported at sr=48000).
        layout: "CT" for (channels, frames) or "TC" for (frames, channels).
        starts_48k: Optional per-item start sample offsets at 48 kHz.
        lens_48k: Optional per-item sample lengths at 48 kHz (-1 for until end).
        seg_s: Parallel chain duration in seconds (default 1.0; use 1e9 for serial per-item).
        preroll_ms: Decoder convergence preroll in ms (default 500.0 -> ~3 ULP vs serial libopus).
        stride: CUDA thread stride per chain (default DEFAULT_DEC_STRIDE).
        max_batch: Maximum concurrent chains per kernel launch to bound workspace VRAM (default 2048).
        strict_granule: Require every OGG page granule_position to match packet TOC sums.
        on_error: "raise" (default) or "none" (isolate corrupt items as None without aborting batch).
        device: Target PyTorch CUDA device (e.g., "cuda", "cuda:0", "cuda:1").
        return_meta: If True, returns (tensors, metas).
    """
    if sr == 48000 and dtype == "int16":
        mode = MODE_S16_48K
    elif sr == 48000 and dtype == "float32":
        mode = MODE_F32_48K
    elif sr == 44100 and dtype == "float32":
        mode = MODE_F32_44K1
    elif sr == 24000 and dtype == "float32":
        mode = MODE_F32_24K
    elif sr == 16000 and dtype == "float32":
        mode = MODE_F32_16K
    else:
        raise ValueError(
            f"Unsupported (sr={sr}, dtype={dtype}); supported: "
            "(48000, float32|int16), (44100, float32), (24000, float32), (16000, float32)"
        )
    if layout not in ("CT", "TC"):
        raise ValueError(f"layout must be 'CT' or 'TC', got {layout!r}")
    if on_error not in ("raise", "none"):
        raise ValueError(f"on_error must be 'raise' or 'none', got {on_error!r}")

    if len(items) == 0:
        return ([], []) if return_meta else []

    raw, final_rcs, gran_ok, blobs, read_errs = decode_batch(
        items, mode=mode, starts_48k=starts_48k, lens_48k=lens_48k,
        seg_s=seg_s, preroll_ms=preroll_ms, stride=stride, max_batch=max_batch,
        strict_granule=strict_granule, device=device,
        on_error=on_error, return_rc=True,
    )
    lib = _load_lib()
    outs = []
    metas = []
    for i, t in enumerate(raw):
        if t is None or final_rcs[i] != 0:
            outs.append(None)
            if return_meta:
                rc_i = final_rcs[i]
                if i in read_errs:
                    emsg = read_errs[i]
                elif rc_i in (1, 3, 4):
                    s0 = starts_48k[i] if starts_48k is not None else 0
                    l0 = lens_48k[i] if lens_48k is not None else -1
                    emsg = _probe_single_error(lib, blobs[i], mode, s0, l0, strict_granule) or f"probe error rc={rc_i}"
                elif rc_i == 2:
                    emsg = "device arena overflow"
                elif rc_i == 5:
                    emsg = "decoded frame count mismatch"
                else:
                    emsg = f"opus packet decode error ({rc_i})"
                metas.append({
                    "ok": False,
                    "rc": rc_i,
                    "error": emsg,
                    "sr": int(sr),
                    "channels": 0,
                    "frames": 0,
                    "dtype": dtype,
                    "layout": layout,
                })
            continue

        if mode == MODE_S16_48K:
            f, c = int(t.shape[0]), int(t.shape[1])
            o = t.T.contiguous() if layout == "CT" else t
        else:
            c, f = int(t.shape[0]), int(t.shape[1])
            o = t if layout == "CT" else t.T.contiguous()
        outs.append(o)
        if return_meta:
            metas.append({
                "ok": True,
                "rc": 0,
                "sr": int(sr),
                "channels": c,
                "frames": f,
                "dtype": dtype,
                "layout": layout,
                "granule_strict_ok": gran_ok[i],
            })
    return (outs, metas) if return_meta else outs


def _normalize_waveform_ct(w, layout: str) -> torch.Tensor:
    if isinstance(w, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
    elif isinstance(w, torch.Tensor):
        t = w.to(dtype=torch.float32) if w.dtype != torch.float32 else w
    else:
        raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(w)}")
    if t.ndim == 1:
        t = t.unsqueeze(0)
    elif t.ndim == 2:
        if layout == "TC":
            t = t.T
    else:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {tuple(t.shape)}")
    if int(t.shape[0]) not in (1, 2):
        raise ValueError(f"Expected 1 or 2 channels (check `layout={layout!r}`), got channels={t.shape[0]} with shape {tuple(w.shape)}")
    return t.contiguous()


def _batch_to_gpu_ct(norm_list, dev: torch.device):
    """Transfer a batch of normalized (C, T) waveforms to `dev` using a single pinned PCIe DMA."""
    global _ENC_PIN_STAGE
    need_elems = 0
    any_cpu = False
    for t in norm_list:
        if not t.is_cuda or t.device != dev:
            need_elems += int(t.numel())
            any_cpu = True
    if not any_cpu:
        return norm_list
    if need_elems == 0:
        return [t.to(device=dev) for t in norm_list]

    if _ENC_PIN_STAGE is None or int(_ENC_PIN_STAGE.numel()) < need_elems:
        try:
            _ENC_PIN_STAGE = torch.empty(need_elems, dtype=torch.float32, pin_memory=True)
        except RuntimeError:
            _ENC_PIN_STAGE = None

    if _ENC_PIN_STAGE is not None:
        h_pin = _ENC_PIN_STAGE[:need_elems]
        off = 0
        for t in norm_list:
            if not t.is_cuda or t.device != dev:
                tc = t.cpu() if t.is_cuda else t
                nel = int(tc.numel())
                h_pin[off:off + nel].copy_(tc.view(-1))
                off += nel
        d_flat = h_pin.to(device=dev, non_blocking=True)
        out = []
        off = 0
        for t in norm_list:
            if t.is_cuda and t.device == dev:
                out.append(t)
            else:
                nel = int(t.numel())
                out.append(d_flat[off:off + nel].view(t.shape))
                off += nel
        return out

    return [t.to(device=dev, non_blocking=True).contiguous() for t in norm_list]


def encode_opus_gpu(
    tensors,
    sr: int = 48000,
    bitrates_bps=256000,
    layout: str = "CT",
    complexity: int = 10,
    vbr: int = 1,
    seg_frames: int = 0,
    preroll_frames: int = 6,
    stride: int = DEFAULT_ENC_STRIDE,
    max_batch: int = 2048,
    dc_reject: bool = False,
    device=None,
    out_paths=None,
    allow_low_bitrate_celt: bool = False,
    dll_override: str = None,
):
    """Encode a batch of float32 CUDA/CPU tensors or NumPy arrays (sr=48000, 44100, 24000, or 16000)
    into RFC 7845 OGG/Opus byte strings using floating-point CUDA CELT Fullband (recommended 96-256 kbps)."""
    n = len(tensors)
    if n == 0:
        return []
    if sr not in (48000, 44100, 24000, 16000):
        raise ValueError(f"encode_opus_gpu supports sr in (48000, 44100, 24000, 16000), got {sr}")
    if layout not in ("CT", "TC"):
        raise ValueError(f"layout must be 'CT' or 'TC', got {layout!r}")

    br_list = [int(bitrates_bps)] * n if isinstance(bitrates_bps, int) else [int(b) for b in bitrates_bps]
    if len(br_list) != n:
        raise ValueError(f"len(bitrates_bps)={len(br_list)} != len(tensors)={n}")
    if not allow_low_bitrate_celt and any(b < 64000 for b in br_list):
        min_b = min(br_list)
        raise ValueError(
            f"encode_opus_gpu uses CELT Fullband and requires bitrate >= 64000 bps (got {min_b}). "
            "For speech bitrates < 64 kbps (SILK/Hybrid), use `encode_opus(..., backend='auto')` "
            "or `full_cpu_encode_f32_to_ogg(...)`."
        )

    if device is not None:
        dev = torch.device(device)
    elif isinstance(tensors[0], torch.Tensor) and tensors[0].is_cuda:
        dev = tensors[0].device
    else:
        dev = torch.device("cuda")

    norm_all = [_normalize_waveform_ct(t, layout) for t in tensors]
    all_on_target_gpu = all(t.is_cuda and t.device == dev for t in norm_all)

    # Stream CPU inputs in <= 512 MiB pinned DMA groups so 64x15s (366 MiB) runs in 1 batch
    max_group_elems = (512 * 1024 * 1024) // 4
    all_blobs = []

    with torch.cuda.device(dev):
        g0 = 0
        while g0 < n:
            if all_on_target_gpu:
                g1 = n
            else:
                acc_el = 0
                g1 = g0
                while g1 < n and (g1 == g0 or acc_el + int(norm_all[g1].numel()) <= max_group_elems):
                    acc_el += int(norm_all[g1].numel())
                    g1 += 1
            sub_ct = _batch_to_gpu_ct(norm_all[g0:g1], dev)
            if sr == 48000:
                t48_list = sub_ct
            else:
                shapes = {tuple(t.shape) for t in sub_ct}
                if len(shapes) == 1 and len(sub_ct) > 1:
                    t48_list = []
                    for i0 in range(0, len(sub_ct), 16):
                        up_b = _resample_planar_gpu(torch.stack(sub_ct[i0:i0 + 16], dim=0), sr, 48000)
                        for k in range(up_b.shape[0]):
                            t48_list.append(up_b[k])
                        del up_b
                else:
                    t48_list = [_resample_planar_gpu(t, sr, 48000) for t in sub_ct]
            sub_blobs = gpu_encode_batch_f32(
                t48_list, bitrates_bps=br_list[g0:g1], complexity=complexity,
                vbr=vbr, seg_frames=seg_frames, preroll_frames=preroll_frames,
                stride=stride, max_batch=max_batch, dc_reject=dc_reject,
                dll_override=dll_override,
            )
            all_blobs.extend(sub_blobs)
            del sub_ct, t48_list
            g0 = g1

    if out_paths is not None:
        _write_opus_files(all_blobs, out_paths)
    return all_blobs


def encode_opus(
    waveforms,
    sr: int = 48000,
    bitrates_bps=256000,
    layout: str = "CT",
    complexity: int = 10,
    vbr: int = 1,
    backend: str = "auto",
    max_workers: int = 8,
    max_batch: int = 2048,
    device=None,
    out_paths=None,
):
    """Unified batch Opus encoder:
      - `backend="auto"` (default): uses `encode_opus_gpu` when CUDA is available and all bitrates >= 64 kbps;
        automatically dispatches to multi-threaded official CPU `libopus 1.5.2` (SILK/Hybrid/CELT + tonality)
        when bitrates < 64 kbps or CUDA is unavailable.
      - `backend="gpu"`: forces GPU CELT Fullband encoder.
      - `backend="cpu"`: forces multi-threaded GIL-free official CPU `libopus 1.5.2` encoder.
    """
    n = len(waveforms)
    if n == 0:
        return []
    if sr not in (48000, 44100, 24000, 16000):
        raise ValueError(f"encode_opus supports sr in (48000, 44100, 24000, 16000), got {sr}")
    if layout not in ("CT", "TC"):
        raise ValueError(f"layout must be 'CT' or 'TC', got {layout!r}")
    if backend not in ("auto", "gpu", "cpu"):
        raise ValueError(f"backend must be 'auto', 'gpu', or 'cpu', got {backend!r}")

    br_list = [int(bitrates_bps)] * n if isinstance(bitrates_bps, int) else [int(b) for b in bitrates_bps]
    use_gpu = (
        backend == "gpu"
        or (backend == "auto" and torch.cuda.is_available() and all(b >= 64000 for b in br_list))
    )
    if use_gpu:
        return encode_opus_gpu(
            waveforms, sr=sr, bitrates_bps=br_list, layout=layout,
            complexity=complexity, vbr=vbr, max_batch=max_batch,
            device=device, out_paths=out_paths,
        )

    # Multi-threaded GIL-free official CPU libopus 1.5.2 path
    pcm_tc_list = []
    for w in waveforms:
        if isinstance(w, torch.Tensor):
            t = w.detach().to(dtype=torch.float32)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            elif layout == "TC":
                t = t.T
            if sr != 48000:
                t = _resample_planar_gpu(t, sr, 48000)
            arr = t.T.contiguous().cpu().numpy()
        else:
            arr = np.asarray(w, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            elif layout == "CT":
                arr = arr.T
            if sr != 48000:
                t_cpu = torch.from_numpy(np.ascontiguousarray(arr.T))
                arr = _resample_planar_gpu(t_cpu, sr, 48000).T.contiguous().numpy()
            else:
                arr = np.ascontiguousarray(arr, dtype=np.float32)
        pcm_tc_list.append(arr)

    def _enc_one(idx):
        return full_cpu_encode_f32_to_ogg(pcm_tc_list[idx], bitrate_bps=br_list[idx], complexity=complexity, vbr=vbr)

    if n >= 2 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, n)) as ex:
            blobs = list(ex.map(_enc_one, range(n)))
    else:
        blobs = [_enc_one(i) for i in range(n)]

    if out_paths is not None:
        _write_opus_files(blobs, out_paths)
    return blobs
