# -*- coding: utf-8 -*-
"""Self-contained synthetic test suite for cuda-opus.

Requires zero external audio files: all test signals and malformed/transcoded
OGG containers are synthesized in memory.

Run:
    python -X utf8 tests/self_test.py
"""
import os
import struct
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cuda_opus as cf


def _build_ogg_crc_table():
    tbl = []
    for i in range(256):
        r = i << 24
        for _ in range(8):
            if r & 0x80000000:
                r = ((r << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                r = (r << 1) & 0xFFFFFFFF
        tbl.append(r)
    return tbl


_OGG_CRC_TABLE = _build_ogg_crc_table()


def _ogg_crc32(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = ((crc << 8) ^ _OGG_CRC_TABLE[((crc >> 24) ^ b) & 0xFF]) & 0xFFFFFFFF
    return crc


def _patch_ogg_pages(ogg_bytes: bytes, granule_offset: int = 0, corrupt_audio_page: int = -1) -> bytes:
    """Rewrite OGG pages to inject a positive granule_position offset (simulating
    Vorbis/WMA/ASF -> Opus remuxed streams) or corrupt a specific audio packet
    while keeping valid OGG page CRCs."""
    buf = bytearray(ogg_bytes)
    pos = 0
    page_idx = 0
    audio_page_idx = 0
    n = len(buf)
    while pos + 27 <= n:
        if buf[pos:pos + 4] != b"OggS":
            break
        nsegs = buf[pos + 26]
        hdr_len = 27 + nsegs
        body_len = sum(buf[pos + 27:pos + hdr_len])
        page_end = pos + hdr_len + body_len
        if page_end > n:
            break
        gran = struct.unpack_from("<q", buf, pos + 6)[0]
        if page_idx >= 2:
            if granule_offset != 0 and gran > 0:
                struct.pack_into("<q", buf, pos + 6, gran + granule_offset)
            if audio_page_idx == corrupt_audio_page and body_len >= 4:
                buf[pos + hdr_len] = 0xFB
                buf[pos + hdr_len + 1] = 0x07
            audio_page_idx += 1
        struct.pack_into("<I", buf, pos + 22, 0)
        crc = _ogg_crc32(bytes(buf[pos:page_end]))
        struct.pack_into("<I", buf, pos + 22, crc)
        pos = page_end
        page_idx += 1
    return bytes(buf)


def _patch_opushead_channels(ogg_bytes: bytes, new_channels: int) -> bytes:
    buf = bytearray(ogg_bytes)
    nsegs = buf[26]
    hdr_len = 27 + nsegs
    body_len = sum(buf[27:hdr_len])
    page_end = hdr_len + body_len
    assert buf[hdr_len:hdr_len + 8] == b"OpusHead"
    buf[hdr_len + 9] = new_channels & 0xFF
    struct.pack_into("<I", buf, 22, 0)
    struct.pack_into("<I", buf, 22, _ogg_crc32(bytes(buf[:page_end])))
    return bytes(buf)


def _synth_signal(frames: int, channels: int, sr: int = 48000, amp: float = 0.5) -> np.ndarray:
    t = np.arange(frames, dtype=np.float64) / float(sr)
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 1.7 * t)
    c0 = amp * env * (
        0.55 * np.sin(2.0 * np.pi * 220.0 * t + 0.3 * np.sin(2.0 * np.pi * 3.0 * t))
        + 0.30 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 3100.0 * t)
    )
    if channels == 1:
        return c0.astype(np.float32)[:, None]
    c1 = amp * env * (
        0.50 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1320.0 * t + 0.5)
        + 0.15 * np.sin(2.0 * np.pi * 4200.0 * t)
    )
    return np.stack([c0, c1], axis=1).astype(np.float32)


def _rms_dbfs(x: torch.Tensor) -> float:
    rms = float(torch.sqrt(torch.mean(x.double() ** 2)).item())
    return 20.0 * np.log10(max(rms, 1e-30))


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA device not available"
    cap_mib = os.environ.get("GPU_CAP_MIB")
    if cap_mib:
        total_mib = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        torch.cuda.set_per_process_memory_fraction(min(0.95, float(cap_mib) / total_mib), 0)

    n_gpus = torch.cuda.device_count()
    dev_name = torch.cuda.get_device_name(0)
    print(f"[cuda-opus self_test] GPU 0: {dev_name} (visible GPUs: {n_gpus})")

    cf.warmup()
    cf.enc_warmup()
    dec_stack_kib = cf.stack_limit_bytes() / 1024.0
    print(f"[init] decoder stack_limit={dec_stack_kib:.2f} KiB/thread")

    # ------------------------------------------------------------------
    # Test 1: Multi-mode decode (SILK, Hybrid, CELT), odd frame lengths,
    #         parallel vs serial convergence, 48k/44.1k/24k/16k & slicing
    # ------------------------------------------------------------------
    pcm_silk_1ch = _synth_signal(48000 * 3 + 123, 1)       # 144,123 samples (SILK 20 kbps)
    pcm_hyb_2ch  = _synth_signal(48000 * 3 + 777, 2)       # 144,777 samples (Hybrid 44 kbps)
    pcm_celt_2ch = _synth_signal(48000 * 4 + 321, 2)       # 192,321 samples (CELT 256 kbps)

    ogg_silk = cf.full_cpu_encode_f32_to_ogg(pcm_silk_1ch, bitrate_bps=20000)
    ogg_hyb  = cf.full_cpu_encode_f32_to_ogg(pcm_hyb_2ch,  bitrate_bps=44000)
    ogg_celt = cf.full_cpu_encode_f32_to_ogg(pcm_celt_2ch, bitrate_bps=256000)
    batch = [ogg_silk, ogg_hyb, ogg_celt]
    exp_48k = [144123, 144777, 192321]
    exp_ch  = [1, 2, 2]

    par_48k = cf.decode_opus(batch, sr=48000, dtype="float32", layout="CT", seg_s=1.0, preroll_ms=500.0)
    ser_48k = cf.decode_opus(batch, sr=48000, dtype="float32", layout="CT", seg_s=1e9, preroll_ms=0.0)
    for i, (tp, ts) in enumerate(zip(par_48k, ser_48k)):
        assert tuple(tp.shape) == (exp_ch[i], exp_48k[i]), f"shape mismatch item {i}: {tp.shape}"
        max_diff = float((tp - ts).abs().max().item())
        assert max_diff < 2e-5, f"parallel vs serial mismatch on item {i}: max_diff={max_diff:.3e}"

    out_s16 = cf.decode_opus(batch, sr=48000, dtype="int16", layout="TC")
    out_44k = cf.decode_opus(batch, sr=44100, dtype="float32", layout="CT")
    out_24k = cf.decode_opus(batch, sr=24000, dtype="float32", layout="CT")
    out_16k = cf.decode_opus(batch, sr=16000, dtype="float32", layout="CT")
    for i in range(3):
        assert tuple(out_s16[i].shape) == (exp_48k[i], exp_ch[i]) and out_s16[i].dtype == torch.int16
        assert out_44k[i].shape == (exp_ch[i], (exp_48k[i] * 147 + 159) // 160)
        assert out_24k[i].shape == (exp_ch[i], (exp_48k[i] + 1) // 2)
        assert out_16k[i].shape == (exp_ch[i], (exp_48k[i] + 2) // 3)

    starts = [24000, 48000, 60123]
    lens   = [48000, 36000, 50000]
    sliced = cf.decode_opus(batch, sr=48000, dtype="float32", starts_48k=starts, lens_48k=lens)
    for i in range(3):
        ref = ser_48k[i][:, starts[i]:starts[i] + lens[i]]
        sdiff = float((sliced[i] - ref).abs().max().item())
        assert tuple(sliced[i].shape) == (exp_ch[i], lens[i])
        assert sdiff < 2e-5, f"slice mismatch item {i}: {sdiff:.3e}"
    print("[PASS 1/6] SILK/Hybrid/CELT decode, odd sample counts, 48k/44.1k/24k/16k resampling & slicing")

    # ------------------------------------------------------------------
    # Test 2: Floating-point dynamic range (-105 dBFS quiet & 1.20 peak)
    # ------------------------------------------------------------------
    t_vec = torch.arange(48000 * 2, device="cuda", dtype=torch.float32) / 48000.0
    quiet_amp = 10.0 ** (-105.0 / 20.0)
    sig_quiet = (quiet_amp * torch.sin(2.0 * np.pi * 440.0 * t_vec)).unsqueeze(0).contiguous()
    sig_hot = torch.stack([
        1.20 * torch.sin(2.0 * np.pi * 440.0 * t_vec),
        1.15 * torch.sin(2.0 * np.pi * 554.37 * t_vec),
    ], dim=0).contiguous()

    enc_blobs = cf.encode_opus_gpu([sig_quiet, sig_hot], sr=48000, bitrates_bps=[160000, 256000])
    dec_q, dec_h = cf.decode_opus(enc_blobs, sr=48000, dtype="float32")

    rms_q = _rms_dbfs(dec_q[:, 2400:-2400])
    assert -115.0 < rms_q < -98.0, f"-105 dBFS signal lost or corrupted: {rms_q:.2f} dBFS"
    peak_h = float(dec_h[:, 2400:-2400].abs().max().item())
    assert peak_h > 1.10, f"unclipped >1.0 float32 peak was clipped: peak={peak_h:.4f}"
    print(f"[PASS 2/6] Floating-point dynamic range: -105 dBFS -> {rms_q:.2f} dBFS, 1.20 peak -> {peak_h:.4f}")

    # ------------------------------------------------------------------
    # Test 3: Positive OGG granule_position PTS offset tolerance
    # ------------------------------------------------------------------
    ogg_shifted = _patch_ogg_pages(ogg_celt, granule_offset=30000)
    dec_shift, meta_shift = cf.decode_opus([ogg_shifted], sr=48000, return_meta=True)
    assert meta_shift[0]["ok"] is True and meta_shift[0]["granule_strict_ok"] is False
    assert dec_shift[0].shape == par_48k[2].shape
    shift_diff = float((dec_shift[0] - par_48k[2]).abs().max().item())
    assert shift_diff == 0.0, f"granule-offset stream differed from clean stream: {shift_diff}"

    raised_strict = False
    try:
        cf.decode_opus([ogg_shifted], sr=48000, strict_granule=True)
    except cf.CuopusError:
        raised_strict = True
    assert raised_strict, "strict_granule=True should reject shifted granule_position"
    print("[PASS 3/6] Positive OGG granule_position offset handled cleanly (0 sample loss, 0 diff)")

    # ------------------------------------------------------------------
    # Test 4: Batch error isolation (on_error="none", return_meta=True)
    # ------------------------------------------------------------------
    ogg_bad_pkt = _patch_ogg_pages(ogg_celt, corrupt_audio_page=1)
    ogg_6ch = _patch_opushead_channels(ogg_hyb, 6)
    mixed_items = [
        ogg_silk,                                  # 0: valid 1ch
        b"",                                       # 1: empty bytes
        ogg_hyb,                                   # 2: valid 2ch
        b"RIFF\x24\x00\x00\x00WAVEfmt ",           # 3: non-OGG header
        os.path.join(ROOT, "_nonexistent_00.opus"),# 4: missing file
        ogg_bad_pkt,                               # 5: mid-stream corrupt Opus packet (GPU kernel rc=-4)
        ogg_6ch,                                   # 6: unsupported 6ch OpusHead
        ogg_celt,                                  # 7: valid 2ch
    ]
    for sr_test in (48000, 44100, 24000):
        clean_only = cf.decode_opus([ogg_silk, ogg_hyb, ogg_celt], sr=sr_test)
        mixed_out, mixed_meta = cf.decode_opus(mixed_items, sr=sr_test, on_error="none", return_meta=True)
        for bad_i in (1, 3, 4, 5, 6):
            assert mixed_out[bad_i] is None, f"expected None at corrupt index {bad_i}"
            assert mixed_meta[bad_i]["ok"] is False and mixed_meta[bad_i]["rc"] != 0
        for ok_idx, ref_idx in ((0, 0), (2, 1), (7, 2)):
            assert mixed_out[ok_idx] is not None and mixed_meta[ok_idx]["ok"] is True
            d = float((mixed_out[ok_idx] - clean_only[ref_idx]).abs().max().item())
            assert d == 0.0, f"valid item {ok_idx} altered by corrupt neighbors at sr={sr_test}: {d}"
    print("[PASS 4/6] Batch error isolation (on_error='none') verified at 48k, 44.1k, and 24k")

    # ------------------------------------------------------------------
    # Test 5: Low-bitrate CELT guard, unified encode_opus auto-fallback,
    #         24k/44.1k dependency-free Kaiser upsampler, and out_paths
    # ------------------------------------------------------------------
    guarded = False
    try:
        cf.encode_opus_gpu([sig_hot], sr=48000, bitrates_bps=32000)
    except ValueError:
        guarded = True
    assert guarded, "encode_opus_gpu should guard against bitrates < 64 kbps by default"

    # Unified encode_opus(..., backend="auto") handles 24 kbps SILK via CPU and 192 kbps via GPU
    pcm_24k_tc = _synth_signal(24000 * 3, 2, sr=24000)
    with tempfile.TemporaryDirectory() as tmpd:
        out_p = [os.path.join(tmpd, f"t_{k}.opus") for k in range(2)]
        auto_low = cf.encode_opus([pcm_24k_tc, pcm_24k_tc], sr=24000, layout="TC", bitrates_bps=28000, backend="auto", out_paths=out_p)
        dec_from_files = cf.decode_opus(out_p, sr=24000)
        assert len(auto_low) == 2 and dec_from_files[0].shape[0] == 2 and abs(dec_from_files[0].shape[1] - 72000) <= 32

    t44_list = [torch.from_numpy(_synth_signal(44100 * 3, 2, sr=44100).T.copy()).cuda() for _ in range(4)]
    enc_44k = cf.encode_opus_gpu(t44_list, sr=44100, bitrates_bps=192000, max_batch=32)
    dec_44k = cf.decode_opus(enc_44k, sr=44100, max_batch=32)
    for orig, rec in zip(t44_list, dec_44k):
        assert orig.shape[0] == rec.shape[0] and abs(orig.shape[1] - rec.shape[1]) <= 64
    print("[PASS 5/6] <64k CELT guard, encode_opus(backend='auto'), 24k/44.1k encode, and file output")

    # ------------------------------------------------------------------
    # Test 6: Strict max_batch VRAM capping & multi-GPU workspace release
    # ------------------------------------------------------------------
    cf.release_workspaces()
    cf.release_enc_workspaces()
    many_oggs = [ogg_celt + b"" for _ in range(32)]  # 32 x ~4s = ~128 chains
    _ = cf.decode_opus(many_oggs, sr=44100, max_batch=16)
    ws_dec_mib = cf.workspace_bytes() / (1024 * 1024)
    assert ws_dec_mib < 50.0, f"44.1k max_batch=16 workspace exceeded bound: {ws_dec_mib:.1f} MiB"

    if n_gpus >= 2:
        t_gpu1 = cf.decode_opus([ogg_celt], sr=24000, device="cuda:1")[0]
        assert t_gpu1.device.index == 1 and t_gpu1.shape == (2, (192321 + 1) // 2)
        t_gpu0 = cf.decode_opus([ogg_celt], sr=24000, device="cuda:0")[0]
        assert float((t_gpu0.cpu() - t_gpu1.cpu()).abs().max().item()) == 0.0

    cf.release_workspaces()
    cf.release_enc_workspaces()
    assert cf.workspace_bytes() == 0 and cf.enc_workspace_bytes() == 0
    print(f"[PASS 6/6] Bounded 44.1k workspace ({ws_dec_mib:.1f} MiB at max_batch=16) & release -> 0 B")

    dt = time.perf_counter() - t0
    print(f"=== ALL SELF-TESTS PASSED in {dt:.2f}s ===")


if __name__ == "__main__":
    main()
