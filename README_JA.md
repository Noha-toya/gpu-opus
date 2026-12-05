# gpu-opus — PyTorch 向け GPU OGG/Opus 高速デコーダ・エンコーダ（CUDA）

**NVIDIA GPU（CUDA）上で動く PyTorch 向け単精度浮動小数点 OGG/Opus 一括音声デコーダ・融合カイザー窓リサンプラ（`48k` / `44.1k` / `24k` / `16k`）・並列 CELT エンコーダ（Windows / Linux 対応）**

[English Documentation (README.md)](README.md)

> **公開ステータス・保守に関するご案内（現状渡し）**
>
> 本リポジトリは個人研究の副産物を BSD 3-Clause ライセンスで切り出して公開したものであり、**現状渡し（as-is）** で提供されます。**継続的な保守・機能追加・Issue / Pull Request への個別対応は約束していません。** ご自身の用途に合わせて自由にフォーク・組み込み・改変してご利用ください。

---

## これは何？（GPU による Opus 復号・符号化の特徴と使いどころ）

動画（`NVDEC` / `NVENC`）や画像（`nvJPEG`）と異なり、NVIDIA GPU には Opus 音声専用のハードウェア回路が存在しないため、一般的なデータローダ（`NVIDIA DALI`・`TorchCodec`・`torchaudio`・`FFmpeg`）でも `.opus` 音声の復号自体は **CPU** で行われます。そのため、音声合成（TTS）・音声認識（ASR）・自己教師あり学習（SSL）・大規模音声データセットの前処理において、大量の `.opus` ファイルを扱うと CPU 全コアが埋まり、学習や他処理の足を引っ張ることがよくあります。

`gpu-opus` は、[Kaption-AI/cuopus](https://github.com/Kaption-AI/cuopus) の 1秒チェーン並列設計と公式 [Xiph.Org `libopus 1.5.2`](https://opus-codec.org/) を土台に、固定小数点・モノラル・16 kHz 専用だった仕組みを **GPU（CUDA）上の全段 IEEE-754 単精度浮動小数点（`!FIXED_POINT`）・ステレオ/モノラル対応パイプライン** へ拡張し、CPU コアをほとんど使わずに PyTorch の GPU Tensor へ直接波形を展開・一括 Opus 化するライブラリです。

### 4つの柱

1. **CPU `soundfile` とほぼ一致する `float32` 精度（約 3 ULP）＋ステレオ対応**
   - 公式 `libopus 1.5.2` の浮動小数点経路（`!FIXED_POINT` `opus_decode_float`）を GPU 上で動かし、**SILK・Hybrid・CELT の全ビットレート、1ch（モノラル）/ 2ch（ステレオ）** に対応。
   - 既定の 500 ms 助走（preroll）で、CPU の `soundfile`（`libsndfile` `float32`）との差は **最大 `3.58e-7`・RMS 差 `-165〜-186 dBFS`** に収まり、`-96 dBFS` 未満の微弱な残響や `1.0` を超える未クリップ `float32` ピークもそのまま保持します。
2. **GPU VRAM 直接出力＋オンライン融合カイザー窓 FIR リサンプラ（`48k` / `44.1k` / `24k` / `16k` — 中間 `48k` 結合バッファ `0 B`）**
   - 純 CELT は `ALLOC` ゼロ・`<= 128` レジスタ（`16 warps/SM`・追加 CUDA スタック `0 MiB`）のフルスクラッチ Warp 協調デコーダ（`2.5 / 5 / 10 / 20 ms` 全フレーム長・`code=0..3` 複数フレーム対応）で高速復号し、SILK/Hybrid は自動フォールバック。
   - GPU→CPU コピーも **中間の 48 kHz 全長バッファ（`d_cat`）も一切作らず**、呼び出し側の CUDA ストリーム（`cuda:0`, `cuda:1` 等の複数 GPU 対応）の Tensor へ直接出力：
     - `sr=48000`（`float32` または `int16`）— Warp スキャンから直接出力（中間バッファ `0 B`）
     - `sr=44100`（`float32`）— オンライン・スライディング窓 `147/160` 多相カイザー窓 FIR リサンプラ（高音質オーディオ・TTS 向け）
     - `sr=24000`（`float32`）— オンライン・スライディング窓 `1/2` 49タップ カイザー窓 FIR リサンプラ（24 kHz 系 TTS・音声 Codec 向け）
     - `sr=16000`（`float32`）— オンライン・スライディング窓 `1/3` 49タップ カイザー窓 FIR リサンプラ（ASR・SSL 向け）
   - 全サンプルレートで同一の小さな作業 VRAM（64×15秒ステレオでも約 `84 MiB`、`max_batch=16` で `4.8 MiB`）に厳密制限されます。
3. **実データの「壊れ・時刻印ずれ」でバッチが止まらない実用耐性**
   - **Ogg `granule_position` ずれ耐性**：Vorbis や WMA 等から再変換された `.opus` に多い「開始 PTS オフセット」や途中ページの丸め揺れ（`libsndfile` / `soundfile` が途中停止・切り詰めを起こすデータ）を、`ffmpeg` と同じ最終ページ増分式で処理し、1サンプル単位で `ffmpeg` と一致します。
   - **個別エラー隔離（`on_error="none"`）**：空データ・非 OGG ヘッダ・途中の破損 Opus パケットが混ざってもバッチ全体を止めず、該当位置だけ `None`（と失敗理由 `meta`）を返し、他の正常データは 1 ビットも変えずに復号します。
   - **部分区間切り出し（`starts_48k`, `lens_48k`）**：長尺音声の必要な秒数だけを GPU 上で切り出し可能。
4. **フルスクラッチ GPU 並列 CELT エンコーダ＋GPU ネイティブ OGG ページ構築＋自動 CPU SILK 切り替え（`encode_opus`）**
   - `48k` / `44.1k` / `24k` / `16k` の波形（CUDA/CPU Tensor または NumPy 配列、`torchaudio` 不要）を、GPU 上のフルスクラッチ Warp 協調 CELT（`<= 128` レジスタ・`16 warps/SM`・追加 CUDA スタック `0 MiB`）で符号化し、**RFC 7845 OGG ページ構築と 32 レーン並列 GF(2) CRC32 まで GPU 上で完結** させて 1 回の Pinned DMA で回収します。
   - 統合関数 `encode_opus(..., backend="auto")` を使えば、`64 kbps` 以上は GPU 並列 CELT、`64 kbps` 未満の低ビットレート音声は同梱のインプロセス公式 CPU `libopus 1.5.2`（SILK/Hybrid＋音調解析、GIL 解放）へ自動で振り分けます。

---

## 既存ツールとの比較

| 項目 | 本家 `Kaption-AI/cuopus` | CPU `soundfile` / `DALI` / `TorchCodec` | `gpu-opus`（本リポジトリ） |
|---|---|---|---|
| 実行デバイス | NVIDIA GPU (CUDA) | CPU（`libsndfile` / `FFmpeg`） | **NVIDIA GPU (CUDA)** |
| 演算経路 | 固定小数点 `FIXED_POINT` (`int16`) | 浮動小数点 (`!FIXED_POINT`) | **浮動小数点 (`!FIXED_POINT`)** |
| チャンネル数 | 1ch のみ（2ch はモノ混合） | 1ch / 2ch / 多ch | **1ch / 2ch ステレオそのまま** |
| 出力サンプルレート | 16 kHz (`int16`) のみ | 48 kHz（変換は別途必要） | **48k (`f32`/`i16`)・44.1k・24k・16k (`f32`) VRAM 直出** |
| `-96 dBFS` 未満の微弱音・`1.0` 超ピーク | 切り捨て / 飽和クリップ | 保持 | **GPU 復号・GPU 符号化とも保持** |
| Vorbis/WMA 変換由来の `granule_position` ずれ | 非想定 | `soundfile` で途中停止・長さ不一致 | **`ffmpeg` と 1 サンプル単位で一致** |
| バッチ内の破損ファイル混入 | バッチ全体が例外停止 | Python ループで個別処理 | **`on_error="none"` で該当要素のみ `None` 隔離** |
| `max_batch` による作業 VRAM 上限 | 16k 固定小数点のみ | CPU メモリ | **全レート（48k/44.1k/24k/16k）・符号化すべてで厳密制限** |
| 同一プロセスでの複数 GPU（`cuda:0`, `cuda:1`） | 単一グローバル状態 | 対象外 | **GPU ごとに独立した作業領域（最大16枚）** |
| GPU Opus エンコーダ | なし | なし（CPU `libopus`） | **Float GPU CELT（`>=64k`）＋低ビットレート自動 CPU 切替** |
| 対応 OS | Linux のみ | Windows / Linux / macOS | **Windows (`cl` + `nvcc`) / Linux (`gcc` + `nvcc`)** |

---

## GPU 実測ベンチマーク（参考値）

> ※ Windows 11 環境・NVIDIA GeForce RTX 4070 Ti SUPER（66 SM・電力上限 `250 W`・PCIe Gen4 x16）および NVIDIA GeForce RTX 3090（82 SM・電力上限 `290 W`・PCIe Gen4 x4）のアイドル状態で実測した**参考値**です。全カーネルは標準の `FP32`/`INT32` 演算のみを使用します（`FP16`・Tensor Core 不使用）。実測値は GPU の電力・クロック設定やホスト構成により変動します。

| 処理内容 | CPU 比較対象 | `gpu-opus` (GPU) | 比較・備考 |
|---|---|---|---|
| **10.0分 ステレオ曲**（256k）→ `48k` / `44.1k` `f32` 復号 | 約 `1,360 ms`＋リサンプル（`soundfile` 1糸） | **`83.1 / 86.3 ms`**（4070 TiS）/ **`108.2 / 111.5 ms`**（3090） | **実時間の 5,380〜7,221倍**・作業 VRAM `62.8〜74.3 MiB` |
| **15秒×64本（計16分）ステレオ** → `48 kHz` `f32` 復号 | `384 ms`（`soundfile` 8糸・約6.6コア） | **`108.7 ms`**（4070 TiS）/ **`141.0 ms`**（3090） | **実時間の 6,807〜8,830倍**・作業 VRAM `73.5〜84.4 MiB` |
| **15秒×64本（計16分）ステレオ** → `44.1k / 24k / 16k` 復号 | `384 ms`＋リサンプル（約6.6コア超） | **`113.5 / 112.1 / 110.4 ms`**（4070 TiS）/ **`146.1 / 144.1 / 142.3 ms`**（3090） | **実時間の 6,570〜8,693倍**・`d_cat = 0 B` |
| **実データ 9,590本（計16.9時間）一括走査**（`48 kHz`） | `soundfile` は 163本で途中停止 | **`30.6 秒`**（RTX 3090・0.21コア） | **停止 0件**・全本 `ffmpeg` と標本数完全一致 |
| **15秒×64本（計16分）ステレオ** → `256 kbps` 符号化（`c=10/5`） | `1,130 ms`（`ffmpeg` 8並列）/ `880 ms`（`full_cpu` 8糸） | **`154.6 / 149.5 ms`**（4070 TiS）/ **`209.4 / 204.4 ms`**（3090） | **実時間の 4,585〜6,420倍**・CPU 約1.0コア（GPU OGG Mux） |
| **15秒×64本（計16分）ステレオ** → `64 kbps` 符号化（`c=5`） | `880 ms`（`full_cpu` 8糸） | **`91.1 ms`**（4070 TiS）/ **`117.3 ms`**（3090） | **実時間の 8,188〜10,535倍**・CPU 約1.0コア |
| **CPU NumPy（366 MiB）→ `.opus` 完成**（`256k c=10`） | `880 ms`（`full_cpu` 8糸・7.7コア） | **`192.5 ms`**（4070 TiS Gen4x16）/ **`277.4 ms`**（3090 Gen4x4） | **実時間の 3,461〜4,986倍**（Pinned H2D＋GPU符号化＋GPU OGG） |

---

## 得意な場面と注意点（使い分けの目安）

Opus パケットは 20 ms ごとに算術符号化されているため、GPU 版では音声を **1秒ごとの独立チェーン** に分割し、短い助走区間（preroll）で状態を収束させながら数百〜数千チェーンを CUDA スレッドで並列実行します。

1. **短い音声は 1 本ずつループで呼ばず、リストにまとめて渡す**：
   - 10秒未満の短いファイルを **1本だけ** 渡すと数チェーンしか立たず GPU の大半が遊んでしまうため、CPU `soundfile` の方が速くなります。必ず 32〜512 本程度のリストにまとめて 1 回の `decode_opus(items)` / `encode_opus(waveforms)` で呼んでください。
2. **何エポックも同じ音声を読む学習との使い分け**：
   - 同じデータを何十周も読む学習で SSD 容量に余裕があるなら、最初に 1 回だけ復号して SSD に展開しておく方が毎周の復号自体を省けます。本ツールは **その事前展開データの GPU 高速作成・数万本の 1回走査・CPU が埋まっている環境でのオンザフライ読み込み・GPU で合成した音声の高速 Opus 保管** に特に向いています。
3. **GPU エンコーダ（`encode_opus_gpu`）の射程**：
   - **`64 kbps` 以上（推奨 `96〜256 kbps`）の CELT Fullband** 専用です。CPU `OpusEncoder` の直列な先読み音調解析（`tonality_analysis`）を省いて並列化しているため、256 kbps 有声音の対原音 SNR は公式 CPU 版より約 `0.9 dB` 低くなります（`26.9 dB` 対 `27.8 dB`、高域スペクトル差 `< 0.16 dB`）。
   - `encode_opus_gpu` に `64 kbps` 未満を渡すと誤用防止のためエラーを送出します。`encode_opus(..., backend="auto")` を使えば、`64 kbps` 未満の時は自動で同梱の公式 CPU `libopus 1.5.2`（SILK/Hybrid）へ切り替わります。
4. **PyTorch `DataLoader(num_workers > 0)` での注意**：
   - 純 CELT 復号および GPU 符号化はスタックフレーム `0 B`（既定 `1,024 B/thread` のまま＝**追加スタック VRAM `0 MiB`**）で動作します（SILK / Hybrid 音声を復号した時のみオンデマンドで `~1.5 KiB/thread` に拡張）。一般的な CUDA ライブラリと同様、複数の worker 子プロセス内で個別に CUDA コンテキストを開くのを避け、**親 1 プロセス（または専用 1 プロセス）から呼び出してください。**

---

## 必要環境とビルド手順

### 動作要件
- **GPU**: NVIDIA Ampere 以降（既定で `sm_80`, `sm_86`, `sm_89` 等をビルド。環境変数 `CUOPUS_GENCODE` で変更可）
- **CUDA Toolkit**: `nvcc` 11.8 または 12.x
- **C/C++ コンパイラ**:
  - **Windows**: Visual Studio 2019 / 2022 C++ Build Tools（`build_windows.bat` が `vswhere.exe` で環境変数を自動設定）
  - **Linux**: `gcc` / `g++`（AVX2・`-pthread` 対応）
- **Python**: 3.9 以上、`numpy`、`torch`（CUDA 版。`torchaudio` や `libsndfile` は不要です）

### ビルド・導入・自己完結テスト

**Windows（コマンドプロンプト / PowerShell）：**
```bat
build_windows.bat
pip install -e .
python -X utf8 tests\self_test.py
```

**Linux：**
```bash
chmod +x build_linux.sh
./build_linux.sh
pip install -e .
python3 tests/self_test.py
```

（※ `pip install -e .` を実行すると別フォルダのスクリプトからも `import gpu_opus` できます。リポジトリ直下で使うだけなら省略しても構いません。ビルドに必要な未改変の公式 `libopus 1.5.2` ソース一式は `vendor/opus-1.5.2/` に同梱済みです。）

---

## 使い方（Python API）

```python
import gpu_opus as co

# 1. OGG/Opus ファイルパスまたはバイト列のリストを GPU Tensor へ一括復号
tensors, metas = co.decode_opus(
    ["utt_001.opus", "utt_002.opus"],
    sr=24000,              # 48000, 44100, 24000, 16000 から選択
    dtype="float32",       # "float32" または "int16"（int16 は sr=48000 のみ）
    layout="CT",           # "CT"=(C, T) または "TC"=(T, C)
    max_batch=256,         # 作業用 VRAM の上限（全サンプルレートで厳密に制限）
    on_error="none",       # 破損ファイルが混ざっても止めずに該当位置へ None を返す
    device="cuda:0",       # 複数 GPU 安全対応（"cuda:0", "cuda:1" 等）
    return_meta=True,
)

# 2. 区間指定の部分復号（48 kHz サンプル単位で開始位置と長さを指定：1.5秒目から2.0秒間）
clips = co.decode_opus(
    ["long_track.opus"],
    sr=44100,
    starts_48k=[72000],
    lens_48k=[96000],
)

# 3. 波形リスト（CUDA/CPU Tensor または NumPy 配列）を .opus へ一括符号化・ファイル保存
#    backend="auto" なら >=64kbps は GPU CELT、<64kbps は自動でマルチスレッド公式 CPU SILK/Hybrid
opus_blobs = co.encode_opus(
    tensors,
    sr=24000,              # 48000, 44100, 24000, 16000 に対応
    bitrates_bps=192000,
    layout="CT",
    complexity=10,         # 速度優先なら 5、品質優先なら 10
    backend="auto",        # "auto", "gpu", "cpu"
    max_batch=256,
    out_paths=["out_001.opus", "out_002.opus"],
)

# 4. 処理フェーズの切り替え時などに再利用ワークスペース VRAM・固定メモリを解放（0 B に戻る）
co.release_workspaces()
co.release_enc_workspaces()
```

---

## GPU VRAM 使用量の目安

| 部品 | 1プロセス追加 CUDA スタック | 作業ワークスペース（`64×15秒` 2ch・全レート） | 作業ワークスペース（`max_batch=16`） |
|---|---|---|---|
| **GPU デコーダ（`cuopus_decode`）** | 純 CELT は **`0 MiB`**（既定 `1,024 B` のまま・SILK/Hybrid 時のみ自動拡張） | 全レート（`48k`/`44.1k`/`24k`/`16k`）共通 約 **`84 MiB`**（`d_cat = 0 B`） | 約 **`4.8 MiB`** |
| **GPU エンコーダ（`cuopus_encode`）** | **`0 MiB`**（既定 `1,024 B` のまま） | 約 **`228 MiB`**（プリパス＋GPU OGG Mux 込み） | 約 **`15 MiB`** |

不要時は `co.release_workspaces()` / `co.release_enc_workspaces()` で作業領域・固定ホストメモリとも `0 B` に解放できます。

---

## ライセンス・謝辞

本ソフトウェアは **BSD 3-Clause License**（[LICENSE](LICENSE)）の下で公開されています。

- **Opus Audio Codec (`libopus 1.5.2`)**: Copyright (c) 2001–2023 Xiph.Org, Skype Limited, Octasic, Jean-Marc Valin, Timothy B. Terriberry, CSIRO, Gregory Maxwell, Mark Borgerding, Erik de Castro Lopo, Mozilla, Amazon (`vendor/opus-1.5.2/COPYING`, BSD 3-Clause).
- **Original GPU Decoder Architecture (`cuopus`)**: Copyright (c) 2026 Kaption AI ([Kaption-AI/cuopus](https://github.com/Kaption-AI/cuopus), BSD 3-Clause).

*NVIDIA および CUDA は NVIDIA Corporation の登録商標です。Windows は Microsoft Corporation の登録商標、PyTorch は Linux Foundation の商標です。本プロジェクトは独立したオープンソースであり、各社・団体の公式・公認ソフトウェアではありません。*
