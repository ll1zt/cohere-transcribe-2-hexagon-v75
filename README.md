# Cohere Transcribe 2 (2B) on Hexagon V75 NPU

Standalone Qualcomm Hexagon V75 NPU inference runtime for [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) on Snapdragon 8 Gen 3 (SM8650). Runs without PyTorch at runtime (`numpy`, `soundfile`, `tokenizers`, and a C Bionic QNN worker).

## Overview

- **Encoder**: 3-part FP16 Conformer with QNN multi-graph weight sharing (`10s` + `35s` buckets) and DLBC.
- **Decoder**: 8-layer W8A16 Transformer with in-worker FP16 token embedding and RoPE.
- **IPC**: Persistent Bionic `qnn_worker` over `/dev/shm` mmap.

## Benchmarks (SM8650 / Hexagon V75, QAIRT 2.53.0.261127)

Measured on 160 FLEURS clips (ZH/EN/JA) + 10 silence clips (`--bucket both --encoder fp16 --mode clean`):

| Metric | Value |
| --- | --- |
| Disk (`qnn_bins/`) | 4.2 GiB |
| System RAM (`MemAvailable` delta) | 4.89 GB loaded / 4.96 GB active |
| Host RSS | 66–123 MB |
| Load Time | 1.81 s (warm) / 6.72 s (cold) |
| Mean RTF | 0.054 (`10s` bucket) / 0.076 (`35s` bucket) |
| Decoder Latency | 6.96 ms/tok (143.6 tok/s) |
| Accuracy (ZH CER / EN WER / JA CER) | 7.22% / 4.04% / 2.92% |
| Silence Hallucination | 0 / 10 |

## Layout

```text
.
├── infer_asr_npu.py
├── runtime/
│   ├── qnn_worker.c
│   └── build_worker.sh
├── scripts/
│   ├── fetch_qairt_minimal.py
│   ├── cohere_npu_models.py
│   └── build_shared_fp16_encoder.py
├── qnn_bins/
├── docs/MODEL_CARD_HF.md
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python3 scripts/fetch_qairt_minimal.py ./qairt
QAIRT_DIR=./qairt ./runtime/build_worker.sh
```

Download precompiled binaries from Hugging Face (`lllzt/cohere-transcribe-2-hexagon-v75`):

```bash
hf download lllzt/cohere-transcribe-2-hexagon-v75 --local-dir .
```

Then run:

```bash
python3 infer_asr_npu.py audio_16k.wav --lang zh --mode clean --encoder fp16 --bucket both
```

Override paths via `COHERE_NPU_DIR` and `QAIRT_DIR` if needed.

## License

Code is licensed under Apache 2.0 (`LICENSE`). Base weights follow [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0). Qualcomm QAIRT libraries must be obtained separately from Qualcomm Software Center.
