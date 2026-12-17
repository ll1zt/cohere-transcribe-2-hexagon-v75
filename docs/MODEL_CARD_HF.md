---
license: apache-2.0
base_model:
  - CohereLabs/cohere-transcribe-2.0
tags:
  - automatic-speech-recognition
  - qualcomm-qnn
  - hexagon-npu
  - sm8650
  - v75
---

# Cohere Transcribe 2 (2B) — Hexagon V75 QNN Binaries

Precompiled QNN HTP context binaries for [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) targeting Snapdragon 8 Gen 3 (SM8650, `dsp_arch: v75`, QAIRT `2.53.0.261127`).

## Specs

- **Disk**: 4.2 GiB
- **RAM (`--bucket both`)**: ~4.89 GB `MemAvailable` delta
- **Files**:
  - `enc_p{1,2,3}_shared_fp16_v75.bin`: FP16 Encoder (`10s` + `35s` shared weights, `dlbc=1`)
  - `dec_{prefill,step}_w8a16_v75.bin`: W8A16 Decoder (`dlbc=1`)
  - `assets/`: tokenizer, prompt table, Mel filterbank, FP16 embeddings, RoPE tables

## SHA-256

```text
7119fe6749084e24ec6bfdbacd7f2ed92eeea182ab68e13ccb954df18fbd7368  qnn_worker
5ed2fc81a0601a49a92896f1ee9f3bec7cb5b0b6063e22ec37ef42724a26376c  qnn_bins/dec_prefill_w8a16_v75.bin
7e3044a0acb8ccc3f697dc18a354278d5533b99a12386756aeae04c608a0de94  qnn_bins/dec_step_w8a16_v75.bin
204df7c2bf8d6bcc8328dee345fe5c3ff42402a68f8e80cbf9a51dafdd97f3de  qnn_bins/enc_p1_shared_fp16_v75.bin
0bfb16d694faa8c38caba27c85873e1de46d4e48c0fb9f8e8259e8e8f6d8c4bb  qnn_bins/enc_p2_shared_fp16_v75.bin
388068606e94d8014cb59c0164a63aad644403a524eb6dc87276232f96394e91  qnn_bins/enc_p3_shared_fp16_v75.bin
```

## License

Apache 2.0 (derived from `CohereLabs/cohere-transcribe-2.0`). Qualcomm QAIRT runtime libraries are not redistributed.
