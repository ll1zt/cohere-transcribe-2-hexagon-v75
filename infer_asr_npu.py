#!/usr/bin/env python3
import argparse
import json
import mmap
import os
import re
import subprocess
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from tokenizers import Tokenizer

LOG_ZERO_GUARD_VALUE = 5.960464477539063e-08
NORM_EPSILON = 1e-5
EOS_TOKEN_ID = 3
MAX_DEC_STEPS = 256


class CohereMelExtractor:


    def __init__(self, assets_dir: Path):
        self.sampling_rate = 16000
        self.n_fft = 512
        self.win_length = 400
        self.hop_length = 160
        self.preemphasis = np.float32(0.97)
        self.dither = np.float32(1e-5)
        self.max_audio_clip_s = 35.0
        self.overlap_chunk_second = 5.0
        self.min_energy_window_samples = 1600
        mf = np.fromfile(assets_dir / "mel_filters_fp32.bin", dtype=np.float32).reshape(128, 257)
        self.mel_filters_T = np.ascontiguousarray(mf.T, dtype=np.float32)

        win = np.hanning(self.win_length).astype(np.float32)
        pad_l = (self.n_fft - self.win_length) // 2
        self.window_padded = np.zeros(self.n_fft, dtype=np.float32)
        self.window_padded[pad_l : pad_l + self.win_length] = win

    def split_chunks(self, wav: np.ndarray) -> list[np.ndarray]:
        w = np.ascontiguousarray(wav, dtype=np.float32)
        chunk_size = int(round(self.max_audio_clip_s * self.sampling_rate))
        boundary_ctx = int(round(self.overlap_chunk_second * self.sampling_rate))
        fast_thresh = int(round((self.max_audio_clip_s - self.overlap_chunk_second) * self.sampling_rate))
        total = w.shape[0]
        if total <= fast_thresh or total <= chunk_size:
            return [w]
        chunks = []
        idx = 0
        while idx < total:
            if idx + chunk_size >= total:
                chunks.append(w[idx:total])
                break
            s_start = max(idx, idx + chunk_size - boundary_ctx)
            s_end = min(idx + chunk_size, total)
            seg = w[s_start:s_end]
            if seg.shape[0] <= self.min_energy_window_samples:
                split = (s_start + s_end) // 2
            else:
                min_e = float("inf")
                split = s_start
                upper = seg.shape[0] - self.min_energy_window_samples
                for i in range(0, upper, self.min_energy_window_samples):
                    win = seg[i : i + self.min_energy_window_samples]
                    e = float(np.sqrt(np.mean(win * win)))
                    if e < min_e:
                        min_e = e
                        split = s_start + i
            split = max(idx + 1, min(split, total))
            chunks.append(w[idx:split])
            idx = split
        return chunks

    def iter_file_chunks(self, wav_path: str):

        chunk_size = int(round(self.max_audio_clip_s * self.sampling_rate))
        boundary_ctx = int(round(self.overlap_chunk_second * self.sampling_rate))
        with sf.SoundFile(wav_path) as f:
            if f.samplerate != 16000:
                raise ValueError(f"Expected 16000 Hz audio, got {f.samplerate} Hz")
            buf = np.empty(0, dtype=np.float32)
            while True:
                need = (chunk_size + 1) - buf.shape[0]
                if need > 0:
                    data = f.read(need, dtype="float32", always_2d=False)
                    if data.ndim > 1:
                        data = data.mean(axis=-1).astype(np.float32, copy=False)
                    if data.shape[0] > 0:
                        buf = np.concatenate([buf, data]) if buf.shape[0] > 0 else np.ascontiguousarray(data, dtype=np.float32)
                if buf.shape[0] == 0:
                    break
                if buf.shape[0] <= chunk_size:
                    yield np.ascontiguousarray(buf, dtype=np.float32)
                    break
                s_start = chunk_size - boundary_ctx
                seg = buf[s_start:chunk_size]
                if seg.shape[0] <= self.min_energy_window_samples:
                    split = (s_start + chunk_size) // 2
                else:
                    min_e = float("inf")
                    split = s_start
                    upper = seg.shape[0] - self.min_energy_window_samples
                    for i in range(0, upper, self.min_energy_window_samples):
                        win = seg[i : i + self.min_energy_window_samples]
                        e = float(np.sqrt(np.mean(win * win)))
                        if e < min_e:
                            min_e = e
                            split = s_start + i
                split = max(1, min(split, buf.shape[0]))
                yield np.ascontiguousarray(buf[:split], dtype=np.float32)
                buf = buf[split:]

    def extract(self, wav: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(wav, dtype=np.float32)
        n = x.shape[0]
        feat_len = n // self.hop_length
        if feat_len <= 0:
            return np.zeros((0, 128), dtype=np.float32)
        if self.dither > 0 and n > 0:
            rng = np.random.default_rng(n)
            x = x + self.dither * rng.standard_normal(n, dtype=np.float32)
        if self.preemphasis:
            x_pre = np.empty_like(x)
            x_pre[0] = x[0]
            x_pre[1:] = x[1:] - self.preemphasis * x[:-1]
            x = x_pre

        pad = self.n_fft // 2
        x_pad = np.pad(x, (pad, pad), mode="constant")

        stride = x_pad.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(feat_len, self.n_fft),
            strides=(self.hop_length * stride, stride),
        )
        spec = np.fft.rfft(frames * self.window_padded, n=self.n_fft, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = np.matmul(power, self.mel_filters_T)
        mel = np.log(mel + np.float32(LOG_ZERO_GUARD_VALUE))
        if feat_len > 1:
            mean = mel.mean(axis=0, keepdims=True)
            var = ((mel - mean) ** 2).sum(axis=0, keepdims=True) / np.float32(feat_len - 1)
            mel = (mel - mean) / (np.sqrt(var) + np.float32(NORM_EPSILON))
        return np.ascontiguousarray(mel, dtype=np.float32)


def build_enc_inputs(mel_np: np.ndarray, B_mel: int, T_enc: int) -> dict[str, np.ndarray]:
    T_in = mel_np.shape[0]
    T_use = min(T_in, B_mel)
    inp = np.zeros((1, B_mel, 128), dtype=np.float32)
    inp[0, :T_use, :] = mel_np[:T_use]
    mel_mask = np.zeros((1, B_mel, 1), dtype=np.float32)
    mel_mask[0, :T_use, 0] = 1.0

    L1 = (T_use + 1) // 2
    L2 = (L1 + 1) // 2
    L3 = (L2 + 1) // 2
    T1, T2 = B_mel // 2, B_mel // 4

    sub_mask1 = np.zeros((1, 1, T1, 1), dtype=np.float32)
    sub_mask1[0, 0, : min(L1, T1), 0] = 1.0
    sub_mask2 = np.zeros((1, 1, T2, 1), dtype=np.float32)
    sub_mask2[0, 0, : min(L2, T2), 0] = 1.0
    valid_mask = np.zeros((1, 1, T_enc), dtype=np.float32)
    v = min(L3, T_enc)
    valid_mask[0, 0, :v] = 1.0
    attn_bias = np.full((1, 1, T_enc, T_enc), -10000.0, dtype=np.float32)
    attn_bias[0, 0, :, :v] = 0.0
    return {
        "input_features": inp,
        "mel_mask": mel_mask,
        "sub_mask1": sub_mask1,
        "sub_mask2": sub_mask2,
        "valid_mask": valid_mask,
        "attn_bias": attn_bias,
        "_valid_len": v,
    }


class NamedQNNWorker:


    def __init__(self, worker_bin: Path, model_bins: list[Path], qairt_dir: Path, tag: str = "cohere"):
        self.shm_path = Path(f"/dev/shm/{tag}_{os.getpid()}.shm")
        env = {
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "PATH": "/system/bin:/vendor/bin",
            "LD_LIBRARY_PATH": f"{qairt_dir}/lib/aarch64-android:/vendor/lib64:/system/lib64:/apex/com.android.runtime/lib64/bionic",
            "ADSP_LIBRARY_PATH": f"{qairt_dir}/lib/hexagon-v75/unsigned;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp",
            "QNN_BACKEND_LIB": "libQnnHtp.so",
            "QNN_SHM_PATH": str(self.shm_path),
        }
        cmd = [str(worker_bin)] + [str(p) for p in model_bins]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        line = self.proc.stdout.readline().strip()
        if not line.startswith("READY SHM "):
            err = self.proc.stderr.read()
            raise RuntimeError(f"qnn_worker failed to start: got {line}\n{err}")
        parts = line.split()
        total_bytes = int(parts[2])
        self._fd = open(self.shm_path, "r+b")
        self._mm = mmap.mmap(self._fd.fileno(), total_bytes, access=mmap.ACCESS_WRITE)
        self.graph_names: list[str] = []
        self.in_views: list[dict[str, np.ndarray]] = []
        self.out_views: list[dict[str, np.ndarray]] = []
        self.in_idx: list[dict[str, int]] = []
        self.out_idx: list[dict[str, int]] = []
        for spec in parts[3:]:
            if "@" in spec:
                gname, spec = spec.split("@", 1)
            else:
                gname = ""
            self.graph_names.append(gname)
            in_s, out_s = spec.split("|")
            iv = {}
            ii = {}
            for idx_i, item in enumerate(in_s.split(",") if in_s else []):
                name, rest = item.split("=")
                off, elems = (int(x) for x in rest.split(":"))
                if off >= 0:
                    iv[name] = np.frombuffer(self._mm, dtype=np.float32, count=elems, offset=off)
                ii[name] = idx_i
            ov = {}
            oi = {}
            for idx_o, item in enumerate(out_s.split(",") if out_s else []):
                name, rest = item.split("=")
                off, elems = (int(x) for x in rest.split(":"))
                if off >= 0:
                    ov[name] = np.frombuffer(self._mm, dtype=np.float32, count=elems, offset=off)
                oi[name] = idx_o
            self.in_views.append(iv)
            self.out_views.append(ov)
            self.in_idx.append(ii)
            self.out_idx.append(oi)

    def in_mask(self, model_idx: int, names) -> int:
        m = 0
        idx_map = self.in_idx[model_idx]
        for n in names:
            if n in idx_map:
                m |= (1 << idx_map[n])
        return m

    def out_mask(self, model_idx: int, names) -> int:
        m = 0
        idx_map = self.out_idx[model_idx]
        for n in names:
            if n in idx_map:
                m |= (1 << idx_map[n])
        return m

    def load_in(self, model_idx: int, in_mask: int) -> None:
        self.proc.stdin.write(f"LOAD_IN {model_idx} {in_mask:x}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker LOAD_IN error on model {model_idx}: {resp}")

    def copy_tensor(self, src_m: int, src_out: str, dst_m: int, dst_in: str) -> None:
        self.proc.stdin.write(f"COPY_TENSOR {src_m} {src_out} {dst_m} {dst_in}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker COPY_TENSOR error: {resp}")

    def copy_cross(self, enc_m: int, pre_m: int, stp_m: int, t_enc: int, n_layers: int) -> None:
        self.proc.stdin.write(f"COPY_CROSS {enc_m} {pre_m} {stp_m} {t_enc} {n_layers}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker COPY_CROSS error: {resp}")

    def kv_init(self, pre_idx: int, stp_idx: int, n_layers: int, seq_len: int = 6) -> None:
        self.proc.stdin.write(f"KV_INIT {pre_idx} {stp_idx} {n_layers} {seq_len}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker KV_INIT error: {resp}")

    def load_dec_assets(self, embed_path: Path, cos_path: Path, sin_path: Path) -> None:
        self.proc.stdin.write(f"LOAD_DEC_ASSETS {embed_path} {cos_path} {sin_path}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker LOAD_DEC_ASSETS error: {resp}")

    def decode_loop(
        self, stp_idx: int, first_tok: int, max_tokens: int, eos_id: int, n_layers: int, init_len: int = 6
    ) -> tuple[float, int, list[int]]:
        self.proc.stdin.write(f"DECODE_LOOP {stp_idx} {first_tok} {max_tokens} {eos_id} {n_layers} {init_len}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker DECODE_LOOP error: {resp}")
        ps = resp.split()
        dt_steps = float(ps[1])
        n_steps = int(ps[2])
        toks = [int(x) for x in ps[3:]]
        return dt_steps, n_steps, toks

    def dec_step(self, stp_idx: int, in_mask: int, cur_len: int, n_layers: int) -> tuple[float, int]:
        self.proc.stdin.write(f"DEC_STEP {stp_idx} {in_mask:x} {cur_len} {n_layers}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker DEC_STEP error: {resp}")
        ps = resp.split()
        return float(ps[1]), int(ps[2])

    def run_raw(self, model_idx: int, in_mask: Optional[int] = None, out_mask: Optional[int] = None) -> float:
        if in_mask is None and out_mask is None:
            cmd = f"RUNM {model_idx}\n"
        else:
            im = 0xFFFFFFFFFFFFFFFF if in_mask is None else in_mask
            om = 0xFFFFFFFFFFFFFFFF if out_mask is None else out_mask
            cmd = f"RUNM {model_idx} {im:x} {om:x}\n"
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"qnn_worker error on model {model_idx}: {resp}")
        return float(resp.split()[1])

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        self.in_views.clear()
        self.out_views.clear()
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None
        if hasattr(self, "_fd") and self._fd is not None:
            self._fd.close()
            self._fd = None
        try:
            self.shm_path.unlink(missing_ok=True)
        except Exception:
            pass


class CohereTranscribeNPU:


    def __init__(self, base_dir: Path, qairt_dir: Path, encoder: str = "fp16", bucket: str = "both"):
        self.base_dir = Path(base_dir)
        self.encoder = encoder
        self.bucket_mode = bucket
        bins_dir = self.base_dir / "qnn_bins"
        assets_dir = (bins_dir / "nano_assets") if encoder == "nano" else (bins_dir / "assets")

        self.mel = CohereMelExtractor(assets_dir)
        self.tokenizer = Tokenizer.from_file(str(assets_dir / "tokenizer.json"))
        self.prompt_table = json.loads((assets_dir / "prompt_table.json").read_text())
        self.assets_dir = assets_dir
        self.embed_tokens = np.memmap(assets_dir / "embed_tokens_fp16.bin", dtype=np.float16, mode="r", shape=(16384, 1024))
        self.dec_layers = 4 if encoder == "nano" else 8

        if encoder == "nano":
            b10_files = [bins_dir / "nano_enc_10s_fp16_v75.bin"]
            b35_files = [bins_dir / "nano_enc_35s_fp16_v75.bin"]
            dec_files = [
                bins_dir / "nano_dec_prefill_fp16_v75.bin",
                bins_dir / "nano_dec_step_fp16_v75.bin",
            ]
        elif encoder == "fp16":
            b10_files = [
                bins_dir / "enc_p1_10s_fp16_v75.bin",
                bins_dir / "enc_p2_10s_fp16_v75.bin",
                bins_dir / "enc_p3_10s_fp16_v75.bin",
            ]
            b35_files = [
                bins_dir / "enc_p1_35s_fp16_v75.bin",
                bins_dir / "enc_p2_35s_fp16_v75.bin",
                bins_dir / "enc_p3_35s_fp16_v75.bin",
            ]
            dec_files = [
                bins_dir / "dec_prefill_w8a16_v75.bin",
                bins_dir / "dec_step_w8a16_v75.bin",
            ]
        else:
            b10_files = [
                bins_dir / "enc_part1_10s_lpbq_v75.bin",
                bins_dir / "enc_part2_10s_lpbq_v75.bin",
            ]
            b35_files = [
                bins_dir / "enc_part1_35s_lpbq_v75.bin",
                bins_dir / "enc_part2_35s_lpbq_v75.bin",
            ]
            dec_files = [
                bins_dir / "dec_prefill_w8a16_v75.bin",
                bins_dir / "dec_step_w8a16_v75.bin",
            ]

        shared_enc_files = [
            bins_dir / "enc_p1_shared_fp16_v75.bin",
            bins_dir / "enc_p2_shared_fp16_v75.bin",
            bins_dir / "enc_p3_shared_fp16_v75.bin",
        ]
        use_shared_enc = (encoder == "fp16") and all(p.exists() for p in shared_enc_files)
        shared_dec_file = bins_dir / "dec_shared_w8a16_v75.bin"
        use_shared_dec = (encoder != "nano") and shared_dec_file.exists()

        model_bins: list[Path] = []
        self.m_10s: Optional[tuple[int, ...]] = None
        self.m_35s: Optional[tuple[int, ...]] = None
        if use_shared_enc:
            model_bins.extend(shared_enc_files)
        else:
            if bucket in ("both", "10s"):
                start = len(model_bins)
                model_bins.extend(b10_files)
                self.m_10s = tuple(range(start, len(model_bins)))
            if bucket in ("both", "35s"):
                start = len(model_bins)
                model_bins.extend(b35_files)
                self.m_35s = tuple(range(start, len(model_bins)))

        if use_shared_dec:
            model_bins.append(shared_dec_file)
        else:
            self.m_pre = len(model_bins)
            self.m_stp = len(model_bins) + 1
            model_bins.extend(dec_files)

        worker_bin = self.base_dir / "qnn_worker"
        if not worker_bin.exists():
            alt_bin = Path(__file__).resolve().parent / "runtime" / "qnn_worker"
            if alt_bin.exists():
                worker_bin = alt_bin
        self.worker = NamedQNNWorker(worker_bin, model_bins, qairt_dir)
        gmap = {name: i for i, name in enumerate(self.worker.graph_names)}
        if use_shared_enc:
            if bucket in ("both", "10s"):
                self.m_10s = (gmap["enc_p1_10s_fp16"], gmap["enc_p2_10s_fp16"], gmap["enc_p3_10s_fp16"])
            if bucket in ("both", "35s"):
                self.m_35s = (gmap["enc_p1_35s_fp16"], gmap["enc_p2_35s_fp16"], gmap["enc_p3_35s_fp16"])
        if use_shared_dec:
            self.m_pre = gmap.get("dec_prefill", gmap.get("dec_prefill_fp32"))
            self.m_stp = gmap.get("dec_step", gmap.get("dec_step_fp32"))
        else:
            self.m_pre = len(self.worker.graph_names) - 2
            self.m_stp = len(self.worker.graph_names) - 1
        self.worker.load_dec_assets(self.assets_dir / "embed_tokens_fp16.bin", self.assets_dir / "dec_rope_cos_fp32.bin", self.assets_dir / "dec_rope_sin_fp32.bin")
        self.stp_cross_bias_mask = self.worker.in_mask(self.m_stp, ["cross_bias"])
        self.stp_step_in_mask = self.worker.in_mask(self.m_stp, ["input_embed", "cos", "sin", "self_bias"])
        self.pre_in_mask = self.worker.in_mask(self.m_pre, ["inputs_embeds", "cross_bias"])
        self.pre_out_logits_mask = self.worker.out_mask(self.m_pre, ["logits"])
        self.enc_next_in_masks = {}
        for m_tuple in (self.m_10s, self.m_35s):
            if m_tuple:
                for m_idx in m_tuple[1:]:
                    self.enc_next_in_masks[m_idx] = self.worker.in_mask(m_idx, ["valid_mask", "attn_bias"])

    def close(self):
        self.worker.close()

    def _prepare_chunk(self, wav: np.ndarray):
        t0 = time.perf_counter()
        mel_np = self.mel.extract(wav)
        t_mel = (time.perf_counter() - t0) * 1000.0
        T_mel = mel_np.shape[0]
        if T_mel <= 1008 and self.m_10s is not None:
            bucket, B_mel, T_enc, m_parts = "10s", 1008, 126, self.m_10s
        elif self.m_35s is not None:
            bucket, B_mel, T_enc, m_parts = "35s", 3504, 438, self.m_35s
        else:
            bucket, B_mel, T_enc, m_parts = "10s", 1008, 126, self.m_10s
        enc_in = build_enc_inputs(mel_np, B_mel, T_enc)
        valid_len = enc_in.pop("_valid_len")
        return t_mel, bucket, B_mel, T_enc, m_parts, enc_in, valid_len

    def transcribe_chunk(
        self,
        wav: np.ndarray,
        lang: Optional[str] = None,
        mode: str = "verbatim",
        max_tokens: int = MAX_DEC_STEPS,
        precomputed=None,
    ) -> dict:
        t0 = time.perf_counter()
        if precomputed is None:
            t_mel, bucket, B_mel, T_enc, m_parts, enc_in, valid_len = self._prepare_chunk(wav)
        else:
            t_mel, bucket, B_mel, T_enc, m_parts, enc_in, valid_len = precomputed


        m_p1 = m_parts[0]
        iv1 = self.worker.in_views[m_p1]
        for k, arr in enc_in.items():
            np.copyto(iv1[k], arr.ravel())
        dt_p1 = self.worker.run_raw(m_p1, out_mask=0)

        dt_p2 = 0.0
        dt_p3 = 0.0
        m_last = m_p1
        if len(m_parts) >= 2:
            m_p2 = m_parts[1]
            self.worker.copy_tensor(m_p1, "hidden", m_p2, "x")
            iv2 = self.worker.in_views[m_p2]
            np.copyto(iv2["valid_mask"], enc_in["valid_mask"].ravel())
            np.copyto(iv2["attn_bias"], enc_in["attn_bias"].ravel())
            dt_p2 = self.worker.run_raw(m_p2, in_mask=self.enc_next_in_masks[m_p2], out_mask=0)
            m_last = m_p2
        if len(m_parts) == 3:
            m_p3 = m_parts[2]
            self.worker.copy_tensor(m_p2, "hidden", m_p3, "x")
            iv3 = self.worker.in_views[m_p3]
            np.copyto(iv3["valid_mask"], enc_in["valid_mask"].ravel())
            np.copyto(iv3["attn_bias"], enc_in["attn_bias"].ravel())
            dt_p3 = self.worker.run_raw(m_p3, in_mask=self.enc_next_in_masks[m_p3], out_mask=0)
            m_last = m_p3


        self.worker.copy_cross(m_last, self.m_pre, self.m_stp, T_enc, self.dec_layers)

        iv_pre = self.worker.in_views[self.m_pre]
        iv_stp = self.worker.in_views[self.m_stp]
        cross_bias = np.full((1, 1, 1, 438), -10000.0, dtype=np.float32)
        cross_bias[0, 0, 0, :valid_len] = 0.0
        np.copyto(iv_pre["cross_bias"], cross_bias.ravel())
        np.copyto(iv_stp["cross_bias"], cross_bias.ravel())


        self.worker.load_in(self.m_stp, self.stp_cross_bias_mask)


        key = f"{mode}_{lang if lang is not None else chr(78)+chr(111)+chr(110)+chr(101)}"
        prompt_ids = self.prompt_table[key]["ids"]
        prompt_emb = self.embed_tokens[prompt_ids].astype(np.float32)
        np.copyto(iv_pre["inputs_embeds"], prompt_emb.ravel())
        dt_pre = self.worker.run_raw(self.m_pre, in_mask=self.pre_in_mask, out_mask=self.pre_out_logits_mask)

        ov_pre = self.worker.out_views[self.m_pre]
        next_tok = int(np.argmax(ov_pre["logits"]))


        self.worker.kv_init(self.m_pre, self.m_stp, self.dec_layers, 6)


        dt_steps, n_steps, generated = self.worker.decode_loop(
            self.m_stp, next_tok, max_tokens, EOS_TOKEN_ID, self.dec_layers, 6
        )

        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        dur_s = len(wav) / 16000.0
        return {
            "text": text,
            "tokens": len(generated),
            "bucket": bucket,
            "duration_s": round(dur_s, 3),
            "mel_ms": round(t_mel, 2),
            "enc_p1_ms": round(dt_p1, 2),
            "enc_p2_ms": round(dt_p2, 2),
            "enc_p3_ms": round(dt_p3, 2),
            "dec_prefill_ms": round(dt_pre, 2),
            "dec_steps_ms": round(dt_steps, 2),
            "dec_n_steps": n_steps,
            "wall_ms": round(wall_ms, 2),
            "rtf": round((wall_ms / 1000.0) / max(dur_s, 1e-6), 4),
        }

    def transcribe_file(self, wav_path: str, lang: Optional[str] = None, mode: str = "verbatim") -> dict:
        t_file0 = time.perf_counter()
        chunk_iter = self.mel.iter_file_chunks(wav_path)
        first_ch = next(chunk_iter, None)
        if first_ch is None:
            return {"text": "", "chunks": 0, "duration_s": 0.0, "wall_ms": 0.0, "rtf": 0.0}
        second_ch = next(chunk_iter, None)
        if second_ch is None:
            return self.transcribe_chunk(first_ch, lang=lang, mode=mode)

        texts = []
        n_chunks = 0
        total_samples = 0
        with ThreadPoolExecutor(max_workers=1) as pool:
            cur_ch = first_ch
            cur_fut = pool.submit(self._prepare_chunk, cur_ch)
            nxt_ch = second_ch
            while cur_ch is not None:
                prep = cur_fut.result()
                if nxt_ch is not None:
                    cur_fut = pool.submit(self._prepare_chunk, nxt_ch)
                r = self.transcribe_chunk(cur_ch, lang=lang, mode=mode, precomputed=prep)
                if r["text"]:
                    texts.append(r["text"])
                n_chunks += 1
                total_samples += cur_ch.shape[0]
                cur_ch = nxt_ch
                nxt_ch = next(chunk_iter, None) if cur_ch is not None else None
        total_wall = (time.perf_counter() - t_file0) * 1000.0
        dur_s = total_samples / 16000.0
        return {
            "text": " ".join(texts),
            "chunks": n_chunks,
            "duration_s": round(dur_s, 3),
            "wall_ms": round(total_wall, 2),
            "rtf": round((total_wall / 1000.0) / max(dur_s, 1e-6), 4),
        }


def _norm_text(s: str, lang: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", "", s)
    if lang in ("zh", "ja"):
        s = re.sub(r"\s+", "", s)
    else:
        s = re.sub(r"\s+", " ", s).strip()
    return s


def _edit_distance(a: list, b: list) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[n]


def run_fleurs_eval(engine: CohereTranscribeNPU, eval_dir: Path, mode: str = "verbatim"):
    manifest = json.loads((eval_dir / "eval_manifest.json").read_text())
    results = []
    by_lang = {"zh": [0, 0], "en": [0, 0], "ja": [0, 0]}
    sil_halluc = 0
    sil_total = 0
    b10_rtfs, b35_rtfs = [], []
    b10_enc, b35_enc = [], []
    step_ms_all = []

    for idx, item in enumerate(manifest):
        lang = item["lang"]
        wav_path = str(eval_dir / "audio" / item["file"])
        use_lang = None if lang == "silence" else lang
        res = engine.transcribe_file(wav_path, lang=use_lang, mode=mode)
        pred = res["text"]
        ref = item.get("ref", item.get("text", ""))
        results.append({**item, **res, "pred": pred})

        if lang == "silence":
            sil_total += 1
            if _norm_text(pred, "en"):
                sil_halluc += 1
        else:
            p_n = _norm_text(pred, lang)
            r_n = _norm_text(ref, lang)
            p_u = list(p_n) if lang in ("zh", "ja") else p_n.split()
            r_u = list(r_n) if lang in ("zh", "ja") else r_n.split()
            by_lang[lang][0] += _edit_distance(r_u, p_u)
            by_lang[lang][1] += max(len(r_u), 1)
            if res.get("bucket") == "10s":
                b10_rtfs.append(res["rtf"])
                b10_enc.append(res["enc_p1_ms"] + res["enc_p2_ms"] + res.get("enc_p3_ms", 0.0))
            elif res.get("bucket") == "35s":
                b35_rtfs.append(res["rtf"])
                b35_enc.append(res["enc_p1_ms"] + res["enc_p2_ms"] + res.get("enc_p3_ms", 0.0))
            if res.get("dec_n_steps", 0) > 0:
                step_ms_all.append(res["dec_steps_ms"] / res["dec_n_steps"])

        if (idx + 1) % 20 == 0 or idx == len(manifest) - 1:
            iid, bkt, wms, rtfv = item["id"], res.get("bucket"), res["wall_ms"], res["rtf"]
            print(f"[{idx+1}/{len(manifest)}] {iid} ({bkt}, {wms}ms, RTF={rtfv}): {pred[:60]}", flush=True)

    summary = {
        "zh_cer_pct": round(100.0 * by_lang["zh"][0] / max(by_lang["zh"][1], 1), 3),
        "en_wer_pct": round(100.0 * by_lang["en"][0] / max(by_lang["en"][1], 1), 3),
        "ja_cer_pct": round(100.0 * by_lang["ja"][0] / max(by_lang["ja"][1], 1), 3),
        "silence_hallucination": f"{sil_halluc}/{sil_total} ({100.0*sil_halluc/max(sil_total,1):.1f}%)",
        "bucket_10s_count": len(b10_rtfs),
        "bucket_10s_mean_enc_ms": round(float(np.mean(b10_enc)), 2) if b10_enc else None,
        "bucket_10s_mean_rtf": round(float(np.mean(b10_rtfs)), 4) if b10_rtfs else None,
        "bucket_35s_count": len(b35_rtfs),
        "bucket_35s_mean_enc_ms": round(float(np.mean(b35_enc)), 2) if b35_enc else None,
        "bucket_35s_mean_rtf": round(float(np.mean(b35_rtfs)), 4) if b35_rtfs else None,
        "mean_dec_step_ms": round(float(np.mean(step_ms_all)), 2) if step_ms_all else None,
        "mean_dec_tok_per_s": round(1000.0 / float(np.mean(step_ms_all)), 1) if step_ms_all else None,
    }
    out_path = eval_dir / f"npu_v75_real_eval_{engine.encoder}_{mode}.json"
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False))
    print("\n=== REAL HEXAGON V75 NPU FLEURS EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="?", help="Path to 16kHz WAV file")
    default_base = os.environ.get("COHERE_NPU_DIR", str(Path(__file__).resolve().parent))
    default_qairt = os.environ.get("QAIRT_DIR", str(Path(__file__).resolve().parent / "qairt"))
    ap.add_argument("--base-dir", default=default_base, help="Directory containing qnn_bins/ and qnn_worker (or env COHERE_NPU_DIR)")
    ap.add_argument("--qairt-dir", default=default_qairt, help="Path to minimal QAIRT runtime directory (or env QAIRT_DIR)")
    ap.add_argument("--lang", default="auto", choices=["zh", "en", "ja", "auto"])
    ap.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"])
    ap.add_argument("--encoder", default="fp16", choices=["fp16", "lpbq", "nano"])
    ap.add_argument("--bucket", default="auto", choices=["auto", "both", "35s", "10s"])
    ap.add_argument("--eval-fleurs", action="store_true")
    args = ap.parse_args()

    bucket = args.bucket
    if bucket == "auto":
        if args.eval_fleurs:
            bucket = "both"
        elif args.audio:
            dur = sf.info(args.audio).duration
            bucket = "10s" if dur <= 10.0 else "35s"
        else:
            bucket = "both"

    engine = CohereTranscribeNPU(Path(args.base_dir), Path(args.qairt_dir), encoder=args.encoder, bucket=bucket)
    try:
        if args.eval_fleurs:
            run_fleurs_eval(engine, Path(args.base_dir) / "eval", mode=args.mode)
        elif args.audio:
            lang = None if args.lang == "auto" else args.lang
            res = engine.transcribe_file(args.audio, lang=lang, mode=args.mode)
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            ap.error("Provide an audio path or --eval-fleurs")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
