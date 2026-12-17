import argparse, gc, json, math, os, shutil, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSpeechSeq2Seq

MODEL_DIR = "/tmp/cohere-transcribe-2.0"
Q = "/tmp/qairt/qairt/2.53.0.261127"
PYLIB = "/root/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu/lib"
OUT_ROOT = "/tmp/fp16_bins"


class StaticRMSNorm(nn.Module):

    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone().float())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        xs = x / scale
        var = (xs * xs).mean(dim=-1, keepdim=True)

        inv_rms = torch.rsqrt(var + self.eps)
        return (xs * inv_rms) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class StaticEncoderBlock(nn.Module):
    def __init__(self, blk, cos_t: torch.Tensor, sin_t: torch.Tensor):
        super().__init__()
        self.norm_ff1 = StaticRMSNorm(blk.norm_feed_forward1.weight, blk.norm_feed_forward1.variance_epsilon)
        self.ff1_gate = blk.feed_forward1.gate_proj
        self.ff1_up = blk.feed_forward1.up_proj
        self.ff1_down = blk.feed_forward1.down_proj

        self.norm_attn = StaticRMSNorm(blk.norm_self_att.weight, blk.norm_self_att.variance_epsilon)
        self.q_proj = blk.self_attn.q_proj
        self.k_proj = blk.self_attn.k_proj
        self.v_proj = blk.self_attn.v_proj
        self.o_proj = blk.self_attn.o_proj
        self.q_norm = StaticRMSNorm(blk.self_attn.q_norm.weight, blk.self_attn.q_norm.variance_epsilon)
        self.k_norm = StaticRMSNorm(blk.self_attn.k_norm.weight, blk.self_attn.k_norm.variance_epsilon)
        self.head_dim = blk.self_attn.head_dim
        self.num_heads = self.q_proj.out_features // self.head_dim
        self.scaling = float(blk.self_attn.scaling)
        self.register_buffer("cos", cos_t.clone())
        self.register_buffer("sin", sin_t.clone())

        self.norm_conv = StaticRMSNorm(blk.norm_conv.weight, blk.norm_conv.variance_epsilon)
        self.pw1 = blk.conv.pointwise_conv1
        self.dw = blk.conv.depthwise_conv

        bn = blk.conv.norm
        with torch.no_grad():
            std = torch.sqrt(bn.running_var + bn.eps)
            scale = bn.weight / std
            w = self.dw.weight.data * scale.view(-1, 1, 1)
            b = (self.dw.bias.data if self.dw.bias is not None else torch.zeros_like(bn.running_mean))
            b = (b - bn.running_mean) * scale + bn.bias.data
            new_dw = nn.Conv1d(self.dw.in_channels, self.dw.out_channels, self.dw.kernel_size,
                               stride=self.dw.stride, padding=self.dw.padding, groups=self.dw.groups, bias=True)
            new_dw.weight.data.copy_(w)
            new_dw.bias.data.copy_(b)
            self.dw = new_dw
        self.pw2 = blk.conv.pointwise_conv2

        self.norm_ff2 = StaticRMSNorm(blk.norm_feed_forward2.weight, blk.norm_feed_forward2.variance_epsilon)
        self.ff2_gate = blk.feed_forward2.gate_proj
        self.ff2_up = blk.feed_forward2.up_proj
        self.ff2_down = blk.feed_forward2.down_proj

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:

        h = self.norm_ff1(x)
        h = self.ff1_down(F.silu(self.ff1_gate(h)) * self.ff1_up(h))
        x = x + 0.5 * h


        B, T, D = x.shape
        h = self.norm_attn(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = (q * self.cos) + (rotate_half(q) * self.sin)
        k = (k * self.cos) + (rotate_half(k) * self.sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling + attn_bias
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(attn_out)


        h = self.norm_conv(x).transpose(1, 2)
        h = self.pw1(h)
        h_a, h_b = h.chunk(2, dim=1)
        h = h_a * torch.sigmoid(h_b)
        h = h * valid_mask
        h = self.pw2(F.silu(self.dw(h))).transpose(1, 2)
        x = x + h


        h = self.norm_ff2(x)
        h = self.ff2_down(F.silu(self.ff2_gate(h)) * self.ff2_up(h))
        x = x + 0.5 * h
        return x


def get_enc_rope(enc, T_enc: int):
    pos = torch.arange(T_enc, dtype=torch.long).unsqueeze(0)
    dummy = torch.zeros(1, T_enc, 1280, dtype=torch.float32)
    cos, sin = enc.rotary_emb(dummy, pos)
    return cos.unsqueeze(1).float(), sin.unsqueeze(1).float()


class EncPart1(nn.Module):
    def __init__(self, hf_model, T_enc: int):
        super().__init__()
        enc = hf_model.model.encoder
        self.sub_layers = enc.subsampler.layers
        self.sub_linear = enc.subsampler.linear
        cos, sin = get_enc_rope(enc, T_enc)
        self.blocks = nn.ModuleList([StaticEncoderBlock(enc.layers[i], cos, sin) for i in range(0, 16)])

    def forward(self, input_features, mel_mask, sub_mask1, sub_mask2, valid_mask, attn_bias):
        x = (input_features * mel_mask).unsqueeze(1)
        x = self.sub_layers[0](x) * sub_mask1
        x = self.sub_layers[1](x)
        x = self.sub_layers[2](x) * sub_mask2
        x = self.sub_layers[3](x) * sub_mask2
        x = self.sub_layers[4](x)
        vm4 = valid_mask.transpose(1, 2).unsqueeze(1)
        x = self.sub_layers[5](x) * vm4
        x = self.sub_layers[6](x) * vm4
        x = self.sub_layers[7](x)
        x = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], -1)
        x = self.sub_linear(x)
        for blk in self.blocks:
            x = blk(x, valid_mask, attn_bias)
        return x


class EncPart2(nn.Module):
    def __init__(self, hf_model, T_enc: int):
        super().__init__()
        enc = hf_model.model.encoder
        cos, sin = get_enc_rope(enc, T_enc)
        self.blocks = nn.ModuleList([StaticEncoderBlock(enc.layers[i], cos, sin) for i in range(16, 32)])

    def forward(self, x, valid_mask, attn_bias):
        for blk in self.blocks:
            x = blk(x, valid_mask, attn_bias)
        return x


class EncPart3(nn.Module):
    def __init__(self, hf_model, T_enc: int):
        super().__init__()
        enc = hf_model.model.encoder
        cos, sin = get_enc_rope(enc, T_enc)
        self.blocks = nn.ModuleList([StaticEncoderBlock(enc.layers[i], cos, sin) for i in range(32, 48)])
        self.out_norm = StaticRMSNorm(enc.out_norm.weight, enc.out_norm.variance_epsilon)
        self.projector = hf_model.model.multi_modal_projector
        self.k_projs = nn.ModuleList()
        self.k_norms = nn.ModuleList()
        self.v_projs = nn.ModuleList()
        for dec_layer in hf_model.model.decoder.layers:
            ca = dec_layer.encoder_attn
            self.k_projs.append(ca.k_proj)
            self.k_norms.append(StaticRMSNorm(ca.k_norm.weight, ca.k_norm.variance_epsilon))
            self.v_projs.append(ca.v_proj)

    def forward(self, x, valid_mask, attn_bias):
        for blk in self.blocks:
            x = blk(x, valid_mask, attn_bias)
        x = self.out_norm(x)
        x = self.projector(x)
        B, T, _ = x.shape
        ks, vs = [], []
        for kp, kn, vp in zip(self.k_projs, self.k_norms, self.v_projs):
            k = kn(kp(x).view(B, T, 8, 128)).transpose(1, 2)
            v = vp(x).view(B, T, 8, 128).transpose(1, 2)
            ks.append(k)
            vs.append(v)
        return tuple(ks + vs)


def get_qairt_env():
    env = os.environ.copy()
    env["QNN_SDK_ROOT"] = Q
    env["PATH"] = f"/tmp/qairt-venv/bin:{Q}/bin/x86_64-linux-clang:" + env["PATH"]
    env["PYTHONPATH"] = f"{Q}/lib/python:" + env.get("PYTHONPATH", "")
    env["LD_LIBRARY_PATH"] = f"{PYLIB}:{Q}/lib/x86_64-linux-clang:" + env.get("LD_LIBRARY_PATH", "")
    return env


def test_fp16_numerics():
    print("=== Testing PyTorch FP16 numerics vs HF FP32 ===", flush=True)
    hf = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_DIR, dtype=torch.float32, local_files_only=True, use_kernels=False).eval()
    B_mel, T_enc = 1008, 126
    torch.manual_seed(42)
    T_valid = 600
    inp = torch.zeros(1, B_mel, 128)
    inp[0, :T_valid] = torch.randn(T_valid, 128)
    am = torch.zeros(1, B_mel, dtype=torch.long)
    am[0, :T_valid] = 1


    with torch.no_grad():
        enc_out = hf.model.encoder(input_features=inp, attention_mask=am).last_hidden_state
        proj_ref = hf.model.multi_modal_projector(enc_out)
        ref_ks, ref_vs = [], []
        for dl in hf.model.decoder.layers:
            ca = dl.encoder_attn
            ref_ks.append(ca.k_norm(ca.k_proj(proj_ref).view(1, T_enc, 8, 128)).transpose(1, 2))
            ref_vs.append(ca.v_proj(proj_ref).view(1, T_enc, 8, 128).transpose(1, 2))


    mel_mask = am.float().unsqueeze(-1)
    L1 = (T_valid + 1) // 2; L2 = (L1 + 1) // 2; L3 = (L2 + 1) // 2
    sm1 = torch.zeros(1, 1, B_mel // 2, 1); sm1[0, 0, :L1, 0] = 1.0
    sm2 = torch.zeros(1, 1, B_mel // 4, 1); sm2[0, 0, :L2, 0] = 1.0
    vm = torch.zeros(1, 1, T_enc); vm[0, 0, :L3] = 1.0
    ab = torch.full((1, 1, T_enc, T_enc), -10000.0); ab[0, 0, :, :L3] = 0.0

    p1 = EncPart1(hf, T_enc).eval()
    p2 = EncPart2(hf, T_enc).eval()
    p3 = EncPart3(hf, T_enc).eval()

    with torch.no_grad():
        h1_32 = p1(inp, mel_mask, sm1, sm2, vm, ab)
        h2_32 = p2(h1_32, vm, ab)
        outs_32 = p3(h2_32, vm, ab)
    cos32 = [F.cosine_similarity(r.reshape(-1), o.reshape(-1), dim=0).item() for r, o in zip(ref_ks + ref_vs, outs_32)]
    print(f"FP32 wrapper vs HF: min_cos={min(cos32):.6f}, mean_cos={np.mean(cos32):.6f}", flush=True)


    p1.half(); p2.half(); p3.half()
    with torch.no_grad():
        h1_16 = p1(inp.half(), mel_mask.half(), sm1.half(), sm2.half(), vm.half(), ab.half())
        h2_16 = p2(h1_16, vm.half(), ab.half())
        outs_16 = p3(h2_16, vm.half(), ab.half())
    any_nan = any(torch.isnan(o).any().item() or torch.isinf(o).any().item() for o in [h1_16, h2_16, *outs_16])
    cos16 = [F.cosine_similarity(r.reshape(-1), o.float().reshape(-1), dim=0).item() for r, o in zip(ref_ks + ref_vs, outs_16)]
    print(f"FP16 wrapper vs HF FP32: any_nan_inf={any_nan}, min_cos={min(cos16):.6f}, mean_cos={np.mean(cos16):.6f}", flush=True)
    assert not any_nan, "NaN/Inf detected in FP16!"
    assert min(cos16) > 0.999, f"FP16 min_cos too low: {min(cos16)}"
    print("FP16 NUMERICS PASSED PERFECTLY!", flush=True)


def export_dlc(hf, bucket: str, part: int, work: str):
    B_mel, T_enc = (1008, 126) if bucket == "10s" else (3504, 438)
    name = f"enc_p{part}_{bucket}_fp16"
    dlc_path = f"{work}/{name}.dlc"
    if os.path.exists(dlc_path):
        print(f"SKIP existing DLC {dlc_path}", flush=True)
        return name, dlc_path

    if part == 1:
        mod = EncPart1(hf, T_enc).eval()
        dummy = (
            torch.zeros(1, B_mel, 128),
            torch.ones(1, B_mel, 1),
            torch.ones(1, 1, B_mel // 2, 1),
            torch.ones(1, 1, B_mel // 4, 1),
            torch.ones(1, 1, T_enc),
            torch.zeros(1, 1, T_enc, T_enc),
        )
        in_names = ["input_features", "mel_mask", "sub_mask1", "sub_mask2", "valid_mask", "attn_bias"]
        out_names = ["hidden"]
    elif part == 2:
        mod = EncPart2(hf, T_enc).eval()
        dummy = (torch.zeros(1, T_enc, 1280), torch.ones(1, 1, T_enc), torch.zeros(1, 1, T_enc, T_enc))
        in_names = ["x", "valid_mask", "attn_bias"]
        out_names = ["hidden"]
    else:
        mod = EncPart3(hf, T_enc).eval()
        dummy = (torch.zeros(1, T_enc, 1280), torch.ones(1, 1, T_enc), torch.zeros(1, 1, T_enc, T_enc))
        in_names = ["x", "valid_mask", "attn_bias"]
        out_names = [f"cross_k_{i}" for i in range(8)] + [f"cross_v_{i}" for i in range(8)]

    onnx_dir = f"{work}/onnx_{name}"
    os.makedirs(onnx_dir, exist_ok=True)
    onnx_path = f"{onnx_dir}/{name}.onnx"
    t0 = time.time()
    torch.onnx.export(mod, dummy, onnx_path, input_names=in_names, output_names=out_names, opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"Exported {name}.onnx in {time.time()-t0:.1f}s", flush=True)
    del mod, dummy; gc.collect()

    env = get_qairt_env()
    t0 = time.time()
    subprocess.run([
        f"{Q}/bin/x86_64-linux-clang/qairt-converter",
        "--input_network", onnx_path,
        "--float_bitwidth", "16",
        "-o", dlc_path,
    ], env=env, check=True)
    print(f"qairt-converter {name}.dlc done in {time.time()-t0:.1f}s ({os.path.getsize(dlc_path)/1e6:.1f} MB)", flush=True)
    shutil.rmtree(onnx_dir)
    return name, dlc_path


def build_shared_part(part: int):
    bin_name = f"enc_p{part}_shared_fp16_v75"
    bin_path = f"{OUT_ROOT}/{bin_name}.bin"
    if os.path.exists(bin_path):
        print(f"SKIP existing {bin_path} ({os.path.getsize(bin_path)/1e6:.1f} MB)", flush=True)
        return

    work = f"/tmp/work_shared_p{part}"
    os.makedirs(work, exist_ok=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    t_all = time.time()
    print(f"\n=== BUILDING SHARED {bin_name}.bin (10s + 35s, weight_sharing + DLBC) ===", flush=True)

    hf = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_DIR, dtype=torch.float32, local_files_only=True, use_kernels=False).eval()
    g10, dlc10 = export_dlc(hf, "10s", part, work)
    g35, dlc35 = export_dlc(hf, "35s", part, work)
    del hf; gc.collect()

    env = get_qairt_env()
    htp_cfg = f"{work}/htp.json"
    ext_cfg = f"{work}/ext.json"
    with open(htp_cfg, "w") as f:
        json.dump({
            "context": {
                "weight_sharing_enabled": True
            },
            "graphs": [{
                "graph_names": [g10, g35],
                "vtcm_mb": 8,
                "O": 3.0,
                "hvx_threads": 4,
                "fp16_relaxed_precision": 1,
                "dlbc": 1,
                "dlbc_weights": 1
            }],
            "devices": [{
                "soc_model": 57,
                "dsp_arch": "v75",
                "cores": [{"core_id": 0, "perf_profile": "burst", "rpc_control_latency": 100}]
            }]
        }, f, indent=2)
    with open(ext_cfg, "w") as f:
        json.dump({
            "backend_extensions": {
                "shared_library_path": f"{Q}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so",
                "config_file_path": htp_cfg
            }
        }, f, indent=2)

    t0 = time.time()
    cmd = [
        f"{Q}/bin/x86_64-linux-clang/qnn-context-binary-generator",
        "--backend", f"{Q}/lib/x86_64-linux-clang/libQnnHtp.so",
        "--model", f"{Q}/lib/x86_64-linux-clang/libQnnModelDlc.so",
        "--dlc_path", f"{dlc10},{dlc35}",
        "--output_dir", OUT_ROOT,
        "--binary_file", bin_name,
        "--config_file", ext_cfg,
        "--log_level", "warn"
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)
    print(f"DONE {bin_name}.bin in {time.time()-t0:.1f}s! Size: {os.path.getsize(bin_path)/1e6:.2f} MB (total {time.time()-t_all:.1f}s)", flush=True)
    os.remove(dlc10)
    os.remove(dlc35)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[1, 2, 3], required=True)
    args = ap.parse_args()
    build_shared_part(args.part)
