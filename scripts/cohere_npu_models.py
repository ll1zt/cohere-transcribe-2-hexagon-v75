import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def fold_conv_bn(dw_conv: nn.Conv1d, bn: nn.BatchNorm1d):
    w = dw_conv.weight.detach().clone().float()
    b = dw_conv.bias.detach().clone().float() if dw_conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
    scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    w_folded = w * scale.view(-1, 1, 1)
    b_folded = (b - bn.running_mean.detach().float()) * scale + bn.bias.detach().float()
    new_conv = nn.Conv1d(
        dw_conv.in_channels, dw_conv.out_channels, dw_conv.kernel_size,
        stride=dw_conv.stride, padding=dw_conv.padding, groups=dw_conv.groups, bias=True
    ).to(w.device)
    new_conv.weight.data.copy_(w_folded)
    new_conv.bias.data.copy_(b_folded)
    return new_conv

def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

class StaticRMSNorm(nn.Module):
    def __init__(self, orig_norm):
        super().__init__()
        self.weight = nn.Parameter(orig_norm.weight.detach().clone().float())
        self.eps = float(orig_norm.variance_epsilon)
    def forward(self, x):
        var = (x * x).mean(dim=-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(var + self.eps))

class StaticEncBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.norm_ff1 = StaticRMSNorm(block.norm_feed_forward1)
        self.ff1_gate = block.feed_forward1.gate_proj
        self.ff1_up = block.feed_forward1.up_proj
        self.ff1_down = block.feed_forward1.down_proj

        self.norm_att = StaticRMSNorm(block.norm_self_att)
        self.q_proj = block.self_attn.q_proj
        self.k_proj = block.self_attn.k_proj
        self.v_proj = block.self_attn.v_proj
        self.o_proj = block.self_attn.o_proj
        self.q_norm = StaticRMSNorm(block.self_attn.q_norm)
        self.k_norm = StaticRMSNorm(block.self_attn.k_norm)
        self.num_heads = block.self_attn.config.num_attention_heads
        self.head_dim = block.self_attn.head_dim
        self.scaling = float(block.self_attn.scaling)

        self.norm_conv = StaticRMSNorm(block.norm_conv)
        self.pw1 = block.conv.pointwise_conv1
        self.dw = fold_conv_bn(block.conv.depthwise_conv, block.conv.norm)
        self.pw2 = block.conv.pointwise_conv2

        self.norm_ff2 = StaticRMSNorm(block.norm_feed_forward2)
        self.ff2_gate = block.feed_forward2.gate_proj
        self.ff2_up = block.feed_forward2.up_proj
        self.ff2_down = block.feed_forward2.down_proj

    def forward(self, x, cos, sin, attn_bias, valid_mask):
        T = x.shape[1]
        h = self.norm_ff1(x)
        h = self.ff1_down(F.silu(self.ff1_gate(h)) * self.ff1_up(h))
        x = x + 0.5 * h

        h = self.norm_att(x)
        q = self.q_norm(self.q_proj(h).view(1, T, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(1, T, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(1, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scaling + attn_bias
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(1, T, -1)
        x = x + self.o_proj(out)

        h = self.norm_conv(x).transpose(1, 2)
        h = self.pw1(h)
        h1, h2 = torch.split(h, 1280, dim=1)
        h = h1 * torch.sigmoid(h2)
        h = h * valid_mask
        h = self.dw(h)
        h = F.silu(h)
        h = self.pw2(h).transpose(1, 2)
        x = x + h

        h = self.norm_ff2(x)
        h = self.ff2_down(F.silu(self.ff2_gate(h)) * self.ff2_up(h))
        x = x + 0.5 * h
        return x

class EncPart1(nn.Module):
    def __init__(self, hf_model, T_enc, device="cpu"):
        super().__init__()
        enc = hf_model.model.encoder
        self.sub_layers = enc.subsampler.layers
        self.sub_linear = enc.subsampler.linear
        self.blocks = nn.ModuleList([StaticEncBlock(enc.layers[i]) for i in range(24)])
        pos = torch.arange(T_enc, device=device)[None]
        dummy = torch.zeros(1, T_enc, 1280, device=device, dtype=torch.float32)
        cos, sin = enc.rotary_emb(dummy, pos)
        self.register_buffer("cos", cos.unsqueeze(1).float())
        self.register_buffer("sin", sin.unsqueeze(1).float())

    def forward(self, input_features, mel_mask, sub_mask1, sub_mask2, valid_mask, attn_bias):
        x = (input_features * mel_mask).unsqueeze(1)
        conv_idx = 0
        sub_masks = [sub_mask1, sub_mask2, sub_mask2, valid_mask.unsqueeze(-1), valid_mask.unsqueeze(-1)]
        for layer in self.sub_layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                x = x * sub_masks[conv_idx]
                conv_idx += 1
        x = x.transpose(1, 2).reshape(1, x.shape[2], -1)
        x = self.sub_linear(x)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin, attn_bias, valid_mask)
        return x

class EncPart2(nn.Module):
    def __init__(self, hf_model, T_enc, device="cpu"):
        super().__init__()
        enc = hf_model.model.encoder
        self.blocks = nn.ModuleList([StaticEncBlock(enc.layers[i]) for i in range(24, 48)])
        self.out_norm = StaticRMSNorm(enc.out_norm)
        self.projector = hf_model.model.multi_modal_projector.linear
        self.cross_k_projs = nn.ModuleList([l.encoder_attn.k_proj for l in hf_model.model.decoder.layers])
        self.cross_k_norms = nn.ModuleList([StaticRMSNorm(l.encoder_attn.k_norm) for l in hf_model.model.decoder.layers])
        self.cross_v_projs = nn.ModuleList([l.encoder_attn.v_proj for l in hf_model.model.decoder.layers])
        pos = torch.arange(T_enc, device=device)[None]
        dummy = torch.zeros(1, T_enc, 1280, device=device, dtype=torch.float32)
        cos, sin = enc.rotary_emb(dummy, pos)
        self.register_buffer("cos", cos.unsqueeze(1).float())
        self.register_buffer("sin", sin.unsqueeze(1).float())

    def forward(self, x, valid_mask, attn_bias):
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin, attn_bias, valid_mask)
        x = self.out_norm(x)
        proj = self.projector(x)
        T = proj.shape[1]
        outs = []
        for i in range(8):
            ck = self.cross_k_norms[i](self.cross_k_projs[i](proj).view(1, T, 8, 128)).transpose(1, 2)
            cv = self.cross_v_projs[i](proj).view(1, T, 8, 128).transpose(1, 2)
            outs.append(ck)
            outs.append(cv)
        return tuple(outs)

class StaticDecLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.in_norm = StaticRMSNorm(layer.input_layernorm)
        self.q_proj = layer.self_attn.q_proj
        self.k_proj = layer.self_attn.k_proj
        self.v_proj = layer.self_attn.v_proj
        self.o_proj = layer.self_attn.o_proj
        self.q_norm = StaticRMSNorm(layer.self_attn.q_norm)
        self.k_norm = StaticRMSNorm(layer.self_attn.k_norm)
        self.scaling = float(layer.self_attn.scaling)

        self.post_norm = StaticRMSNorm(layer.post_attention_layernorm)
        self.cq_proj = layer.encoder_attn.q_proj
        self.cq_norm = StaticRMSNorm(layer.encoder_attn.q_norm)
        self.co_proj = layer.encoder_attn.o_proj
        self.c_scaling = float(layer.encoder_attn.scaling)

        self.final_norm = StaticRMSNorm(layer.final_layernorm)
        self.gate = layer.mlp.gate_proj
        self.up = layer.mlp.up_proj
        self.down = layer.mlp.down_proj

    def forward_prefill(self, x, cos, sin, causal_bias, cross_k, cross_v, cross_bias):
        S = x.shape[1]
        h = self.in_norm(x)
        q = self.q_norm(self.q_proj(h).view(1, S, 8, 128)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(1, S, 4, 128)).transpose(1, 2)
        v = self.v_proj(h).view(1, S, 4, 128).transpose(1, 2)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        k_rep = k.unsqueeze(2).expand(1, 4, 2, S, 128).reshape(1, 8, S, 128)
        v_rep = v.unsqueeze(2).expand(1, 4, 2, S, 128).reshape(1, 8, S, 128)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling + causal_bias
        out = torch.matmul(F.softmax(scores, dim=-1), v_rep).transpose(1, 2).reshape(1, S, 1024)
        x = x + self.o_proj(out)

        h = self.post_norm(x)
        cq = self.cq_norm(self.cq_proj(h).view(1, S, 8, 128)).transpose(1, 2)
        cscores = torch.matmul(cq, cross_k.transpose(2, 3)) * self.c_scaling + cross_bias
        cout = torch.matmul(F.softmax(cscores, dim=-1), cross_v).transpose(1, 2).reshape(1, S, 1024)
        x = x + self.co_proj(cout)

        h = self.final_norm(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x, k, v

    def forward_step(self, x, cos, sin, past_k, past_v, self_bias, cross_k, cross_v, cross_bias):
        h = self.in_norm(x)
        q = self.q_norm(self.q_proj(h).view(1, 1, 8, 128)).transpose(1, 2)
        new_k = self.k_norm(self.k_proj(h).view(1, 1, 4, 128)).transpose(1, 2)
        new_v = self.v_proj(h).view(1, 1, 4, 128).transpose(1, 2)
        q = (q * cos) + (rotate_half(q) * sin)
        new_k = (new_k * cos) + (rotate_half(new_k) * sin)

        all_k = torch.cat([past_k, new_k], dim=2)
        all_v = torch.cat([past_v, new_v], dim=2)
        S_all = all_k.shape[2]
        k_rep = all_k.unsqueeze(2).expand(1, 4, 2, S_all, 128).reshape(1, 8, S_all, 128)
        v_rep = all_v.unsqueeze(2).expand(1, 4, 2, S_all, 128).reshape(1, 8, S_all, 128)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling + self_bias
        out = torch.matmul(F.softmax(scores, dim=-1), v_rep).transpose(1, 2).reshape(1, 1, 1024)
        x = x + self.o_proj(out)

        h = self.post_norm(x)
        cq = self.cq_norm(self.cq_proj(h).view(1, 1, 8, 128)).transpose(1, 2)
        cscores = torch.matmul(cq, cross_k.transpose(2, 3)) * self.c_scaling + cross_bias
        cout = torch.matmul(F.softmax(cscores, dim=-1), cross_v).transpose(1, 2).reshape(1, 1, 1024)
        x = x + self.co_proj(cout)

        h = self.final_norm(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x, new_k, new_v

class DecPrefill(nn.Module):
    def __init__(self, hf_model, prompt_len=6, device="cpu"):
        super().__init__()
        dec = hf_model.model.decoder
        self.layers = nn.ModuleList([StaticDecLayer(l) for l in dec.layers])
        self.norm = StaticRMSNorm(dec.norm)
        self.proj_out = hf_model.proj_out
        pos = torch.arange(prompt_len, device=device)[None]
        dummy = torch.zeros(1, prompt_len, 1024, device=device, dtype=torch.float32)
        cos, sin = dec.rotary_emb(dummy, pos)
        self.register_buffer("cos", cos.unsqueeze(1).float())
        self.register_buffer("sin", sin.unsqueeze(1).float())
        causal = torch.triu(torch.full((prompt_len, prompt_len), -10000.0, device=device), diagonal=1)
        self.register_buffer("causal_bias", causal.view(1, 1, prompt_len, prompt_len))

    def forward(self, inputs_embeds, cross_bias, *cross_kv):
        x = inputs_embeds
        self_kv = []
        for i, layer in enumerate(self.layers):
            ck = cross_kv[2*i]
            cv = cross_kv[2*i + 1]
            x, sk, sv = layer.forward_prefill(x, self.cos, self.sin, self.causal_bias, ck, cv, cross_bias)
            self_kv.append(sk)
            self_kv.append(sv)
        last_h = self.norm(x[:, -1:, :])
        logits = self.proj_out(last_h).squeeze(1)
        return (logits, *self_kv)

class DecStep(nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        dec = hf_model.model.decoder
        self.layers = nn.ModuleList([StaticDecLayer(l) for l in dec.layers])
        self.norm = StaticRMSNorm(dec.norm)
        self.proj_out = hf_model.proj_out

    def forward(self, input_embed, cos, sin, self_bias, cross_bias, *kvs):
        x = input_embed
        new_kv = []
        for i, layer in enumerate(self.layers):
            pk, pv = kvs[2*i], kvs[2*i + 1]
            ck, cv = kvs[16 + 2*i], kvs[16 + 2*i + 1]
            x, nk, nv = layer.forward_step(x, cos, sin, pk, pv, self_bias, ck, cv, cross_bias)
            new_kv.append(nk)
            new_kv.append(nv)
        logits = self.proj_out(self.norm(x)).squeeze(1)
        return (logits, *new_kv)
