"""Minimal Llama forward (TinyLlama-1.1B) with every matmul routed through a backend.

Matmuls -> backend (NPU MXU emulation or bf16):
    q/k/v/o_proj, gate/up/down_proj, Q@K^T, P@V, lm_head          (8 + lm_head per layer stack)
Plain GPU bf16 (mirrors HF LlamaForCausalLM eager numerics):
    embedding gather, RMSNorm (fp32 internally, like HF), RoPE (fp32 table -> bf16),
    1/sqrt(d) scale, causal mask, softmax (fp32 internally, like HF), SiLU*up, residual adds
"""
import torch
import torch.nn.functional as F


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class EmuLlama:
    def __init__(self, hf_model):
        cfg = hf_model.config
        sd = hf_model.state_dict()
        self.L = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.eps = cfg.rms_norm_eps
        theta = getattr(cfg, "rope_theta", None) or (cfg.rope_parameters or {}).get("rope_theta", 10000.0)
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, self.D, 2, dtype=torch.float) / self.D))
        self.embed = sd["model.embed_tokens.weight"]
        self.norm = sd["model.norm.weight"]
        self.lm_head = sd["lm_head.weight"]
        p = "model.layers.{}."
        self.layers = [{k: sd[p.format(i) + v] for k, v in dict(
            ln1="input_layernorm.weight", ln2="post_attention_layernorm.weight",
            q="self_attn.q_proj.weight", k="self_attn.k_proj.weight", v="self_attn.v_proj.weight",
            o="self_attn.o_proj.weight", gate="mlp.gate_proj.weight", up="mlp.up_proj.weight",
            down="mlp.down_proj.weight").items()} for i in range(self.L)]

    def rms(self, x, w):
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return w * h.to(x.dtype)

    def rope(self, S, device, dtype):
        pos = torch.arange(S, device=device, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq.to(device)[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    @torch.no_grad()
    def forward(self, ids, be):
        B, S = ids.shape
        H, Hkv, D = self.H, self.Hkv, self.D
        rep = H // Hkv
        x = self.embed[ids]
        cos, sin = self.rope(S, ids.device, x.dtype)
        causal = torch.ones(S, S, dtype=torch.bool, device=ids.device).tril()
        for i, W in enumerate(self.layers):
            r = x
            h = self.rms(x, W["ln1"])
            q = be.linear(h, W["q"], f"L{i}.q").view(B, S, H, D).transpose(1, 2)
            k = be.linear(h, W["k"], f"L{i}.k").view(B, S, Hkv, D).transpose(1, 2)
            v = be.linear(h, W["v"], f"L{i}.v").view(B, S, Hkv, D).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            # GQA: the `rep` query heads sharing a KV head are stacked along M of one matmul
            qg = q.reshape(B * Hkv, rep * S, D)
            s = be.bmm(qg, k.reshape(B * Hkv, S, D).transpose(1, 2), f"L{i}.qk") * (D ** -0.5)
            s = s.view(B, Hkv, rep, S, S).masked_fill(~causal, float("-inf"))
            pr = F.softmax(s, dim=-1, dtype=torch.float32).to(x.dtype)
            o = be.bmm(pr.reshape(B * Hkv, rep * S, S), v.reshape(B * Hkv, S, D), f"L{i}.pv")
            o = o.view(B, H, S, D).transpose(1, 2).reshape(B, S, H * D)
            x = r + be.linear(o, W["o"], f"L{i}.o")
            r = x
            h = self.rms(x, W["ln2"])
            g = be.linear(h, W["gate"], f"L{i}.gate")
            u = be.linear(h, W["up"], f"L{i}.up")
            x = r + be.linear(F.silu(g) * u, W["down"], f"L{i}.down")
        x = self.rms(x, self.norm)
        return be.linear(x, self.lm_head, "lm_head")
