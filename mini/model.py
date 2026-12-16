"""Three ways to give one language model eyes, after "Unbundling Multimodal Vision Encoding".

encoder       a ViT reads the image first, then hands its tokens to the backbone (paper eq. 4)
encoder_free  raw patches go straight into the backbone (eq. 5)
in_fusion     like encoder_free, plus vision-only weights added inside the first layers (eqs. 2-3)
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .data import IMG, TEXT_LEN, TEXTONLY_LEN, VOCAB

DESIGNS = ["encoder", "encoder_free", "in_fusion"]


@dataclass(frozen=True)
class Config:
    design: str
    d: int = 128
    layers: int = 8
    head: int = 32
    patch: int = 8
    vocab: int = len(VOCAB)
    text_len: int = TEXT_LEN            # text tokens after an image
    textonly_len: int = TEXTONLY_LEN    # length of a text-only row

    # Backbone proportions follow the paper's 1.7B model (Table 4 and Appendix G).
    @property
    def q_heads(self): return self.d // self.head
    @property
    def kv_heads(self): return self.q_heads // 2
    @property
    def ffn(self): return 3 * self.d
    @property
    def vision_tokens(self): return (IMG // self.patch) ** 2
    @property
    def patch_dim(self): return 3 * self.patch ** 2

    # Encoder: half the width, one layer fewer, 4x MLP.
    @property
    def enc_d(self): return self.d // 2
    @property
    def enc_layers(self): return self.layers - 1
    @property
    def enc_heads(self): return round(0.75 * self.d / self.head)

    @property
    def fused_layers(self): return round(8 * self.layers / 28)

    @property
    def fused_ffn(self):
        """Width of the vision-only FFNs that spends exactly what the encoder spends."""
        w, inner = self.enc_d, self.enc_heads * self.head
        block = 4 * w * inner + 2 * w * 4 * w + 2 * w + 2 * self.head
        encoder = self.patch_dim * w + self.vision_tokens * w + self.enc_layers * block + w + w * self.d
        patch_embed = self.patch_dim * self.d + self.d + 1
        qkvo = 2 * self.fused_layers * self.d * self.head * (self.q_heads + self.kv_heads)
        return round((encoder - patch_embed - qkvo) / (3 * self.d * self.fused_layers))


def linear(a, b):
    return nn.Linear(a, b, bias=False)


def rope_angles(pos, dim):
    return pos[:, None].float() * 10000 ** (-torch.arange(0, dim, 2).float() / dim)


def rotate(x, angles):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = angles.cos(), angles.sin()
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


def grid(side):
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    return y.flatten(), x.flatten()


def sincos_2d(side, d):
    parts = [rope_angles(p, d // 2) for p in grid(side)]
    return torch.cat([f(a) for a in parts for f in (torch.sin, torch.cos)], -1)


def patchify(images, p):
    b, h, w, c = images.shape
    x = images.float() / 127.5 - 1
    return x.view(b, h // p, p, w // p, p, c).transpose(2, 3).reshape(b, -1, c * p * p)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.gate, self.up, self.down = linear(d, hidden), linear(d, hidden), linear(hidden, d)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GeluMLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.up, self.down = linear(d, hidden), linear(hidden, d)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Projections(nn.Module):
    def __init__(self, d, head, q_heads, kv_heads):
        super().__init__()
        self.q, self.k = linear(d, q_heads * head), linear(d, kv_heads * head)
        self.v, self.o = linear(d, kv_heads * head), linear(q_heads * head, d)


class VisionModules(nn.Module):
    """Vision-only counterparts of one backbone layer. They add to the shared outputs."""

    def __init__(self, cfg):
        super().__init__()
        self.attn = Projections(cfg.d, cfg.head, cfg.q_heads, cfg.kv_heads)
        self.ffn = SwiGLU(cfg.d, cfg.fused_ffn)


class Block(nn.Module):
    def __init__(self, d, head, q_heads, kv_heads, ffn, vision=None):
        super().__init__()
        self.head, self.repeat = head, q_heads // kv_heads
        self.norm1, self.norm2 = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
        self.attn = Projections(d, head, q_heads, kv_heads)
        self.q_norm, self.k_norm = nn.RMSNorm(head, eps=1e-6), nn.RMSNorm(head, eps=1e-6)
        self.ffn = ffn
        self.vision = vision

    def forward(self, x, angles, mask=None, causal=False, n_vision=0):
        use_vision = self.vision is not None and n_vision > 0

        def apply(shared, extra, z):
            out = shared(z)
            if use_vision:  # m_i = 1 only for the leading vision tokens
                out = out + F.pad(extra(z[:, :n_vision]), (0, 0, 0, z.shape[1] - n_vision))
            return out

        extra = self.vision.attn if use_vision else self.attn
        z = self.norm1(x)
        q, k, v = (apply(getattr(self.attn, n), getattr(extra, n), z).unflatten(-1, (-1, self.head)).transpose(1, 2)
                   for n in "qkv")
        q, k = rotate(self.q_norm(q), angles), rotate(self.k_norm(k), angles)
        if self.repeat > 1:
            k, v = k.repeat_interleave(self.repeat, 1), v.repeat_interleave(self.repeat, 1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        x = x + apply(self.attn.o, extra.o, a.transpose(1, 2).flatten(-2))
        return x + apply(self.ffn, self.vision.ffn if use_vision else self.ffn, self.norm2(x))


class Encoder(nn.Module):
    """Small MoonViT-style ViT: learned positions plus 2D RoPE, bidirectional attention."""

    def __init__(self, cfg):
        super().__init__()
        w, side = cfg.enc_d, IMG // cfg.patch
        self.patch = linear(cfg.patch_dim, w)
        self.pos = nn.Parameter(torch.zeros(cfg.vision_tokens, w))
        self.blocks = nn.ModuleList(Block(w, cfg.head, cfg.enc_heads, cfg.enc_heads, GeluMLP(w, 4 * w))
                                    for _ in range(cfg.enc_layers))
        self.norm = nn.RMSNorm(w, eps=1e-6)
        self.project = linear(w, cfg.d)
        self.register_buffer("angles", torch.cat([rope_angles(p, cfg.head // 2) for p in grid(side)], -1),
                             persistent=False)

    def forward(self, patches):
        x = self.patch(patches) + self.pos
        for b in self.blocks:
            x = b(x, self.angles)
        return self.project(self.norm(x))


class PatchEmbed(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch = linear(cfg.patch_dim, cfg.d)
        self.norm = nn.RMSNorm(cfg.d, eps=1e-6)
        self.gate = nn.Parameter(torch.tensor(0.1))
        self.register_buffer("pos", sincos_2d(IMG // cfg.patch, cfg.d), persistent=False)

    def forward(self, patches):
        return self.gate * self.norm(self.patch(patches) + self.pos)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d)
        self.vision_in = Encoder(cfg) if cfg.design == "encoder" else PatchEmbed(cfg)
        fused = cfg.fused_layers if cfg.design == "in_fusion" else 0
        self.blocks = nn.ModuleList(
            Block(cfg.d, cfg.head, cfg.q_heads, cfg.kv_heads, SwiGLU(cfg.d, cfg.ffn),
                  VisionModules(cfg) if i < fused else None) for i in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.d, eps=1e-6)
        n, v = cfg.vision_tokens + cfg.textonly_len, cfg.vision_tokens
        self.register_buffer("angles", rope_angles(torch.arange(n), cfg.head), persistent=False)
        mask = torch.ones(n, n, dtype=torch.bool).tril()
        mask[:v, :v] = True
        self.register_buffer("mask", mask, persistent=False)
        self._init()

    def _init(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = (0.4 / m.in_features) ** 0.5
                if name.endswith((".o", ".down")):
                    std /= (2 * self.cfg.layers) ** 0.5
                nn.init.normal_(m.weight, std=std)
        nn.init.normal_(self.embed.weight, std=0.02)
        for b in self.blocks:
            if b.vision is not None:  # start exactly at the encoder-free model
                for p in (*b.vision.attn.parameters(), b.vision.ffn.down.weight):
                    nn.init.zeros_(p)

    def vision_only_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith("vision_in") or ".vision." in n]

    def forward(self, tokens, images=None):
        x, v = self.embed(tokens), 0
        if images is not None:
            vis = self.vision_in(patchify(images, self.cfg.patch))
            v = vis.shape[1]
            x = torch.cat((vis, x), 1)
        t = x.shape[1]
        for b in self.blocks:
            x = b(x, self.angles[:t], mask=self.mask[:t, :t] if v else None, causal=not v, n_vision=v)
        return F.linear(self.norm(x[:, v:]), self.embed.weight)


def train_flops(cfg, image_rows, text_rows, text_len=None, textonly_len=None):
    """Matrix-multiply FLOPs of one training step: forward, plus backward at twice that (Appendix A.5)."""
    d, h, v = cfg.d, cfg.head, cfg.vision_tokens
    text_len, textonly_len = text_len or cfg.text_len, textonly_len or cfg.textonly_len
    qkvo = 2 * d * h * (cfg.q_heads + cfg.kv_heads)

    def row(t, scored):
        per_layer = 2 * t * (qkvo + 3 * d * cfg.ffn) + 4 * cfg.q_heads * h * t * t
        return cfg.layers * per_layer + 2 * scored * d * cfg.vocab

    if cfg.design == "encoder":
        w, inner = cfg.enc_d, cfg.enc_heads * h
        vision = 2 * v * (cfg.patch_dim * w + w * d)
        vision += cfg.enc_layers * (2 * v * (4 * w * inner + 8 * w * w) + 4 * inner * v * v)
    else:
        vision = 2 * v * cfg.patch_dim * d
        if cfg.design == "in_fusion":
            vision += cfg.fused_layers * 2 * v * (qkvo + 3 * d * cfg.fused_ffn)
    return 3 * (image_rows * (row(v + text_len, text_len) + vision) + text_rows * row(textonly_len, textonly_len))
