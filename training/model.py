"""Little guy: every learned layer is attention.
  spectrum  300 bands become 100 semitone tokens that attend to each other (absolute + relative position)
  harmonics each of the 88 notes attends to the tokens where its harmonics lie
  notes     blocks of attention over each note's own past (causal, limited reach), then across the 88 notes
The spectrum front end, the harmonic positions and the delayed outputs follow JIT-MPE (Kobayashi 2026, MIT licence)."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from jit_mpe.frontend import HOP, RATE, WINDOWS, Frontend  # noqa: F401

NOTES, TOKENS = 88, 100
DELAYS = (0, 1, 2, 4, 8)                                # his five answers describe the sound this many 20 ms frames ago
FRONT = (WINDOWS[2], WINDOWS[3], ("asym", 32, 5))        # the three analysis windows
HARMONICS = (0.5, 1, 1.5) + tuple(range(2, 17))

class Attend(nn.Module):
    def __init__(self, d, heads=4, near=None):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d)
        if near is not None:                    # relative position: one learned bias per distance and head
            self.bias = nn.Parameter(torch.zeros(heads, 2 * near - 1))
            i = torch.arange(near)
            self.register_buffer("gap", i[None] - i[:, None] + near - 1, persistent=False)

    def forward(self, x, mask=None):
        N, L, D = x.shape
        q, k, v = self.qkv(self.norm(x)).view(N, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if hasattr(self, "gap"): mask = self.bias[:, self.gap][None].to(q.dtype)
        return x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(N, L, D))

class Feed(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x): return x + self.net(x)

class LittleGuy(nn.Module):
    def __init__(self, d=32, spectral=2, depth=2, reach=48, inner=8):
        # inner: width of each of the 12 harmonic heads. Keep every head 8 wide (or a multiple): others run far slower.
        super().__init__()
        self.options = dict(kind="T", wanted=True, d=d, spectral=spectral, depth=depth, reach=reach, inner=inner or d // 12)
        self.inner = I = inner or d // 12
        self.reach, self.history = reach, depth * (reach - 1) + 2
        self.register_buffer("mean", torch.zeros(3, 300)); self.register_buffer("std", torch.ones(3, 300))
        self.embed = nn.Linear(27, d)           # 3 windows x 3 bands x this frame and the two before
        self.where = nn.Parameter(torch.randn(TOKENS, d) * 0.02)
        self.spectral = nn.ModuleList(nn.Sequential(Attend(d, near=TOKENS), Feed(d)) for _ in range(spectral))
        # a note may only look at the tokens where its harmonics fall (each lies between two semitones, so 36 places).
        # 12 heads, each starting out on a different harmonic; the learned preference is shared by all notes.
        at = torch.tensor([[math.floor(p + 12 * math.log2(h) + 0.01) + o for h in HARMONICS for o in (0, 1)] for p in range(NOTES)])
        place = torch.full((NOTES, TOKENS), -1)
        for p in range(NOTES):
            for k in reversed(range(36)):
                if 0 <= at[p, k] < TOKENS: place[p, at[p, k]] = k
        self.register_buffer("place", place, persistent=False)
        prefer = torch.zeros(12, 36)
        for n, k in enumerate((1, 1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10)): prefer[n, 2 * k:2 * k + 2] = 3
        self.prefer = nn.Parameter(prefer)
        self.note = nn.Parameter(torch.randn(NOTES, d) * 0.02)
        self.hn, self.hq, self.hkv, self.hout = nn.LayerNorm(d), nn.Linear(d, 12 * I), nn.Linear(d, 24 * I), nn.Linear(12 * I, d)
        self.hint = nn.Embedding(3, d)          # not told, told "not wanted", told "wanted"
        self.time = nn.ModuleList(Attend(d) for _ in range(depth))
        self.lag = nn.Parameter(torch.zeros(depth, 4, reach))
        self.across = nn.ModuleList(Attend(d, near=NOTES) for _ in range(depth))
        self.feed = nn.ModuleList(nn.ModuleList((Feed(d), Feed(d))) for _ in range(depth))
        self.end, self.out = nn.LayerNorm(d), nn.Linear(d, 5)
        nn.init.constant_(self.out.bias, -4.0)

    def forward(self, x, wanted=None, state=None):
        """x [B, T, 3, 300], wanted [B, T, 88] or None -> logits [B, T, 88, 5], state (the recent past)."""
        B, T = x.shape[:2]
        w = torch.zeros(B, T, NOTES, device=x.device) if wanted is None else wanted.float()
        old = 0
        if state is not None:
            old = state[0].shape[1]
            x, w = torch.cat((state[0], x), 1), torch.cat((state[1], w), 1)
        keep = (x[:, -self.history:], w[:, -self.history:])
        L = x.shape[1]
        h = ((x - self.mean) / self.std).view(B, L, 3, TOKENS, 3).permute(0, 1, 3, 2, 4).reshape(B, L, TOKENS, 9)
        h = torch.cat((F.pad(h, (0, 0, 0, 0, 2, 0))[:, :L], F.pad(h, (0, 0, 0, 0, 1, 0))[:, :L], h), 3)
        h = (self.embed(h) + self.where).view(B * L, TOKENS, -1)
        for block in self.spectral: h = block(h)
        D = h.shape[-1]
        near = (self.prefer[:, self.place.clamp_min(0)].masked_fill(self.place < 0, float("-inf")))[None].to(h.dtype)
        h = self.hn(h)
        q = self.hq(self.note).view(1, NOTES, 12, self.inner).transpose(1, 2).expand(B * L, -1, -1, -1)
        k, v = self.hkv(h).view(B * L, TOKENS, 2, 12, self.inner).permute(2, 0, 3, 1, 4)
        z = self.note + self.hout(F.scaled_dot_product_attention(q, k, v, attn_mask=near).transpose(1, 2).reshape(B * L, NOTES, 12 * self.inner))
        told = (w.amax(2, keepdim=True) > 0).long()
        z = z.view(B, L, NOTES, D) + self.hint(told * (1 + (w > 0).long()))
        i = torch.arange(L, device=x.device)
        back = i[:, None] - i[None]
        legal = (back >= 0) & (back < self.reach)
        for n in range(len(self.time)):
            m = self.lag[n][:, back.clamp(0, self.reach - 1)].masked_fill(~legal, float("-inf"))[None].to(z.dtype)
            z = self.time[n](z.transpose(1, 2).reshape(B * NOTES, L, D), m)
            z = self.feed[n][0](z).view(B, NOTES, L, D).transpose(1, 2).reshape(B * L, NOTES, D)
            z = self.feed[n][1](self.across[n](z)).view(B, L, NOTES, D)
        return self.out(self.end(z[:, old:])), keep

def load(path, device="cuda"):
    s = torch.load(path, map_location="cpu", weights_only=True); m = LittleGuy(**{k: v for k, v in s["options"].items() if k not in ("kind", "wanted")}); m.load_state_dict(s["model"]); return m.to(device).eval()
