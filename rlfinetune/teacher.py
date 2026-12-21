"""The frozen vision teacher: ViT-S/16 encoder + perceiver state pooler.

The teacher is a pretrained vision model (the "vit120k_h32" checkpoint, a ViT-S/16 with a perceiver
pooler). It is loaded by path and never trained. Frames (B, N, C, H, W, 3) uint8 become
  * states  (B, N, n_state, state_dim)   the pooler output the policy reads as state tokens, and
  * tokens  (B, N, C, n_tok, tok_dim)    the encoder's patch tokens the policy cross-attends to.
"""

import torch
import torch.nn.functional as F
from torch import nn

from rlfinetune.layers import Block


class ViTEncoder(nn.Module):
    """ViT-S/16 with learned position embeddings (bicubically resized to other grids), CLS first."""

    def __init__(self, dim: int = 384, depth: int = 12, heads: int = 6, patch: int = 16,
                 base_res: int = 160):
        super().__init__()
        self.dim, self.patch, self.g0 = dim, patch, base_res // patch
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, self.g0 * self.g0, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def grid_shape(self, H: int, W: int) -> tuple[int, int]:
        return H // self.patch, W // self.patch

    def _pos(self, gh: int, gw: int) -> torch.Tensor:
        if (gh, gw) == (self.g0, self.g0):
            return self.pos
        p = self.pos.view(1, self.g0, self.g0, -1).permute(0, 3, 1, 2)
        p = F.interpolate(p, size=(gh, gw), mode="bicubic", align_corners=False)
        return p.permute(0, 2, 3, 1).flatten(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        gh, gw = x.shape[2:]
        x = x.flatten(2).transpose(1, 2) + self._pos(gh, gw)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class CrossBlock(nn.Module):
    """Queries attend to a (masked) token set, then an MLP."""

    def __init__(self, dim: int, kv_dim: int, heads: int):
        super().__init__()
        self.h = heads
        self.nq, self.nkv, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(kv_dim), nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(kv_dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, Q, D = q.shape
        N = kv.shape[1]
        qh = self.q(self.nq(q)).view(B, Q, self.h, -1).transpose(1, 2)
        k, v = self.kv(self.nkv(kv)).view(B, N, 2, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qh, k, v, attn_mask=mask[:, None, None, :])
        q = q + self.proj(y.transpose(1, 2).reshape(B, Q, D))
        return q + self.mlp(self.n2(q))


class StatePooler(nn.Module):
    """Perceiver pooler: encoder tokens of all cameras -> n_state tokens of state_dim."""

    def __init__(self, tok_dim: int = 384, width: int = 512, n_state: int = 8,
                 state_dim: int = 1024, depth: int = 2, heads: int = 8, n_cams: int = 2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_state, width) * 0.02)
        self.cam = nn.Parameter(torch.zeros(n_cams, tok_dim))
        self.cross = nn.ModuleList([CrossBlock(width, tok_dim, heads) for _ in range(depth)])
        self.selfb = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, state_dim))

    def forward(self, tokens: torch.Tensor, cam_valid: torch.Tensor) -> torch.Tensor:
        """tokens (B, C, n, tok_dim), cam_valid (B, C) bool -> states (B, n_state, state_dim)."""
        B, C, n, _ = tokens.shape
        kv = (tokens + self.cam[:C, None]).flatten(1, 2)
        mask = cam_valid[:, :, None].expand(B, C, n).reshape(B, C * n)
        q = self.queries.expand(B, -1, -1)
        for cb, sb in zip(self.cross, self.selfb):
            q = sb(cb(q, kv, mask))
        return self.out(q)


class Teacher(nn.Module):
    def __init__(self, tok_dim: int, state_dim: int, n_state: int, n_cams: int,
                 pool_width: int = 512, base_res: int = 160):
        super().__init__()
        self.encoder = ViTEncoder(tok_dim, heads=max(1, tok_dim // 64), base_res=base_res)
        self.pooler = StatePooler(tok_dim, pool_width, n_state, state_dim, n_cams=n_cams)

    def encode(self, frames: torch.Tensor, cam_valid: torch.Tensor, tokens: bool = False):
        """frames (B, N, C, H, W, 3) uint8, cam_valid (B, C) -> states (B, N, S, D), and with
        tokens=True also the tokens (B, N, C, n, tok_dim) (zeros for absent cameras)."""
        B, N, C = frames.shape[:3]
        sel = cam_valid[:, None, :].expand(B, N, C)
        x = frames[sel].permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
        tok = self.encoder(x)
        full = tok.new_zeros(B, N, C, *tok.shape[1:])
        full[sel] = tok
        cv = cam_valid[:, None].expand(B, N, C).reshape(B * N, C)
        s = self.pooler(full.flatten(0, 1), cv)
        s = s.view(B, N, *s.shape[1:])
        return (s, full) if tokens else s


def load_teacher(path: str, device: torch.device) -> tuple[Teacher, dict]:
    """Load a teacher checkpoint (a dict with "cfg" and "model"): only the encoder and pooler
    weights are used. Returns the frozen, eval-mode teacher and its config."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    assert cfg.get("encoder", "vit") == "vit", f"unsupported teacher encoder {cfg.get('encoder')}"
    assert not cfg.get("slot_wrist", 0), "teachers with camera-bound pooler slots are not supported"
    t = Teacher(cfg["tok_dim"], cfg["state_dim"], cfg["n_state"], cfg["n_cams"],
                cfg.get("pool_width", 512), cfg.get("base_res", 160))
    sd = {k: v for k, v in ck["model"].items() if k.startswith(("encoder.", "pooler."))}
    missing, unexpected = t.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith(".allowed")]
    assert not missing and not unexpected, (missing, unexpected)
    return t.to(device).eval().requires_grad_(False), cfg
