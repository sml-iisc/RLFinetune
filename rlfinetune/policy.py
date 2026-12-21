"""Flow-matching action-chunk policy over frozen-teacher states.

Sequence per clip of T steps (one forward pass trains a chunk at every step):

  [embodiment][goal text][goal image (8 tokens)]
                      then per step t: [s_t (8 tokens)][proprio_t][clean a_t]
                      then per chunk step t: [noisy chunk_t (H tokens)]

The noisy chunk of step t sees the prefix, the states and proprio of steps <= t, the clean
(executed) actions of steps < t and its own tokens; never other noisy chunks. Its tokens also
cross-attend to the teacher's encoder tokens of frame t (every camera). One flow time per chunk;
with probability p_prefix the first d (1..max_prefix) actions of the chunk are given clean (flow
time 1, no loss): the committed prefix of real-time chunking.

Flow matching (rectified flow): x_tau = (1 - tau) noise + tau a, the head predicts v = a - noise,
sampling integrates tau 0 -> 1 in `n_steps` Euler steps. tau is skewed towards noise (1 - Beta(1.5, 1)).
Actions are the store-standardised 16-dim unified chunk (`chunk_n`); the loss covers the dims the
store uses (`action_mask`) and valid chunk steps only. A done head on each clip step's proprio
token predicts whether the instruction is finished; an outcome token (unknown / success / failed)
conditions the policy, and at test time it is set to "success".
"""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from rlfinetune.layers import Block

KIND_EMB, KIND_GOAL, KIND_STATE, KIND_PROPRIO, KIND_ACT, KIND_NOISY = range(6)


@dataclass
class PolicyConfig:
    state_dim: int = 1024
    n_state: int = 8
    tok_dim: int = 384
    n_tok: int = 101            # encoder tokens per camera at the base grid (CLS + 10 x 10);
                                # other grids (aspect buckets) interpolate the positions. Token
                                # caches (TOK_MAX padded slots): one learned position per slot
    n_cams: int = 2
    text_dim: int = 1152
    action_dim: int = 16
    proprio_dim: int = 20
    chunk: int = 8
    width: int = 512
    depth: int = 8
    heads: int = 8
    max_T: int = 64
    n_stores: int = 1024        # embodiment / store vocabulary
    use_tokens: bool = True
    p_drop_goal: float = 0.1    # classifier-free guidance on the goal
    goal_image: bool = False    # a goal-image token (the state of the episode's last frame)
    p_drop_goal_img: float = 0.5
    p_drop_store: float = 0.2   # the embodiment token without the store id (mask-only)
    p_prefix: float = 0.5
    max_prefix: int = 4
    state_noise: float = 0.0    # Gaussian noise on input states / tokens, x RMS per token
    # per clip, no executed past actions (all a_null): the policy must not just copy its past
    p_drop_actions: float = 0.0
    # the last base_proprio_dims proprio dims are the base velocity (unused on LIBERO: masked)
    base_proprio_dims: int = 0
    p_drop_speed: float = 0.0
    # > 0: a "done" head on each clip step's proprio token (it sees the goal and the observations
    # up to that step) predicts whether the goal's task is complete, so a high-level orchestrator
    # gets control back when the policy says so; BCE weighted by done_weight (labels: loader's
    # done / done_valid, the end of the episode or language segment the goal text belongs to)
    done_weight: float = 0.0
    # outcome conditioning: an embedding of the clip's episode outcome (b["outcome"]: 0 unknown,
    # 1 success, 2 failed) added to the embodiment token, dropped to unknown with p_drop_outcome.
    # At test time the policy is conditioned on success.
    outcome_token: bool = False
    p_drop_outcome: float = 0.3


def time_embed(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of flow times in [0, 1] -> (..., dim)."""
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=tau.device) / half)
    a = tau.float()[..., None] * 1000.0 * f
    return torch.cat([a.sin(), a.cos()], -1)


def _noisy(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    rms = x.float().pow(2).mean(-1, keepdim=True).sqrt()
    return x + (sigma * rms * torch.randn_like(x, dtype=torch.float32)).to(x.dtype)


class CrossAttn(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h = heads
        self.nq, self.nkv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv, self.proj = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (G, Q, D) queries, kv (G, N, D), mask (G, N) True = may attend."""
        G, Q, D = x.shape
        q = self.q(self.nq(x)).view(G, Q, self.h, -1).transpose(1, 2)
        k, v = self.kv(self.nkv(kv)).view(G, kv.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        return x + self.proj(y.transpose(1, 2).reshape(G, Q, D))


class Policy(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = c = cfg
        W, A = c.width, c.action_dim
        self.s_in = nn.Linear(c.state_dim, W)
        self.slot = nn.Parameter(torch.randn(c.n_state, W) * 0.02)
        self.time = nn.Parameter(torch.randn(c.max_T, W) * 0.02)
        self.kind = nn.Parameter(torch.randn(6, W) * 0.02)
        self.store = nn.Embedding(c.n_stores + 1, W)          # last row: no store id
        self.emb_in = nn.Sequential(nn.Linear(A + c.proprio_dim, W), nn.GELU(), nn.Linear(W, W))
        self.goal_in = nn.Linear(c.text_dim, W)
        self.goal_null = nn.Parameter(torch.zeros(W))
        if c.goal_image:
            self.gimg_in = nn.Linear(c.state_dim, W)
            self.gimg_null = nn.Parameter(torch.zeros(c.n_state, W))
        self.p_in = nn.Linear(2 * c.proprio_dim, W)
        self.a_in = nn.Sequential(nn.Linear(2 * A, W), nn.GELU(), nn.Linear(W, W))
        self.a_null = nn.Parameter(torch.zeros(W))
        self.x_in = nn.Sequential(nn.Linear(2 * A, W), nn.GELU(), nn.Linear(W, W))
        self.tau_in = nn.Sequential(nn.Linear(W, W), nn.SiLU(), nn.Linear(W, W))
        self.pos = nn.Parameter(torch.randn(c.chunk, W) * 0.02)  # position in the chunk
        self.blocks = nn.ModuleList([Block(W, c.heads) for _ in range(c.depth)])
        if c.use_tokens:
            self.tok_in = nn.Linear(c.tok_dim, W)
            self.tok_pos = nn.Parameter(torch.randn(c.n_cams, c.n_tok, W) * 0.02)
            self.tok_null = nn.Parameter(torch.zeros(1, W))
            self.cross = nn.ModuleList([CrossAttn(W, c.heads) for _ in range(c.depth)])
        self.norm = nn.LayerNorm(W)
        self.head = nn.Linear(W, A)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if c.done_weight > 0:  # registered last: resuming a run without it appends its params
            self.done_norm = nn.LayerNorm(W)
            self.done_head = nn.Linear(W, 1)
        if c.outcome_token:  # registered last, zero-init: resuming without it changes nothing
            self.outcome_emb = nn.Embedding(3, W)
            nn.init.zeros_(self.outcome_emb.weight)
        self._masks: dict[tuple[Any, ...], torch.Tensor] = {}

    # ------------------------------------------------------------ attention layout
    @property
    def n_prefix(self) -> int:
        return 2 + (self.cfg.n_state if self.cfg.goal_image else 0)

    def _mask(self, T: int, steps: tuple[int, ...], device) -> torch.Tensor:
        """(L, L) bool, True = may attend. Tokens: the prefix (embodiment, goal text, goal
        image), T x (S state, proprio, clean action), then H noisy tokens per chunk step in
        `steps`."""
        key = (T, steps, str(device))
        m = self._masks.get(key)
        if m is not None:
            return m
        S, H, P = self.cfg.n_state, self.cfg.chunk, self.n_prefix
        per = S + 2
        step = torch.cat([torch.full((P,), -1), torch.arange(T).repeat_interleave(per),
                          torch.tensor(steps, dtype=torch.long).repeat_interleave(H)])
        kind = torch.cat([torch.tensor([KIND_EMB] + [KIND_GOAL] * (P - 1)),
                          torch.tensor([KIND_STATE] * S + [KIND_PROPRIO, KIND_ACT]).repeat(T),
                          torch.full((len(steps) * H,), KIND_NOISY)])
        group = torch.cat([torch.full((P + T * per,), -1),
                           torch.arange(len(steps)).repeat_interleave(H)])
        q_step, k_step = step[:, None], step[None, :]
        q_kind, k_kind = kind[:, None], kind[None, :]
        pre_k = k_kind <= KIND_GOAL
        obs_k = (k_kind == KIND_STATE) | (k_kind == KIND_PROPRIO)
        act_k = k_kind == KIND_ACT
        obs_q = (q_kind == KIND_STATE) | (q_kind == KIND_PROPRIO)
        act_q = q_kind == KIND_ACT
        noisy_q = q_kind == KIND_NOISY
        m = pre_k.expand(len(step), -1).clone()                     # everyone sees the prefix
        m |=(obs_q | noisy_q) & obs_k & (k_step <= q_step)
        m |= act_q & obs_k & (k_step <= q_step)
        m |= (obs_q | noisy_q) & act_k & (k_step < q_step)
        m |= act_q & act_k & (k_step <= q_step)
        m |= noisy_q & (k_kind == KIND_NOISY) & (group[:, None] == group[None, :])
        m = m.to(device)
        self._masks[key] = m
        return m

    # ------------------------------------------------------------ forward
    def _tok_pos(self, N: int, grid_hw: tuple[int, int] | None) -> torch.Tensor:
        """Token positions (C, N, W) for a CLS + gh x gw grid: the learned base grid (n_tok - 1
        = g0 x g0 patches), bicubically interpolated as the ViT does for its own positions."""
        if N == self.cfg.n_tok:
            return self.tok_pos
        g0 = math.isqrt(self.cfg.n_tok - 1)
        assert grid_hw is not None and 1 + grid_hw[0] * grid_hw[1] == N, (N, grid_hw)
        C, _, W = self.tok_pos.shape
        g = self.tok_pos[:, 1:].reshape(C, g0, g0, W).permute(0, 3, 1, 2)
        g = F.interpolate(g.float(), size=(int(grid_hw[0]), int(grid_hw[1])), mode="bicubic",
                          align_corners=False)
        g = g.to(self.tok_pos.dtype).permute(0, 2, 3, 1).flatten(1, 2)
        return torch.cat([self.tok_pos[:, :1], g], 1)

    def forward(self, b: dict[str, Any], x: torch.Tensor, tau: torch.Tensor,
                steps: tuple[int, ...] | None = None, drop_goal: torch.Tensor | None = None,
                drop_store: torch.Tensor | None = None,
                drop_goal_img: torch.Tensor | None = None, done: bool = False,
                drop_outcome: torch.Tensor | None = None) -> Any:
        """Velocity for the noisy chunks. b: a batch (see rlfinetune/data/clips.py) on the device; x (B, n, H, A)
        noisy chunks at clip steps `steps` (default: all T); tau (B, n, H) flow time per action
        (1 on a committed prefix). drop_goal / drop_store (B,) bool. Returns v (B, n, H, A), and
        with done=True also the done logits (B, T) of every clip step (they do not depend on x)."""
        c = self.cfg
        st = b["states"]
        B = st.shape[0]
        T = b["actions_n"].shape[1]
        steps = tuple(range(T)) if steps is None else tuple(steps)
        n, H = len(steps), c.chunk
        dev = st.device
        sidx = torch.tensor(steps, device=dev)
        am = b["action_mask"].to(x.dtype)                                    # (B, A)
        pm = b["proprio_mask"].to(x.dtype)
        if drop_goal is None:
            drop_goal = torch.zeros(B, dtype=torch.bool, device=dev)
        if drop_store is None:
            drop_store = torch.zeros(B, dtype=torch.bool, device=dev)

        sid = torch.where(drop_store, c.n_stores, b["store_id"])
        emb = self.store(sid) + self.emb_in(torch.cat([am, pm], -1)) + self.kind[KIND_EMB]
        if c.outcome_token:
            o = b["outcome"].long() if "outcome" in b else torch.zeros(B, dtype=torch.long,
                                                                         device=dev)
            if drop_outcome is not None:
                o = torch.where(drop_outcome, 0, o)
            emb = emb + self.outcome_emb(o)
        if "goal_text" in b:
            g = self.goal_in(b["goal_text"].to(x.dtype))
            use = b["text_valid"].bool() & ~drop_goal
            g = torch.where(use[:, None], g, self.goal_null)
        else:
            g = self.goal_null.expand(B, -1)
        g = g + self.kind[KIND_GOAL]
        pre = [emb[:, None], g[:, None]]
        if c.goal_image:
            gi = self.gimg_null.expand(B, -1, -1).to(x.dtype)
            if "goal_state" in b:
                use = torch.ones(B, dtype=torch.bool, device=dev) if drop_goal_img is None \
                    else ~drop_goal_img
                gs = self.gimg_in(b["goal_state"].to(x.dtype)) + self.slot
                gi = torch.where(use[:, None, None], gs, gi)
            pre.append(gi + self.kind[KIND_GOAL])

        s = _noisy(st[:, :T], c.state_noise if self.training else 0.0)
        xs = self.s_in(s.to(x.dtype)) + self.slot + self.time[:T, None] + self.kind[KIND_STATE]
        p = b["proprio_n"].to(x.dtype) * pm[:, None]
        xp = self.p_in(torch.cat([p, pm[:, None].expand_as(p)], -1)) + self.time[:T] \
            + self.kind[KIND_PROPRIO]
        a = b["actions_n"].to(x.dtype) * am[:, None]
        xa = self.a_in(torch.cat([a, am[:, None].expand_as(a)], -1))
        xa = torch.where(b["action_valid"][..., None], xa, self.a_null) + self.time[:T] \
            + self.kind[KIND_ACT]
        ctx = torch.cat([xs, xp[:, :, None], xa[:, :, None]], 2).flatten(1, 2)  # (B, T*(S+2), W)

        xn = self.x_in(torch.cat([x * am[:, None, None], am[:, None, None].expand_as(x)], -1))
        xn = xn + self.tau_in(time_embed(tau, c.width).to(xn.dtype)) + self.pos \
            + self.time[sidx][:, None] + self.kind[KIND_NOISY]                 # (B, n, H, W)
        seq = torch.cat([*pre, ctx, xn.flatten(1, 2)], 1)
        mask = self._mask(T, steps, dev)

        kv = kv_mask = None
        if c.use_tokens and "tokens" in b and b["tokens"].shape[-1] == c.tok_dim:
            tok = _noisy(b["tokens"][:, sidx], c.state_noise if self.training else 0.0)
            N = tok.shape[3]
            kv = self.tok_in(tok.to(x.dtype)) + self._tok_pos(N, b.get("grid_hw"))  # (B,n,C,N,W)
            kv = torch.cat([self.tok_null.expand(B, n, 1, -1).to(kv.dtype), kv.flatten(2, 3)], 2)
            kv = kv.flatten(0, 1)                                              # (B*n, 1+C*N, W)
            # tok_valid: per camera (B, C), or per token (B, C, N) for padded token caches
            tv = b["tok_valid"]
            tv = (tv[:, None, :, None] if tv.dim() == 2 else tv[:, None]).expand(B, n, c.n_cams, N)
            kv_mask = torch.cat([torch.ones(B, n, 1, dtype=torch.bool, device=dev),
                                 tv.flatten(2)], 2).flatten(0, 1)
        elif c.use_tokens:  # no tokens in this batch: the null token only
            kv = self.tok_null.expand(B * n, 1, -1).to(seq.dtype)
            kv_mask = torch.ones(B * n, 1, dtype=torch.bool, device=dev)

        L0 = seq.shape[1] - n * H
        for i, blk in enumerate(self.blocks):
            seq = blk(seq, mask)
            if kv is not None:
                q = seq[:, L0:].reshape(B * n, H, -1)
                q = self.cross[i](q, kv, kv_mask)
                seq = torch.cat([seq[:, :L0], q.view(B, n * H, -1)], 1)
        v = self.head(self.norm(seq[:, L0:])).view(B, n, H, -1)
        if not done:
            return v
        S, P = c.n_state, self.n_prefix
        idx = P + torch.arange(T, device=dev) * (S + 2) + S                  # proprio tokens
        return v, self.done_head(self.done_norm(seq[:, idx])).squeeze(-1).float()

    @property
    def has_done(self) -> bool:
        return self.cfg.done_weight > 0

    # ------------------------------------------------------------ training loss
    def loss(self, b: dict[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        c = self.cfg
        a = b["chunk_n"]                                                     # (B, T, H, A)
        B, T, H, _ = a.shape
        dev = a.device
        am = b["action_mask"].to(a.dtype)
        noise = torch.randn_like(a) * am[:, None, None]
        tau = (1 - torch.distributions.Beta(1.5, 1.0).sample((B, T)).to(dev)) * 0.999
        tau = tau[..., None].expand(B, T, H).clone()
        # committed prefix: the first d actions clean (tau 1), no loss there
        d = torch.randint(1, c.max_prefix + 1, (B, T), device=dev)
        d = torch.where(torch.rand(B, T, device=dev) < c.p_prefix, d, 0)
        pref = torch.arange(H, device=dev)[None, None] < d[..., None]          # (B, T, H)
        tau = torch.where(pref, torch.ones_like(tau), tau)
        x = (1 - tau[..., None]) * noise + tau[..., None] * a
        drop_goal = torch.rand(B, device=dev) < c.p_drop_goal
        drop_store = torch.rand(B, device=dev) < c.p_drop_store
        drop_gi = torch.rand(B, device=dev) < c.p_drop_goal_img
        if c.p_drop_actions > 0:
            keep = torch.rand(B, device=dev) >= c.p_drop_actions
            b = {**b, "action_valid": b["action_valid"] & keep[:, None]}
        if c.p_drop_speed > 0 and c.base_proprio_dims > 0:
            drop = torch.rand(B, device=dev) < c.p_drop_speed
            pm = b["proprio_mask"].clone()
            pm[:, -c.base_proprio_dims:] &= ~drop[:, None]
            b = {**b, "proprio_mask": pm}
        use_done = self.has_done and "done" in b
        drop_out = torch.rand(B, device=dev) < c.p_drop_outcome if c.outcome_token else None
        out = self(b, x, tau, drop_goal=drop_goal, drop_store=drop_store, drop_goal_img=drop_gi,
                   done=use_done, drop_outcome=drop_out)
        v = out[0] if use_done else out
        w = (b["chunk_valid"] & ~pref)[..., None].to(a.dtype) * am[:, None, None]
        err = (v.float() - (a - noise).float()) ** 2
        loss = (err * w).sum() / w.sum().clamp_min(1)
        logs = {"loss": loss.detach(), "prefix_frac": pref.float().mean()}
        if use_done:
            # labels only where the goal text is shown (no goal -> nothing to be done with)
            dv = b["done_valid"] & b["text_valid"].bool()[:, None] & ~drop_goal[:, None]
            y = b["done"].float()
            bce = F.binary_cross_entropy_with_logits(out[1], y, reduction="none")
            n = dv.sum().clamp_min(1)
            dl = (bce * dv).sum() / n
            loss = loss + c.done_weight * dl
            logs.update(done_loss=dl.detach(),
                        done_acc=(((out[1] > 0).float() == y) & dv).sum() / n,
                        done_pos=(y * dv).sum() / n)
            logs["loss"] = loss.detach()
            logs["flow_loss"] = ((err * w).sum() / w.sum().clamp_min(1)).detach()
        return loss, logs

    # ------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, b: dict[str, Any], t: int, n_steps: int = 10,
               return_done: bool = False) -> Any:
        """Chunk (B, H, A) (store-standardised) at clip step t by Euler integration of the flow;
        with return_done (needs the done head) also P(done) (B,) at t."""
        assert not return_done or self.has_done, "this policy has no done head"
        p_done = None
        c = self.cfg
        B, H, A = b["states"].shape[0], c.chunk, c.action_dim
        dev = b["states"].device
        am = b["action_mask"].float()
        x = torch.randn(B, 1, H, A, device=dev) * am[:, None, None]
        for k in range(n_steps):
            tau = torch.full((B, 1, H), k / n_steps, device=dev)
            if return_done and k == 0:
                v, dl = self(b, x, tau, steps=(t,), done=True)
                p_done = torch.sigmoid(dl[:, t])
            else:
                v = self(b, x, tau, steps=(t,))
            x = x + v.float() / n_steps
        if return_done:
            return x[:, 0] * am[:, None], p_done
        return x[:, 0] * am[:, None]
