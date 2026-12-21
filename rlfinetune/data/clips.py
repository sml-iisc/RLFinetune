"""Training clips from episode stores.

A clip is T clip steps of one episode spaced `stride` action steps apart (~dt seconds), plus the
episode's last frame (the goal image). For every clip step it returns the images of the requested
cameras, the action summed over the step, the action chunk that follows (`chunk` steps at
`chunk_hz`) and the proprio. Workers read JPEG bytes with one pread per image and decode on the
CPU. Whole collated batches are yielded (use DataLoader(batch_size=None)).
"""

import math
import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset, default_collate, get_worker_info

from rlfinetune.data.store import EpisodeStore, TextCache, aspect_size, decode


class ClipDataset(IterableDataset):
    """Endless clips from several stores, sampled in proportion to `weights` (default: steps).

    Every frame of a clip shares one crop per camera (random with random_crop, centred with
    probability center_prob). Options:
      p_segment     probability that the goal text is the subgoal covering the clip's last real
                    step (when the episode has labels), else the episode instruction
      done_margin   > 0 (seconds): done labels for the done head: 1 within done_margin of the end
                    of what the goal text describes (the episode's last step, or the subgoal's end)
      p_done_end    probability that the clip is placed at the very end of the episode
      p_done_after  probability that the goal is a subgoal that ended within the last second
      base_proprio  append two proprio dims (previous base velocity); zeros on LIBERO
      label_dir     directory of <group>__<store>.jsonl subgoal labels
    Standardisation (per store, statistics from random samples at setup): chunk_n (T, H, A),
    proprio_n (T, P), actions_n (T, A); the statistics are exposed as chunk_norm / proprio_norm / norm.
    """

    def __init__(self, store_paths: list[str], *, T: int = 16, dt: float = 0.2, res: int = 160,
                 split: str = "train", weights: list[float] | None = None, seed: int = 0,
                 random_crop: bool = True, cameras: tuple[str, ...] = ("primary",),
                 chunk: int = 8, chunk_hz: float = 15.0, center_prob: float = 0.5,
                 text_cache: str | None = None, min_T: int | None = None,
                 batch: int = 64, zoom: float = 0.15, p_segment: float = 0.0,
                 base_proprio: bool = False, done_margin: float = 0.0, p_done_end: float = 0.0,
                 p_done_after: float = 0.0, done_after_s: float = 1.0,
                 label_dir: str | None = None):
        self.paths, self.T, self.dt = store_paths, T, dt
        self.p_segment, self.base_proprio = p_segment, base_proprio
        self.done_margin, self.p_done_end = done_margin, p_done_end
        self.p_done_after, self.done_after_s = p_done_after, done_after_s
        self.label_dir, self.batch, self.zoom = label_dir, batch, zoom
        # episodes need min_T clip steps; shorter than T, the clip is padded with the last step
        self.min_T = T if min_T is None else min(min_T, T)
        self.res, self.split, self.seed = res, split, seed
        self.random_crop, self.cam_names, self.chunk = random_crop, cameras, chunk
        self.chunk_hz, self.center_prob = chunk_hz, center_prob
        self.text_cache = text_cache
        self._hold_dims = np.array([6, 13, 14, 15])  # absolute dims held when resampling chunks
        self._weights = weights
        self._setup()

    def _setup(self) -> None:
        self.stores = [EpisodeStore.shared(p) for p in self.paths]
        self.texts = TextCache(self.text_cache) if self.text_cache else None
        if self.label_dir:
            for s in self.stores:
                group = os.path.basename(os.path.dirname(s.path.rstrip("/")))
                f = os.path.join(self.label_dir, f"{group}__{s.name}.jsonl")
                if os.path.exists(f):
                    s.add_label_segments(f)
        self.text_rows = [np.array([self.texts.lookup(t) for t in s.instructions], np.int64)
                          if self.texts else None for s in self.stores]
        self.eps, self.strides, self.align, self.cam_idx, self.norm = [], [], [], [], []
        for s in self.stores:
            idx = [s.cameras.index(c) if c in s.cameras else -1 for c in self.cam_names]
            align = math.lcm(*[int(s.cam_stride[c]) for c in idx if c >= 0] or [1])
            stride = max(align, round(s.fps * self.dt / align) * align)
            ep = s.episodes(self.split)
            ep = ep[s.ep_len[ep] >= (self.min_T - 1) * stride + 1]
            self.eps.append(ep)
            self.norm.append(self._action_stats(s, ep, stride))
            self.strides.append(stride)
            self.align.append(align)
            self.cam_idx.append(idx)
        w = np.array(self._weights if self._weights is not None else
                     [s.ep_len[e].sum() for s, e in zip(self.stores, self.eps)], np.float64)
        w[[len(e) == 0 for e in self.eps]] = 0
        self.p = w / w.sum()
        self.sizes = [self._size(s, idx) for s, idx in zip(self.stores, self.cam_idx)]
        assert len({self.sizes[i] for i in range(len(self.stores)) if self.p[i] > 0}) == 1, \
            "stores with different frame sizes cannot share a batch"
        self.chunk_norm = [self._chunk_stats(s, e) for s, e in zip(self.stores, self.eps)]
        self.proprio_norm = [self._proprio_stats(s, e) for s, e in zip(self.stores, self.eps)]

    def _size(self, s: EpisodeStore, idx: list[int]) -> tuple[int, int]:
        c = next((c for c in idx if c >= 0), -1)
        return aspect_size(*s.image_hw(c), self.res) if c >= 0 else (self.res, self.res)

    # ------------------------------------------------------------ statistics
    def _chunk_stats(self, s: EpisodeStore, ep: np.ndarray,
                     n: int = 256) -> tuple[np.ndarray, np.ndarray]:
        """Mean / std per dim of the action-chunk steps, from n random chunks; grippers (absolute)
        and unused dims keep mean 0, std 1."""
        A = s.actions.shape[1]
        mean, std = np.zeros(A, np.float32), np.ones(A, np.float32)
        if not len(ep):
            return mean, std
        rng = np.random.default_rng(1)
        e = rng.choice(ep, n)
        r = s.ep_start[e] + (rng.random(n) * s.ep_len[e]).astype(np.int64)
        ch, ok = zip(*[self._chunk(s, int(r_), int(s.ep_start[e_] + s.ep_len[e_]))
                       for r_, e_ in zip(r, e)])
        a = np.concatenate(ch)[np.concatenate(ok)]
        if len(a) < 16:
            return mean, std
        dims = s.action_mask.copy()
        dims[[6, 13]] = False
        mean[dims] = a[:, dims].mean(0)
        std[dims] = np.maximum(a[:, dims].std(0), 1e-4)
        return mean, std

    BASE = [14, 15]  # action dims of the planar base velocity

    def _proprio_mask(self, s: EpisodeStore) -> np.ndarray:
        if not self.base_proprio:
            return s.proprio_mask
        return np.concatenate([s.proprio_mask, s.action_mask[self.BASE]])

    def _proprio(self, s: EpisodeStore, rows: np.ndarray, start: np.ndarray | int) -> np.ndarray:
        x = s.proprio[rows]
        if not self.base_proprio:
            return x
        prev = np.maximum(rows - 1, 0)
        ok = (rows - 1 >= start) & s.action_valid[prev]
        v = s.actions[prev][:, self.BASE] * ok[:, None] * s.action_mask[self.BASE]
        return np.concatenate([x, v.astype(x.dtype)], 1)

    def _proprio_stats(self, s: EpisodeStore, ep: np.ndarray,
                       n: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        m = self._proprio_mask(s)
        mean, std = np.zeros(len(m), np.float32), np.ones(len(m), np.float32)
        if not len(ep) or not m.any():
            return mean, std
        rng = np.random.default_rng(2)
        e = rng.choice(ep, n)
        x = self._proprio(s, s.ep_start[e] + (rng.random(n) * s.ep_len[e]).astype(np.int64),
                          s.ep_start[e])
        mean[m] = x[:, m].mean(0)
        std[m] = np.maximum(x[:, m].std(0), 1e-3)
        return mean, std

    def _action_stats(self, s: EpisodeStore, ep: np.ndarray, stride: int,
                      n: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        """Mean / std per dim of the clip-step actions (summed over `stride` steps)."""
        A = s.actions.shape[1]
        mean, std = np.zeros(A, np.float32), np.ones(A, np.float32)
        rng = np.random.default_rng(0)
        ok = ep[s.ep_len[ep] > stride]
        if not len(ok):
            return mean, std
        e = rng.choice(ok, n)
        r = s.ep_start[e] + (rng.random(n) * (s.ep_len[e] - stride)).astype(np.int64)
        win = r[:, None] + np.arange(stride)
        good = s.action_valid[win].all(1)
        if good.sum() < 16:
            return mean, std
        a = s.actions[win[good]].sum(1)
        dims = s.action_mask.copy()
        dims[[6, 13]] = False
        mean[dims] = a[:, dims].mean(0)
        std[dims] = np.maximum(a[:, dims].std(0), 1e-4)
        return mean, std

    # ------------------------------------------------------------ one clip
    def sample(self, rng: np.random.Generator, i: int | None = None) -> dict:
        """One clip from store i (default: a random store by the sampling weights)."""
        if i is None:
            i = int(rng.choice(len(self.stores), p=self.p))
        s, stride, align = self.stores[i], self.strides[i], self.align[i]
        e = int(rng.choice(self.eps[i]))
        L = int(s.ep_len[e])
        span = (self.T - 1) * stride
        if self.p_done_end > 0 and rng.random() < self.p_done_end:
            t0 = align * (max(0, L - 1 - span) // align)  # the clip ends at the episode's end
        else:
            t0 = align * int(rng.integers(0, max(0, L - 1 - span) // align + 1))
        last = (L - 1) // align * align  # the last step that has images
        ts = t0 + stride * np.arange(self.T)
        real = ts <= last  # False: padding past the end of a short episode
        ts = np.minimum(ts, t0 + stride * (int(real.sum()) - 1))
        steps = np.concatenate([ts, [last]])  # clip steps + the goal frame
        C = len(self.cam_names)
        H, W = self.sizes[i]
        frames = np.zeros((len(steps), C, H, W, 3), np.uint8)
        cam_valid = np.zeros(C, bool)
        for j, c in enumerate(self.cam_idx[i]):
            if c < 0 or s.cam_start[e, c] < 0:
                continue
            cam_valid[j] = True
            frac, zoom = (0.5, 0.5), 1.0
            if self.random_crop and rng.random() >= self.center_prob:
                frac = (float(rng.random()), float(rng.random()))
                zoom = 1.0 + self.zoom * float(rng.random())  # the bucket fits: zoom for the crop
            cam = s.camera(c)
            for n, t in enumerate(steps):
                frames[n, j] = decode(cam.read(s.image_row(e, c, int(t))), self.res, None, frac,
                                      (H, W), zoom)
        extra = self._text(i, s, e, int(ts[real][-1]) if real.any() else int(ts[0]), rng)
        end = extra.pop("_end", -1)
        if self.done_margin > 0 and "goal_text" in extra:
            m = round(self.done_margin * s.fps)
            extra["done"] = torch.from_numpy(((ts >= end - m) & (end >= 0)).astype(np.float32))
            extra["done_valid"] = torch.from_numpy(real & (end >= 0))
        out = {
            "frames": torch.from_numpy(frames),                       # (T + 1, C, H, W, 3)
            "cam_valid": torch.from_numpy(cam_valid),                 # (C,)
            "t": torch.from_numpy(steps - t0),
            "outcome": torch.tensor((1 if s.ep_success[e] else 2) if s.outcome_known else 0),
            **self._actions(i, s, e, ts, real),
            **extra,
        }
        cm, cs = self.chunk_norm[i]
        out["chunk_n"] = torch.from_numpy(np.clip((out["action_chunk"].numpy() - cm) / cs, -5, 5))
        pm, ps = self.proprio_norm[i]
        out["proprio_n"] = torch.from_numpy(
            np.clip((out["proprio"].numpy() - pm) / ps, -5, 5).astype(np.float32))
        return out

    def _text(self, i: int, s: EpisodeStore, e: int, t: int,
              rng: np.random.Generator) -> dict[str, Any]:
        """The goal text's cached embedding: a subgoal covering step t with probability p_segment
        (when the episode has labels), else the episode instruction."""
        if self.texts is None:
            return {}
        rows = self.text_rows[i]
        r = int(rows[s.ep_instr[e]])
        end = int(s.ep_len[e]) - 1 if s.ep_success[e] else -1   # where the text's task is finished
        if len(s.seg_ep):
            u = rng.random()
            k = -1
            if u < self.p_done_after:
                k = s.segment_k_ended(e, t, round(self.done_after_s * s.fps))
            elif u < self.p_done_after + self.p_segment:
                k = s.segment_k(e, t)
            if k >= 0 and rows[s.seg_instr[k]] >= 0:
                r, end = int(rows[s.seg_instr[k]]), int(s.seg_end[k])
        emb = np.asarray(self.texts.emb[r]) if r >= 0 else np.zeros(self.texts.dim, np.float16)
        return {"goal_text": torch.from_numpy(emb.copy()), "text_valid": r >= 0, "text_row": r,
                "_end": end if r >= 0 else -1}

    def _actions(self, i: int, s: EpisodeStore, e: int, ts: np.ndarray,
                 real: np.ndarray) -> dict[str, Any]:
        stride = self.strides[i]
        L, start = int(s.ep_len[e]), int(s.ep_start[e])
        a_rows = start + ts
        end = start + L  # one past the episode's last step row
        acts = np.stack([s.actions[r:min(r + stride, end)].sum(0) for r in a_rows])
        for o in (6, 13):  # gripper dims: the last value
            if s.action_mask[o]:
                acts[:, o] = s.actions[np.minimum(a_rows + stride - 1, end - 1), o]
        valid = np.array([r + stride <= end - 1 and bool(s.action_valid[r:r + stride].all())
                          for r in a_rows]) & real
        chunk, chunk_valid = zip(*[self._chunk(s, int(r), end) for r in a_rows])
        chunk, chunk_valid = np.stack(chunk), np.stack(chunk_valid) & real[:, None]
        acts[~real] = 0
        return {
            "actions": torch.from_numpy(acts.astype(np.float32)),
            "actions_n": torch.from_numpy(np.clip((acts - self.norm[i][0]) / self.norm[i][1],
                                                  -5, 5).astype(np.float32)),
            "action_valid": torch.from_numpy(valid),
            "clip_valid": torch.from_numpy(real),
            "action_chunk": torch.from_numpy(chunk.astype(np.float32)),  # (T, H, A) at chunk_hz
            "chunk_valid": torch.from_numpy(chunk_valid),
            "proprio": torch.from_numpy(self._proprio(s, a_rows, start)),
            "action_mask": torch.from_numpy(s.action_mask),
            "proprio_mask": torch.from_numpy(self._proprio_mask(s)),
            "fps": torch.tensor(s.fps, dtype=torch.float32),
            "stride": stride,
            "store": i,
            "episode": e,
            "instr": int(s.ep_instr[e]),
            "task_id": int(s.task_id[e]),
        }

    def _chunk(self, s: EpisodeStore, r: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Actions of the `chunk` steps of 1/chunk_hz s starting at step row r -> (H, A), (H,).

        Motion dims (translation, rotation vector) are deltas: their running sum over the stored
        steps is interpolated linearly in time and differenced at the chunk times. Gripper
        (absolute) dims hold the value of the stored step the chunk step starts in. A chunk step
        is valid when every stored step it overlaps is."""
        H, ratio = self.chunk, s.fps / self.chunk_hz
        u = np.arange(H + 1) * ratio                     # chunk times in stored steps
        n = int(np.ceil(u[-1] - 1e-9)) + 1
        rows = r + np.arange(n)
        inside = rows < end
        rows_c = np.minimum(rows, end - 1)
        a = s.actions[rows_c] * inside[:, None]
        ok = inside & s.action_valid[rows_c]
        cum = np.concatenate([np.zeros((1, a.shape[1]), a.dtype), np.cumsum(a, 0)])
        i = np.minimum(np.floor(u + 1e-9).astype(np.int64), n - 1)
        f = (u - i)[:, None]
        at_u = cum[i] * (1 - f) + cum[np.minimum(i + 1, n)] * f
        out = np.diff(at_u, axis=0)
        hold = self._hold_dims
        out[:, hold] = a[i[:-1]][:, hold]
        hi = np.maximum(i[:-1], np.ceil(u[1:] - 1e-9).astype(np.int64) - 1)
        okc = np.concatenate([[0], np.cumsum(~ok)])
        valid = (hi < n) & (okc[np.minimum(hi + 1, n)] - okc[i[:-1]] == 0)
        return out, valid

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        rank = int(os.environ.get("RANK", "0"))
        rng = np.random.default_rng([self.seed, rank, wid])
        while True:
            yield default_collate([self.sample(rng) for _ in range(self.batch)])
