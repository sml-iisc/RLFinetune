"""Episode stores: the on-disk format the policy trains on, and the text-embedding cache.

<root>/<group>/<name>/                      (e.g. <root>/sim/libero_90)
    episodes.npz        episode table: per-step actions / proprio, episode offsets, instruction ids,
                        camera layout, outcome flags (see data/libero.py, which writes it)
    instructions.json   instruction strings (ep_instr indexes into it)
    cam_<name>/shard_*.bin + pack.npz   JPEG bytes of each camera, image row -> (shard, offset, length)
<root>/siglip_cache/text_cache.npz          SigLIP-2 text embeddings of every instruction / subgoal text
"""

import glob
import io
import json
import math
import os
import struct
import zipfile

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- unified action / proprio layout
ARM_ACTION, ARM_PROPRIO = 7, 10        # per arm: [dx dy dz rx ry rz gripper] / [p, R[:,0], R[:,1], closure]
ACTION_DIM = 2 * ARM_ACTION + 2        # two arms + a planar base velocity (unused on LIBERO)
PROPRIO_DIM = 2 * ARM_PROPRIO


class Camera:
    """One camera's packed JPEG images (pack.npz + shard_*.bin in `path`)."""

    def __init__(self, path: str):
        self.path = path
        p = np.load(os.path.join(path, "pack.npz"))
        self.shard, self.offset, self.length = p["shard"], p["offset"], p["length"]
        self._fds: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.length)

    def read(self, row: int) -> bytes:
        k = int(self.shard[row])
        fd = self._fds.get(k)
        if fd is None:
            fd = self._fds[k] = os.open(os.path.join(self.path, f"shard_{k:05d}.bin"), os.O_RDONLY)
        return os.pread(fd, int(self.length[row]), int(self.offset[row]))


_LOADED: dict[str, "EpisodeStore"] = {}


class EpisodeStore:
    @classmethod
    def shared(cls, path: str) -> "EpisodeStore":
        """One read-only copy per process (train and val datasets share the episode tables)."""
        s = _LOADED.get(path)
        if s is None:
            s = _LOADED[path] = cls(path)
        return s

    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path.rstrip("/"))
        e = np.load(os.path.join(path, "episodes.npz"))
        self.ep_start, self.ep_len = e["ep_start"], e["ep_len"]
        self.actions, self.action_valid = e["actions"], e["action_valid"]
        self.proprio = e["proprio"]
        self.action_mask, self.proprio_mask = e["action_mask"], e["proprio_mask"]
        self.ep_instr, self.task_id, self.is_val = e["ep_instr"], e["task_id"], e["is_val"]
        self.fps = float(e["fps"])
        self.outcome_known = "ep_success" in e.files
        self.ep_success = (e["ep_success"].astype(bool) if self.outcome_known
                           else np.ones(len(self.ep_len), bool))
        self.cameras = [str(c) for c in e["cameras"]]
        self.cam_stride = e["cam_stride"].astype(np.int64)
        self.cam_start = e["cam_start"]
        self.cam_dirs = [os.path.join(path, f"cam_{c}") for c in self.cameras]
        self._cam_hw = e["cam_hw"].astype(np.int64)
        self._cams: dict[int, Camera] = {}
        with open(os.path.join(path, "instructions.json")) as f:
            self.instructions = json.load(f)
        # language segments (sub-task texts inside episodes), grouped by episode
        self.seg_ep = self.seg_start = self.seg_end = self.seg_instr = np.zeros(0, np.int64)
        self.label_file: str | None = None

    def add_label_segments(self, jsonl: str) -> int:
        """Subgoal labels (one JSON per episode: subgoals with t_start / t_end in episode steps
        and a text) as language segments. Texts are appended to self.instructions."""
        if self.label_file is not None:
            return 0
        self.label_file = jsonl
        idx = {t: i for i, t in enumerate(self.instructions)}
        ep, st, en, ins = [], [], [], []
        with open(jsonl) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sg = r.get("subgoals") or []
                e = int(r.get("episode", -1))
                if r.get("ok") is False or len(sg) < 2 or not 0 <= e < len(self.ep_len):
                    continue  # one subgoal = the whole episode: nothing to add
                L = int(self.ep_len[e])
                for g in sg:
                    text = str(g.get("text") or "").strip()
                    a, b = int(g.get("t_start", 0)), min(int(g.get("t_end", L - 1)), L - 1)
                    if not text or b <= a:
                        continue
                    if text not in idx:
                        idx[text] = len(self.instructions)
                        self.instructions.append(text)
                    ep.append(e)
                    st.append(a)
                    en.append(b)
                    ins.append(idx[text])
        if ep:
            o = np.argsort(np.array(ep), kind="stable")
            self.seg_ep, self.seg_start = np.array(ep)[o], np.array(st)[o]
            self.seg_end, self.seg_instr = np.array(en)[o], np.array(ins)[o]
        return len(ep)

    def segment_k(self, e: int, t: int) -> int:
        """Row (into seg_*) of the shortest language segment of episode e covering step t, -1."""
        lo, hi = np.searchsorted(self.seg_ep, [e, e + 1])
        if lo == hi:
            return -1
        st, en = self.seg_start[lo:hi], self.seg_end[lo:hi]
        hit = np.flatnonzero((st <= t) & (t <= en))
        if not len(hit):
            return -1
        return int(lo + hit[np.argmin((en - st)[hit])])

    def segment_k_ended(self, e: int, t: int, window: int) -> int:
        """Row of the segment of episode e that ended most recently in [t - window, t), -1."""
        lo, hi = np.searchsorted(self.seg_ep, [e, e + 1])
        if lo == hi:
            return -1
        en = self.seg_end[lo:hi]
        hit = np.flatnonzero((en < t) & (en >= t - window))
        if not len(hit):
            return -1
        return int(lo + hit[np.argmax(en[hit])])

    def episodes(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.is_val if split == "val" else ~self.is_val)

    def camera(self, c: int) -> Camera:
        cam = self._cams.get(c)
        if cam is None:
            cam = self._cams[c] = Camera(self.cam_dirs[c])
        return cam

    def image_hw(self, c: int) -> tuple[int, int]:
        return int(self._cam_hw[c][0]), int(self._cam_hw[c][1])

    def image_row(self, e: int, c: int, t: int) -> int:
        """Image row of step t of episode e in camera c (t must be a multiple of its stride)."""
        k = int(self.cam_stride[c])
        assert t % k == 0 and self.cam_start[e, c] >= 0, (self.name, e, c, t)
        return int(self.cam_start[e, c]) + t // k


# ---------------------------------------------------------------- images
# Aspect buckets (width / height): an image goes to the bucket nearest its own aspect at about
# (res / patch)^2 patches. LIBERO frames are square, so every frame is res x res.
ASPECTS = (1.0, 4 / 3, 16 / 9, 2.0)


def aspect_size(h: int, w: int, res: int, patch: int = 16) -> tuple[int, int]:
    a = max(h, w) / min(h, w)
    k = int(np.argmin([abs(math.log(a / b)) for b in ASPECTS]))
    n = (res / patch) ** 2
    gh = max(1, round(math.sqrt(n / ASPECTS[k])))
    gw = max(1, round(gh * ASPECTS[k]))
    H, W = gh * patch, gw * patch
    return (H, W) if w >= h else (W, H)


def decode(b: bytes, res: int, rng: np.random.Generator | None,
           frac: tuple[float, float] | None = None, size: tuple[int, int] | None = None,
           scale: float = 1.0) -> np.ndarray:
    """JPEG bytes -> (H, W, 3) uint8 with (H, W) = size (default res x res): resized, aspect kept,
    to just cover H x W (times `scale` >= 1, a zoom for random crops), then cropped. The crop is
    centred, random (rng), or at `frac` (x, y in [0, 1] of the free range)."""
    H, W = size or (res, res)
    im = Image.open(io.BytesIO(b))
    im.draft("RGB", (W, H))
    im = im.convert("RGB")
    w, h = im.size
    s = max(H / h, W / w) * scale
    if abs(s - 1.0) > 1e-9:
        im = im.resize((max(W, round(w * s)), max(H, round(h * s))), Image.Resampling.BILINEAR)
    w, h = im.size
    if frac is not None:
        x, y = round(frac[0] * (w - W)), round(frac[1] * (h - H))
    else:
        x = int(rng.integers(0, w - W + 1)) if rng is not None else (w - W) // 2
        y = int(rng.integers(0, h - H + 1)) if rng is not None else (h - H) // 2
    return np.asarray(im.crop((x, y, x + W, y + H)))


def encode_jpeg(rgb: np.ndarray, short_side: int = 256, quality: int = 90) -> bytes:
    """(H, W, 3) uint8 -> JPEG bytes (shorter side reduced to short_side if > 0, never enlarged)."""
    im = Image.fromarray(rgb)
    w, h = im.size
    s = short_side / min(w, h)
    if short_side > 0 and s < 1.0:
        im = im.resize((round(w * s), round(h * s)), Image.Resampling.BILINEAR, reducing_gap=2.0)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# ---------------------------------------------------------------- text cache
def npz_memmap(path: str, name: str) -> np.memmap:
    """Memory-map array `name` of an uncompressed .npz (no pickle, read-only)."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name + ".npy")
    assert info.compress_type == zipfile.ZIP_STORED, f"{path}:{name} is compressed"
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)
        assert local[:4] == b"PK\x03\x04", path
        n_name, n_extra = struct.unpack("<HH", local[26:30])
        f.seek(info.header_offset + 30 + n_name + n_extra)
        version = np.lib.format.read_magic(f)
        read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read(f)
        assert not fortran and not dtype.hasobject, (path, name)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)


class TextCache:
    """Frozen SigLIP-2 text embeddings of every instruction / subgoal text (the goal space)."""

    def __init__(self, path: str):
        utf8 = np.asarray(npz_memmap(path, "text_utf8")).tobytes()
        off = np.asarray(npz_memmap(path, "text_off"))
        self.row = {utf8[off[i]:off[i + 1]].decode(): i for i in range(len(off) - 1)}
        self.emb = npz_memmap(path, "emb")  # (N, 1152) fp16
        self.dim = int(self.emb.shape[1])

    def lookup(self, text: str) -> int:
        return self.row.get(text.strip(), -1)


def find_stores(root: str, globs: str) -> list[str]:
    out: list[str] = []
    for g in globs.split(","):
        out += [p for p in sorted(glob.glob(os.path.join(root, g)))
                if os.path.exists(os.path.join(p, "episodes.npz"))]
    return sorted(set(out))
