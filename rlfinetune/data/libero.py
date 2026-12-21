#!/usr/bin/env python
"""Build episode stores from the LIBERO HDF5 demos (https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets).

One store per suite (libero_spatial, libero_object, libero_goal, libero_10, libero_90); one
episode per demo; the instruction is the task's language_instruction. LIBERO runs at 20 Hz:
actions keep every step, images are kept every 4th step (5 Hz).

  unified arm 0: p = obs/ee_pos, R = rv2m(obs/ee_ori) (axis-angle, world frame);
                 action[t] = [p[t+1]-p[t], rotvec(R[t] -> R[t+1]), gripper command of step t]
                 with the command mapped from LIBERO's -1 open / +1 close to 0 / 1.
  proprio:       [p, R[:, 0], R[:, 1], closure] with closure = 1 - finger gap / 0.08 m.
  cameras:       primary = agentview_rgb, wrist0 = eye_in_hand_rgb, both rotated 180 degrees
                 (LIBERO renders upside down), kept at 128 px, JPEG quality 95.

  python -m rlfinetune.data.libero --src <libero datasets dir> --out <root>/sim [--suites libero_10,libero_90]
"""

import argparse
import glob
import json
import os
import shutil
import zlib
from multiprocessing import Pool

import numpy as np
from PIL import Image

from rlfinetune.data.store import ACTION_DIM, ARM_ACTION, ARM_PROPRIO, PROPRIO_DIM, encode_jpeg
from rlfinetune.geometry import rotvec_between, rv2m

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]
SRC_FPS = 20.0
IMAGE_HZ = 5.0
FINGER_GAP_MAX = 0.08
ACTION_STRIDE = 1                       # LIBERO's 20 Hz is already the stored action rate
IMG_STRIDE = round(SRC_FPS / IMAGE_HZ)  # one image every 4 steps


def is_val_episode(ep_id: str, frac: float = 0.02) -> bool:
    return (zlib.crc32(ep_id.encode()) % 10000) < frac * 10000


def task_ids(ds: str, ep_instr: np.ndarray, instructions: list[str]) -> np.ndarray:
    return np.array([zlib.crc32(f"{ds}|{instructions[i]}".encode()) & 0x7FFFFFFF
                     for i in ep_instr], np.int64).astype(np.int32)


def arm_unified(p, R, grip_cmd, grip_state, actions, proprio) -> None:
    """Fill the unified action / proprio of one episode in place (arm 0)."""
    if len(p) > 1:
        actions[:-1, 0:3] = p[1:] - p[:-1]
        actions[:-1, 3:6] = rotvec_between(R[:-1], R[1:])
    actions[:, 6] = grip_cmd
    proprio[:, 0:3] = p
    proprio[:, 3:6] = R[:, :, 0]
    proprio[:, 6:9] = R[:, :, 1]
    proprio[:, 9] = grip_state


class ShardWriter:
    """Appends JPEG byte strings as consecutive image rows of one camera directory."""

    def __init__(self, out_dir: str, shard_bytes: int = 1 << 30):
        os.makedirs(out_dir, exist_ok=True)
        self.dir, self.cap = out_dir, shard_bytes
        self.shard: list[int] = []
        self.offset: list[int] = []
        self.length: list[int] = []
        self.k, self.off, self.f = 0, 0, None
        self.hw: tuple[int, int] | None = None

    def add(self, b: bytes) -> None:
        if self.f is None or self.off >= self.cap:
            if self.f is not None:
                self.f.close()
                self.k += 1
            self.f = open(os.path.join(self.dir, f"shard_{self.k:05d}.bin"), "wb")  # noqa: SIM115
            self.off = 0
        if self.hw is None:
            import io
            w, h = Image.open(io.BytesIO(b)).size
            self.hw = (h, w)
        self.f.write(b)
        self.shard.append(self.k)
        self.offset.append(self.off)
        self.length.append(len(b))
        self.off += len(b)

    def __len__(self) -> int:
        return len(self.length)

    def close(self) -> tuple[int, int]:
        if self.f is not None:
            self.f.close()
        np.savez(os.path.join(self.dir, "pack.npz"), shard=np.array(self.shard, np.int32),
                 offset=np.array(self.offset, np.int64), length=np.array(self.length, np.int32),
                 n_shards=self.k + 1 if self.f is not None else 0)
        return self.hw or (0, 0)


def read_task(job):
    """One task file -> [(ep_id, text, actions, proprio, valid, images)]."""
    import h5py
    path, quality = job
    out = []
    with h5py.File(path, "r") as f:
        d = f["data"]
        text = json.loads(d.attrs["problem_info"])["language_instruction"].strip()
        task = os.path.basename(path)[: -len("_demo.hdf5")]
        for demo in sorted(d.keys(), key=lambda s: int(s.split("_")[1])):
            g = d[demo]
            o = g["obs"]
            idx = np.arange(0, len(g["actions"]), ACTION_STRIDE)
            L = len(idx)
            p = o["ee_pos"][:][idx]
            R = rv2m(o["ee_ori"][:][idx])
            act = g["actions"][:][idx]
            fingers = o["gripper_states"][:][idx]
            closure = np.clip(1 - (fingers[:, 0] - fingers[:, 1]) / FINGER_GAP_MAX, 0, 1)
            actions = np.zeros((L, ACTION_DIM), np.float32)
            proprio = np.zeros((L, PROPRIO_DIM), np.float32)
            arm_unified(p, R, (np.clip(act[:, 6], -1, 1) + 1) / 2, closure, actions, proprio)
            valid = np.ones(L, bool)
            valid[-1] = False
            im = idx[::IMG_STRIDE]
            images = {
                "primary": [encode_jpeg(np.ascontiguousarray(x[::-1, ::-1]), 0, quality)
                            for x in o["agentview_rgb"][:][im]],
                "wrist0": [encode_jpeg(np.ascontiguousarray(x[::-1, ::-1]), 0, quality)
                           for x in o["eye_in_hand_rgb"][:][im]],
            }
            out.append((f"{task}/{demo}", text, actions, proprio, valid, images))
    return out


def build(suite: str, args) -> None:
    out = os.path.join(args.out, suite)
    if os.path.exists(os.path.join(out, "episodes.npz")):
        print(f"[{suite}] done already")
        return
    files = sorted(glob.glob(os.path.join(args.src, suite, "*_demo.hdf5")))
    assert files, f"no demos in {os.path.join(args.src, suite)}"
    tmp = out + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cams = ["primary", "wrist0"]
    writers = [ShardWriter(os.path.join(tmp, f"cam_{c}")) for c in cams]
    ids, texts, lens, starts = [], [], [], []
    cols: dict[str, list] = {"actions": [], "proprio": [], "action_valid": []}
    with Pool(min(args.workers, len(files))) as pool:
        for eps in pool.imap(read_task, [(f, args.quality) for f in files]):
            for ep_id, text, actions, proprio, valid, images in eps:
                starts.append([len(w) for w in writers])
                for c, w in zip(cams, writers):
                    for b in images[c]:
                        w.add(b)
                ids.append(ep_id)
                texts.append(text)
                lens.append(len(actions))
                cols["actions"].append(actions)
                cols["proprio"].append(proprio)
                cols["action_valid"].append(valid)
    hw = np.array([w.close() for w in writers], np.int64)
    instr = sorted(set(texts))
    lut = {t: i for i, t in enumerate(instr)}
    ep_instr = np.array([lut[t] for t in texts], np.int32)
    ep_len = np.array(lens, np.int64)
    am = np.zeros(ACTION_DIM, bool)
    pm = np.zeros(PROPRIO_DIM, bool)
    am[:ARM_ACTION] = True
    pm[:ARM_PROPRIO] = True
    np.savez(os.path.join(tmp, "episodes.npz"),
             ep_ids=np.array(ids), ep_start=np.concatenate([[0], np.cumsum(ep_len)[:-1]]),
             ep_len=ep_len, ep_instr=ep_instr, task_id=task_ids(suite, ep_instr, instr),
             is_val=np.array([is_val_episode(e) for e in ids]),
             actions=np.concatenate(cols["actions"]), proprio=np.concatenate(cols["proprio"]),
             action_valid=np.concatenate(cols["action_valid"]), action_mask=am, proprio_mask=pm,
             fps=np.float32(SRC_FPS), cameras=np.array(cams),
             cam_stride=np.array([IMG_STRIDE] * 2), cam_start=np.array(starts, np.int64),
             cam_hw=hw, embodiment=np.array("franka_libero"), format=np.array("foresight_v2"))
    with open(os.path.join(tmp, "instructions.json"), "w") as f:
        json.dump(instr, f)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    print(f"[{suite}] {len(ids)} episodes, {int(ep_len.sum())} steps at {SRC_FPS:g} Hz", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory holding <suite>/<task>_demo.hdf5")
    ap.add_argument("--out", required=True, help="store root group, e.g. <root>/sim")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality (images are 128 px)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    for s in args.suites.split(","):
        build(s, args)


if __name__ == "__main__":
    main()
