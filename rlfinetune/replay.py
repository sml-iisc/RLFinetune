"""The replay set: successful old-task episodes of the reference (base) policy.

Episodes are the .npz files written by rlfinetune.collect. A *decision* is a clip step at which the
policy sampled a chunk; its input is the window of up to T clip steps ending there (exactly what the
agent saw), so the logged chunk can be used as a flow-matching target without the simulator. Only
episodes that succeeded are kept (success-filtered self-replay).
"""

import glob
import os
import re

import numpy as np
import torch


class ReplayBuffer:
    KEYS = ("S", "TOK", "P", "ACT", "GOAL", "CAM", "CHT", "CH", "success", "task")

    def __init__(self, dirs: str, T: int, store_id: int, action_mask: np.ndarray,
                 proprio_mask: np.ndarray, action_mean: np.ndarray, action_std: np.ndarray,
                 dev: torch.device, success_only: bool = True):
        self.T, self.dev, self.sid = T, dev, store_id
        files = sorted(f for d in dirs.split(",") for f in glob.glob(os.path.join(d, "**", "t*_e*.npz"), recursive=True))
        self.eps = []
        for f in files:
            z = np.load(f)
            self.eps.append({k: z[k] for k in self.KEYS})
        self.n_total = len(self.eps)
        if success_only:
            self.eps = [e for e in self.eps if float(e["success"]) > 0.5]
        assert self.eps, f"no (successful) episodes in {dirs}"
        # decisions: the clip steps where the policy sampled; window [max(0, t-T+1) .. t], unpadded
        self.idx = [(i, t) for i, e in enumerate(self.eps) for t in e["CHT"].tolist()]
        self.by_m: dict[int, list[tuple[int, int]]] = {}
        for i, t in self.idx:
            self.by_m.setdefault(min(t + 1, T), []).append((i, t))
        self.amask = torch.as_tensor(action_mask).to(dev)
        self.pmask = torch.as_tensor(proprio_mask).to(dev)
        self.am_, self.as_ = action_mean, action_std

    def __len__(self) -> int:
        return len(self.idx)

    def n_tasks(self) -> int:
        return len({int(e["task"]) for e in self.eps})

    def sample_train(self, n: int, chunk_mean: np.ndarray, chunk_std: np.ndarray) -> dict:
        """n decisions with the same window length as a TRAINING batch: chunk_n = the logged chunk,
        standardised like the store's chunks, at the last clip step only. The window length is drawn
        with probability proportional to its share of the decisions, so batch means are unbiased."""
        ms = list(self.by_m)
        w = np.array([len(self.by_m[m]) for m in ms], float)
        m = ms[int(np.random.choice(len(ms), p=w / w.sum()))]
        items = [self.by_m[m][j] for j in np.random.randint(len(self.by_m[m]), size=n)]
        b = self._batch(items, m)
        am = self.amask.cpu().numpy().astype(np.float32)
        ch = np.stack([np.clip((self.eps[i]["CH"][list(self.eps[i]["CHT"]).index(t)] - chunk_mean)
                               / chunk_std, -10, 10) * am for i, t in items]).astype(np.float32)
        b["chunk_n"] = torch.zeros(n, m, *ch.shape[1:], device=self.dev)
        b["chunk_n"][:, -1] = torch.as_tensor(ch, device=self.dev)
        b["chunk_valid"] = torch.zeros(n, m, ch.shape[1], dtype=torch.bool, device=self.dev)
        b["chunk_valid"][:, -1] = True
        return b

    def _batch(self, items: list[tuple[int, int]], m: int) -> dict:
        dev, n = self.dev, len(items)
        S, TK, P, A, AV, G = [], [], [], [], [], []
        for i, t in items:
            e = self.eps[i]
            w = slice(t - m + 1, t + 1)
            S.append(e["S"][w])
            TK.append(e["TOK"][w])
            P.append(e["P"][w])
            G.append(e["GOAL"])
            a = np.zeros((m, len(self.am_)), np.float32)
            a[:-1] = np.clip((e["ACT"][w][:-1] - self.am_) / self.as_, -5, 5)
            A.append(a)
            av = np.ones(m, bool)
            av[-1] = False
            AV.append(av)

        def f(x, dt=torch.float32):
            return torch.as_tensor(np.stack(x)).to(dev, dt)
        cam = torch.as_tensor(self.eps[0]["CAM"]).to(dev)[None].expand(n, -1).contiguous()
        return {"states": f(S), "tokens": f(TK), "tok_valid": cam, "cam_valid": cam,
                "actions_n": f(A), "action_valid": f(AV, torch.bool),
                "action_mask": self.amask[None].expand(n, -1).contiguous(), "proprio_n": f(P),
                "proprio_mask": self.pmask[None].expand(n, -1).contiguous(), "goal_text": f(G),
                "text_valid": torch.ones(n, dtype=torch.bool, device=dev),
                "store_id": torch.full((n,), self.sid, device=dev),
                "outcome": torch.full((n,), 1, device=dev),   # condition on success
                "grid_hw": (0, 0)}


def newest_episodes(pool_dir: str, n: int) -> list[str]:
    """The n most recently written episode files of the rollout pool (finished ones only)."""
    fs = [f for f in glob.glob(os.path.join(pool_dir, "s*_t*_k*", "t*_e*.npz")) if "tmp" not in f]
    return sorted(fs, key=os.path.getmtime)[-n:]


def window_outcomes(files: list[str], step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(task ids, success flags, ages in optimiser steps of the policy snapshot used) of the episodes."""
    tasks, succ = [], []
    for f in files:
        z = np.load(f)
        tasks.append(int(z["task"]))
        succ.append(float(z["success"]))
    ages = [step - int(re.search(r"/s(\d+)_t", f).group(1)) for f in files]
    return np.array(tasks), np.array(succ), np.array(ages)


def reference_success(dirs: str) -> dict[int, float]:
    """Per-task success rate of the reference policy over a collected set (all episodes, not only successes)."""
    per: dict[int, list[float]] = {}
    for d in dirs.split(","):
        for f in glob.glob(os.path.join(d, "**", "t*_e*.npz"), recursive=True):
            z = np.load(f)
            per.setdefault(int(z["task"]), []).append(float(z["success"]))
    return {t: float(np.mean(v)) for t, v in sorted(per.items())}


def main() -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Write the reference per-task success {task: rate} (J_ref) of a collected set.")
    ap.add_argument("--dir", required=True, help="collected set (comma-separated directories)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = reference_success(a.dir)
    with open(a.out, "w") as f:
        json.dump({str(k): v for k, v in ref.items()}, f, indent=1)
    print(f"{len(ref)} tasks, mean success {np.mean(list(ref.values())):.3f} -> {a.out}")


if __name__ == "__main__":
    main()
