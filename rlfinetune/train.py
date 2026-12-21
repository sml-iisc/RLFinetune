"""Train the policy: base training, plain fine-tuning, and VAA-R adaptation.

Three uses of one loop (the frozen teacher encodes frames live, so crops are augmented):

  # base training on the old suite from scratch
  torchrun --nproc_per_node 8 -m rlfinetune.train --config configs/base_libero90.yaml \
      --root <data root> --teacher <teacher.pt> --out runs/base

  # plain fine-tuning on the new suite (the naive baseline): the new suite's tasks share the old
  # suite's embedding row and statistics (--alias), language is the only task signal
  torchrun --nproc_per_node 1 -m rlfinetune.train --config configs/finetune_libero10.yaml \
      --root <data root> --teacher <teacher.pt> --init runs/base/model_0025000.pt --out runs/naive

  # VAA-R: success-filtered self-replay with the value-constraint controller on the replay share rho
  torchrun --nproc_per_node 1 -m rlfinetune.train --config configs/vaar_libero10.yaml \
      --root <data root> --teacher <teacher.pt> --init runs/base/model_0025000.pt \
      --replay <replay set dir> --ref_json <reference per-task success> --out runs/vaar
  python -m rlfinetune.pool --dir runs/vaar/pool ...      # in parallel: the rollout pool

Loss per optimiser step with replay:  (1 - rho) * L_flow(demos of the new suite) + rho * L_flow(replay),
rho from the value-constraint controller (rlfinetune/dual.py; --rho_fixed 1 keeps it constant).
Outputs in --out: last.pt (model + optimiser, for --resume), model_<step>.pt (bf16 weights plus what
evaluation needs: config, stores, normalisation statistics), metrics.jsonl.
"""

import argparse
import contextlib
import dataclasses
import datetime
import json
import math
import os
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from rlfinetune.data.clips import ClipDataset
from rlfinetune.data.store import find_stores
from rlfinetune.dual import ReplayDual
from rlfinetune.layers import n_params
from rlfinetune.policy import Policy, PolicyConfig
from rlfinetune.pool import write_snapshot
from rlfinetune.replay import ReplayBuffer, newest_episodes, window_outcomes
from rlfinetune.teacher import load_teacher

CFG_FIELDS = ("chunk", "width", "depth", "heads", "p_drop_goal", "p_drop_store", "p_prefix",
              "max_prefix", "state_noise", "p_drop_goal_img", "p_drop_actions", "p_drop_speed",
              "done_weight", "p_drop_outcome")


class PolicyLoss(torch.nn.Module):
    """forward = the training loss, so DDP's gradient hooks see every term."""

    def __init__(self, policy: Policy):
        super().__init__()
        self.policy = policy
        self.rep_fn = None   # () -> a training batch of replayed old-task chunks
        self.rho = 0.0       # replay share of the loss

    def forward(self, b: dict[str, Any]):
        loss, m = self.policy.loss(b)
        if self.rep_fn is not None:
            loss_r, _ = self.policy.loss(self.rep_fn())
            loss = (1.0 - self.rho) * loss + self.rho * loss_r
            m = dict(m, replay_loss=loss_r.detach())
        return loss, m


def accum_backward(net: torch.nn.Module, next_batch, accum: int) -> dict[str, float]:
    """`accum` micro-batches into one gradient (DDP sync only on the last); returns their mean metrics."""
    out: dict[str, float] = {}
    for i in range(accum):
        b = next_batch()
        sync = getattr(net, "no_sync", None) if i < accum - 1 else None
        with sync() if sync is not None else contextlib.nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, m = net(b)
            (loss / accum).backward()
        for k, v in {**m, "loss": loss.detach()}.items():
            out[k] = out.get(k, 0.0) + float(v) / accum
    return out


def lr_at(step: int, a) -> float:
    """Linear warmup, then cosine decay to 0.1 x the peak at the last step."""
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


@torch.no_grad()
def encode(teacher, b: dict[str, Any], T: int, store_ids: torch.Tensor | None) -> None:
    """Frames -> the teacher's states (clip steps + goal frame) and tokens, in place, dropping the frames."""
    b["grid_hw"] = teacher.encoder.grid_shape(*b["frames"].shape[3:5])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s, tok = teacher.encode(b.pop("frames"), b["cam_valid"], tokens=True)
    b["tok_valid"] = b["cam_valid"]
    b["states"] = s
    b["tokens"] = tok[:, :T]
    b["goal_state"] = s[:, -1]
    b["store_id"] = b["store"] if store_ids is None else store_ids[b["store"]]


def to_dev(b: dict, dev) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def sampled_mse(model: Policy, b: dict[str, Any], n_steps: int) -> tuple[float, float]:
    """Sampled chunk at the middle clip step vs the truth, and the zero (mean-action) baseline."""
    t = b["chunk_n"].shape[1] // 2
    pred = model.sample(b, t, n_steps=n_steps).float()
    a = b["chunk_n"][:, t].float()
    w = b["chunk_valid"][:, t, :, None].float() * b["action_mask"][:, None].float()
    n = w.sum().clamp_min(1)
    return float(((pred - a) ** 2 * w).sum() / n), float((a ** 2 * w).sum() / n)


def make_loader(a, paths: list[str], split: str, seed: int) -> DataLoader:
    ds = ClipDataset(paths, T=a.T, dt=a.dt, res=a.res, split=split, seed=seed,
                     weights=[float(np.load(os.path.join(p, "episodes.npz"))["ep_len"].sum()) ** a.mix_alpha
                              for p in paths],
                     random_crop=split == "train", cameras=tuple(a.cams.split(",")), chunk=a.chunk,
                     center_prob=a.center_prob, min_T=a.min_T or None,
                     text_cache=os.path.join(a.root, "siglip_cache", "text_cache.npz"),
                     batch=a.batch, p_segment=a.p_segment if split == "train" else 0.0,
                     base_proprio=True, done_margin=a.done_margin if a.done_weight > 0 else 0.0,
                     p_done_end=a.p_done_end if split == "train" else 0.0,
                     p_done_after=a.p_done_after if split == "train" else 0.0,
                     label_dir=a.labels or None)
    workers = a.workers if split == "train" else max(1, a.workers // 6)
    return DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0,
                      prefetch_factor=(a.prefetch if split == "train" else 1) if workers else None)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="", help="YAML file of argument defaults (command-line arguments win)")
    g = ap.add_argument_group("data")
    g.add_argument("--root", required=True, help="data root: <root>/<store>/..., <root>/siglip_cache/text_cache.npz")
    g.add_argument("--stores", default="sim/libero_90", help="comma-separated stores under --root to train on")
    g.add_argument("--teacher", required=True, help="frozen teacher checkpoint (path)")
    g.add_argument("--labels", default="", help="directory of <group>__<store>.jsonl subgoal labels (goal texts inside episodes)")
    g.add_argument("--cams", default="primary,wrist0")
    g.add_argument("--res", type=int, default=160)
    g.add_argument("--center_prob", type=float, default=0.5, help="probability of a centred (not random) crop")
    g.add_argument("--mix_alpha", type=float, default=0.5)
    g.add_argument("--T", type=int, default=16, help="clip steps (history + current)")
    g.add_argument("--min_T", type=int, default=0)
    g.add_argument("--dt", type=float, default=0.2, help="seconds per clip step")
    g.add_argument("--p_segment", type=float, default=0.5, help="goal text = the subgoal covering the clip's last step")
    g.add_argument("--done_margin", type=float, default=0.4)
    g.add_argument("--p_done_end", type=float, default=0.1)
    g.add_argument("--p_done_after", type=float, default=0.1)
    g = ap.add_argument_group("optimisation")
    g.add_argument("--batch", type=int, default=64, help="clips per GPU and micro-batch")
    g.add_argument("--accum", type=int, default=1, help="micro-batches per optimiser step (global batch = batch x GPUs x accum)")
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--prefetch", type=int, default=2)
    g.add_argument("--steps", type=int, default=25_000)
    g.add_argument("--warmup", type=int, default=1000)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--wd", type=float, default=0.05)
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--compile", action="store_true", help="torch.compile the teacher's encoder")
    g = ap.add_argument_group("policy")
    d = PolicyConfig()
    for f in CFG_FIELDS:
        g.add_argument(f"--{f}", type=type(getattr(d, f)), default=0.0 if f == "done_weight" else getattr(d, f))
    ap.set_defaults(p_drop_actions=0.5, p_drop_speed=0.5, done_weight=0.1, p_drop_outcome=0.3)
    g = ap.add_argument_group("initialisation")
    g.add_argument("--init", default="", help="policy checkpoint to start from (fine-tuning / VAA-R)")
    g.add_argument("--alias", default="", help="tied stores, e.g. sim/libero_10=sim/libero_90: train that store under the target store's embedding row and statistics")
    g.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    g = ap.add_argument_group("VAA-R (replay + value constraint)")
    g.add_argument("--replay", default="", help="replay set directory (rlfinetune.collect output); empty = no replay")
    g.add_argument("--old_store", default="sim/libero_90", help="the old suite's store (its row and statistics label the replay batches)")
    g.add_argument("--ref_json", default="", help="reference policy's per-task old-suite success {task: rate} (J_ref)")
    g.add_argument("--eta", type=float, default=0.05, help="allowed drop of the old-task success")
    g.add_argument("--rho0", type=float, default=0.5)
    g.add_argument("--rho_lr", type=float, default=1.0, help="dual step size")
    g.add_argument("--rho_min", type=float, default=0.1)
    g.add_argument("--rho_max", type=float, default=0.9)
    g.add_argument("--rho_fixed", type=int, default=0, help="1 = constant rho (no dual)")
    g.add_argument("--pool_dir", default="", help="rollout pool directory (rlfinetune.pool); snapshots are published here")
    g.add_argument("--refresh_every", type=int, default=50, help="steps between snapshots / dual updates")
    g.add_argument("--window", type=int, default=90, help="newest pool episodes used to estimate J_old")
    g.add_argument("--window_min", type=int, default=90, help="skip the dual update until the pool holds this many episodes")
    g = ap.add_argument_group("logging")
    g.add_argument("--out", required=True)
    g.add_argument("--log_every", type=int, default=50)
    g.add_argument("--val_every", type=int, default=2000)
    g.add_argument("--val_batches", type=int, default=20)
    g.add_argument("--val_flow_steps", type=int, default=10)
    g.add_argument("--save_every", type=int, default=5000)
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    ap = parser()
    pre, _ = argparse.ArgumentParser(add_help=False), None
    pre.add_argument("--config", default="")
    cfg_path = pre.parse_known_args(argv)[0].config
    if cfg_path:
        import yaml
        with open(cfg_path) as f:
            ap.set_defaults(**yaml.safe_load(f))
    return ap.parse_args(argv)


def main() -> None:
    a = parse_args()
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    main_proc = rank == 0
    dev = torch.device("cuda")
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.manual_seed(1234 + 1000 * a.seed + rank)
    torch.set_float32_matmul_precision("medium")
    torch.backends.cudnn.allow_tf32 = True
    a.root = os.path.expanduser(a.root)

    teacher, tcfg = load_teacher(a.teacher, dev)
    assert len(a.cams.split(",")) == tcfg["n_cams"], (a.cams, tcfg["n_cams"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        n_tok = teacher.encoder(torch.zeros(1, 3, a.res, a.res, device=dev)).shape[1]
    if a.compile:
        teacher.encoder.compile()

    paths = find_stores(a.root, a.stores)
    assert paths, f"no stores match {a.stores} under {a.root}"
    train_dl = make_loader(a, paths, "train", seed=1_000_003 * a.seed + rank)
    ds = train_dl.dataset
    cfg = PolicyConfig(n_tok=n_tok, tok_dim=tcfg["tok_dim"], n_cams=tcfg["n_cams"],
                       state_dim=tcfg["state_dim"], n_state=tcfg["n_state"],
                       text_dim=ds.texts.dim, action_dim=ds.stores[0].actions.shape[1],
                       proprio_dim=len(ds.proprio_norm[0][0]), n_stores=len(paths),
                       use_tokens=True, goal_image=True, outcome_token=True, base_proprio_dims=2,
                       **{f: getattr(a, f) for f in CFG_FIELDS})
    rel = [os.path.relpath(p, a.root) for p in paths]
    alias = dict(kv.split("=") for kv in a.alias.split(",") if kv)
    ick: dict[str, Any] | None = None
    store_ids, tied = None, {}
    if a.init:
        ick = torch.load(a.init, map_location="cpu", weights_only=True)
        missing = [r for r in rel if alias.get(r, r) not in ick["stores"]]
        assert not missing, f"stores not in the init checkpoint: {missing}"
        cfg = PolicyConfig(**ick["cfg"])
        store_ids = torch.tensor([ick["stores"].index(alias.get(r, r)) for r in rel], device=dev)
        tied = {i: ick["stores"].index(alias[r]) for i, r in enumerate(rel) if r in alias}

    def tie_norms(dset: ClipDataset) -> None:   # the alias target's frozen statistics
        for i, j in tied.items():
            dset.chunk_norm[i] = tuple(np.array(x, np.float32) for x in ick["chunk_norm"][j])
            dset.proprio_norm[i] = tuple(np.array(x, np.float32) for x in ick["proprio_norm"][j])
            dset.norm[i] = tuple(np.array(x, np.float32) for x in ick["action_norm"][j])
    tie_norms(ds)

    model = Policy(cfg).to(dev)
    last = os.path.join(a.out, "last.pt")
    resuming = a.resume and os.path.exists(last)
    if ick is not None and not resuming:
        model.load_state_dict({k: v.float() for k, v in ick["model"].items()})
        if main_proc:
            print(f"init from {a.init}", flush=True)
    if main_proc:
        print(f"{len(paths)} store(s) {rel}; policy {n_params(model):.1f}M params; teacher {a.teacher} "
              f"({a.cams}, {n_tok} tokens)", flush=True)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    step = 0
    os.makedirs(a.out, exist_ok=True)
    if resuming:
        ck = torch.load(last, map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        if main_proc:
            print(f"resumed from {last} at step {step}", flush=True)
    net = DDP(PolicyLoss(model)) if ddp else PolicyLoss(model)
    pl = net.module if ddp else net

    # ---- VAA-R: replay set + value-constraint controller
    dual = None
    if a.replay:
        assert ick is not None and a.ref_json, "replay needs --init (the reference policy) and --ref_json"
        osid = ick["stores"].index(a.old_store)
        e0 = np.load(os.path.join(a.root, a.old_store, "episodes.npz"))
        am_, as_ = (np.array(x, np.float32) for x in ick["action_norm"][osid])
        pm0 = e0["proprio_mask"].astype(bool)
        pm_ = np.concatenate([pm0, np.zeros(len(ick["proprio_norm"][osid][0]) - len(pm0), bool)])
        rbuf = ReplayBuffer(a.replay, a.T, osid, e0["action_mask"].astype(bool), pm_, am_, as_, dev)
        rcm, rcs = (np.array(x, np.float32) for x in ick["chunk_norm"][osid])
        dual = ReplayDual(a.ref_json, a.eta, a.rho0, a.rho_lr, a.rho_min, a.rho_max, bool(a.rho_fixed))
        pl.rho = dual.rho
        pl.rep_fn = lambda: rbuf.sample_train(a.batch, rcm, rcs)
        if main_proc:
            print(f"VAA-R replay set: {len(rbuf.eps)} successful episodes of {rbuf.n_total}, {len(rbuf)} "
                  f"(obs, chunk) decisions, {rbuf.n_tasks()} tasks; rho0 {a.rho0} fixed={a.rho_fixed}", flush=True)

    val_dl = make_loader(a, paths, "val", seed=10_000) if main_proc else None
    if val_dl is not None:
        tie_norms(val_dl.dataset)
    meta: dict[str, Any] = {
        "cfg": dataclasses.asdict(cfg), "teacher": os.path.abspath(a.teacher),
        "cams": a.cams.split(","), "res": a.res, "aspect": True, "base_proprio": True,
        "stores": rel,
        "chunk_norm": [(m.tolist(), s.tolist()) for m, s in ds.chunk_norm],
        "proprio_norm": [(m.tolist(), s.tolist()) for m, s in ds.proprio_norm],
        "action_norm": [(m.tolist(), s.tolist()) for m, s in ds.norm]}
    if ick is not None:  # the init's store list (embedding rows), with this run's statistics
        for k in ("stores", "chunk_norm", "proprio_norm", "action_norm"):
            meta[k] = list(ick[k])
        for i, r in enumerate(rel):
            if r in alias:
                continue
            j = ick["stores"].index(r)
            meta["chunk_norm"][j], meta["proprio_norm"][j], meta["action_norm"][j] = (
                (ds.chunk_norm[i][0].tolist(), ds.chunk_norm[i][1].tolist()),
                (ds.proprio_norm[i][0].tolist(), ds.proprio_norm[i][1].tolist()),
                (ds.norm[i][0].tolist(), ds.norm[i][1].tolist()))
        meta["init"] = os.path.abspath(a.init)

    it = iter(train_dl)
    t0, n_clips, acc, t_data = time.time(), 0, {}, 0.0
    model.train()
    tb = {"data": 0.0, "clips": 0}
    metrics = open(os.path.join(a.out, "metrics.jsonl"), "a") if main_proc else None

    def next_batch():
        td = time.time()
        b = to_dev(next(it), dev)
        tb["data"] += time.time() - td
        encode(teacher, b, a.T, store_ids)
        tb["clips"] += b["states"].shape[0]
        return b

    def refresh(step: int) -> None:
        """Publish a snapshot to the pool and take one dual step from the newest pool episodes."""
        assert dual is not None and a.pool_dir
        lst = os.path.join(a.out, f"window_{step}.txt")
        if main_proc:
            write_snapshot(a.pool_dir, step, {**meta, "model": {k: v.float() for k, v in model.state_dict().items()}, "step": step})
            fs = newest_episodes(a.pool_dir, a.window)
            if len(fs) >= a.window_min:
                with open(lst, "w") as f:
                    f.write("\n".join(fs))
        if ddp:
            dist.barrier()
        if not os.path.exists(lst):
            if main_proc:
                print(f"  refresh @ {step}: pool has < {a.window_min} episodes, rho unchanged", flush=True)
            return
        fs = open(lst).read().split("\n")
        tasks, succ, ages = window_outcomes(fs, step)
        r = dual.update(tasks, succ)
        pl.rho = dual.rho
        if main_proc:
            print(f"  replay-dual @ {step}: J_ref(same tasks) {r['J_ref']:.3f} J_old(theta, newest {len(fs)} eps) "
                  f"{r['J_old']:.3f} violation J_ref-J_old-eta {r['violation']:+.3f} -> rho {r['rho']:.3f} "
                  f"(eta {a.eta}, fixed {a.rho_fixed}); snapshot age mean {ages.mean():.0f} max {ages.max():.0f} steps", flush=True)
            metrics.write(json.dumps({"step": step, **{f"dual/{k}": v for k, v in r.items()}}) + "\n")
        if ddp:
            dist.barrier()
        if main_proc:
            os.remove(lst)

    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        if dual is not None and a.pool_dir and step > 0 and step % a.refresh_every == 0:
            refresh(step)
        tb.update(data=0.0, clips=0)
        opt.zero_grad(set_to_none=True)
        m = accum_backward(net, next_batch, a.accum)
        t_data += tb["data"]
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        step += 1
        n_clips += tb["clips"]
        m["grad_norm"] = float(gn)
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        if step % a.log_every == 0:
            dt = time.time() - t0
            avg = {k: v / a.log_every for k, v in acc.items()}
            avg["clips_per_s"] = n_clips * world / dt
            avg["lr"] = opt.param_groups[0]["lr"]
            if dual is not None:
                avg["rho"] = dual.rho
            wait = torch.tensor(t_data / dt, device=dev)
            if ddp:
                dist.all_reduce(wait, op=dist.ReduceOp.MAX)
            avg["data_wait"] = float(wait)
            if main_proc:
                print(f"step {step} flow {avg.get('flow_loss', avg['loss']):.4f} loss {avg['loss']:.4f} "
                      f"gn {avg['grad_norm']:.2f} | {avg['clips_per_s']:,.0f} clips/s, data wait {100 * avg['data_wait']:.0f}%"
                      + (f" | rho {dual.rho:.3f} replay flow loss {avg.get('replay_loss', 0.0):.4f}" if dual else ""), flush=True)
                metrics.write(json.dumps({"step": step, **{f"train/{k}": v for k, v in avg.items()}}) + "\n")
                metrics.flush()
            t0, n_clips, acc, t_data = time.time(), 0, {}, 0.0
        if main_proc and val_dl is not None and (step % a.val_every == 0 or step == a.steps):
            model.eval()
            vl, se, s0 = 0.0, 0.0, 0.0
            vit = iter(val_dl)
            with torch.no_grad():
                for _ in range(a.val_batches):
                    vb = to_dev(next(vit), dev)
                    encode(teacher, vb, a.T, store_ids)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vl += float(model.loss(vb)[0])
                        x, z = sampled_mse(model, vb, a.val_flow_steps)
                    se, s0 = se + x, s0 + z
            n = a.val_batches
            print(f"val loss {vl / n:.4f} sample_mse {se / n:.4f} zero_mse {s0 / n:.4f} rel_mse {se / max(s0, 1e-9):.4f}", flush=True)
            model.train()
        if main_proc and (step % a.save_every == 0 or step == a.steps):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, **meta}, last + ".tmp")
            os.replace(last + ".tmp", last)
            torch.save({"model": {k: v.to(torch.bfloat16) if v.is_floating_point() else v
                                  for k, v in model.state_dict().items()},
                        "step": step, **meta}, os.path.join(a.out, f"model_{step:07d}.pt"))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
