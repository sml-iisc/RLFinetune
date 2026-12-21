"""Asynchronous old-task rollout pool.

While the trainer runs, a pool of simulator processes continuously rolls out the *latest* policy
snapshot on the old tasks (one episode per process, round-robin over the tasks). The trainer writes a
snapshot every `--refresh_every` steps (snap_<step>.pt, LATEST holds its path) and reads the newest
episodes back to measure the real old-task success of its own recent policy (rlfinetune.dual).

  python -m rlfinetune.pool --dir runs/adapt/pool --gpus 0,1,2,3 --procs 36 \
      --teacher <teacher.pt> --root <data root> --suite libero_90 --init_hdf5 <libero_90 demo dir>
  touch runs/adapt/pool/STOP     # no new episodes; running ones finish

Episode directories: <dir>/s<snapshot step>_t<task>_k<round>/t<task>_e0.npz.
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def write_snapshot(pool_dir: str, step: int, state: dict) -> str:
    """Atomically publish a snapshot (a policy checkpoint dict) as the pool's LATEST."""
    import torch
    snap = os.path.join(pool_dir, f"snap_{step}.pt")
    torch.save(state, snap + ".tmp")
    os.replace(snap + ".tmp", snap)
    with open(os.path.join(pool_dir, "LATEST.tmp"), "w") as f:
        f.write(snap)
    os.replace(os.path.join(pool_dir, "LATEST.tmp"), os.path.join(pool_dir, "LATEST"))
    return snap


def run_episode_job(a, task: int, k: int) -> None:
    ck = open(os.path.join(a.dir, "LATEST")).read().strip()
    step = os.path.basename(ck)[len("snap_"):-len(".pt")]
    gpus = a.gpus.split(",")
    g = gpus[(task + k) % len(gpus)]
    out = os.path.join(a.dir, f"s{step}_t{task}_k{k}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "rlfinetune.collect", "--policy", ck, "--teacher", a.teacher,
           "--root", a.root, "--suite", a.suite, "--tasks", str(task), "--episodes", "1",
           "--init_hdf5", a.init_hdf5, "--demo_offset", str(a.demo_offset + k % 10),
           "--seed", str(70000 + 100 * k + task + a.seed * 1_000_000), "--dtype", "bf16",
           "--out", out]
    with open(out + ".log", "w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="pool directory (must hold snap_0.pt and LATEST, or pass --init)")
    ap.add_argument("--init", default="", help="policy checkpoint to publish as snap_0 if the pool is empty")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids the simulators are spread over")
    ap.add_argument("--procs", type=int, default=32, help="simulator processes in flight")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--suite", default="libero_90")
    ap.add_argument("--n_tasks", type=int, default=90)
    ap.add_argument("--init_hdf5", required=True, help="demo initial states of the old suite")
    ap.add_argument("--demo_offset", type=int, default=40, help="demo init offset (disjoint from the replay set's)")
    ap.add_argument("--seed", type=int, default=0, help="seed offset of the policy noise")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    if not os.path.exists(os.path.join(a.dir, "LATEST")):
        assert a.init, "empty pool: pass --init (the policy to start with)"
        snap = os.path.join(os.path.abspath(a.dir), "snap_0.pt")
        if not os.path.exists(snap):
            os.symlink(os.path.abspath(a.init), snap)
        with open(os.path.join(a.dir, "LATEST"), "w") as f:
            f.write(snap)
    stop = os.path.join(a.dir, "STOP")
    with ThreadPoolExecutor(a.procs) as ex:
        futures, k = [], 0
        while not os.path.exists(stop):
            for t in range(a.n_tasks):
                if os.path.exists(stop):
                    break
                futures.append(ex.submit(run_episode_job, a, t, k))
                while sum(not f.done() for f in futures) >= a.procs and not os.path.exists(stop):
                    time.sleep(1.0)
                futures = [f for f in futures if not f.done()]
            k += 1


if __name__ == "__main__":
    main()
