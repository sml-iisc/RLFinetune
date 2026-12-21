"""Collect old-task rollouts of a policy into a replay set (success-filtered later by the trainer).

Episodes start from the demonstrations' initial states (never the benchmark initial states, which are
reserved for evaluation). Episode e of a task starts from demo (e + --demo_offset) % n_demos. Each
episode is written to <out>/t<task>_e<episode>.npz with what the policy saw (frozen-teacher states and
tokens, normalised proprio), what it executed, the chunk it sampled at every decision, and whether
the episode succeeded (rollout.Recorder).

  python -m rlfinetune.collect --policy base/model_0025000.pt --teacher <teacher.pt> --root <data root> \
      --suite libero_90 --tasks 0,1,2 --episodes 20 --init_hdf5 <libero_90 demo dir> --out replay/ref
"""

import argparse
import os
import sys

import numpy as np

from rlfinetune.rollout import (MAX_STEPS, Agent, Recorder, demo_inits, load_suite, run_episode,
                                task_env)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--root", required=True)
    ap.add_argument("--suite", default="libero_90")
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per task")
    ap.add_argument("--init_hdf5", required=True, help="directory of <task>_demo.hdf5, or an .npz {task name: init states}")
    ap.add_argument("--demo_offset", type=int, default=0)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--flow_steps", type=int, default=10)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--store_alias", default="")
    ap.add_argument("--seed", type=int, default=-1, help=">= 0: seed torch (a fresh, reproducible noise draw)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    try:  # one process per output directory: a second one exits at once
        open(os.path.join(a.out, "LOCK"), "x").close()
    except FileExistsError:
        print("LOCK exists: another process owns", a.out, flush=True)
        sys.exit(0)
    if a.seed >= 0:
        import torch
        torch.manual_seed(a.seed)
    suite = load_suite(a.suite)
    agent = Agent(a.policy, a.teacher, a.root, f"sim/{a.suite}", a.store_alias, a.T, a.dtype, a.flow_steps)
    tasks = [int(x) for x in a.tasks.split(",")] if a.tasks else list(range(suite.n_tasks))
    for ti in tasks:
        task, env = task_env(suite, ti)
        inits = demo_inits(a.init_hdf5, suite, ti, a.demo_offset)
        succ = []
        for ep in range(min(a.episodes, len(inits))):
            rec = Recorder()
            ok, steps = run_episode(env, agent, task.language, inits[ep], MAX_STEPS[a.suite], a.execute, recorder=rec)
            rec.save(os.path.join(a.out, f"t{ti}_e{ep}.npz"), agent, ti, ep, ok, steps)
            succ.append(ok)
            print(f"task {ti} ep {ep}: {'success' if ok else 'fail'} ({steps} steps); task so far {np.mean(succ):.2f}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
