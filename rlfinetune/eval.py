"""Evaluate a policy checkpoint on LIBERO tasks (standard protocol).

Episode j of a task starts from the benchmark's fixed initial state j; success is the environment
predicate; the horizon is 400 control steps for LIBERO-90 and 520 for LIBERO-10 (20 Hz). One process
runs the tasks given by --tasks sequentially; scripts/eval.sh runs many in parallel.

  python -m rlfinetune.eval --policy runs/adapt/model_0003000.pt --teacher <teacher.pt> --root <data root> \
      --suite libero_90 --tasks 18,19 --episodes 5 --out results/l90_18_19.json
  # a LIBERO-10 evaluation of a checkpoint trained with the L10 store tied to the L90 embedding row:
  python -m rlfinetune.eval ... --suite libero_10 --store_alias sim/libero_10=sim/libero_90
"""

import argparse
import time

import numpy as np

from rlfinetune.rollout import (MAX_STEPS, Agent, benchmark_inits, load_suite, run_episode,
                                task_env, write_json)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="policy checkpoint (model_*.pt)")
    ap.add_argument("--teacher", default="", help="frozen teacher checkpoint (default: the one in the policy checkpoint)")
    ap.add_argument("--root", required=True, help="data root holding <store>/episodes.npz and siglip_cache/text_cache.npz")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--T", type=int, default=16, help="clip steps of history")
    ap.add_argument("--execute", type=int, default=8, help="control steps run per chunk (a multiple of 4)")
    ap.add_argument("--kp", type=float, default=1.0, help="servo gain on the pose error")
    ap.add_argument("--flow_steps", type=int, default=10, help="Euler steps of the flow")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--store_alias", default="", help="e.g. sim/libero_10=sim/libero_90: use that checkpoint store row and norms")
    ap.add_argument("--seed", type=int, default=-1, help=">= 0: seed torch for the policy's sampling noise")
    ap.add_argument("--out", default="", help="results JSON")
    a = ap.parse_args()
    if a.seed >= 0:
        import torch
        torch.manual_seed(a.seed)
    t0 = time.time()
    suite = load_suite(a.suite)
    agent = Agent(a.policy, a.teacher, a.root, f"sim/{a.suite}", a.store_alias, a.T, a.dtype, a.flow_steps)
    tasks = [int(x) for x in a.tasks.split(",")] if a.tasks else list(range(suite.n_tasks))
    results, episodes = {}, {}
    for ti in tasks:
        task, env = task_env(suite, ti)
        inits = benchmark_inits(suite, ti)
        succ = []
        for ep in range(min(a.episodes, len(inits))):
            ok, steps = run_episode(env, agent, task.language, inits[ep], MAX_STEPS[a.suite], a.execute, a.kp)
            succ.append(ok)
            print(f"task {ti} ep {ep}: {'success' if ok else 'fail'} ({steps} steps); task so far {np.mean(succ):.2f}", flush=True)
        env.close()
        results[task.language] = float(np.mean(succ))
        episodes[task.language] = [bool(s) for s in succ]
    print(f"{a.suite}: mean success {np.mean(list(results.values())):.3f} over {len(results)} tasks [{time.time() - t0:.0f} s]", flush=True)
    if a.out:
        write_json(a.out, {"suite": a.suite, "policy": a.policy, "results": results, "episodes": episodes, "args": vars(a)})


if __name__ == "__main__":
    main()
