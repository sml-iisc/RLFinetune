<h1 align="center">RL fine-tuning as a constrained MDP over policies</h1>
<p align="center"><b>Fine-tune a robot policy on new tasks without forgetting the old ones.</b><br>
Value-anchored adaptation (VAA): success-filtered self-replay with a value-constraint controller, for flow-matching action-chunk policies, on LIBERO.</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="#citation">Citation</a> ·
  <a href="https://arxiv.org/abs/XXXX.XXXXX">Paper</a> (in preparation)
</p>

## Same policy, three ways of learning the new tasks

Each column is one task and each row is one policy, all started from the same initial state. The italic text is the language instruction given to the policy. Every cell shows the main camera (left) and the wrist camera (right). Left: a task of the *old* suite (LIBERO-90). Right: a task of the *new* suite (LIBERO-10) in the same scene.

<!-- assets/grid.html is generated with the videos; the table below mirrors it -->
<table align="center">
  <tr><th></th><th>old task (LIBERO-90)<br><i>"put the chocolate pudding to the left of the plate"</i></th><th>new task (LIBERO-10)<br><i>"put the white mug on the plate and put the chocolate pudding to the right of the plate"</i></th></tr>
  <tr><th>base policy</th><td><img src="assets/grid_base_l90.gif" width="360"></td><td><img src="assets/grid_base_l10.gif" width="360"></td></tr>
  <tr><th>naive fine-tuning</th><td><img src="assets/grid_naive_l90.gif" width="360"></td><td><img src="assets/grid_naive_l10.gif" width="360"></td></tr>
  <tr><th>ours (VAA)</th><td><img src="assets/grid_ours_l90.gif" width="360"></td><td><img src="assets/grid_ours_l10.gif" width="360"></td></tr>
</table>
<p align="center"><a href="assets/grid.mp4">Combined video (mp4)</a></p>

<p align="center"><img src="assets/paper/keyframes.png" width="860"></p>
<p align="center"><sub>Key frames of the same episodes (Figure 1 of the paper). Numbers: mean success over the 35 old tasks that share scenes with the new ones, and over the 10 new tasks.</sub></p>

## Method

<p align="center"><img src="assets/paper/method.png" width="860"></p>
<p align="center"><sub>Overview (Figure 2 of the paper).</sub></p>

Fine-tuning a policy on new tasks with plain behaviour cloning overwrites what it could do before. VAA keeps the old skills by replaying the policy's own successful old-task rollouts next to the new-task demonstrations: the loss is $`\mathcal{L} = (1-\rho)\,\mathcal{L}_\mathrm{flow}(\text{new demos}) + \rho\,\mathcal{L}_\mathrm{flow}(\text{replay})`$, where the replay set holds only episodes in which the reference policy succeeded. The replay share $`\rho`$ is not a hand-tuned constant. A controller measures the real old-task success of the policy being trained, on fresh episodes from an asynchronous rollout pool, and raises $`\rho`$ whenever that success falls more than $`\eta`$ below the reference policy's ($`\rho \leftarrow \mathrm{clip}\big(\rho + \alpha\,(J_\mathrm{ref} - J_\mathrm{old} - \eta),\ \rho_{\min},\ \rho_{\max}\big)`$, with step size $`\alpha`$). No value function, parameter projection or distillation target is required. Paper in preparation: [arXiv link placeholder](https://arxiv.org/abs/XXXX.XXXXX).

## Install

The code needs Python 3.10+, PyTorch with CUDA, and (for rollouts and evaluation) the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) simulator. Everything is installed with [uv](https://docs.astral.sh/uv/):

```bash
git clone git@github.com:sml-iisc/RLFinetune.git && cd RLFinetune
uv venv && source .venv/bin/activate
uv pip install -e ".[sim,text]"
uv pip install "libero @ git+https://github.com/Lifelong-Robot-Learning/LIBERO.git"   # the simulator
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

You also need the frozen vision teacher checkpoint (`vit120k_h32`, a ViT-S/16 with a perceiver state pooler; pass its path with `--teacher`) and the SigLIP-2 text model (`google/siglip2-so400m-patch16-256`) for the instruction embeddings.

## Quickstart

All commands take the paths explicitly; nothing is hard-coded. The scripts read `ROOT` (data root), `TEACHER` (teacher checkpoint) and `DEMOS` (LIBERO-90 demo HDF5 directory) from the environment (`scripts/env.sh`).

**1. Data.** Convert the LIBERO demonstrations to episode stores and embed the instructions (subgoal labels for the demonstrations are in `data/labels/`):

```bash
python -m rlfinetune.data.libero --src <libero datasets dir> --out $ROOT/sim --suites libero_90,libero_10
python -m rlfinetune.data.text --stores $ROOT/sim/libero_* --labels data/labels \
    --model google/siglip2-so400m-patch16-256 --cache $ROOT/siglip_cache/text_cache.npz
```

**2. Base policy** on the old suite (skip if you already have a checkpoint):

```bash
torchrun --nproc_per_node 8 -m rlfinetune.train --config configs/base_libero90.yaml \
    --root $ROOT --teacher $TEACHER --out runs/base
```

**3. Replay set**: roll the base policy out on the old suite from the demonstrations' initial states, and record the reference per-task success:

```bash
export ROOT TEACHER DEMOS
scripts/collect_replay.sh runs/base/model_0025000.pt runs/replay 20
python -m rlfinetune.replay --dir runs/replay --out runs/replay/ref_success.json
```

**4. VAA** on the new suite (trainer on one GPU, rollout pool on the others):

```bash
TRAIN_GPUS=0 POOL_GPUS=1,2,3 POOL_PROCS=36 \
    scripts/run_vaar.sh runs/base/model_0025000.pt runs/replay runs/vaar
```

`configs/vaar_libero10.yaml` holds the settings (`eta`, `rho0`, `rho_lr`, `rho_min`, `rho_max`, window size). `configs/vaar_libero10_fixed_rho.yaml` keeps `rho` constant (no controller), and `configs/finetune_libero10.yaml` is plain fine-tuning without any replay.

**5. Evaluation** on both suites (standard LIBERO protocol: the benchmark's fixed initial states, success = environment predicate):

```bash
scripts/eval.sh runs/vaar/model_0003000.pt results/old libero_90 5
ALIAS=sim/libero_10=sim/libero_90 scripts/eval.sh runs/vaar/model_0003000.pt results/new libero_10 10
```

## Repository layout

```
rlfinetune/
  teacher.py      frozen ViT-S/16 encoder + state pooler, loaded by path
  policy.py       flow-matching action-chunk policy (transformer over states, proprio, past actions)
  data/           LIBERO -> episode stores (libero.py), clip loader (clips.py), stores (store.py), text embeddings (text.py)
  replay.py       the replay set: successful reference episodes as flow-matching targets
  dual.py         the value-constraint controller on the replay share ρ
  pool.py         asynchronous rollout pool (latest snapshot, one episode per process)
  rollout.py      closed-loop LIBERO rollouts: observations, chunk-to-OSC servo, recording
  collect.py      collect a replay set        eval.py   evaluate a checkpoint
  train.py        base training, plain fine-tuning and VAA in one loop
configs/          YAML argument defaults        scripts/   launch scripts
data/labels/      subgoal labels of the LIBERO-90 / LIBERO-10 demonstrations
```

## Citation

```bibtex
@misc{rlfinetune2026,
  title  = {Paper in preparation},
  author = {{RLFinetune authors}},
  year   = {2026},
  note   = {arXiv link to follow}
}
```

## License

MIT, see [LICENSE](LICENSE).
