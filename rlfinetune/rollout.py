"""Closed-loop LIBERO rollouts of a policy checkpoint (used by evaluation, replay collection and the pool).

Observations are made to look like the stores (data/libero.py): both cameras rotated 180 degrees,
JPEG-encoded at quality 95, decoded like the training loader; proprio [eef pos, R[:, 0], R[:, 1],
gripper closure]. Every 4 control steps (0.2 s, one clip step) the frozen teacher encodes the frames
into states and tokens; the policy samples a chunk (8 steps at 15 Hz) at the newest clip step from up
to T clip steps of history, the chunk becomes target end-effector poses at 20 Hz, and a proportional
servo turns them into OSC commands for the next `execute` control steps.

Success is LIBERO's environment predicate; an episode ends at success or at the suite's horizon
(the benchmark protocol; the policy's done head is not used).
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from rlfinetune.data.store import TextCache, aspect_size, decode, encode_jpeg
from rlfinetune.geometry import quat2m, rotvec_between, rv2m
from rlfinetune.policy import Policy, PolicyConfig
from rlfinetune.teacher import load_teacher

CTRL_HZ = 20.0
CHUNK_HZ = 15.0
FINGER_GAP_MAX = 0.08
# achieved end-effector motion per control step per unit of OSC command (least squares on the LIBERO
# demos' native vs unified actions): position m, rotation rad
GAIN = np.array([0.0110, 0.0121, 0.0115, 0.1215, 0.0973, 0.1113])
LIBERO_CAMS = {"primary": "agentview_image", "wrist0": "robot0_eye_in_hand_image"}
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520,
             "libero_90": 400}


# ---------------------------------------------------------------- observations
def eef(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(obs["robot0_eef_pos"], np.float64), quat2m(np.asarray(obs["robot0_eef_quat"]))


def proprio(obs: dict[str, Any], dim: int = 20) -> np.ndarray:
    p, R = eef(obs)
    g = np.asarray(obs["robot0_gripper_qpos"])
    out = np.zeros(dim, np.float32)
    out[:3], out[3:6], out[6:9] = p, R[:, 0], R[:, 1]
    out[9] = np.clip(1 - (g[0] - g[1]) / FINGER_GAP_MAX, 0, 1)
    return out


def frames(obs: dict[str, Any], cams: list[str], res: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """(C, H, W, 3) uint8 for the camera slots `cams` as the stores hold them, and which slots LIBERO has."""
    h, w = obs[LIBERO_CAMS["primary"]].shape[:2]
    H, W = aspect_size(h, w, res)
    out = np.zeros((len(cams), H, W, 3), np.uint8)
    ok = np.zeros(len(cams), bool)
    for j, c in enumerate(cams):
        if c in LIBERO_CAMS:
            b = encode_jpeg(np.ascontiguousarray(obs[LIBERO_CAMS[c]][::-1, ::-1]), 0, 95)
            out[j], ok[j] = decode(b, res, None, size=(H, W)), True
    return out, ok


# ---------------------------------------------------------------- actions
def chunk_targets(p0: np.ndarray, R0: np.ndarray, chunk: np.ndarray, chunk_hz: float,
                  n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified chunk (H, A) of per-step deltas at chunk_hz (world-frame translation, rotation vector,
    gripper 0 open / 1 closed) from pose (p0, R0) -> target poses and gripper commands at control
    steps 1..n (20 Hz): (n, 3), (n, 3, 3), (n,). Beyond the chunk the last pose holds."""
    H = len(chunk)
    ps, Rs = [p0], [R0]
    for j in range(H):
        ps.append(ps[-1] + chunk[j, :3])
        Rs.append(rv2m(chunk[j, 3:6][None])[0] @ Rs[-1])
    tp, tR, tg = np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros(n)
    for i in range(n):
        u = (i + 1) * chunk_hz / CTRL_HZ                    # time in chunk steps
        j = min(int(np.floor(u)), H)
        f = u - j if j < H else 0.0
        jj = min(j, H - 1)
        tp[i] = ps[j] + f * (chunk[jj, :3] if j < H else 0)
        tR[i] = rv2m((f * chunk[jj, 3:6])[None])[0] @ Rs[j] if j < H else Rs[H]
        tg[i] = chunk[min(int(np.ceil(u)) - 1, H - 1), 6]
    return tp, tR, tg


def servo(obs: dict[str, Any], p_t: np.ndarray, R_t: np.ndarray, grip: float, kp: float = 1.0) -> np.ndarray:
    """OSC command (7,) moving the end effector towards (p_t, R_t) in one control step."""
    p, R = eef(obs)
    err = np.concatenate([p_t - p, rotvec_between(R[None], R_t[None])[0]])
    a = np.clip(kp * err / GAIN, -1, 1)
    return np.concatenate([a, [1.0 if grip > 0.5 else -1.0]])


# ---------------------------------------------------------------- environment
def make_env(bddl: str, res: int = 128):
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=res, camera_widths=res)


def benchmark_inits(suite, task_id: int) -> np.ndarray:
    """The suite's fixed benchmark initial states (reserved for evaluation)."""
    import numpy.core.multiarray as ma
    from libero.libero import get_libero_path
    task = suite.get_task(task_id)
    p = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    with torch.serialization.safe_globals([ma._reconstruct, np.ndarray, np.dtype,
                                           type(np.dtype("float64"))]):
        return np.asarray(torch.load(p, weights_only=True))


def demo_inits(source: str, suite, task_id: int, offset: int = 0) -> np.ndarray:
    """Initial simulator states of the task's demonstrations (training-side rollouts must start from
    these, never from the benchmark inits). `source`: a directory of <task>_demo.hdf5 files or an
    .npz {task name: (n_demos, state_dim)}. Episode e starts from demo (e + offset) % n_demos."""
    t = suite.get_task(task_id)
    if source.endswith(".npz"):
        st = np.load(source)[t.name]
    else:
        import h5py
        with h5py.File(os.path.join(source, f"{t.name}_demo.hdf5")) as h:
            ks = sorted(h["data"].keys(), key=lambda k: int(k.split("_")[1]))
            st = np.stack([h["data"][k]["states"][0] for k in ks])
    return np.roll(np.concatenate([st] * 4), -offset, axis=0)


# ---------------------------------------------------------------- the agent
class Agent:
    """Frozen teacher + policy with a rolling history of clip steps."""

    def __init__(self, policy: str, teacher: str = "", root: str = "", store: str = "sim/libero_90",
                 store_alias: str = "", T: int = 16, dtype: str = "bf16", flow_steps: int = 10,
                 use_actions: bool = True):
        self.dev = torch.device("cuda")
        self.amp = dtype == "bf16"
        ck = torch.load(policy, map_location="cpu", weights_only=True)
        self.teacher, _ = load_teacher(teacher or ck["teacher"], self.dev)
        self.cams = list(ck.get("cams", ["primary", "wrist0"]))
        self.res = int(ck.get("res", 160))
        self.cfg = PolicyConfig(**ck["cfg"])
        self.policy = Policy(self.cfg)
        self.policy.load_state_dict({k: v.float() for k, v in ck["model"].items()})
        self.policy.to(self.dev).eval()
        alias = dict(kv.split("=") for kv in store_alias.split(",") if kv)
        self.sid = ck["stores"].index(alias.get(store, store))
        self.cm, self.cs = (np.array(x, np.float32) for x in ck["chunk_norm"][self.sid])
        self.pm, self.ps = (np.array(x, np.float32) for x in ck["proprio_norm"][self.sid])
        self.am_, self.as_ = (np.array(x, np.float32) for x in ck["action_norm"][self.sid])
        e = np.load(os.path.join(os.path.expanduser(root), store, "episodes.npz"))
        self.amask = e["action_mask"].astype(bool)
        pmask = e["proprio_mask"].astype(bool)
        self.pmask = np.concatenate([pmask, np.zeros(len(self.pm) - len(pmask), bool)])
        self.text = TextCache(os.path.join(os.path.expanduser(root), "siglip_cache", "text_cache.npz"))
        self.T, self.flow_steps, self.use_actions = T, flow_steps, use_actions
        self.goal = np.zeros(0, np.float32)
        self.cam_ok = np.zeros(len(self.cams), bool)
        self.grid_hw = (0, 0)
        self.hist: list[dict[str, Any]] = []

    def reset(self, instruction: str) -> None:
        r = self.text.lookup(instruction)
        assert r >= 0, f"no cached text embedding for {instruction!r}"
        self.goal = np.asarray(self.text.emb[r], np.float32)
        self.hist = []

    def observe(self, obs: dict[str, Any], executed: np.ndarray | None) -> None:
        """A new clip step: encode the frames; `executed` is the clip-step action that led here."""
        f, v = frames(obs, self.cams, self.res)
        self.grid_hw = self.teacher.encoder.grid_shape(*f.shape[1:3])
        fr = torch.from_numpy(f)[None, None].to(self.dev)
        ok = torch.from_numpy(v)[None].to(self.dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            s, tok = self.teacher.encode(fr, ok, tokens=True)
        self.cam_ok = v
        if executed is not None and self.hist:
            self.hist[-1]["act"] = executed
        self.hist.append({"s": s[0, 0].float().cpu(), "tok": tok[0, 0].float().cpu(),
                          "p": np.clip((proprio(obs, len(self.pm)) - self.pm) / self.ps, -5, 5),
                          "act": None})
        self.hist = self.hist[-self.T:]

    def act(self) -> np.ndarray:
        """Chunk (H, A) in unified units at the newest clip step."""
        n = len(self.hist)
        acts = np.zeros((n, len(self.amask)), np.float32)
        aval = np.zeros(n, bool)
        for i, h in enumerate(self.hist[:-1]):
            if h["act"] is not None and self.use_actions:
                acts[i] = np.clip((h["act"] - self.am_) / self.as_, -5, 5)
                aval[i] = True

        def t(x, dt=None):
            return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x,
                                   dtype=dt)[None].to(self.dev)
        b: dict[str, Any] = {
            "states": t(torch.stack([h["s"] for h in self.hist]), torch.float32),
            "tokens": t(torch.stack([h["tok"] for h in self.hist]), torch.float32),
            "tok_valid": t(self.cam_ok), "cam_valid": t(self.cam_ok),
            "actions_n": t(acts), "action_valid": t(aval), "action_mask": t(self.amask),
            "proprio_n": t(np.stack([h["p"] for h in self.hist])), "proprio_mask": t(self.pmask),
            "goal_text": t(self.goal), "text_valid": t(np.array(True)),
            "store_id": t(np.array(self.sid)), "outcome": t(np.array(1)),  # condition on success
            "grid_hw": self.grid_hw}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            x = self.policy.sample(b, n - 1, n_steps=self.flow_steps)
        ch = x.float().cpu().numpy() * self.cs + self.cm                 # (1, H, A)
        ch[:, :, ~self.amask] = 0
        return ch[0]


# ---------------------------------------------------------------- recording (replay sets)
@dataclass
class Recorder:
    """Per-episode record of what the policy saw and did, so that old-task data can be replayed
    without the simulator. Each clip step t keeps the teacher state S / tokens TOK, the normalised
    proprio P and the executed clip-step action ACT; CHT lists the clip steps where the policy decided
    and CH the chunk it sampled there."""
    S: list = field(default_factory=list)
    TOK: list = field(default_factory=list)
    P: list = field(default_factory=list)
    ACT: list = field(default_factory=list)
    CH: list = field(default_factory=list)
    CHT: list = field(default_factory=list)

    def observe(self, agent: Agent, executed: np.ndarray | None) -> None:
        if executed is not None and self.ACT:
            self.ACT[-1] = np.asarray(executed, np.float32)
        h = agent.hist[-1]
        self.S.append(h["s"].numpy().astype(np.float16))
        self.TOK.append(h["tok"].numpy().astype(np.float16))
        self.P.append(np.asarray(h["p"], np.float32))
        self.ACT.append(np.zeros(len(agent.amask), np.float32))

    def decide(self, chunk: np.ndarray) -> None:
        self.CHT.append(len(self.S) - 1)
        self.CH.append(np.asarray(chunk, np.float32))

    def save(self, path: str, agent: Agent, task: int, ep: int, success: bool, steps: int) -> None:
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, S=np.stack(self.S), TOK=np.stack(self.TOK), P=np.stack(self.P),
                            ACT=np.stack(self.ACT), CAM=np.asarray(agent.cam_ok), GOAL=agent.goal.copy(),
                            task=task, ep=ep, success=bool(success), steps=int(steps),
                            CHT=np.asarray(self.CHT), CH=np.stack(self.CH))
        os.replace(tmp, path)


# ---------------------------------------------------------------- one episode
def run_episode(env, agent: Agent, instruction: str, init_state: np.ndarray, max_steps: int,
                execute: int = 8, kp: float = 1.0, recorder: Recorder | None = None,
                frame_hook=None) -> tuple[bool, int]:
    """Roll out one episode from `init_state`. Returns (success, control steps). frame_hook(obs) is
    called at every clip step (video recording)."""
    assert execute % 4 == 0, "--execute must be a whole number of clip steps (4 control steps)"
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):  # let objects settle (as the LIBERO evaluations do)
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    agent.reset(instruction)
    agent.observe(obs, None)
    if recorder is not None:
        recorder.observe(agent, None)
    if frame_hook is not None:
        frame_hook(obs)
    p_prev, R_prev = eef(obs)
    done, t = False, 0
    while t < max_steps and not done:
        plan = agent.act()
        if recorder is not None:
            recorder.decide(plan)
        p0, R0 = eef(obs)
        tp, tR, tg = chunk_targets(p0, R0, plan, CHUNK_HZ, execute)
        for i in range(execute):
            obs, _, d_, _ = env.step(servo(obs, tp[i], tR[i], tg[i], kp))
            done |= bool(d_)
            t += 1
            if t % 4 == 0 and not done:  # a clip step (0.2 s) has passed
                p, R = eef(obs)
                a = np.zeros(len(agent.amask), np.float32)
                a[:3] = p - p_prev
                a[3:6] = rotvec_between(R_prev[None], R[None])[0]
                a[6] = tg[i]
                p_prev, R_prev = p, R
                agent.observe(obs, a)
                if recorder is not None:
                    recorder.observe(agent, a)
                if frame_hook is not None:
                    frame_hook(obs)
            if done:
                break
    return done, t


def load_suite(name: str):
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[name]()


def task_env(suite, task_id: int):
    from libero.libero import get_libero_path
    task = suite.get_task(task_id)
    env = make_env(os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file))
    return task, env


def write_json(path: str, obj: Any) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
