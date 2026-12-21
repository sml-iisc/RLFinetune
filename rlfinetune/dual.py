"""The value-constraint controller of VAA-R.

Constraint: the old-task success J_old(theta) of the *current* policy must not fall more than eta
below the reference policy's J_ref (measured on the same tasks):  J_ref - J_old(theta) <= eta.
J_old is the success rate of the newest episodes of the rollout pool (real environment returns of
recent snapshots of theta); J_ref is the base policy's per-task success (a JSON {task: success}).
The Lagrangian is handled on the replay share: the training loss is

    (1 - rho) * L_flow(new-task demos) + rho * L_flow(replay set),

and the dual step moves rho with the constraint violation,

    rho <- clip(rho + rho_lr * (J_ref - J_old - eta), rho_min, rho_max).

Replay enters as flow matching on the reference policy's own successful old-task chunks: no value
function, projection or distillation target is needed.
"""

import json
from dataclasses import dataclass

import numpy as np


@dataclass
class ReplayDual:
    ref_json: str
    eta: float = 0.05
    rho: float = 0.5
    rho_lr: float = 1.0
    rho_min: float = 0.1
    rho_max: float = 0.9
    fixed: bool = False   # True: constant rho (no dual)

    def __post_init__(self) -> None:
        with open(self.ref_json) as f:
            self.ref = {int(k): float(v) for k, v in json.load(f).items()}

    def update(self, tasks: np.ndarray, success: np.ndarray) -> dict[str, float]:
        """One dual step from a window of pool episodes (their tasks and success flags)."""
        j_ref = float(np.mean([self.ref[int(t)] for t in tasks]))
        j_old = float(np.mean(success))
        violation = j_ref - j_old - self.eta
        if not self.fixed:
            self.rho = float(np.clip(self.rho + self.rho_lr * violation, self.rho_min, self.rho_max))
        return {"J_ref": j_ref, "J_old": j_old, "violation": violation, "rho": self.rho}
