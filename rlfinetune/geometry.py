"""Rotation helpers (axis-angle <-> matrices) for the unified action space."""

import numpy as np


def rv2m(r: np.ndarray) -> np.ndarray:
    """Axis-angle vectors (K, 3) -> rotation matrices (K, 3, 3)."""
    r = np.asarray(r, np.float64)
    th = np.linalg.norm(r, axis=1)
    k = r / np.maximum(th, 1e-12)[:, None]
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - np.transpose(K, (0, 2, 1))
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def rotvec_between(R0: np.ndarray, R1: np.ndarray) -> np.ndarray:
    """Axis-angle r with R1 = rv2m(r) @ R0 (world-frame rotation), batched (K, 3, 3)."""
    D = R1 @ np.transpose(R0, (0, 2, 1))
    cos = np.clip((np.trace(D, axis1=1, axis2=2) - 1) / 2, -1, 1)
    ang = np.arccos(cos)
    v = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1)
    s = np.sin(ang)
    scale = np.where(s > 1e-6, ang / (2 * np.maximum(s, 1e-12)), 0.5)
    return v * scale[:, None]


def quat2m(q: np.ndarray) -> np.ndarray:
    """robosuite quaternion (x, y, z, w) -> rotation matrix."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
