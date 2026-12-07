"""Training-time augmentation (never apply to the test split).

Operates on the *preprocessed* feature vectors, so it needs no raw frames.
"""
from __future__ import annotations

import numpy as np

from signlang.config import RANDOM_SEED, TIME_STEPS


def _renorm_keypoints(pts: np.ndarray) -> np.ndarray:
    peak = np.abs(pts).reshape(len(pts), -1).max(axis=1)
    peak[peak == 0] = 1.0
    return pts / peak[:, None, None]


def augment_keypoints(X: np.ndarray, y: np.ndarray, copies: int = 1,
                      max_rotation_deg: float = 10.0, scale_range: float = 0.1,
                      noise_std: float = 0.01, seed: int = RANDOM_SEED):
    """Rotate/scale/jitter landmark vectors; returns originals + augmented copies."""
    rng = np.random.default_rng(seed)
    pts = X.reshape(len(X), -1, 2)
    outs, labels = [X], [y]
    for _ in range(copies):
        theta = np.deg2rad(rng.uniform(-max_rotation_deg, max_rotation_deg, len(X)))
        c, s = np.cos(theta), np.sin(theta)
        rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (n,2,2)
        aug = np.einsum("nij,npj->npi", rot, pts)
        aug = aug * rng.uniform(1 - scale_range, 1 + scale_range, (len(X), 1, 1))
        aug = aug + rng.normal(0, noise_std, aug.shape)
        aug[:, 0, :] = 0.0                       # wrist stays the origin
        aug = _renorm_keypoints(aug)
        outs.append(aug.reshape(len(X), -1).astype(np.float32)); labels.append(y)
    return np.concatenate(outs), np.concatenate(labels)


def augment_point_history(X: np.ndarray, y: np.ndarray, copies: int = 1,
                          noise_std: float = 0.002, scale_range: float = 0.1,
                          seed: int = RANDOM_SEED):
    """Scale and jitter trajectories; the first point stays at the origin."""
    rng = np.random.default_rng(seed)
    outs, labels = [X], [y]
    for _ in range(copies):
        pts = X.reshape(len(X), TIME_STEPS, 2)
        aug = pts * rng.uniform(1 - scale_range, 1 + scale_range, (len(X), 1, 1))
        aug = aug + rng.normal(0, noise_std, aug.shape)
        aug = aug - aug[:, :1, :]
        outs.append(aug.reshape(len(X), -1).astype(np.float32)); labels.append(y)
    return np.concatenate(outs), np.concatenate(labels)
