"""Train/test splitting, grouped by signer where possible."""
from __future__ import annotations

import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from signlang.config import RANDOM_SEED
from signlang.data.loading import Dataset


def split_dataset(ds: Dataset, train_size: float = 0.75, seed: int = RANDOM_SEED,
                  holdout_signers: Optional[Sequence[str]] = None
                  ) -> Tuple[Dataset, Dataset, str]:
    """Return (train, test, strategy).

    * ``holdout_signers`` given -> those signers form the test set.
    * >= 2 signers -> GroupShuffleSplit so no signer appears on both sides.
    * 1 signer -> stratified random split, with a warning (no cross-signer
      generalisation can be measured).
    """
    idx = np.arange(len(ds))
    signers = np.unique(ds.signers)

    if holdout_signers:
        mask = np.isin(ds.signers, list(holdout_signers))
        if not mask.any() or mask.all():
            raise ValueError("holdout_signers must select some, but not all, rows")
        train_idx, test_idx, strategy = idx[~mask], idx[mask], "holdout-signers"
    elif len(signers) >= 2:
        gss = GroupShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
        train_idx, test_idx = next(gss.split(idx, ds.y, groups=ds.signers))
        strategy = "group-by-signer"
    else:
        warnings.warn("only one signer found; using a stratified random split, "
                      "results do not measure generalisation to new signers")
        stratify = ds.y if np.bincount(ds.y).min() >= 2 else None
        train_idx, test_idx = train_test_split(
            idx, train_size=train_size, random_state=seed, stratify=stratify)
        strategy = "stratified-random"

    return _subset(ds, train_idx), _subset(ds, test_idx), strategy


def _subset(ds: Dataset, idx: np.ndarray) -> Dataset:
    return Dataset(ds.X[idx], ds.y[idx], ds.signers[idx], ds.sources)
