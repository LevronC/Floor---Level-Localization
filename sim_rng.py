"""Reproducible RNG for Monte Carlo sweeps."""

import random


def seed_sweep_trial(base_seed, cell_index, trial_index):
    """Deterministic seed per grid cell and trial (base_seed=None skips seeding)."""
    if base_seed is None:
        return
    random.seed(base_seed + cell_index * 10_007 + trial_index * 7919)
