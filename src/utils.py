"""Small helpers shared by all modules."""
import random

import numpy as np

SEED = 42


def set_global_seed(seed=SEED):
    """Seed Python's and NumPy's random number generators."""
    random.seed(seed)
    np.random.seed(seed)
