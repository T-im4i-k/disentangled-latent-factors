"""Fixed sending orders for an eligible campaign audience."""

import numpy as np


def random_order(eligible: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample recipients uniformly without replacement."""
    return rng.permutation(eligible)


def historical_rate_order(
    eligible: np.ndarray, training_rates: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Rank by prior opens per send, breaking ties uniformly at random."""
    shuffled = rng.permutation(eligible)
    return shuffled[np.argsort(-training_rates[shuffled], kind="stable")]
