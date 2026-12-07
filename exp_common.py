"""Corpus definition shared by all experiments."""
from pegasynth import generate_app

CORPUS = [(t, s, 'base') for t in 'SML' for s in range(10)] + [('M', 100 + s, 'deep') for s in range(10)]


def load(tier, seed, regime):
    return generate_app(tier, seed, regime=regime)
