"""The model-agnostic surprise interface and its backends.

Everything downstream (bench, reward, memory, viewer) sees only `Trace`s, so a model is swapped by
naming a different backend in a config.
"""

from automat.surprise.base import Clip, SurpriseModel, Trace
from automat.surprise.registry import available, create

__all__ = ["Clip", "SurpriseModel", "Trace", "available", "create"]
