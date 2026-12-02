"""Phydrax-native Adam with precise moments and explicit dtype conversion."""

from __future__ import annotations

from ._transformation import _adam_core, GradientTransformation


def adam(
    learning_rate: float, /, *, b1: float = 0.9, b2: float = 0.999, eps: float = 1.0e-8
) -> GradientTransformation:
    """Adam with at least float32 moments and updates in the input leaf dtype."""
    return _adam_core(learning_rate, b1=b1, b2=b2, eps=eps, weight_decay=0.0)


__all__ = ["adam"]
