"""Native differentiable manifold learning with explicit hard topology contracts."""

from ._common import build_neighbor_graph, ManifoldDiagnostics, NeighborhoodGraph
from ._diffusion import (
    ConnectionFrameMode,
    ConnectionSpectralEmbeddingModel,
    ConnectionSpectralEmbeddingRecipe,
    DiffusionMapModel,
    DiffusionMapRecipe,
)
from ._lle import (
    LLEVariant,
    LocallyLinearEmbeddingModel,
    LocallyLinearEmbeddingRecipe,
)
from ._spectral import (
    IsomapModel,
    IsomapRecipe,
    MDSMethod,
    MultidimensionalScalingModel,
    MultidimensionalScalingRecipe,
    SpectralEmbeddingModel,
    SpectralEmbeddingRecipe,
)
from ._stochastic import (
    FuzzyGraphEmbeddingModel,
    FuzzyGraphEmbeddingRecipe,
    TSNEModel,
    TSNERecipe,
)


__all__ = [
    "ConnectionFrameMode",
    "ConnectionSpectralEmbeddingModel",
    "ConnectionSpectralEmbeddingRecipe",
    "DiffusionMapModel",
    "DiffusionMapRecipe",
    "FuzzyGraphEmbeddingModel",
    "FuzzyGraphEmbeddingRecipe",
    "IsomapModel",
    "IsomapRecipe",
    "LLEVariant",
    "LocallyLinearEmbeddingModel",
    "LocallyLinearEmbeddingRecipe",
    "MDSMethod",
    "ManifoldDiagnostics",
    "MultidimensionalScalingModel",
    "MultidimensionalScalingRecipe",
    "NeighborhoodGraph",
    "SpectralEmbeddingModel",
    "SpectralEmbeddingRecipe",
    "TSNEModel",
    "TSNERecipe",
    "build_neighbor_graph",
]
