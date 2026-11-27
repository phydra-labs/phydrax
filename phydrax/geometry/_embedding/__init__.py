#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Global cell embedding certification package."""

from __future__ import annotations

from .._embedding_state import EmbeddingCounts, MeshEmbeddingWitness
from .._mesh_certificates import MeshCertificateStatus
from ._certificate import (
    certify_global_embedding,
    GlobalEmbeddingCertificate,
    ValidatedGlobalEmbedding,
)
from ._strata import cell_global_ids


__all__ = [
    "EmbeddingCounts",
    "GlobalEmbeddingCertificate",
    "MeshCertificateStatus",
    "MeshEmbeddingWitness",
    "ValidatedGlobalEmbedding",
    "cell_global_ids",
    "certify_global_embedding",
]
