"""Native meshing sources, controls, and plans, loaded only when requested."""

from typing import TYPE_CHECKING

from ..._deferred_exports import deferred_exports


_DEFERRED_EXPORTS = {
    "NativeCurveSource": "._native_sources",
    "NativeImplicitSource": "._native_sources",
    "NativeLayerCoreSource": "._native_sources",
    "NativeMappedHexSource": "._native_sources",
    "NativeMeshingOptions": "._native_options",
    "NativeMeshingPlan": "._native",
    "NativeMeshingProvider": "._native",
    "NativeMeshingRoute": "._native_options",
    "NativeMeshingSource": "._native_source_type",
    "NativePeriodicSource": "._native_periodic",
    "NativePlanarSource": "._native_sources",
    "NativePlcSource": "._native_sources",
    "NativePolyhedralSource": "._native_sources",
    "NativeStructuredSource": "._native_sources",
    "NativeSurfaceSchedule": "._native_schedules",
    "NativeSweepSource": "._native_sources",
}

__all__ = list(_DEFERRED_EXPORTS)
__getattr__, __dir__ = deferred_exports(__name__, globals(), _DEFERRED_EXPORTS)


if TYPE_CHECKING:
    from ._native import (
        NativeMeshingPlan as NativeMeshingPlan,
        NativeMeshingProvider as NativeMeshingProvider,
    )
    from ._native_options import (
        NativeMeshingOptions as NativeMeshingOptions,
        NativeMeshingRoute as NativeMeshingRoute,
    )
    from ._native_periodic import NativePeriodicSource as NativePeriodicSource
    from ._native_schedules import NativeSurfaceSchedule as NativeSurfaceSchedule
    from ._native_source_type import NativeMeshingSource as NativeMeshingSource
    from ._native_sources import (
        NativeCurveSource as NativeCurveSource,
        NativeImplicitSource as NativeImplicitSource,
        NativeLayerCoreSource as NativeLayerCoreSource,
        NativeMappedHexSource as NativeMappedHexSource,
        NativePlanarSource as NativePlanarSource,
        NativePlcSource as NativePlcSource,
        NativePolyhedralSource as NativePolyhedralSource,
        NativeStructuredSource as NativeStructuredSource,
        NativeSweepSource as NativeSweepSource,
    )
