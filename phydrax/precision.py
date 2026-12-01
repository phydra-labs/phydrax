#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Canonical precision formats, evidence, bounded rewriting, and selection."""

from importlib import import_module
from typing import Any, TYPE_CHECKING

from ._dtype_names import __all__ as _dtype_all
from ._jax_config import process_numerics
from ._precision import __all__ as _format_all
from ._precision_rewrite import __all__ as _rewrite_all


if TYPE_CHECKING:
    from ._dtype_names import (
        accumulation_dtype_for as accumulation_dtype_for,
        complex_precision_dtype as complex_precision_dtype,
        ComplexPrecisionDType as ComplexPrecisionDType,
        format_embeds as format_embeds,
        is_precision_dtype as is_precision_dtype,
        join_precision_dtype as join_precision_dtype,
        precision_dtype_name as precision_dtype_name,
        real_precision_dtype_name as real_precision_dtype_name,
        RealPrecisionDType as RealPrecisionDType,
        ScalarPrecisionDType as ScalarPrecisionDType,
        strictly_narrower as strictly_narrower,
    )
    from ._precision import (
        dequantize_mx as dequantize_mx,
        MicroscaledArray as MicroscaledArray,
        MicroscalingElementFormat as MicroscalingElementFormat,
        MicroscalingFormat as MicroscalingFormat,
        precision_itemsize as precision_itemsize,
        PrecisionEvidenceEnvelope as PrecisionEvidenceEnvelope,
        PrecisionFormat as PrecisionFormat,
        PrecisionRequest as PrecisionRequest,
        PrecisionResolution as PrecisionResolution,
        PrecisionResourceAssumptions as PrecisionResourceAssumptions,
        PrecisionRole as PrecisionRole,
        quantize_mx as quantize_mx,
    )
    from ._precision_rewrite import (
        execute_precision_rewrite as execute_precision_rewrite,
        PrecisionRewritePlan as PrecisionRewritePlan,
        PrecisionRewritePolicy as PrecisionRewritePolicy,
        PrecisionRewriteRule as PrecisionRewriteRule,
        PrecisionSelectionCandidate as PrecisionSelectionCandidate,
        PrecisionSelectionEvidence as PrecisionSelectionEvidence,
        PrecisionSelectionPolicy as PrecisionSelectionPolicy,
        prepare_precision_rewrite as prepare_precision_rewrite,
        prepare_precision_selection as prepare_precision_selection,
        PreparedPrecisionSelection as PreparedPrecisionSelection,
    )


_FACADE_EXPORT_MODULES = ("._dtype_names", "._precision", "._precision_rewrite")


def __getattr__(name: str) -> Any:
    with process_numerics():
        for module_name in reversed(_FACADE_EXPORT_MODULES):
            module = import_module(module_name, __package__)
            if name in module.__all__:
                value = getattr(module, name)
                globals()[name] = value
                return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = sorted({*_dtype_all, *_format_all, *_rewrite_all})
