#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Sparse polynomial systems, exact grading evidence, and root lowering."""

from importlib import import_module
from typing import Any

from .._jax_config import process_numerics
from ._certification import (
    ExactRealRootInterval,
    isolate_univariate_real_roots,
    krawczyk_certificate,
    KrawczykCertificate,
    smale_alpha_certificate,
    SmaleAlphaCertificate,
)
from ._continuation import (
    PolynomialBranchEndpoint,
    PolynomialBranchResult,
    PolynomialBranchSegment,
    PolynomialBranchStop,
    track_polynomial_branch,
    verify_polynomial_branch,
    verify_polynomial_branch_membership,
)
from ._exact import (
    EliminateArguments,
    ExactCoefficientDomain,
    ExactPolynomialResult,
    ExactSparsePolynomialSystem,
    ExactSymbolicArguments,
    ExactSymbolicEvidence,
    ExactSymbolicOperation,
    ExactSymbolicPlan,
    ExactSymbolicResult,
    ExactSymbolicStatus,
    execute_exact_symbolic,
    GF,
    GroebnerBasisArguments,
    NormalFormArguments,
    plan_exact_symbolic,
    prepare_exact_symbolic,
    PreparedExactSymbolic,
    QQ,
    UnivariateDiscriminantArguments,
    UnivariateResultantArguments,
    ZZ,
)
from ._grading import (
    BezoutForecastKind,
    multihomogeneous_bezout_forecast,
    multihomogeneous_degrees,
    polynomial_degree_profile,
    PolynomialBezoutForecast,
    PolynomialDegreeProfile,
    PolynomialVariableGeometry,
    PolynomialVariableGroup,
    total_degree_bezout_forecast,
    total_degrees,
)
from ._isolated import __all__ as _isolated_all
from ._nonlinear import (
    ComplexPolynomialRootLowering,
    lower_complex_polynomial_root,
)
from ._positive_dimensional import __all__ as _positive_dimensional_all
from ._quotient import __all__ as _quotient_all
from ._symmetry import (
    analyze_exponent_lattice_scaling,
    ExponentLatticeScalingEvidence,
)
from ._system import PolynomialScaling, SparsePolynomialSupport, SparsePolynomialSystem


_FACADE_EXPORT_MODULES = ("._isolated", "._positive_dimensional", "._quotient")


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


__all__ = [
    "ExactRealRootInterval",
    "isolate_univariate_real_roots",
    "KrawczykCertificate",
    "krawczyk_certificate",
    "SmaleAlphaCertificate",
    "smale_alpha_certificate",
    "PolynomialBranchEndpoint",
    "PolynomialBranchResult",
    "PolynomialBranchSegment",
    "PolynomialBranchStop",
    "track_polynomial_branch",
    "verify_polynomial_branch",
    "verify_polynomial_branch_membership",
    "analyze_exponent_lattice_scaling",
    "BezoutForecastKind",
    "ComplexPolynomialRootLowering",
    "EliminateArguments",
    "ExactCoefficientDomain",
    "ExactPolynomialResult",
    "ExactSparsePolynomialSystem",
    "ExactSymbolicArguments",
    "ExactSymbolicEvidence",
    "ExactSymbolicOperation",
    "ExactSymbolicPlan",
    "ExactSymbolicResult",
    "ExactSymbolicStatus",
    "execute_exact_symbolic",
    "ExponentLatticeScalingEvidence",
    "GF",
    "GroebnerBasisArguments",
    "lower_complex_polynomial_root",
    "multihomogeneous_bezout_forecast",
    "multihomogeneous_degrees",
    "polynomial_degree_profile",
    "NormalFormArguments",
    "plan_exact_symbolic",
    "prepare_exact_symbolic",
    "PreparedExactSymbolic",
    "PolynomialBezoutForecast",
    "PolynomialDegreeProfile",
    "PolynomialScaling",
    "PolynomialVariableGeometry",
    "PolynomialVariableGroup",
    "QQ",
    "SparsePolynomialSupport",
    "SparsePolynomialSystem",
    "UnivariateDiscriminantArguments",
    "UnivariateResultantArguments",
    "ZZ",
    "total_degree_bezout_forecast",
    "total_degrees",
]
__all__ += [
    name
    for name in (*_positive_dimensional_all, *_quotient_all, *_isolated_all)
    if name not in __all__
]
