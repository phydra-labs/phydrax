#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from pathlib import Path

import pytest

from phydrax.qualification import builtin_capability_catalog
from tools.check_capability_consistency import (
    _read_manifest,
    capability_consistency_errors,
)


def test_checked_capability_inventory_matches_canonical_catalog() -> None:
    root = Path(__file__).parents[2]

    errors = capability_consistency_errors(
        root,
        builtin_capability_catalog(),
        inventory=Path("docs/data/capabilities.json"),
        portfolios=Path("docs/data/application_portfolios.json"),
    )

    assert errors == ()


@pytest.mark.parametrize("second", [1, 2], ids=["equal", "conflicting"])
def test_capability_manifest_refuses_duplicate_nested_claim(
    tmp_path: Path, second: int
) -> None:
    path = tmp_path / "claims.json"
    path.write_text('{"science":{"thermal":1,"thermal":' + str(second) + "}}")
    with pytest.raises(ValueError, match=r"claims\.json: .*'thermal'"):
        _read_manifest(path)


def test_capability_manifests_keep_independently_scoped_claims(tmp_path: Path) -> None:
    path = tmp_path / "claims.json"
    path.write_text('{"a":{"thermal":1},"b":{"thermal":2}}')
    assert _read_manifest(path) == {"a": {"thermal": 1}, "b": {"thermal": 2}}
