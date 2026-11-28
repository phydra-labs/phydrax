#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Internal model archive codec package organized by scientific domain."""

from __future__ import annotations

from ..._model._archive_io import (
    _model_archive_content_id as _model_archive_content_id,
    _MODEL_ARRAYS as _MODEL_ARRAYS,
    _MODEL_KIND as _MODEL_KIND,
    _read_model_archive as _read_model_archive,
    _require_model_type as _require_model_type,
    _same_implicit_archive as _same_implicit_archive,
    _same_model_content as _same_model_content,
    _selected_model_subtree as _selected_model_subtree,
    _unaliased_recipe as _unaliased_recipe,
    _validate_archive_columns as _validate_archive_columns,
    _write_model_archive_recipe as _write_model_archive_recipe,
    model_archive_content_id as model_archive_content_id,
    MODEL_ARCHIVE_LIMITS as MODEL_ARCHIVE_LIMITS,
    read_model_archive as read_model_archive,
    read_model_archive_fields as read_model_archive_fields,
    read_model_artifact as read_model_artifact,
    write_model_archive as write_model_archive,
    write_model_artifact as write_model_artifact,
)
from ..._model._archive_registry import (
    _register_model_archive_types as _register_model_archive_types,
    restore_model_archive_value as restore_model_archive_value,
    RestoreContext as RestoreContext,
    RestoreFn as RestoreFn,
    RestoreHandler as RestoreHandler,
    TypeRegistrar as TypeRegistrar,
)
from ._adaptation import (
    mixed_adaptation_policy_recipe as mixed_adaptation_policy_recipe,
    restore_mixed_adaptation_policy as restore_mixed_adaptation_policy,
)
from ._discretization import (
    _hp_epoch_archive_recipe as _hp_epoch_archive_recipe,
    _restore_hp_epoch_archive_recipe as _restore_hp_epoch_archive_recipe,
    _restore_owner_local_dependencies as _restore_owner_local_dependencies,
    _restore_periodic_finite_element_transfer_root as _restore_periodic_finite_element_transfer_root,
    finite_element_field_banks_recipe as finite_element_field_banks_recipe,
    restore_finite_element_field_banks as restore_finite_element_field_banks,
)
from ._geometry import (
    _rebuild_compiled_analytic_geometry as _rebuild_compiled_analytic_geometry,
)
from ._layers import (
    _layer_core_accepted_lifecycle_recipes as _layer_core_accepted_lifecycle_recipes,
    _require_layer_adaptation_recipe_inputs as _require_layer_adaptation_recipe_inputs,
    _require_layer_endpoint_coordinate_origin as _require_layer_endpoint_coordinate_origin,
    _require_layer_result_recipe_inputs as _require_layer_result_recipe_inputs,
    _require_layer_root_transfer as _require_layer_root_transfer,
    _restore_layer_column as _restore_layer_column,
    _restore_layer_core_accepted_adaptation as _restore_layer_core_accepted_adaptation,
    _restore_layer_core_accepted_lifecycle as _restore_layer_core_accepted_lifecycle,
    _restore_layer_core_accepted_result as _restore_layer_core_accepted_result,
    _restore_layer_core_computed_root as _restore_layer_core_computed_root,
    _restore_layer_geometry_transition as _restore_layer_geometry_transition,
    _restore_layer_overlap as _restore_layer_overlap,
    layer_core_accepted_adaptation_recipe as layer_core_accepted_adaptation_recipe,
    layer_core_accepted_result_recipe as layer_core_accepted_result_recipe,
    layer_core_authoring_recipe as layer_core_authoring_recipe,
    restore_boundary_layer_state as restore_boundary_layer_state,
    restore_layer_core_accepted_adaptation as restore_layer_core_accepted_adaptation,
    restore_layer_core_accepted_result as restore_layer_core_accepted_result,
    restore_layer_core_authoring as restore_layer_core_authoring,
    restore_layer_core_root_geometry as restore_layer_core_root_geometry,
    restore_mapped_layer_core_boundary_source as restore_mapped_layer_core_boundary_source,
)
from ._meshing import (
    restore_native_cad_association_authority as restore_native_cad_association_authority,
)
from ._overset_motion import (
    overset_registration_recipe as overset_registration_recipe,
    planar_motion_advance_recipe as planar_motion_advance_recipe,
    restore_overset_registration as restore_overset_registration,
    restore_planar_motion_advance as restore_planar_motion_advance,
)


__all__ = [
    "layer_core_accepted_adaptation_recipe",
    "restore_layer_core_accepted_adaptation",
    "layer_core_accepted_result_recipe",
    "restore_layer_core_accepted_result",
    "restore_layer_core_root_geometry",
    "overset_registration_recipe",
    "restore_overset_registration",
    "planar_motion_advance_recipe",
    "restore_planar_motion_advance",
    "model_archive_content_id",
    "mixed_adaptation_policy_recipe",
    "restore_mixed_adaptation_policy",
    "finite_element_field_banks_recipe",
    "restore_finite_element_field_banks",
    "layer_core_authoring_recipe",
    "restore_layer_core_authoring",
    "read_model_archive",
    "read_model_archive_fields",
    "read_model_artifact",
    "write_model_archive",
    "write_model_artifact",
]
