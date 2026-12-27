"""
regsolid_fw v3.12.0: Parametric Regular-Solid Subsea Xmas Tree Scene Geometry Generator & CFD Equivalence Framework.
"""
from .schema import (
    UNIT_SYSTEM,
    COORDINATE_FRAME,
    LODLevel,
    EnvelopeParams,
    CantileverPanelSpec,
    FlangeSpec,
    ValveSpec,
    FrameTopologyParams,
    AxialCoreParams,
    WingSlotSpec,
    MudmatParams,
    CompilePolicyParams,
    AssetControlSpec,
    resolve_length_scale,
)
from .ir import (
    CSGSceneIR,
    PrimitiveIR,
    SeabedCutoutIR,
    SemanticPortSpec,
    sanitize_file_stem,
    ensure_unique_sanitized_stems,
)
from .collision import (
    AuthorizedPortMateZone,
    audit_pair_3d_collision,
    min_surface_distance_between_meshes,
)
from .registry import ParametricAssetBase, register_asset, create_asset, list_registered_assets
from .validator import (
    validate_compiled_ir,
    measure_ir_and_mesh_min_feature_m,
    audit_cross_backend_geometry_consistency,
)
from .sampler import generate_halton_specs
from .presets import (
    VerticalXmasTreeAsset,
    HorizontalXmasTreeAsset,
    SubseaWellheadAsset,
    SubseaManifoldAsset,
    TerminationAssemblyAsset,
    PipelineEndManifoldAsset,
    RigidSpoolJumperAsset,
    SeabedFlowlineSpoolAsset,
    SeabedCableCorridorAsset,
)

from .kernel_csg import ZSlabExactCSG, count_self_intersections
from .field import (
    PlacedFieldUnit,
    connect_points_with_jumper,
    emit_whole_field_build123d_script,
    default_18unit_production_field,
    default_16unit_production_field,
    compile_and_audit_field,
    emit_whole_field_comsol_java,
    export_field_stl_bundle,
    save_field_layout_json,
    load_field_layout_json,
)
from .scene_generator import (
    SceneValidationPolicy,
    SceneLODPolicy,
    SceneUnitPlacement,
    PipelineLinkSpec,
    SubseaSceneSpec,
    SubseaTreeSceneGenerator,
    render_scene_engineering_preview,
)
from .backends.comsol_java import resolve_comsol_java_class_name
from .forchheimer import calibrate_forchheimer_c2
from .terrain import BathymetryField
from .importer import read_stl, read_binary_stl, import_dirty_mesh_to_spec
from .reference_cad import synthesize_detailed_dvxt_reference, compare_orthographic_silhouettes
from .cfd_harness import (
    run_4tier_dvxt_cfd_benchmark,
    run_cfd_grid_sensitivity_and_detailed_tree_study,
    build_rotated_c2_tensor_grid,
)

__version__ = "3.12.0"
__all__ = [
    "__version__",
    "UNIT_SYSTEM",
    "COORDINATE_FRAME",
    "LODLevel",
    "EnvelopeParams",
    "CantileverPanelSpec",
    "FlangeSpec",
    "ValveSpec",
    "FrameTopologyParams",
    "AxialCoreParams",
    "WingSlotSpec",
    "MudmatParams",
    "CompilePolicyParams",
    "AssetControlSpec",
    "resolve_length_scale",
    "CSGSceneIR",
    "PrimitiveIR",
    "SeabedCutoutIR",
    "SemanticPortSpec",
    "sanitize_file_stem",
    "ensure_unique_sanitized_stems",
    "AuthorizedPortMateZone",
    "audit_pair_3d_collision",
    "min_surface_distance_between_meshes",
    "ParametricAssetBase",
    "register_asset",
    "create_asset",
    "list_registered_assets",
    "validate_compiled_ir",
    "measure_ir_and_mesh_min_feature_m",
    "audit_cross_backend_geometry_consistency",
    "generate_halton_specs",
    "VerticalXmasTreeAsset",
    "HorizontalXmasTreeAsset",
    "SubseaWellheadAsset",
    "SubseaManifoldAsset",
    "TerminationAssemblyAsset",
    "PipelineEndManifoldAsset",
    "RigidSpoolJumperAsset",
    "SeabedFlowlineSpoolAsset",
    "SeabedCableCorridorAsset",
    "ZSlabExactCSG",
    "count_self_intersections",
    "PlacedFieldUnit",
    "connect_points_with_jumper",
    "emit_whole_field_build123d_script",
    "default_18unit_production_field",
    "default_16unit_production_field",
    "compile_and_audit_field",
    "emit_whole_field_comsol_java",
    "export_field_stl_bundle",
    "save_field_layout_json",
    "load_field_layout_json",
    "SceneValidationPolicy",
    "SceneLODPolicy",
    "SceneUnitPlacement",
    "PipelineLinkSpec",
    "SubseaSceneSpec",
    "SubseaTreeSceneGenerator",
    "render_scene_engineering_preview",
    "resolve_comsol_java_class_name",
    "calibrate_forchheimer_c2",
    "BathymetryField",
    "read_stl",
    "read_binary_stl",
    "import_dirty_mesh_to_spec",
    "synthesize_detailed_dvxt_reference",
    "compare_orthographic_silhouettes",
    "run_4tier_dvxt_cfd_benchmark",
    "run_cfd_grid_sensitivity_and_detailed_tree_study",
    "build_rotated_c2_tensor_grid",
]
