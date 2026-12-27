"""
Whole-Field Multi-Asset Scene Composer (`FieldSceneComposer`) (`P0-01`, `P1-01`, `P1-02`, `P1-04`, `P1-08`, `P1-10`, `P1-11`, `P2-01`, `P2-02`, `P2-05`, `P2-06`).

Upgrades in v3.12.0:
1. Subdivision of seated `LOD-3` meshes on uneven beds, followed by independent
   support, gap, burial and topology checks on the resulting geometry (`P1-01`).
2. Mesh-triangle-based 3D overhead jumper clearance across BOTH seabed and crossed seated equipment
   across `LOD-1`, `LOD-2`, and `LOD-3` (eliminating `buffer(-1.2)` empty polygon & `spreader_clamp`
   blind spots) (`P1-04`).
3. 3D collision and sampled volumetric overlap audit via `collision.py` (`audit_pair_3d_collision`) with
   support for `AuthorizedPortMateZone` (`P1-08`, `P0-01`).
4. Cross-version COMSOL Java `Copy` + `keep=false` porous trimming (eliminating `keepAdd || keepSubtracted`
   ambiguity in COMSOL 6.0) + dynamic `spfTag` density binding (`P1-10`).
5. `build_whole_field_step.py` with `* M` (`1000.0 mm/m`) OpenCASCADE meter scaling, 3D lofted undulating
   bathymetry cutter (replacing flat `50x50x20` box), separate solid/porous/bathymetry STEP files, and
   `import_step` roundtrip verification (`P1-02`, `P1-11`).
6. `default_16unit_production_field` returns true 16-unit core field (with `DeprecationWarning`), `units=[]`
   raises `ValueError`, duplicate sanitized stems raise `ValueError`, and JSON outputs use relative paths
   (`P2-01`, `P2-02`, `P2-05`, `P2-06`).
"""
import copy
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import warnings
import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon, box as shp_box
from shapely.affinity import rotate as shp_rotate, translate as shp_translate
from shapely.ops import unary_union

from .schema import AssetControlSpec
from .ir import ensure_unique_sanitized_stems, sanitize_file_stem
from .registry import create_asset
from .presets import (
    VerticalXmasTreeAsset,
    SubseaManifoldAsset,
    TerminationAssemblyAsset,
    RigidSpoolJumperAsset,
    SeabedCableCorridorAsset,
)
from .terrain import (
    BathymetryField,
    subdivide_mesh_max_edge,
    audit_seated_mesh_seabed_conformality,
    _vertical_overlay,
)
from .collision import AuthorizedPortMateZone, audit_pair_3d_collision
from .kernel_manifold import audit_manifold
from .kernel_csg import count_self_intersections
from .validator import validate_compiled_ir
from .backends.comsol_java import emit_comsol_java_method, sanitize_java_identifier
from .backends.step_build123d import STEP_RUNTIME_SOURCE

BATHY_GRID_NX = 97
BATHY_GRID_NY = 73


@dataclass
class PlacedFieldUnit:
    unit_id: str
    spec: AssetControlSpec
    x_m: float
    y_m: float
    yaw_deg: float = 0.0
    is_jumper: bool = False
    lod_override: Optional[str] = None


def connect_points_with_jumper(
    unit_id: str,
    spec_id: str,
    p_start_xy: Tuple[float, float],
    p_end_xy: Tuple[float, float],
    hub_z_start_m: Optional[float] = None,
    hub_z_end_m: Optional[float] = None,
    bridge_elevation_z_m: Optional[float] = None,
    pipe_diameter_m: float = 0.24,
    pipe_count: int = 3,
    enable_end_flanges: bool = False,
    lod_override: Optional[str] = None,
) -> PlacedFieldUnit:
    """Computes exact midpoint, span length, and ENU yaw angle connecting two subsea tie-in porches."""
    dx = float(p_end_xy[0] - p_start_xy[0])
    dy = float(p_end_xy[1] - p_start_xy[1])
    span = round(math.hypot(dx, dy), 5)
    cx = round(0.5 * (p_start_xy[0] + p_end_xy[0]), 5)
    cy = round(0.5 * (p_start_xy[1] + p_end_xy[1]), 5)
    yaw = round(math.degrees(math.atan2(dy, dx)), 4)
    sp = RigidSpoolJumperAsset.default_spec(spec_id, span_m=span)
    sp.custom_params["pipe_diameter_m"] = round(float(pipe_diameter_m), 5)
    sp.custom_params["pipe_count"] = int(pipe_count)
    if enable_end_flanges:
        sp.custom_params["enable_end_flanges"] = True
    if hub_z_start_m is not None:
        sp.custom_params["hub_anchor_z_left_m"] = round(float(hub_z_start_m), 5)
    if hub_z_end_m is not None:
        sp.custom_params["hub_anchor_z_right_m"] = round(float(hub_z_end_m), 5)
    if bridge_elevation_z_m is not None:
        sp.custom_params["bridge_elevation_z_m"] = round(float(bridge_elevation_z_m), 5)
    return PlacedFieldUnit(
        unit_id=unit_id,
        spec=sp,
        x_m=cx,
        y_m=cy,
        yaw_deg=yaw,
        is_jumper=True,
        lod_override=lod_override,
    )


def default_18unit_production_field() -> List[PlacedFieldUnit]:
    return [
        PlacedFieldUnit("DVXT-A1", VerticalXmasTreeAsset.default_spec("DVXT_A1"), -18.0, 14.0, 0.0),
        PlacedFieldUnit("DVXT-A2", VerticalXmasTreeAsset.default_spec("DVXT_A2"),   0.0, 14.0, 0.0),
        PlacedFieldUnit("DVXT-A3", VerticalXmasTreeAsset.default_spec("DVXT_A3"),  18.0, 14.0, 180.0),
        PlacedFieldUnit("DVXT-A4", VerticalXmasTreeAsset.default_spec("DVXT_A4"),  36.0, 14.0, 180.0),
        PlacedFieldUnit("MAN-N1",  SubseaManifoldAsset.default_spec("MAN_N1"),      9.0,  0.0, 0.0),
        PlacedFieldUnit("UTA-W1",  TerminationAssemblyAsset.default_spec("UTA_W1"), -26.0, 0.0, 90.0),
        PlacedFieldUnit("DVXT-B1", VerticalXmasTreeAsset.default_spec("DVXT_B1"), -18.0, -18.0, 0.0),
        PlacedFieldUnit("DVXT-B2", VerticalXmasTreeAsset.default_spec("DVXT_B2"),   0.0, -18.0, 0.0),
        PlacedFieldUnit("DVXT-B3", VerticalXmasTreeAsset.default_spec("DVXT_B3"),  18.0, -18.0, 180.0),
        PlacedFieldUnit("DVXT-B4", VerticalXmasTreeAsset.default_spec("DVXT_B4"),  36.0, -18.0, 180.0),
        PlacedFieldUnit("MAN-S1",  SubseaManifoldAsset.default_spec("MAN_S1"),      9.0, -32.0, 0.0),
        PlacedFieldUnit("UTA-E1",  TerminationAssemblyAsset.default_spec("UTA_E1"), 46.0, -16.0, -90.0),
        connect_points_with_jumper("JMP-N1", "JMP_N1", (1.55, 12.65), (7.20, 2.45)),
        connect_points_with_jumper("JMP-N2", "JMP_N2", (10.80, 2.45), (16.45, 12.65)),
        connect_points_with_jumper("JMP-S1", "JMP_S1", (1.55, -19.35), (7.20, -29.55)),
        connect_points_with_jumper("JMP-S2", "JMP_S2", (10.80, -29.55), (16.45, -19.35)),
        PlacedFieldUnit("CBL-W1",  SeabedCableCorridorAsset.default_spec("CBL_W1", length_m=14.0), -11.0, 0.0, 0.0),
        PlacedFieldUnit("CBL-E1",  SeabedCableCorridorAsset.default_spec("CBL_E1", length_m=14.0), 27.0, -9.0, 0.0),
    ]


def default_16unit_production_field(include_cable_corridors: bool = False) -> List[PlacedFieldUnit]:
    """
    Returns the core 16-unit production cluster (8 DVXTs + 2 Manifolds + 2 UTAs + 4 Jumpers),
    excluding the 2 peripheral cable-berm corridors (`CBL-W1`, `CBL-E1`) unless `include_cable_corridors=True` (`P2-01`).
    """
    warnings.warn(
        "default_16unit_production_field() now returns the true 16-unit core production cluster "
        "(without CBL-W1/CBL-E1); use default_18unit_production_field() for the full 18-unit field with cable berms.",
        DeprecationWarning,
        stacklevel=2,
    )
    all_18 = default_18unit_production_field()
    if include_cable_corridors:
        return all_18
    return [u for u in all_18 if u.unit_id not in ("CBL-W1", "CBL-E1")]


def _sample_rotated_footprint_seabed(
    terrain: BathymetryField, cx: float, cy: float, sx: float, sy: float, yaw_deg: float
) -> Tuple[float, float]:
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    nx_s = max(9, min(33, int(math.ceil(sx / 0.45)) + 1))
    ny_s = max(9, min(25, int(math.ceil(sy / 0.45)) + 1))
    lxs = np.linspace(-0.5 * sx, 0.5 * sx, nx_s)
    lys = np.linspace(-0.5 * sy, 0.5 * sy, ny_s)
    zs = []
    for lx in lxs:
        for ly in lys:
            wx = cx + float(lx) * ca - float(ly) * sa
            wy = cy + float(lx) * sa + float(ly) * ca
            zs.append(terrain.elevation(wx, wy))
    return min(zs), max(zs)


def _trim_lod3_porous_mesh_conformal(
    vw: np.ndarray,
    fw: np.ndarray,
    terrain: BathymetryField,
    domain_box_xy: Tuple[float, float, float, float],
    nx: int = BATHY_GRID_NX,
    ny: int = BATHY_GRID_NY,
    support_face_indices: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Conformally subdivides long XY triangles (`<= 0.35 m` edges) on a seated `LOD-3` porous domain
    and seats its lower skirt directly onto `terrain.discretized_elevation_array` (`P1-01`).
    Preserve pre-deformation bottom face indices for the independent support audit.
    """
    if terrain.is_flat():
        v_sub, f_sub = vw.copy(), fw.copy()
    else:
        v_sub, f_sub = subdivide_mesh_max_edge(vw, fw, max_xy_edge_m=0.35, max_passes=8)

    z_local_bed = terrain.discretized_elevation_array(v_sub[:, :2], domain_box_xy, nx=nx, ny=ny)
    z_bot = float(v_sub[:, 2].min())
    if support_face_indices is not None:
        support_face_indices.extend(np.flatnonzero(np.all(v_sub[f_sub, 2] <= z_bot + 1e-7, axis=1)).tolist())
    z_top = float(v_sub[:, 2].max())
    z_floor = np.maximum(z_bot, z_local_bed)
    if np.any(z_floor > z_bot + 1e-7):
        z_hinge = min(z_top, max(float(np.max(z_floor)) + 0.25, z_bot + 0.35))
        mask = v_sub[:, 2] < z_hinge
        s = (v_sub[mask, 2] - z_bot) / max(z_hinge - z_bot, 1e-6)
        v_sub[mask, 2] = z_floor[mask] + s * (z_hinge - z_floor[mask])
    return v_sub, f_sub


def emit_whole_field_comsol_java(
    unit_irs: List[Tuple[PlacedFieldUnit, Any, float]],
    domain_box_xy: Tuple[float, float, float, float] = (-55.0, 75.0, -50.0, 36.0),
    terrain: BathymetryField = None,
    max_structure_z_m: float = 8.5,
    class_name: str = "BuildWholeFieldCOMSOL",
    comsol_target_version: str = "6.4",
    include_standalone_main: bool = False,
) -> str:
    bf = terrain or BathymetryField()
    x0_d, x1_d, y0_d, y1_d = domain_box_xy
    sx_d, sy_d = round(x1_d - x0_d, 4), round(y1_d - y0_d, 4)
    cx_d, cy_d = round(0.5 * (x0_d + x1_d), 4), round(0.5 * (y0_d + y1_d), 4)
    cls_root = sanitize_java_identifier(class_name)
    comsol_target_version = str(comsol_target_version).strip()
    if comsol_target_version not in ("6.0", "6.2", "6.4", "cross_version"):
        raise ValueError(f"Unsupported COMSOL target: {comsol_target_version!r}")
    cross_ver = comsol_target_version != "6.4"

    g_xs = np.linspace(x0_d - 2.0, x1_d + 2.0, 35)
    g_ys = np.linspace(y0_d - 2.0, y1_d + 2.0, 25)
    z_grid = bf.elevation_grid(g_xs, g_ys)
    z_sub_bot = round(float(np.min(z_grid)) - 4.0, 3)
    z_sub_top = round(float(np.max(z_grid)) + 2.5, 3)
    sz_sub = round(z_sub_top - z_sub_bot, 3)
    cz_sub = round(0.5 * (z_sub_bot + z_sub_top), 3)
    z_probe_up = round(z_sub_top - 0.15, 3)

    p_x0, p_x1 = round(x0_d - 2.0, 4), round(x1_d + 2.0, 4)
    p_y0, p_y1 = round(y0_d - 2.0, 4), round(y1_d + 2.0, 4)
    z_expr = bf.comsol_z_expression("s1", "s2")

    z_top_default = round(max(12.95 if bf.is_flat() else 14.0, float(max_structure_z_m) + 5.5, z_sub_top + 4.0), 2)
    z_top_floor = round(max(float(max_structure_z_m) + 2.0, z_sub_top + 1.5), 2)

    lines = [
        f"// Auto-generated by regsolid_fw v3.12: Terrain-Seated Multi-LOD COMSOL ({comsol_target_version}) CFD Scene [Units: SI m, ENU]",
        "import com.comsol.model.*;",
        "import com.comsol.model.util.*;",
        "",
        f"public class {cls_root} {{",
    ]
    if cross_ver:
        # Safe cross-version Difference helper: ONLY ever consumes BOTH inputs (`keep=false` <-> `keepadd=false, keepsubtracted=false`),
        # using an explicit `Copy` of `subsoil_part` when preserving the tool is required (`P1-10` item 3)!
        lines.extend([
            "  private static void configureDifferenceConsumeBoth(GeomFeature diff) {",
            "    try {",
            '      diff.set("keepadd", false);',
            '      diff.set("keepsubtracted", false);',
            "    } catch (RuntimeException _comsol60PropertyFallback) {",
            '      diff.set("keep", false);',
            "    }",
            "  }",
            "",
        ])

    lines.extend([
        "  public static void buildAll(Model model, String compTag, String geomTag, String spfTag) {",
        f"    buildFluidDomainAndPhysics(model, compTag, geomTag, spfTag, {z_top_default});",
        "  }",
        "",
        "  public static void buildFluidDomainAndPhysics(Model model, String compTag, String geomTag, String spfTag, double zTop) {",
        f"    zTop = Math.max(zTop, {z_top_floor});",
        "    GeomSequence geom = model.component(compTag).geom(geomTag);",
        '    geom.lengthUnit("m");',
        '    java.util.List<String> previous = java.util.Arrays.asList(geom.objectNames());',
        "    // 1. Construct exact 3D underground subsoil cutter solid (bathymetry_seabed strictly wider than subsoil_raw!)",
        '    geom.create("bathymetry_seabed", "ParametricSurface");',
        f'    geom.feature("bathymetry_seabed").set("parmin1", {p_x0});',
        f'    geom.feature("bathymetry_seabed").set("parmax1", {p_x1});',
        f'    geom.feature("bathymetry_seabed").set("parmin2", {p_y0});',
        f'    geom.feature("bathymetry_seabed").set("parmax2", {p_y1});',
        f'    geom.feature("bathymetry_seabed").set("coord", new String[]{{"s1", "s2", "{z_expr}"}});',
        '    geom.create("subsoil_raw", "Block");',
        '    geom.feature("subsoil_raw").set("base", "center");',
        f'    geom.feature("subsoil_raw").set("size", new double[]{{{round(sx_d + 2.0, 4)}, {round(sy_d + 2.0, 4)}, {sz_sub}}});',
        f'    geom.feature("subsoil_raw").set("pos", new double[]{{{cx_d}, {cy_d}, {cz_sub}}});',
        '    geom.create("subsoil_part", "PartitionObjects");',
        '    geom.feature("subsoil_part").selection("input").set(new String[]{"subsoil_raw"});',
        '    geom.feature("subsoil_part").selection("tool").set(new String[]{"bathymetry_seabed"});',
        '    geom.feature("subsoil_part").set("keepinput", false);',
        '    geom.feature("subsoil_part").set("keeptool", false);',
        '    geom.create("upper_half_probe", "BallSelection");',
        '    geom.feature("upper_half_probe").set("entitydim", 3);',
        '    geom.feature("upper_half_probe").set("condition", "intersects");',
        f'    geom.feature("upper_half_probe").set("posx", {cx_d});',
        f'    geom.feature("upper_half_probe").set("posy", {cy_d});',
        f'    geom.feature("upper_half_probe").set("posz", {z_probe_up});',
        '    geom.feature("upper_half_probe").set("r", 0.30);',
        '    geom.create("del_subsoil_upper", "DeleteEntities");',
        '    geom.feature("del_subsoil_upper").selection("input").init(3);',
        '    geom.feature("del_subsoil_upper").selection("input").named("upper_half_probe");',
        '    geom.run("del_subsoil_upper");',
        '    java.util.List<String> soil = new java.util.ArrayList<String>(java.util.Arrays.asList(geom.objectNames()));',
        '    soil.removeAll(previous);',
        '    if (soil.size() != 1) throw new IllegalStateException("Expected one subsoil cutter, found " + soil);',
        '    String subsoilTag = soil.get(0);',
        "",
        "    // 2. Build all placed assets WITHOUT flat 2D WorkPlane baffles; shave underground roots off LOD-3 porous domains",
        "    java.util.List<String> cuttersAndObstacles = new java.util.ArrayList<String>();",
    ])
    helper_classes = []
    physics_lines = []
    force_tags = []
    for idx, (u, ir, seated_dz) in enumerate(unit_irs):
        cls_i = sanitize_java_identifier(f"Unit_{idx:02d}_{u.unit_id}")
        if cls_i == cls_root:
            cls_i = f"Helper_{cls_i}"
        helper_src = emit_comsol_java_method(ir, class_name=cls_i, datum_z=seated_dz)
        body = "\n".join(
            "  " + ln for ln in helper_src.splitlines()
            if not ln.startswith("import ") and not ln.startswith("// Auto-generated")
        ).replace(f"public class {cls_i}", f"public static class {cls_i}", 1)
        helper_classes.append(body)

        pfx = f"u{idx:02d}"
        lines.append(f'    String tag_{idx} = {cls_i}.buildGeometry(geom, "{pfx}", {u.x_m}, {u.y_m}, {u.yaw_deg}, false);')
        if ir.lod == "lod3":
            if not u.is_jumper:
                trim_tag = f"{pfx}_porous_trim"
                if cross_ver:
                    copy_tag = f"{pfx}_subsoil_tool_copy"
                    lines.extend([
                        f'    geom.create("{copy_tag}", "Copy");',
                        f'    geom.feature("{copy_tag}").selection("input").set(new String[]{{subsoilTag}});',
                        f'    geom.feature("{copy_tag}").set("keep", true);',
                        f'    geom.create("{trim_tag}", "Difference");',
                        f'    geom.feature("{trim_tag}").selection("input").set(new String[]{{tag_{idx}}});',
                        f'    geom.feature("{trim_tag}").selection("input2").set(new String[]{{"{copy_tag}"}});',
                        f'    configureDifferenceConsumeBoth(geom.feature("{trim_tag}"));',
                    ])
                else:
                    lines.extend([
                        f'    geom.create("{trim_tag}", "Difference");',
                        f'    geom.feature("{trim_tag}").selection("input").set(new String[]{{tag_{idx}}});',
                        f'    geom.feature("{trim_tag}").selection("input2").set(new String[]{{subsoilTag}});',
                        f'    geom.feature("{trim_tag}").set("keepadd", false);',
                        f'    geom.feature("{trim_tag}").set("keepsubtracted", true);',
                    ])
                lines.extend([
                    f'    geom.feature("{trim_tag}").set("intbnd", false);',
                    f'    geom.feature("{trim_tag}").set("selresult", "on");',
                    f'    geom.feature("{trim_tag}").set("selresultshow", "dom");',
                ])
                dom_ref = f'"{trim_tag}"'
            else:
                dom_ref = f"tag_{idx}"
            force_tags.append(f'"vf_{pfx}"')
            physics_lines.append(
                f'    {cls_i}.applyLod3VolumeForce(model, compTag, spfTag, "vf_{pfx}", geomTag, {dom_ref}, {u.yaw_deg});'
            )
        else:
            lines.append(f"    cuttersAndObstacles.add(tag_{idx});")

    lines.extend([
        '    cuttersAndObstacles.add(subsoilTag);',
        "    // 3. Carve pure above-seabed ocean fluid domain (simultaneously removes subsoil_part & all LOD-1/2 solids!)",
        '    geom.create("ocean_raw", "Block");',
        '    geom.feature("ocean_raw").set("base", "center");',
        f'    geom.feature("ocean_raw").set("size", new double[]{{{sx_d}, {sy_d}, zTop - ({z_sub_bot}) - 0.5}});',
        f'    geom.feature("ocean_raw").set("pos", new double[]{{{cx_d}, {cy_d}, 0.5 * (zTop + ({z_sub_bot}) + 0.5)}});',
        '    geom.create("fluid_minus_solids", "Difference");',
        '    geom.feature("fluid_minus_solids").selection("input").set(new String[]{"ocean_raw"});',
        '    geom.feature("fluid_minus_solids").selection("input2").set(cuttersAndObstacles.toArray(new String[0]));',
    ])
    if cross_ver:
        lines.append('    configureDifferenceConsumeBoth(geom.feature("fluid_minus_solids"));')
    else:
        lines.extend([
            '    geom.feature("fluid_minus_solids").set("keepadd", false);',
            '    geom.feature("fluid_minus_solids").set("keepsubtracted", false);',
        ])
    lines.extend([
        '    geom.feature("fluid_minus_solids").set("intbnd", false);',
        "    // 4. Form Union materializes trimmed LOD-3 subdomains inside ocean fluid BEFORE binding spf VolumeForce!",
        "    geom.run();",
    ])
    if physics_lines:
        lines.append('    if (spfTag == null || spfTag.trim().isEmpty()) spfTag = "spf";')
        lines.extend(physics_lines)
        lines.extend([
            '    java.util.Set<Integer> forced = new java.util.HashSet<Integer>();',
            '    for (String vf : new String[]{' + ", ".join(force_tags) + '}) {',
            '      for (int id : model.component(compTag).physics(spfTag).feature(vf).selection().entities(3)) {',
            '        if (!forced.add(id)) throw new IllegalStateException("Duplicate force on domain " + id);',
            '      }',
            '    }',
        ])
    lines.extend([
        "  }",
        "",
        "  public static void configureSeawaterAndBoundaryLayerMesh(Model model, String compTag, String meshTag) {",
        '    model.component(compTag).material().create("mat_seawater", "Common");',
        '    model.component(compTag).material("mat_seawater").propertyGroup("def").set("density", "1027.5[kg/m^3]");',
        '    model.component(compTag).material("mat_seawater").propertyGroup("def").set("dynamicviscosity", "1.62e-3[Pa*s]");',
        "    MeshSequence mesh = model.component(compTag).mesh(meshTag);",
        '    mesh.create("ftet1", "FreeTet");',
        '    mesh.create("bl1", "BndLayer");',
        '    mesh.feature("bl1").create("blp1", "BndLayerProp");',
        '    mesh.feature("bl1").feature("blp1").set("blnlayers", 8);',
        '    mesh.feature("bl1").feature("blp1").set("blstretch", 1.22);',
        '    mesh.feature("bl1").feature("blp1").set("blhmin", "6.0e-6[m]");',
        "  }",
    ])

    if include_standalone_main:
        lines.extend([
            "",
            "  public static Model createStandaloneModel() {",
            '    Model model = ModelUtil.create("SubseaXmasTreeScene");',
            '    model.component().create("comp1", true);',
            '    model.component("comp1").geom().create("geom1", 3);',
            '    model.component("comp1").mesh().create("mesh1", "geom1");',
            '    model.component("comp1").physics().create("spf", "TurbulentFlowSST", "geom1");',
            '    buildAll(model, "comp1", "geom1", "spf");',
            '    configureSeawaterAndBoundaryLayerMesh(model, "comp1", "mesh1");',
            "    return model;",
            "  }",
            "",
            "  private static Model buildMeshAndSave(String outMph) throws java.io.IOException {",
            "    Model model = createStandaloneModel();",
            '    MeshSequence mesh = model.component("comp1").mesh("mesh1");',
            "    mesh.run();",
            "    long n = mesh.getNumElem();",
            '    if (n <= 0) throw new IllegalStateException("Empty COMSOL mesh");',
            '    System.out.println("REGSOLID_MESH_ELEMENTS " + n);',
            "    model.save(outMph);",
            '    System.out.println("REGSOLID_MODEL_SAVED " + outMph);',
            "    return model;",
            "  }",
            "",
            "  public static Model run() throws java.io.IOException {",
            '    return buildMeshAndSave("subsea_xmas_tree_scene.mph");',
            "  }",
            "",
            "  public static void main(String[] args) throws java.io.IOException {",
            '    // COMSOL batch owns its connection. A direct JVM caller may pass an explicit .mph path.',
            '    if (args == null || args.length == 0 || !args[0].endsWith(".mph")) { run(); return; }',
            "    ModelUtil.initStandalone(false);",
            "    try {",
            "      buildMeshAndSave(args[0]);",
            "    } finally {",
            "      ModelUtil.disconnect();",
            "    }",
            "  }",
        ])

    lines.extend(helper_classes)
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_whole_field_build123d_script(
    unit_irs: List[Tuple[PlacedFieldUnit, Any, float]],
    unit_z_bed_mins: Dict[str, float] = None,
    terrain: BathymetryField = None,
    domain_box_xy: Tuple[float, float, float, float] = (-55.0, 75.0, -50.0, 36.0),
) -> str:
    """
    Emits a standalone build123d Python script assembling solid LOD-1/2, undulating-bathymetry-trimmed
    porous LOD-3, and closed 3D seabed terrain STEP compounds in SI-meter-scaled OpenCASCADE units (`* M`) (`P1-02`, `P1-11`).
    """
    zmins = unit_z_bed_mins or {}
    bf = terrain or BathymetryField()
    payload = {
        "domain_box_xy": list(domain_box_xy),
        "terrain": bf.to_dict(),
        "units": [
            {
                "unit_id": u.unit_id,
                "x_m": u.x_m,
                "y_m": u.y_m,
                "yaw_deg": u.yaw_deg,
                "is_jumper": bool(u.is_jumper),
                "datum_z": dz,
                "z_bed_min": round(float(zmins.get(u.unit_id, dz)), 5),
                "ir": ir.to_dict(),
            }
            for (u, ir, dz) in unit_irs
        ],
    }
    data_str = json.dumps(payload, indent=2, allow_nan=False)
    lines = [
        "#!/usr/bin/env python3",
        "# Auto-generated by regsolid_fw v3.12: Whole-Field World-Space B-Rep STEP Assembler [SI m * M (1000 mm)]",
        "from build123d import Compound, Polygon as BPolygon, Pos, loft",
        STEP_RUNTIME_SOURCE,
        f"SCENE_PAYLOAD = {data_str!r}",
        "SCENE_PAYLOAD = json.loads(SCENE_PAYLOAD)",
        "FIELD_DATA = SCENE_PAYLOAD['units']",
        "",
        "def z_bed_eval(t, x_m: float, y_m: float) -> float:",
        "    ra, wa = float(t['ridge_amp_m']), float(t['wave_amp_m'])",
        "    g1 = ra * math.exp(-((x_m - 6.0)**2 / 950.0 + (y_m - 4.0)**2 / 720.0)) if ra else 0.0",
        "    g2 = -0.48 * ra * math.exp(-((x_m + 18.0)**2 / 800.0 + (y_m + 20.0)**2 / 680.0)) if ra else 0.0",
        "    wv = wa * math.sin(0.055 * x_m) * math.cos(0.065 * y_m) if wa else 0.0",
        "    return float(t['datum_offset_z_m']) + float(t['slope_x']) * x_m + float(t['slope_y']) * y_m + g1 + g2 + wv",
        "",
        "def build_seabed_subsoil_cutter(t_dict, dom_xy, nx: int = 33, ny: int = 25):",
        "    S = UNIT_SCALE_M_TO_OCCT_MM",
        "    x0, x1, y0, y1 = [float(v) for v in dom_xy]",
        "    xs = [x0 - 1.5 + (x1 - x0 + 3.0) * i / (nx - 1) for i in range(nx)]",
        "    ys = [y0 - 1.5 + (y1 - y0 + 3.0) * j / (ny - 1) for j in range(ny)]",
        "    z_floor = min(z_bed_eval(t_dict, x, y) for x in xs for y in ys) - 2.5",
        "    sections = []",
        "    for y in ys:",
        "        pts_xz = [(xs[0] * S, z_floor * S)] + [(x * S, z_bed_eval(t_dict, x, y) * S) for x in xs] + [(xs[-1] * S, z_floor * S)]",
        "        sec = Location((0.0, y * S, 0.0)) * Rotation(90, 0, 0) * BPolygon(*pts_xz, align=None)",
        "        sections.append(sec)",
        "    return loft(sections, ruled=True)",
        "",
        "def build_unit_solid(ir_dict):",
        "    return build_brep(ir_dict)",
        "",
        "def build_whole_field_compounds(payload_dict):",
        "    S = UNIT_SCALE_M_TO_OCCT_MM",
        "    seabed_cutter = build_seabed_subsoil_cutter(payload_dict['terrain'], payload_dict['domain_box_xy'])",
        "    solids_lod12, porous_lod3 = [], []",
        "    for item in payload_dict['units']:",
        "        s_loc = build_unit_solid(item['ir'])",
        "        dz = item['datum_z'] - item['ir'].get('datum_z', 0.0)",
        "        s_world = Pos(item['x_m'] * S, item['y_m'] * S, dz * S) * Rotation(0, 0, item['yaw_deg']) * s_loc",
        "        if item['ir'].get('lod') == 'lod3':",
        "            if not item.get('is_jumper', False):",
        "                s_world = s_world - seabed_cutter",
        "            shape_metrics(s_world)  # Detect an entire unit lost to trimming",
        "            porous_lod3.append(s_world)",
        "        else:",
        "            solids_lod12.append(s_world)",
        "    return (",
        "        Compound(children=solids_lod12) if solids_lod12 else None,",
        "        Compound(children=porous_lod3) if porous_lod3 else None,",
        "        seabed_cutter,",
        "    )",
        "",
        "def verify_step_file_meters(step_file: str, brep_ref=None) -> dict:",
        "    audit = (verify_step_roundtrip(step_file, brep_ref) if brep_ref is not None",
        "             else shape_metrics(import_step(str(step_file))))",
        "    return dict(audit, file=step_file, spans_m=audit['spans_xyz_m'])",
        "",
        "if __name__ == '__main__':",
        "    c_solids, c_porous, c_seabed = build_whole_field_compounds(SCENE_PAYLOAD)",
        "    if c_solids is not None:",
        "        export_verified_step(c_solids, 'whole_field_solids_lod12.step')",
        "    if c_porous is not None:",
        "        export_verified_step(c_porous, 'whole_field_porous_lod3.step')",
        "    export_verified_step(c_seabed, 'bathymetry_seabed_terrain.step')",
    ]
    return "\n".join(lines) + "\n"


def _compute_mesh_jumper_clearances(
    j_uid: str,
    v_j: np.ndarray,
    f_j: np.ndarray,
    port_end_a_xy: Tuple[float, float],
    port_end_b_xy: Tuple[float, float],
    end_exclusion_r_m: float,
    terrain: BathymetryField,
    domain_box_xy: Tuple[float, float, float, float],
    seated_units_mesh_data: List[Tuple[str, Polygon, np.ndarray, np.ndarray]],
    excluded_host_ids: set,
    host_ids_by_end: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Measure vertical clearance on projected mesh overlaps in world meters.

    Exclude link ends only for the overhead span and its two host structures.
    Check seabed penetration and third-party equipment along the entire line.
    """
    tris = v_j[f_j]
    bed = terrain.surface_triangles(domain_box_xy, BATHY_GRID_NX, BATHY_GRID_NY)
    end_disks = [Point(xy).buffer(end_exclusion_r_m, quad_segs=64)
                 for xy in (port_end_a_xy, port_end_b_xy)]
    ends = unary_union(end_disks)
    full = _vertical_overlay(tris, bed)
    span = _vertical_overlay(tris, bed, ends)
    span_valid = bool(len(span))
    if not len(full):
        # An out-of-domain jumper must remain diagnosable, never certified.
        full = np.column_stack((v_j, terrain.discretized_elevation_array(
            v_j[:, :2], domain_box_xy, nx=BATHY_GRID_NX, ny=BATHY_GRID_NY)))
        span_valid = False
    if not span_valid:
        span = full

    def minimum_gap(points):
        values = points[:, 2] - points[:, 3]
        idx = int(np.argmin(values))
        return float(values[idx]), points[idx, :3].tolist()

    min_full, full_witness = minimum_gap(full)
    min_sb_clr, sb_witness = minimum_gap(span)
    min_eq_clr = None
    eq_witness = None
    crossed_unit = None
    for s_uid, _s_poly, s_vw, s_fw in seated_units_mesh_data:
        if s_uid == j_uid:
            continue
        exclusion = None
        if s_uid in excluded_host_ids:
            exclusion = (ends if host_ids_by_end is None else unary_union(
                [disk for host, disk in zip(host_ids_by_end, end_disks) if host == s_uid]))
        overlay = _vertical_overlay(tris, s_vw[s_fw], exclusion)
        if not len(overlay):
            continue
        clr_u, witness = minimum_gap(overlay)
        if min_eq_clr is None or clr_u < min_eq_clr:
            min_eq_clr = clr_u
            crossed_unit = s_uid
            eq_witness = witness

    return {
        "jumper_id": j_uid,
        "bridge_span_evaluated": span_valid,
        "end_exclusion_radius_m": end_exclusion_r_m,
        "min_full_mesh_seabed_clearance_m": min_full,
        "full_mesh_seabed_witness_xyz_m": full_witness,
        "min_seabed_clearance_m": min_sb_clr,
        "seabed_clearance_witness_xyz_m": sb_witness,
        "min_crossed_equipment_clearance_m": min_eq_clr,
        "crossed_equipment_witness_xyz_m": eq_witness,
        "crossed_equipment_unit_id": crossed_unit,
    }


def compile_and_audit_field(
    units: Optional[List[PlacedFieldUnit]] = None,
    roi_xy: Tuple[float, float] = (0.0, 14.0),
    flow_dir_deg: float = 25.0,
    r_near_m: float = 11.5,
    r_mid_m: float = 31.0,
    domain_box_xy: Tuple[float, float, float, float] = (-55.0, 75.0, -50.0, 36.0),
    bg_elements: int = 3400000,
    terrain: BathymetryField = None,
    lod_mode: str = "roi_graded",
    default_lod: str = "lod1",
    comsol_target_version: str = "6.4",
    include_standalone_main: bool = False,
    authorized_port_zones: Optional[List[AuthorizedPortMateZone]] = None,
    jumper_host_map: Optional[Dict[str, Tuple[str, str, float]]] = None,
    validation_policy: Optional[dict] = None,
) -> Dict[str, Any]:
    from .scene_generator import SceneValidationPolicy
    field_policy = SceneValidationPolicy(**(validation_policy or {}))
    field_policy.validate()
    # P2-02: Distinguish `units is None` (default 18-unit field) from explicit empty `units == []` (ValueError!)
    if units is None:
        units = default_18unit_production_field()
    elif len(units) == 0:
        raise ValueError("compile_and_audit_field requires a non-empty list of PlacedFieldUnit; got []")

    # P2-05: Reject colliding sanitized file stems upfront (e.g. "XT" vs "xt")
    ensure_unique_sanitized_stems([u.unit_id for u in units], context="field units")
    if (len(domain_box_xy) != 4 or not all(math.isfinite(v) for v in domain_box_xy)
            or domain_box_xy[0] >= domain_box_xy[1] or domain_box_xy[2] >= domain_box_xy[3]):
        raise ValueError("Field domain requires finite increasing X and Y bounds")
    for u in units:
        if not all(math.isfinite(v) for v in (u.x_m, u.y_m, u.yaw_deg)):
            raise ValueError(f"Invalid nonfinite field placement for '{u.unit_id}'")

    frad = math.radians(flow_dir_deg)
    u_hat = np.array([math.cos(frad), math.sin(frad)])
    terrain = terrain or BathymetryField()
    is_flat_bed = terrain.is_flat()

    max_under_skirt_gap_m = 0.0
    max_gap_witness_xyz_m = [0.0, 0.0, 0.0]
    max_gap_unit_id: Optional[str] = None
    max_illegal_porous_burial_m = 0.0
    max_root_penetration_m = 0.0

    seabed_holes: List[Polygon] = []
    expected_seated_units = 0
    seated_units_with_cutout = 0
    seated_footprints: List[Tuple[str, Polygon, float]] = []
    seated_units_mesh_data: List[Tuple[str, Polygon, np.ndarray, np.ndarray]] = []
    jumper_mesh_records: List[Dict[str, Any]] = []
    out_of_domain_units: List[str] = []

    graded_cells = bg_elements
    uniform_cells = bg_elements
    lod_counts = {"lod1": 0, "lod2": 0, "lod3": 0}
    unit_reports = []
    world_meshes = []
    unit_irs = []
    seabed_domain = shp_box(domain_box_xy[0], domain_box_xy[2], domain_box_xy[1], domain_box_xy[3])

    for u in units:
        dist = math.hypot(u.x_m - roi_xy[0], u.y_m - roi_xy[1])
        rel = np.array([roi_xy[0] - u.x_m, roi_xy[1] - u.y_m])
        down_proj = float(np.dot(rel, u_hat))
        cross_w = abs(-rel[0] * u_hat[1] + rel[1] * u_hat[0])
        in_wake = bool(down_proj > 0.0 and down_proj < 44.0 and cross_w < 10.5)

        if u.lod_override is not None:
            lod = u.lod_override.lower()
        elif lod_mode == "uniform":
            lod = default_lod.lower()
        elif lod_mode == "per_unit":
            lod = (u.spec.policy.lod or default_lod).lower()
        else:
            lod = "lod1" if dist <= r_near_m else ("lod2" if (dist <= r_mid_m or in_wake) else "lod3")
        if lod not in lod_counts:
            raise ValueError(f"Invalid resolved LOD '{lod}' on unit '{u.unit_id}'")
        lod_counts[lod] += 1

        sp_seated = copy.deepcopy(u.spec)
        mud_mx = max(0.0, sp_seated.mudmat.margin_x) if sp_seated.mudmat.enable_mudmat else 0.0
        mud_my = max(0.0, sp_seated.mudmat.margin_y) if sp_seated.mudmat.enable_mudmat else 0.0
        ground_sx = sp_seated.envelope.span_x + 2.0 * mud_mx
        ground_sy = sp_seated.envelope.span_y + 2.0 * mud_my
        z_bed_min, z_bed_max = _sample_rotated_footprint_seabed(
            terrain, u.x_m, u.y_m, ground_sx, ground_sy, u.yaw_deg
        )
        if not u.is_jumper:
            sp_seated.envelope.datum_z = round(z_bed_max, 5)
            sp_seated.envelope.embed_depth_m = 0.0 if is_flat_bed else round((z_bed_max - z_bed_min) + 0.22, 5)

        asset = create_asset(sp_seated)
        v_loc, f_loc, ir = asset.compile_manifold_mesh(lod_override=lod)
        rep_lod = validate_compiled_ir(v_loc, f_loc, ir, min_feature_threshold_m=0.85 * sp_seated.policy.min_feature_m)

        l1_cells = (
            rep_lod["comsol_sst_estimate"]["volume_elements"]
            if lod == "lod1"
            else asset.estimate_lod1_volume_elements()
        )
        graded_cells += rep_lod["comsol_sst_estimate"]["volume_elements"]
        uniform_cells += l1_cells

        ang = math.radians(u.yaw_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        v_w = np.empty_like(v_loc)
        v_w[:, 0] = u.x_m + v_loc[:, 0] * ca - v_loc[:, 1] * sa
        v_w[:, 1] = u.y_m + v_loc[:, 0] * sa + v_loc[:, 1] * ca
        v_w[:, 2] = v_loc[:, 2]

        # P1-01: Apply conformal subdivision & discretized seabed floor seating DIRECTLY during compilation
        # so `world_meshes`, `compile_and_audit_field`, AND `export_field_stl_bundle` operate on the IDENTICAL mesh!
        support_faces = None
        final_topology = rep_lod["topology"]
        if lod == "lod3" and not u.is_jumper:
            support_faces = []
            v_w_final, f_w_final = _trim_lod3_porous_mesh_conformal(
                v_w, f_loc, terrain, domain_box_xy, support_face_indices=support_faces)
            final_topology = audit_manifold(v_w_final, f_w_final)
            final_topology["self_intersections"] = count_self_intersections(v_w_final, f_w_final)
        else:
            v_w_final, f_w_final = v_w, f_loc

        world_meshes.append((u.unit_id, lod, v_w_final, f_w_final))
        unit_irs.append((u, ir, sp_seated.envelope.datum_z))

        if (
            float(v_w_final[:, 0].min()) < domain_box_xy[0]
            or float(v_w_final[:, 0].max()) > domain_box_xy[1]
            or float(v_w_final[:, 1].min()) < domain_box_xy[2]
            or float(v_w_final[:, 1].max()) > domain_box_xy[3]
        ):
            out_of_domain_units.append(u.unit_id)

        # For footprint collision checks on seated equipment, exclude physical pipeline tie-in nozzles extending into ports
        fp_poly = shp_box(-0.5 * ground_sx, -0.5 * ground_sy, 0.5 * ground_sx, 0.5 * ground_sy)
        fp_box_w = shp_translate(shp_rotate(fp_poly, u.yaw_deg, origin=(0, 0)), xoff=u.x_m, yoff=u.y_m)
        if sp_seated.asset_kind.upper() == "FLOWLINE_SPOOL":
            # Use the seated sleeper/trunk footprint box rather than extended tie-in flange tips that mate flush onto host flanges!
            fp_world = fp_box_w
        else:
            hull_w = MultiPoint(v_w_final[:, :2]).convex_hull
            fp_world = hull_w if (isinstance(hull_w, Polygon) and hull_w.area > 1e-4) else fp_box_w

        world_ports = {}
        world_semantic_ports = {}
        for pk, pspec in ir.ports.items():
            pw_spec = pspec.transformed_to_world(u.x_m, u.y_m, u.yaw_deg, owner_unit_id=u.unit_id)
            world_ports[pk] = list(pw_spec.face_center_xyz_m)
            world_semantic_ports[pk] = asdict(pw_spec)
        for ank_k, (ax, ay, az_w) in ir.anchors.items():
            if ank_k.startswith("port_") and ank_k not in world_ports:
                world_ports[ank_k] = [
                    round(u.x_m + ax * ca - ay * sa, 6),
                    round(u.y_m + ax * sa + ay * ca, 6),
                    round(az_w, 6),
                ]

        j_end_L = None
        j_end_R = None
        seating_audit = None
        if not u.is_jumper:
            expected_seated_units += 1
            support_centers = np.asarray([
                (u.x_m + cut.cx * ca - cut.cy * sa, u.y_m + cut.cx * sa + cut.cy * ca)
                for cut in ir.seabed_cutouts
            ], dtype=np.float64).reshape(-1, 2)
            seating_audit = audit_seated_mesh_seabed_conformality(
                v_w_final, f_w_final, terrain, domain_box_xy,
                is_porous_trimmed=(lod == "lod3"),
                nx=BATHY_GRID_NX, ny=BATHY_GRID_NY,
                support_centers_xy=support_centers,
                support_face_indices=(np.asarray(support_faces, dtype=np.int64)
                                      if support_faces is not None else None),
            )
            u_gap = seating_audit["max_under_skirt_gap_m"]
            if u_gap >= max_under_skirt_gap_m:
                max_under_skirt_gap_m = u_gap
                max_gap_witness_xyz_m = seating_audit["max_gap_witness_xyz_m"]
                max_gap_unit_id = u.unit_id
            max_illegal_porous_burial_m = max(max_illegal_porous_burial_m, seating_audit["illegal_porous_burial_m"])
            if lod != "lod3":
                max_root_penetration_m = max(max_root_penetration_m, seating_audit["max_sub_seabed_depth_m"])

            seated_footprints.append((u.unit_id, fp_world, float(v_w_final[:, 2].max())))
            seated_units_mesh_data.append((u.unit_id, fp_world, v_w_final, f_w_final))
            if ir.seabed_cutouts:
                seated_units_with_cutout += 1
            for c in ir.seabed_cutouts:
                if c.shape == "circle":
                    cp_poly = Point(c.cx, c.cy).buffer(c.params["r"], quad_segs=24)
                else:
                    hx, hy = 0.5 * c.params["sx"], 0.5 * c.params["sy"]
                    cp_poly = shp_box(c.cx - hx, c.cy - hy, c.cx + hx, c.cy + hy)
                cp_w = shp_translate(shp_rotate(cp_poly, u.yaw_deg, origin=(0, 0)), xoff=u.x_m, yoff=u.y_m)
                seabed_holes.append(cp_w)
        else:
            p_l_w = world_ports.get("port_left")
            p_r_w = world_ports.get("port_right")
            j_span = float(sp_seated.custom_params.get("jumper_span_m", sp_seated.envelope.span_x))
            j_end_L = [round(p_l_w[0], 5), round(p_l_w[1], 5)] if p_l_w else [round(u.x_m - 0.5 * j_span * ca, 5), round(u.y_m - 0.5 * j_span * sa, 5)]
            j_end_R = [round(p_r_w[0], 5), round(p_r_w[1], 5)] if p_r_w else [round(u.x_m + 0.5 * j_span * ca, 5), round(u.y_m + 0.5 * j_span * sa, 5)]
            host_info = (jumper_host_map or {}).get(u.unit_id)
            excl_hosts = {host_info[0], host_info[1]} if host_info else set()
            excl_r = host_info[2] if host_info else 1.15
            jumper_mesh_records.append({
                "unit_id": u.unit_id,
                "poly": fp_world,
                "v_w": v_w_final,
                "f_w": f_w_final,
                "end_L_xy": tuple(j_end_L),
                "end_R_xy": tuple(j_end_R),
                "excl_hosts": excl_hosts,
                "host_ids_by_end": (host_info[0], host_info[1]) if host_info else None,
                "excl_r": excl_r,
            })

        rep_entry = {
            "unit_id": u.unit_id,
            "asset_kind": sp_seated.asset_kind,
            "x_m": u.x_m,
            "y_m": u.y_m,
            "yaw_deg": u.yaw_deg,
            "seated_datum_z_m": sp_seated.envelope.datum_z,
            "embed_depth_m": sp_seated.envelope.embed_depth_m,
            "compiled_z_min_m": round(float(v_w_final[:, 2].min()), 5),
            "compiled_z_max_m": round(float(v_w_final[:, 2].max()), 5),
            "seabed_z_min_m": round(z_bed_min, 5),
            "dist_to_roi_m": round(dist, 2),
            "in_upstream_wake": in_wake,
            "assigned_lod": lod,
            "passed_unit_gates": bool(
                rep_lod["passed_all_gates"]
                and final_topology["is_2manifold"]
                and final_topology["shell_count"] == 1
                and final_topology["self_intersections"] == 0
                and (seating_audit is None or seating_audit["support_evaluated"])
            ),
            "final_mesh_topology": final_topology,
            "min_feature_audit": rep_lod["min_feature_audit"],
            "cross_backend_consistency": rep_lod["cross_backend_consistency"],
            "shell_count": final_topology["shell_count"],
            "forchheimer_c2_inv_m": ir.forchheimer_c2_inv_m,
            "seabed_cutout_count": len(ir.seabed_cutouts),
            "faces": int(len(f_w_final)),
            "self_intersections": final_topology["self_intersections"],
            "comsol_elements": rep_lod["comsol_sst_estimate"]["volume_elements"],
            "world_ports_enu_m": world_ports,
            "semantic_ports_world": world_semantic_ports,
        }
        if seating_audit is not None:
            rep_entry["seabed_seating_audit"] = seating_audit
            rep_entry["terrain_conformality"] = seating_audit
        if j_end_L is not None:
            rep_entry["jumper_endpoints_xy"] = [j_end_L, j_end_R]
        unit_reports.append(rep_entry)

    # 1. Seated 2D footprint collision + minimum clearance audit (strictly positive overlap area to allow 0.0mm flush flange mating)
    collisions = 0
    footprint_collision_pairs: List[Tuple[str, str]] = []
    min_footprint_clearance_m = 999.0 if len(seated_footprints) >= 2 else 0.0
    for i in range(len(seated_footprints)):
        for j in range(i + 1, len(seated_footprints)):
            d_ij = float(seated_footprints[i][1].distance(seated_footprints[j][1]))
            min_footprint_clearance_m = min(min_footprint_clearance_m, d_ij)
            inter_2d = seated_footprints[i][1].intersection(seated_footprints[j][1])
            if not inter_2d.is_empty and inter_2d.area > 1e-4:
                collisions += 1
                footprint_collision_pairs.append((seated_footprints[i][0], seated_footprints[j][0]))

    # 2. True 3D Mesh-Based Jumper Clearance Audit across Seabed & Crossed Equipment (`P1-04`)
    min_jumper_clearance_m = math.inf if jumper_mesh_records else 0.0
    min_jumper_equipment_clearance_m: Optional[float] = None
    max_jumper_endpoint_gap_m = 0.0
    jumper_clearance_details: List[Dict[str, Any]] = []

    for jrec in jumper_mesh_records:
        cdet = _compute_mesh_jumper_clearances(
            jrec["unit_id"], jrec["v_w"], jrec["f_w"],
            jrec["end_L_xy"], jrec["end_R_xy"],
            end_exclusion_r_m=jrec["excl_r"],
            terrain=terrain,
            domain_box_xy=domain_box_xy,
            seated_units_mesh_data=seated_units_mesh_data,
            excluded_host_ids=jrec["excl_hosts"],
            host_ids_by_end=jrec["host_ids_by_end"],
        )
        jumper_clearance_details.append(cdet)
        min_jumper_clearance_m = min(min_jumper_clearance_m, cdet["min_seabed_clearance_m"])
        if cdet["min_crossed_equipment_clearance_m"] is not None:
            min_jumper_equipment_clearance_m = (
                cdet["min_crossed_equipment_clearance_m"]
                if min_jumper_equipment_clearance_m is None
                else min(min_jumper_equipment_clearance_m, cdet["min_crossed_equipment_clearance_m"])
            )

        if seated_footprints:
            for pt_xy in (jrec["end_L_xy"], jrec["end_R_xy"]):
                pt_end = Point(pt_xy[0], pt_xy[1])
                d_near = min(pt_end.distance(s_poly) for (_sid, s_poly, _sz) in seated_footprints)
                max_jumper_endpoint_gap_m = max(max_jumper_endpoint_gap_m, float(d_near))

    holes_union = unary_union(seabed_holes) if seabed_holes else Polygon()
    perforated_seabed = seabed_domain.difference(holes_union)
    seabed_valid = bool(
        perforated_seabed.is_valid
        and not perforated_seabed.is_empty
        and perforated_seabed.area > 0.0
        and (holes_union.is_empty or seabed_domain.covers(holes_union))
        and seated_units_with_cutout == expected_seated_units
        and (expected_seated_units == 0 or holes_union.area > 0.0)
    )

    # 3. 3D surface and sampled volumetric inter-unit collision audit
    inter_unit_3d_isects = 0
    collision_pairs_3d: List[Dict[str, Any]] = []
    authorized_mate_pairs_3d: List[Dict[str, Any]] = []
    for i in range(len(world_meshes)):
        id_i, _lod_i, vi, fi = world_meshes[i]
        for j in range(i + 1, len(world_meshes)):
            id_j, _lod_j, vj, fj = world_meshes[j]
            cres = audit_pair_3d_collision(
                vi, fi, vj, fj, unit_a=id_i, unit_b=id_j, authorized_zones=authorized_port_zones
            )
            if cres["illegal_hits"] > 0:
                inter_unit_3d_isects += int(cres["illegal_hits"])
                collision_pairs_3d.append({
                    "unit_a": id_i,
                    "unit_b": id_j,
                    "classification": cres["classification"],
                    "intersection_hits": int(cres["illegal_hits"]),
                    "estimated_overlap_volume_m3": cres["estimated_overlap_volume_m3"],
                    "witness_xyz_m": cres.get("witness_xyz_m"),
                })
            elif cres["classification"] in ("AUTHORIZED_PORT_MATE", "FLUSH_TOUCH"):
                authorized_mate_pairs_3d.append(cres)

    # Keep estimates unrounded for policy comparisons. Round only for display.
    ram_graded_gb = graded_cells / 1e6 * 5.15
    ram_uniform_gb = uniform_cells / 1e6 * 5.15
    max_world_z = max((float(vw[:, 2].max()) for (_id, _l, vw, _fw) in world_meshes), default=8.5)
    whole_field_java = emit_whole_field_comsol_java(
        unit_irs,
        domain_box_xy=domain_box_xy,
        terrain=terrain,
        max_structure_z_m=max_world_z,
        comsol_target_version=comsol_target_version,
        include_standalone_main=include_standalone_main,
    )
    unit_zmins = {r["unit_id"]: r["seabed_z_min_m"] for r in unit_reports}
    whole_field_step_py = emit_whole_field_build123d_script(
        unit_irs, unit_z_bed_mins=unit_zmins, terrain=terrain, domain_box_xy=domain_box_xy
    )

    report = {
        "validation_policy": asdict(field_policy),
        "unit_count": len(units),
        "domain_box_xy_m": [float(c) for c in domain_box_xy],
        "lod_mode": lod_mode,
        "lod_counts": lod_counts,
        "footprint_collisions": collisions,
        "footprint_collision_pairs": footprint_collision_pairs,
        "min_footprint_clearance_m": round(float(min_footprint_clearance_m), 4),
        "inter_unit_3d_intersections": int(inter_unit_3d_isects),
        "collision_pairs_3d": collision_pairs_3d,
        "authorized_contact_or_mate_pairs_3d": authorized_mate_pairs_3d,
        "out_of_domain_units": out_of_domain_units,
        "min_jumper_seabed_clearance_m": min_jumper_clearance_m,
        "min_jumper_equipment_clearance_m": min_jumper_equipment_clearance_m,
        "jumper_clearance_details": jumper_clearance_details,
        "max_jumper_endpoint_gap_m": float(max_jumper_endpoint_gap_m),
        "seabed_domain_valid": seabed_valid,
        "seated_units_with_cutout": seated_units_with_cutout,
        "expected_seated_units": expected_seated_units,
        "max_terrain_under_skirt_gap_m": max_under_skirt_gap_m,
        "max_terrain_under_skirt_gap_mm": round(float(max_under_skirt_gap_m) * 1000.0, 4),
        "max_terrain_gap_unit_id": max_gap_unit_id,
        "max_terrain_gap_witness_xyz_m": max_gap_witness_xyz_m,
        "max_illegal_porous_burial_m": max_illegal_porous_burial_m,
        "max_root_penetration_m": round(float(max_root_penetration_m), 5),
        "seabed_total_cutout_area_m2": round(float(holes_union.area), 4),
        "uniform_lod1_elements": int(uniform_cells),
        "graded_elements": int(graded_cells),
        "mesh_reduction_pct": (1.0 - graded_cells / max(1, uniform_cells)) * 100.0,
        "is_ram_analytical_estimate": True,
        "estimated_ram_uniform_gb": ram_uniform_gb,
        "estimated_ram_graded_gb": ram_graded_gb,
        "fits_48core_numa_62gb": bool(ram_graded_gb <= 62.0),
        "units": unit_reports,
        "world_meshes": world_meshes,
        "unit_irs": unit_irs,
        "terrain": terrain,
        "whole_field_comsol_java": whole_field_java,
        "whole_field_step_py": whole_field_step_py,
    }
    report["violations"] = field_gate_violations(report, report["validation_policy"])
    report["field_passed_all_checks"] = not report["violations"]
    return report


def save_field_layout_json(path: str, units: List[PlacedFieldUnit], terrain: BathymetryField = None) -> None:
    unit_list = [
        {
            "unit_id": u.unit_id,
            "x_m": u.x_m,
            "y_m": u.y_m,
            "yaw_deg": u.yaw_deg,
            "is_jumper": u.is_jumper,
            "lod_override": u.lod_override,
            "spec": u.spec.to_dict(),
        }
        for u in units
    ]
    if terrain is None:
        payload: Any = unit_list
    else:
        payload = {
            "terrain": terrain.to_dict(),
            "units": unit_list,
        }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_field_config_json(path: str) -> Tuple[List[PlacedFieldUnit], Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    t_obj = None
    if isinstance(raw, dict):
        if "units" not in raw:
            raise ValueError("Field layout JSON dict must contain a 'units' list")
        unit_items = raw["units"]
        if "terrain" in raw and raw["terrain"] is not None:
            t_obj = BathymetryField.from_dict(raw["terrain"])
    elif isinstance(raw, list):
        unit_items = raw
    else:
        raise ValueError("Field layout JSON must be a list of units or {'terrain': ..., 'units': [...]}")
    if not isinstance(unit_items, list) or len(unit_items) == 0:
        raise ValueError("Field layout JSON 'units' must be a non-empty list")
    units = [
        PlacedFieldUnit(
            unit_id=item["unit_id"],
            spec=AssetControlSpec.from_dict(item["spec"]),
            x_m=float(item["x_m"]),
            y_m=float(item["y_m"]),
            yaw_deg=float(item.get("yaw_deg", 0.0)),
            is_jumper=bool(item.get("is_jumper", item["spec"].get("asset_kind") == "SPOOL_JUMPER")),
            lod_override=item.get("lod_override"),
        )
        for item in unit_items
    ]
    return units, t_obj


def load_field_layout_json(path: str) -> List[PlacedFieldUnit]:
    units, _ = load_field_config_json(path)
    return units


def _build_watertight_bathymetry_slab_mesh(
    terrain: BathymetryField,
    domain_box_xy: Tuple[float, float, float, float],
    nx: int = BATHY_GRID_NX,
    ny: int = BATHY_GRID_NY,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds a strict closed watertight 2-manifold (`open_edges == 0, shell_count == 1`)
    3D seabed terrain slab with top surface `z_bed(x, y)` matching `terrain.discretized_elevation_array`.
    """
    x0, x1, y0, y1 = domain_box_xy
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    Z_top = terrain.elevation_grid(xs, ys)
    z_floor = float(np.min(Z_top)) - 1.80
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    n_grid = nx * ny
    v_top = np.column_stack([X.ravel(), Y.ravel(), Z_top.ravel()])
    v_bot = np.column_stack([X.ravel(), Y.ravel(), np.full(n_grid, z_floor)])
    verts = np.vstack([v_top, v_bot])

    def tidx(i: int, j: int) -> int:
        return i * ny + j

    def bidx(i: int, j: int) -> int:
        return n_grid + i * ny + j

    faces: List[List[int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            t00, t10, t01, t11 = tidx(i, j), tidx(i + 1, j), tidx(i, j + 1), tidx(i + 1, j + 1)
            faces.append([t00, t10, t11])
            faces.append([t00, t11, t01])

            b00, b10, b01, b11 = bidx(i, j), bidx(i + 1, j), bidx(i, j + 1), bidx(i + 1, j + 1)
            faces.append([b00, b11, b10])
            faces.append([b00, b01, b11])

    for i in range(nx - 1):
        faces.append([bidx(i, 0), bidx(i + 1, 0), tidx(i + 1, 0)])
        faces.append([bidx(i, 0), tidx(i + 1, 0), tidx(i, 0)])

        jn = ny - 1
        faces.append([bidx(i, jn), tidx(i, jn), tidx(i + 1, jn)])
        faces.append([bidx(i, jn), tidx(i + 1, jn), bidx(i + 1, jn)])

    for j in range(ny - 1):
        faces.append([bidx(0, j), tidx(0, j), tidx(0, j + 1)])
        faces.append([bidx(0, j), tidx(0, j + 1), bidx(0, j + 1)])

        ie = nx - 1
        faces.append([bidx(ie, j), bidx(ie, j + 1), tidx(ie, j + 1)])
        faces.append([bidx(ie, j), tidx(ie, j + 1), tidx(ie, j)])

    return verts, np.array(faces, dtype=np.int32)


def field_gate_violations(report: Dict[str, Any], policy: Optional[dict] = None) -> List[str]:
    """Common geometry and budget checks for scenes, direct exports, the CLI and G6."""
    if policy is None:
        from .scene_generator import SceneValidationPolicy
        policy = asdict(SceneValidationPolicy(**report.get("validation_policy", {})))

    errors = []
    units = report["units"]
    if not units or len(units) != report["unit_count"]:
        errors.append("Missing or inconsistent unit audits")
    for u in units:
        if not u["passed_unit_gates"] or u["shell_count"] != 1 or u["self_intersections"] != 0:
            errors.append(f"Unit '{u['unit_id']}' failed geometry or support checks")
    if report["footprint_collisions"]:
        errors.append(f"2D footprint collisions: {report['footprint_collision_pairs']}")
    if report["inter_unit_3d_intersections"]:
        errors.append(f"Illegal 3D collisions: {report['collision_pairs_3d']}")
    if report["out_of_domain_units"]:
        errors.append(f"Outside domain: {report['out_of_domain_units']}")
    if not report["seabed_domain_valid"]:
        errors.append("Invalid perforated seabed domain")
    for key, limit in (
        ("max_terrain_under_skirt_gap_m", "max_under_skirt_gap_m"),
        ("max_illegal_porous_burial_m", "max_illegal_porous_burial_m"),
        ("estimated_ram_graded_gb", "max_estimated_ram_gb"),
        ("graded_elements", "max_graded_elements"),
    ):
        if not 0 <= report[key] <= policy[limit]:
            errors.append(f"{key}={report[key]} outside [0, {policy[limit]}]")
    details = report["jumper_clearance_details"]
    expected = {u["unit_id"] for u in units if u["asset_kind"].upper() == "SPOOL_JUMPER"}
    if {d["jumper_id"] for d in details} != expected or len(details) != len(expected):
        errors.append("Missing or inconsistent jumper clearance audits")
    for d in details:
        jid = d["jumper_id"]
        if not d["bridge_span_evaluated"]:
            errors.append(f"Jumper '{jid}' has no measurable bridge span")
        for key, floor in (
            ("min_full_mesh_seabed_clearance_m", 0.0),
            ("min_seabed_clearance_m", policy["min_jumper_seabed_clearance_m"]),
            ("min_crossed_equipment_clearance_m", policy["min_jumper_equipment_clearance_m"]),
        ):
            val = d[key]
            if val is None and key == "min_crossed_equipment_clearance_m" and not d["crossed_equipment_unit_id"]:
                continue
            if val is None or not math.isfinite(val) or val < floor:
                errors.append(f"Jumper '{jid}' {key}={val}, required >= {floor} m")
    return errors


def export_field_stl_bundle(
    out_dir: str,
    field_report: Dict[str, Any],
    domain_box_xy: Tuple[float, float, float, float] = (-55.0, 75.0, -50.0, 36.0),
    terrain: BathymetryField = None,
    export_per_unit_stls: bool = False,
    relative_paths_in_return: bool = False,
) -> Dict[str, Any]:
    """
    Preserve per-unit meshes. Remove shared physical caps from the grouped exterior only.
    Audit every staged binary STL before any formal file is published.
    """
    import tempfile
    from .assembly import assemble_exterior
    from .importer import read_stl
    from .kernel_manifold import concat_disjoint_components, write_binary_stl

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    errors = field_gate_violations(field_report)
    if (not field_report.get("scene_passed_all_checks", True)
            or not field_report.get("field_passed_all_checks", True) or field_report.get("violations")):
        errors.append("Scene or field validation failed")
    if [(u["unit_id"], u["assigned_lod"]) for u in field_report["units"]] != [
        (uid, lod) for uid, lod, _, _ in field_report["world_meshes"]
    ]:
        errors.append("World meshes do not match the audited units")
    bf = terrain or field_report.get("terrain") or BathymetryField()
    if field_report.get("terrain") and bf.to_dict() != field_report["terrain"].to_dict():
        errors.append("Terrain differs from the audited field")
    if "domain_box_xy_m" in field_report:
        audited_box = tuple(field_report["domain_box_xy_m"])
        if domain_box_xy != (-55.0, 75.0, -50.0, 36.0) and tuple(domain_box_xy) != audited_box:
            errors.append("Terrain extent differs from the audited field")
        domain_box_xy = audited_box
    if errors:
        diag = out_p / "_diagnostics_failed"
        diag.mkdir(exist_ok=True)
        (diag / "field_export_blocked.json").write_text(json.dumps({"violations": errors}, indent=2), encoding="utf-8")
        raise ValueError("Field export blocked: " + "; ".join(errors))

    ensure_unique_sanitized_stems([uid for (uid, _l, _vw, _fw) in field_report["world_meshes"]], context="field STL export")

    solids = {uid: (v, f) for uid, lod, v, f in field_report["world_meshes"] if lod in ("lod1", "lod2")}
    porous = [(v, f) for _, lod, v, f in field_report["world_meshes"] if lod == "lod3"]
    paths, unit_stl_paths, audits = {}, {}, {}

    def stage(name, header, v, f, shells):
        path = tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_binary_stl(str(path), v, f, header_text="regsolid:" + header)
        rv, rf = read_stl(str(path))
        topo = audit_manifold(rv, rf)
        audits[name] = topo
        if not topo["is_2manifold"] or topo["shell_count"] != shells or len(rf) != len(f):
            raise ValueError(f"{name} failed STL readback, expected {shells} shells: {topo}")
        return name if relative_paths_in_return else str(out_p / name)

    with tempfile.TemporaryDirectory(dir=out_p, prefix=".stl-") as work:
        tmp = Path(work)
        try:
            if solids:
                v, f, count = assemble_exterior(solids, field_report.get("pipeline_connections", ()))
                paths["solids_stl"] = stage("whole_field_solids_lod12.stl", "whole_field_solids", v, f, count)
            if porous:
                paths["porous_stl"] = stage("whole_field_porous_lod3.stl", "whole_field_porous",
                                            *concat_disjoint_components(porous), len(porous))
            paths["bathymetry_stl"] = stage("bathymetry_seabed_terrain.stl", "bathymetry_seabed",
                                            *_build_watertight_bathymetry_slab_mesh(bf, domain_box_xy), 1)
            if export_per_unit_stls:
                for uid, lod, v, f in field_report["world_meshes"]:
                    name = f"units_world_stl/{sanitize_file_stem(uid)}_{lod}.stl"
                    unit_stl_paths[uid] = stage(name, f"{uid}:{lod}", v, f, 1)
                paths["per_unit_world_stls"] = unit_stl_paths
        except Exception as exc:
            diag = out_p / "_diagnostics_failed"
            diag.mkdir(exist_ok=True)
            (diag / "field_export_blocked.json").write_text(json.dumps(
                {"violations": [str(exc)], "stl_readback": audits}, indent=2), encoding="utf-8")
            raise ValueError(f"Field STL export blocked: {exc}") from exc
        for name in audits:
            (out_p / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp / name).replace(out_p / name)
    field_report["stl_readback"] = audits
    return paths
