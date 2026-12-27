"""
Intermediate Representation (IR) & Semantic Connection Port Specification for Analytic CSG Assemblies.

Decouples high-level parametric structural components from downstream CAD/CFD
backends (Manifold STL, build123d STEP, COMSOL 6.0/6.2/6.4 Java, Scene & Field Orchestrators).

Separates:
- `anchors`: Internal structural reference points (`mudmat_top`, `riser_top`, `frame_top_center`,
             `valve_*`, `actuator_tip_*`, plus backward-compatible `port_*` coordinate mirrors).
- `ports`  : Full 3D physical mating port contracts (`SemanticPortSpec` with face center, outward
             unit normal, bore diameter, flange outer radius, port kind, compatible kinds, multi-pipe
             bundle sub-ports, and LOD virtual-proxy offset metadata) (`P0-01`, `P1-03`).
"""
from dataclasses import dataclass, field, asdict
import math
import re
from typing import Dict, List, Tuple, Any, Optional


def sanitize_file_stem(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw).strip()).strip("_")
    return (cleaned or "asset").lower()


def ensure_unique_sanitized_stems(ids: List[str], context: str = "scene") -> Dict[str, str]:
    """Ensures distinct unit/asset IDs never silently collide on case-folded sanitized filenames (`P2-05`)."""
    seen: Dict[str, str] = {}
    out: Dict[str, str] = {}
    for raw_id in ids:
        stem = sanitize_file_stem(raw_id)
        if stem in seen:
            raise ValueError(
                f"File stem collision in {context}: '{raw_id}' and '{seen[stem]}' both map to sanitized stem '{stem}'"
            )
        seen[stem] = raw_id
        out[raw_id] = stem
    return out


@dataclass
class SemanticPortSpec:
    """Complete physical or virtual-LOD mating port contract (`P0-01`, `P1-03`)."""
    port_id: str
    owner_unit_id: str
    face_center_xyz_m: Tuple[float, float, float]
    outward_normal_xyz: Tuple[float, float, float]
    axis_dir_xyz: Tuple[float, float, float]
    nominal_bore_m: float
    flange_outer_radius_m: float
    port_kind: str                                  # e.g. "wing_hub", "manifold_tiein", "header_export", "plem_tiein", "pipeline_end", "wellhead_top", "umbilical_stab"
    compatible_kinds: List[str] = field(default_factory=list)
    bundle_count: int = 1
    bundle_pitch_m: float = 0.0
    sub_ports_xyz_m: List[Tuple[float, float, float]] = field(default_factory=list)
    is_virtual_lod_proxy: bool = False
    lod_boundary_offset_m: float = 0.0
    applicable_lod_note: str = "Physical mating flange/nozzle face"

    def transformed_to_world(self, x_m: float, y_m: float, yaw_deg: float, owner_unit_id: Optional[str] = None) -> "SemanticPortSpec":
        ang = math.radians(float(yaw_deg))
        ca, sa = math.cos(ang), math.sin(ang)

        def rot_pt(pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
            wx = x_m + pt[0] * ca - pt[1] * sa
            wy = y_m + pt[0] * sa + pt[1] * ca
            return (round(wx, 6), round(wy, 6), round(float(pt[2]), 6))

        def rot_vec(vc: Tuple[float, float, float]) -> Tuple[float, float, float]:
            vx = vc[0] * ca - vc[1] * sa
            vy = vc[0] * sa + vc[1] * ca
            vz = float(vc[2])
            nrm = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
            return (round(vx / nrm, 6), round(vy / nrm, 6), round(vz / nrm, 6))

        subs_w = [rot_pt(sp) for sp in self.sub_ports_xyz_m] if self.sub_ports_xyz_m else [rot_pt(self.face_center_xyz_m)]
        return SemanticPortSpec(
            port_id=self.port_id,
            owner_unit_id=owner_unit_id or self.owner_unit_id,
            face_center_xyz_m=rot_pt(self.face_center_xyz_m),
            outward_normal_xyz=rot_vec(self.outward_normal_xyz),
            axis_dir_xyz=rot_vec(self.axis_dir_xyz),
            nominal_bore_m=round(float(self.nominal_bore_m), 5),
            flange_outer_radius_m=round(float(self.flange_outer_radius_m), 5),
            port_kind=self.port_kind,
            compatible_kinds=list(self.compatible_kinds),
            bundle_count=int(self.bundle_count),
            bundle_pitch_m=round(float(self.bundle_pitch_m), 5),
            sub_ports_xyz_m=subs_w,
            is_virtual_lod_proxy=bool(self.is_virtual_lod_proxy),
            lod_boundary_offset_m=round(float(self.lod_boundary_offset_m), 5),
            applicable_lod_note=self.applicable_lod_note,
        )


@dataclass
class PrimitiveIR:
    kind: str                  # "box" | "lathe" | "horiz_cyl"
    name: str
    subsystem: str             # "frame" | "core" | "wing" | "mudmat" | "porous_domain"
    params: Dict[str, Any]


@dataclass
class SeabedCutoutIR:
    shape: str                 # "circle" | "rect"
    cx: float
    cy: float
    params: Dict[str, float]   # {"r": ...} or {"sx": ..., "sy": ...}


@dataclass
class CSGSceneIR:
    asset_id: str
    asset_kind: str
    lod: str
    overlap_margin_m: float
    plane_snap_tol_m: float
    seabed_patch_size_m: float
    forchheimer_c2_inv_m: List[float]
    datum_z: float = 0.0
    primitives: List[PrimitiveIR] = field(default_factory=list)
    seabed_cutouts: List[SeabedCutoutIR] = field(default_factory=list)
    anchors: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    ports: Dict[str, SemanticPortSpec] = field(default_factory=dict)

    def add_box(
        self,
        name: str,
        subsystem: str,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        apply_overlap: bool = True,
        yaw_deg: float = 0.0,
        pad_x: Optional[float] = None,
        pad_y: Optional[float] = None,
        pad_z: Optional[float] = None,
    ) -> None:
        base_pad = 2.0 * self.overlap_margin_m if apply_overlap else 0.0
        px = base_pad if pad_x is None else float(pad_x)
        py = base_pad if pad_y is None else float(pad_y)
        pz = base_pad if pad_z is None else float(pad_z)
        self.primitives.append(
            PrimitiveIR(
                kind="box",
                name=name,
                subsystem=subsystem,
                params={
                    "cx": round(float(cx), 6),
                    "cy": round(float(cy), 6),
                    "cz": round(float(cz), 6),
                    "sx": round(float(sx + px), 6),
                    "sy": round(float(sy + py), 6),
                    "sz": round(float(sz + pz), 6),
                    "yaw_deg": round(float(yaw_deg), 4),
                },
            )
        )

    def add_horiz_cylinder(
        self,
        name: str,
        subsystem: str,
        cx: float,
        cy: float,
        cz: float,
        length_m: float,
        radius_m: float,
        yaw_deg: float = 0.0,
        z_bands: int = 9,
        apply_axial_overlap: bool = False,
    ) -> None:
        """
        Emits a horizontal yaw-oriented cylinder primitive:
        - Exact analytic horizontal Cylinder in build123d STEP & COMSOL Java.
        - Multi-band midpoint-chord Z-slab approximation (area depends on band count)
          in ZSlabExactCSG, guaranteeing strict single-shell 2-manifold boolean union (`P1-06`).
        """
        ax_pad = (2.0 * self.overlap_margin_m) if apply_axial_overlap else 0.0
        self.primitives.append(
            PrimitiveIR(
                kind="horiz_cyl",
                name=name,
                subsystem=subsystem,
                params={
                    "cx": round(float(cx), 6),
                    "cy": round(float(cy), 6),
                    "cz": round(float(cz), 6),
                    "length_m": round(float(length_m + ax_pad), 6),
                    "radius_m": round(float(radius_m), 6),
                    "yaw_deg": round(float(yaw_deg), 4),
                    "z_bands": max(5, int(z_bands)),
                },
            )
        )

    def add_lathe(
        self,
        name: str,
        subsystem: str,
        cx: float,
        cy: float,
        profile_zr: List[Tuple[float, float]],
        segments: int = 32,
    ) -> None:
        clean_prof = [(round(float(z), 6), round(float(r), 6)) for z, r in profile_zr]
        self.primitives.append(
            PrimitiveIR(
                kind="lathe",
                name=name,
                subsystem=subsystem,
                params={
                    "cx": round(float(cx), 6),
                    "cy": round(float(cy), 6),
                    "profile_zr": clean_prof,
                    "segments": int(segments),
                },
            )
        )

    def add_seabed_circle_cutout(self, cx: float, cy: float, r: float) -> None:
        self.seabed_cutouts.append(
            SeabedCutoutIR(shape="circle", cx=round(float(cx), 6), cy=round(float(cy), 6), params={"r": round(float(r), 6)})
        )

    def add_seabed_rect_cutout(self, cx: float, cy: float, sx: float, sy: float) -> None:
        self.seabed_cutouts.append(
            SeabedCutoutIR(
                shape="rect",
                cx=round(float(cx), 6),
                cy=round(float(cy), 6),
                params={"sx": round(float(sx), 6), "sy": round(float(sy), 6)},
            )
        )

    def register_anchor(self, name: str, xyz: Tuple[float, float, float]) -> None:
        self.anchors[name] = (round(float(xyz[0]), 6), round(float(xyz[1]), 6), round(float(xyz[2]), 6))

    def register_port(self, port: SemanticPortSpec, mirror_anchor: bool = True) -> None:
        """Registers a physical/virtual external connection port and mirrors its coordinate in `anchors` for v3.10/v3.11 compatibility."""
        fc = (
            round(float(port.face_center_xyz_m[0]), 6),
            round(float(port.face_center_xyz_m[1]), 6),
            round(float(port.face_center_xyz_m[2]), 6),
        )
        nrm_len = math.sqrt(sum(float(c) ** 2 for c in port.outward_normal_xyz)) or 1.0
        nrm = tuple(round(float(c) / nrm_len, 6) for c in port.outward_normal_xyz)
        ax_len = math.sqrt(sum(float(c) ** 2 for c in port.axis_dir_xyz)) or 1.0
        axd = tuple(round(float(c) / ax_len, 6) for c in port.axis_dir_xyz)
        subs = (
            [(round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6)) for p in port.sub_ports_xyz_m]
            if port.sub_ports_xyz_m
            else [fc]
        )
        clean_port = SemanticPortSpec(
            port_id=port.port_id,
            owner_unit_id=port.owner_unit_id,
            face_center_xyz_m=fc,
            outward_normal_xyz=nrm,
            axis_dir_xyz=axd,
            nominal_bore_m=round(float(port.nominal_bore_m), 5),
            flange_outer_radius_m=round(float(port.flange_outer_radius_m), 5),
            port_kind=port.port_kind,
            compatible_kinds=list(port.compatible_kinds),
            bundle_count=max(1, int(port.bundle_count)),
            bundle_pitch_m=round(float(port.bundle_pitch_m), 5),
            sub_ports_xyz_m=subs,
            is_virtual_lod_proxy=bool(port.is_virtual_lod_proxy),
            lod_boundary_offset_m=round(float(port.lod_boundary_offset_m), 5),
            applicable_lod_note=port.applicable_lod_note,
        )
        self.ports[port.port_id] = clean_port
        if mirror_anchor:
            self.anchors[port.port_id] = fc

    def prune_nested_seabed_cutouts(self) -> None:
        """Removes redundant inner seabed cutouts strictly enclosed by an outer cutout (e.g., wellhead inside mudmat)."""
        if len(self.seabed_cutouts) <= 1:
            return
        from shapely.geometry import Point, box as shp_box
        polys = []
        for c in self.seabed_cutouts:
            if c.shape == "circle":
                polys.append(Point(c.cx, c.cy).buffer(c.params["r"], quad_segs=32))
            else:
                hx, hy = 0.5 * c.params["sx"], 0.5 * c.params["sy"]
                polys.append(shp_box(c.cx - hx, c.cy - hy, c.cx + hx, c.cy + hy))
        kept = []
        for i, ci in enumerate(self.seabed_cutouts):
            contained = False
            for j, pj in enumerate(polys):
                if i != j and pj.buffer(1e-5).contains(polys[i]):
                    if pj.area > polys[i].area + 1e-6 or j < i:
                        contained = True
                        break
            if not contained:
                kept.append(ci)
        self.seabed_cutouts = kept

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
