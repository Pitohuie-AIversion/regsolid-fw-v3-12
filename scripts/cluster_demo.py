"""Display a build-cluster bundle without editing its world-space geometry.

Run with Blender in background mode, passing the bundle directory after --.
All component locations, dimensions and pipeline paths come from the STLs.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
report_path = out / "render_audit.json"
# Invalidate an earlier attestation if this run fails partway through.
report_path.write_text('{"status":"incomplete"}', encoding="utf8")
audit = json.loads((out / "audit.json").read_text(encoding="utf8"))
ir = json.loads((out / "cluster_ir.json").read_text(encoding="utf8"))
placements = ir["placements_xy_yaw_deg"]
equipment = ir["equipment"]
base_z = ir.get("base_z_m", {})
routes = {route["name"]: route for route in ir["routes"]}
kinds = {name: item["ir"]["asset_kind"] for name, item in equipment.items()}
components = audit["components"]
expected = {"BED", *placements, *equipment, *routes}
if set(components) != expected or len(components) != audit["step_solids"]:
    raise ValueError("Inconsistent cluster IR, STEP count or STL component list")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
stl_record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def material(name, color, metal=0.2, rough=0.4):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = tuple((v / 255) ** 2.2 for v in bytes.fromhex(color)) + (1,)
    mat.metallic = metal
    mat.roughness = rough
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    return mat


gold = material("Safety yellow", "ffbe18")
steel = material("Duplex", "b2cbd2", 0.65)
dark = material("Gunmetal", "263e50", 0.52)
teal = material("Frame", "00777e")
orange = material("Production", "fa5620")
blue = material("Control", "008eea")
floor = material("Seabed", "789999", 0, 0.95)
base = material("Subsoil", "385669", 0, 0.94)
palette = [gold, steel, teal, dark, blue, orange, floor, base]


def finish(name, center):
    """Classify a CAD face in its local equipment frame for material assignment."""
    if name in routes:
        return {"control": blue, "flowline": steel}.get(routes[name]["kind"], orange)
    if name in placements:
        cx, cy, yaw = placements[name]
        cz = 0
    else:
        cx, cy, cz = equipment[name]["origin"]
        yaw = equipment[name].get("yaw_deg", 0)
    dx, dy, z = center - (cx, cy, base_z.get(name, cz))
    angle = math.radians(yaw)
    x = dx * math.cos(angle) + dy * math.sin(angle)
    y = dy * math.cos(angle) - dx * math.sin(angle)
    if name in placements:
        if z > 2.90 or (z > 1.74 and max(abs(x), abs(y)) > 0.78):
            return gold
        if z < 0.82 or z > 2.72:
            return steel
        return teal if z > 1.77 else dark

    if z < 0.20:
        return dark
    if z < 0.285:
        return gold
    if kinds[name] == "MANIFOLD":
        if z > 2.73 or 1.85 < z < 2.23:
            return gold
        if abs(y) > 1.5:
            return teal
        return steel if z > 0.85 else dark
    if kinds[name] == "PLEM":
        if z > 1.42:
            return gold
        return teal if abs(y) > 0.85 else steel
    if kinds[name] == "UTA":
        if z > 1.58:
            return gold
        return steel if min(abs(z - h) for h in [0.38, 1.28, 1.52]) < 0.07 else teal
    return gold if z > 1.27 or 0.55 < z < 0.72 else teal


def seabed_labels(triangles):
    # An upward slope can lie below the field datum. Identify it by winding.
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    top = normal[:, 2] > 0.01 * np.linalg.norm(normal, axis=1)
    return np.where(top, palette.index(floor), palette.index(base))


def tint_seabed(obj):
    # World-space height shaders are Blender-only. The portable GLB retains
    # the neutral seabed material assigned before export.
    _, triangles = read_mesh(obj)
    heights = triangles[seabed_labels(triangles) == palette.index(floor), :, 2]
    lo, hi = float(heights.min()), float(heights.max())
    if hi - lo > 0.05:
        nodes = floor.node_tree.nodes
        link = floor.node_tree.links.new
        pos = nodes.new("ShaderNodeNewGeometry")
        axes = nodes.new("ShaderNodeSeparateXYZ")
        levels = nodes.new("ShaderNodeMapRange")
        levels.inputs["From Min"].default_value = lo
        levels.inputs["From Max"].default_value = hi
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.055, 0.165, 0.205, 1)
        ramp.color_ramp.elements[1].color = (0.60, 0.55, 0.385, 1)
        ramp.color_ramp.elements.new(0.50).color = floor.diffuse_color
        link(pos.outputs["Position"], axes.inputs[0])
        link(axes.outputs["Z"], levels.inputs[0])
        link(levels.outputs[0], ramp.inputs[0])
        link(ramp.outputs[0], nodes["Principled BSDF"].inputs["Base Color"])


def read_mesh(obj):
    if obj.matrix_world != Matrix.Identity(4) or obj.modifiers:
        raise ValueError("Transformed geometry for " + obj.name)
    mesh = obj.data
    points = np.empty((len(mesh.vertices), 3), dtype="<f4")
    mesh.vertices.foreach_get("co", points.ravel())
    indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    if len(indices) != 3 * len(mesh.polygons):
        raise ValueError("Non-triangular faces in " + obj.name)
    return points, points[indices].reshape(-1, 3, 3)


def triangle_digest(triangles):
    # +0 and -0 represent the same coordinate in a binary STL.
    xyz = np.array(triangles, dtype="<f4", order="C", copy=True)
    xyz[xyz == 0] = 0
    return hashlib.sha256(xyz).hexdigest()


def load_component(name, part):
    path = out / part["file"]
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if "sha256" in part and digest != part["sha256"]:
        raise ValueError("STL differs from the audited CAD export for " + name)
    count = int.from_bytes(raw[80:84], "little")
    if not count or count != part["topology"]["faces"] or len(raw) != 84 + count * stl_record.itemsize:
        raise ValueError("Binary STL count or size mismatch for " + name)
    source = np.frombuffer(raw, dtype=stl_record, offset=84)["vertices"]
    if not np.isfinite(source).all():
        raise ValueError("Non-finite coordinates for " + name)
    if "FINISHED" not in bpy.ops.wm.stl_import(filepath=str(path)):
        raise ValueError("Could not import " + name)
    obj = bpy.context.object
    obj.name = name
    points, triangles = read_mesh(obj)
    if not np.array_equal(source, triangles):
        raise ValueError("STL geometry or triangle order changed on import for " + name)
    counts = np.asarray(part["triangles_per_cad_face"])
    if not np.issubdtype(counts.dtype, np.integer) or np.any(counts <= 0) or counts.sum() != count:
        raise ValueError("Invalid CAD face ranges for " + name)
    for mat in palette:
        obj.data.materials.append(mat)
    if name == "BED":
        labels = seabed_labels(triangles)
    else:
        first = np.cumsum(counts) - counts
        centers = np.add.reduceat(triangles.mean(axis=1, dtype=float), first, axis=0) / counts[:, None]
        labels = np.repeat([palette.index(finish(name, center)) for center in centers], counts)
    obj.data.polygons.foreach_set("material_index", labels.astype(np.int32))
    proof = dict(
        file=path.name, triangles=count, file_sha256=digest, stl_xyz_sha256=triangle_digest(source)
    )
    return obj, points, proof


objects, vertices, verification = {}, {}, {}
for asset, part in components.items():
    objects[asset], vertices[asset], verification[asset] = load_component(asset, part)
bpy.ops.object.select_all(action="DESELECT")
if "FINISHED" not in bpy.ops.export_scene.gltf(filepath=str(out / "cluster.glb"), export_apply=False):
    raise RuntimeError("GLB export failed")
tint_seabed(objects["BED"])

scene.world = bpy.data.worlds.new("Soft light")
if bpy.app.version < (5, 0, 0):
    scene.world.use_nodes = True
background = scene.world.node_tree.nodes["Background"]
background.inputs[0].default_value = (0.80, 0.89, 1, 1)
background.inputs[1].default_value = 0.78
all_xyz = np.concatenate(list(vertices.values()))
span = float(np.linalg.norm(np.ptp(all_xyz, axis=0)))
middle = Vector((all_xyz.max(axis=0) + all_xyz.min(axis=0)) / 2)
bpy.ops.object.light_add(type="SUN", location=(-9, -12, 19))
sun = bpy.context.object
sun.rotation_euler = (-sun.location).to_track_quat("-Z", "Y").to_euler()
sun.data.energy = 3.6
sun.data.angle = 0.12
bpy.ops.object.light_add(type="AREA", location=middle + Vector((0.13, 0.20, 0.45)) * span)
lamp = bpy.context.object
lamp.rotation_euler = (middle - lamp.location).to_track_quat("-Z", "Y").to_euler()
lamp.data.energy = 2.5 * span**2
lamp.data.shape = "DISK"
lamp.data.size = 0.3 * span

bpy.ops.object.camera_add()
cam = bpy.context.object
scene.camera = cam
cam.data.type = "ORTHO"
cam.data.sensor_fit = "HORIZONTAL"
cam.data.clip_start = 0.001 * span
cam.data.clip_end = 5 * span
scene.render.engine = "CYCLES"
scene.cycles.samples = 18
scene.cycles.use_denoising = True
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    if any(device.type == "OPTIX" for device in prefs.devices):
        for device in prefs.devices:
            device.use = device.type == "OPTIX"
        scene.cycles.device = "GPU"
except (KeyError, TypeError, RuntimeError):
    scene.cycles.device = "CPU"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.resolution_percentage = 100


def detail_selection():
    """Prefer a foreground tree and the actual pipe running to its manifold."""
    candidates = []
    for name, route in routes.items():
        if route["kind"] != "jumper":
            continue
        tree = next((unit for unit in route["owners"] if unit in placements), None)
        if tree:
            x, y, _ = placements[tree]
            candidates.append((y - 0.22 * x, name, tree, route["owners"]))
    if not candidates:
        return [min(placements or equipment)]
    _, pipe, tree, owners = min(candidates)
    focus = [pipe, *(owner for owner in owners if owner)]
    if np.linalg.norm(np.ptp(vertices[pipe], axis=0)) > 0.65 * span:
        return [tree]
    return focus


def render(name, offset, focus=None):
    # Project every STL vertex onto the actual camera axes. With a horizontal
    # sensor fit the orthographic scale specifies the width, also in portrait.
    rotation = (-Vector(offset)).to_track_quat("-Z", "Y") if offset else Quaternion()
    basis = np.array(rotation.to_matrix())
    xyz = all_xyz if focus is None else np.concatenate([vertices[key] for key in focus])
    projected = xyz @ basis
    low, high = projected.min(axis=0), projected.max(axis=0)
    width, height, _ = high - low
    aspect = np.clip(width / height, 0.6, 2.15)
    scene.render.resolution_x = round(2048 * min(1.0, aspect))
    scene.render.resolution_y = round(2048 * min(1.0, 1.0 / aspect))
    aspect = scene.render.resolution_x / scene.render.resolution_y
    target = Vector(basis @ ((low + high) / 2))
    cam.location = target + rotation @ Vector((0, 0, 2 * span))
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = rotation
    cam.data.ortho_scale = 1.09 * max(width, aspect * height)
    bpy.context.view_layer.update()

    # Verify the final Blender projection, including its aspect and clip range.
    camera_matrix = cam.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(), x=scene.render.resolution_x, y=scene.render.resolution_y
    )
    clip = np.array(camera_matrix @ cam.matrix_world.inverted())
    ndc = xyz @ clip[:3, :3].T + clip[:3, 3]
    if not np.isfinite(ndc).all() or np.max(np.abs(ndc)) >= 1:
        raise ValueError("Clipped STL vertices in " + name)
    scene.render.filepath = str(out / (name + ".png"))
    if name == "overview":
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    space = area.spaces.active
                    space.overlay.show_overlays = False
                    space.shading.color_type = "MATERIAL"
                    space.region_3d.view_location = target
                    space.region_3d.view_distance = cam.data.ortho_scale
                    space.region_3d.view_rotation = rotation
        if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(out / "cluster.blend")):
            raise RuntimeError("Could not save the Blender scene")
    if "FINISHED" not in bpy.ops.render.render(write_still=True):
        raise RuntimeError("Rendering failed for " + name)
    return dict(
        focus=focus or list(components),
        vertices_checked=len(xyz),
        ndc_min=ndc.min(axis=0).tolist(),
        ndc_max=ndc.max(axis=0).tolist(),
    )


views = {
    "overview": render("overview", (9, -32, 26)),
    "detail": render("detail", (7, -25, 14), detail_selection()),
    "plan": render("plan", None),
}
if {o for o in scene.objects if o.type == "MESH"} != set(objects.values()):
    raise ValueError("Mesh inventory changed during display")
for asset, obj in objects.items():
    _, triangles = read_mesh(obj)
    proof = verification[asset]
    proof["blender_xyz_sha256"] = triangle_digest(triangles)
    if proof["blender_xyz_sha256"] != proof["stl_xyz_sha256"]:
        raise ValueError("Geometry changed during display for " + asset)
report = dict(
    status="complete",
    blender=bpy.app.version_string,
    world_space="m",
    triangles_unchanged=True,
    components=verification,
    views=views,
)
report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
