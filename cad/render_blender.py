"""Render the assembly with Blender (no window needed). Run build.py first.

    /Applications/Blender.app/Contents/MacOS/Blender -b -P cad/render_blender.py

Writes JPEGs into docs/img/ and an editable scene to cad/build/assembly.blend.
"""
import json
import math
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
OUT = HERE.parent / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
MM = 0.001

MATERIALS = {               # base colour, metallic, roughness
    "print": ((0.93, 0.42, 0.10, 1), 0.0, 0.45),    # orange PLA/PETG
    "print2": ((0.12, 0.45, 0.80, 1), 0.0, 0.45),   # blue PLA/PETG (small printed parts)
    "print3": ((0.20, 0.22, 0.25, 1), 0.0, 0.50),   # dark grey: printed link segments
    "print4": ((0.45, 0.48, 0.52, 1), 0.0, 0.50),   # lighter grey: the next segment
    "alu": ((0.80, 0.81, 0.83, 1), 1.0, 0.30),
    "steel": ((0.60, 0.61, 0.63, 1), 1.0, 0.25),
    "motor": ((0.70, 0.70, 0.72, 1), 1.0, 0.35),
    "plywood": ((0.78, 0.62, 0.42, 1), 0.0, 0.70),
    "cable": ((0.02, 0.02, 0.02, 1), 0.0, 0.60),
    "pcb": ((0.05, 0.35, 0.12, 1), 0.0, 0.50),
    "pcb2": ((0.05, 0.10, 0.30, 1), 0.0, 0.50),
    "handle": ((0.95, 0.85, 0.15, 1), 0.0, 0.40),   # hot-stick yellow
    "estop": ((0.85, 0.05, 0.05, 1), 0.0, 0.40),
    "magnet": ((0.55, 0.05, 0.08, 1), 0.3, 0.40),
    "shell": ((0.20, 0.22, 0.25, 1), 0.0, 0.50),    # electronics tray
    "shell2": ((0.45, 0.48, 0.52, 1), 0.0, 0.50),   # its lid
}
# Product colours for the overall views: one dark body colour, lighter arms, one accent.
# The exploded and cutaway views keep the colour-coded set above so the parts can be told apart.
PRODUCT = {
    "print": ((0.045, 0.050, 0.058, 1), 0.0, 0.42),
    "print2": ((0.045, 0.050, 0.058, 1), 0.0, 0.42),
    "shell": ((0.045, 0.050, 0.058, 1), 0.0, 0.42),
    "shell2": ((0.085, 0.092, 0.105, 1), 0.0, 0.38),
    "print3": ((0.46, 0.48, 0.50, 1), 0.0, 0.40),
    "print4": ((0.46, 0.48, 0.50, 1), 0.0, 0.40),
    "handle": ((0.95, 0.42, 0.04, 1), 0.0, 0.40),
    "plywood": ((0.30, 0.31, 0.33, 1), 0.0, 0.60),
}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    sc.render.resolution_x, sc.render.resolution_y = 1600, 1000
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 88
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.92, 0.93, 0.95, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.55


def make_materials(override=None, tag=""):
    mats = {}
    for name, (col, met, rough) in {**MATERIALS, **(override or {})}.items():
        m = bpy.data.materials.new(name + tag)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = col
        b.inputs["Metallic"].default_value = met
        b.inputs["Roughness"].default_value = rough
        mats[name] = m
    return mats


def import_scene(entries, mats, coll_name):
    coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(coll)
    objs = []
    for e in entries:
        bpy.ops.wm.stl_import(filepath=str(BUILD / "assembly" / e["file"]), global_scale=MM)
        ob = bpy.context.selected_objects[0]
        ob.name = e["name"]
        for c in ob.users_collection:
            c.objects.unlink(ob)
        coll.objects.link(ob)
        ob.data.materials.clear()
        ob.data.materials.append(mats[e["material"]])
        try:
            bpy.context.view_layer.objects.active = ob
            ob.select_set(True)
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
            ob.select_set(False)
        except Exception:
            pass
        objs.append((ob, e))
    return coll, objs


def lights():
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 2.2
    sun.angle = math.radians(8)
    o = bpy.data.objects.new("sun", sun)
    o.rotation_euler = (math.radians(50), math.radians(10), math.radians(-35))
    bpy.context.scene.collection.objects.link(o)
    fill = bpy.data.lights.new("fill", "SUN")
    fill.energy = 0.5
    o2 = bpy.data.objects.new("fill", fill)
    o2.rotation_euler = (math.radians(-60), 0, math.radians(140))
    bpy.context.scene.collection.objects.link(o2)


def camera(target, direction, dist, lens=50, ortho=None):
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    cam.clip_end = 50
    if ortho:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho
    ob = bpy.data.objects.new("cam", cam)
    bpy.context.scene.collection.objects.link(ob)
    t = Vector(target)
    ob.location = t + Vector(direction).normalized() * dist
    ob.rotation_euler = (t - ob.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = ob
    return ob


def render(path):
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("wrote", path)


def remove_camera():
    for ob in [o for o in bpy.context.scene.objects if o.type == "CAMERA"]:
        bpy.data.objects.remove(ob)


def label(text, at, cam, size=0.011, align="LEFT"):
    cu = bpy.data.curves.new(text, "FONT")
    cu.body = text
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    ob = bpy.data.objects.new("lbl_" + text, cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = at
    ob.rotation_euler = cam.rotation_euler
    m = bpy.data.materials.new("lbl")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.05, 0.05, 0.05, 1)
    cu.materials.append(m)
    return ob


def leader_line(p0, p1, width=0.00025):
    cu = bpy.data.curves.new("leader", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = width
    sp = cu.splines.new("POLY")
    sp.points.add(1)
    sp.points[0].co = (*p0, 1)
    sp.points[1].co = (*p1, 1)
    ob = bpy.data.objects.new("leader", cu)
    bpy.context.scene.collection.objects.link(ob)
    m = bpy.data.materials.new("leader")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.05, 0.05, 0.05, 1)
    cu.materials.append(m)


def draw_leaders(objs, cam, size):
    """Leader line + label for every entry that has one: [[point], [label position]] in mm."""
    right = cam.rotation_euler.to_matrix() @ Vector((1, 0, 0))   # matrix_world is not updated yet
    for ob, e in objs:
        if not e.get("leader"):
            continue
        p0, p1 = (Vector(v) * MM for v in e["leader"])
        to_right = (p1 - p0).dot(right) >= 0
        leader_line(p0, p1 - right * (0.4 * size if to_right else -0.4 * size), width=size * 0.05)
        label(e["name"], p1, cam, size=size, align="LEFT" if to_right else "RIGHT")


def clear_labels():
    for ob in [o for o in bpy.context.scene.objects if o.name.startswith(("lbl_", "leader"))]:
        bpy.data.objects.remove(ob)


def main():
    man = json.loads((BUILD / "manifest.json").read_text())
    reset()
    mats = make_materials()
    product = make_materials(PRODUCT, "_product")
    lights()

    # ---------------- assembly views
    asm, asm_objs = import_scene(man["scenes"]["assembly"], product, "assembly")
    table = bpy.data.materials.new("table")
    table.use_nodes = True
    table.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.70, 0.70, 0.69, 1)
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0, 0.3, -0.0121))
    bpy.context.active_object.name = "table"
    bpy.context.active_object.data.materials.append(table)
    for c in bpy.context.active_object.users_collection:
        c.objects.unlink(bpy.context.active_object)
    asm.objects.link(bpy.data.objects["table"])
    h = man["pose"]["handle_mm"]
    centre = (0.0, 0.25, 0.08)
    camera(centre, (-0.9, -1.1, 0.9), 1.9, lens=40)
    render(OUT / "assembly_iso.jpg")
    remove_camera()
    camera((0.0, 0.2, 0.0), (0, 0, 1), 3.0, ortho=1.62)
    render(OUT / "assembly_top.jpg")
    remove_camera()
    camera((0.15, -0.05, 0.07), (0.9, -1.2, 0.8), 0.55, lens=50)
    render(OUT / "base_joint_closeup.jpg")
    remove_camera()
    camera((h[0] * MM, h[1] * MM, 0.12), (0.8, -1.0, 0.55), 0.55, lens=50)
    render(OUT / "handle_joint_closeup.jpg")
    remove_camera()
    # capstan close-ups on the right joint: top view and a side view from +x
    camera((0.15, -0.055, 0.0), (0, 0, 1), 1.0, ortho=0.34)
    render(OUT / "capstan_top.jpg")
    remove_camera()
    camera((0.15, -0.06, 0.055), (1, 0, 0), 1.0, ortho=0.30)
    render(OUT / "capstan_side.jpg")
    remove_camera()
    # both anchor posts of the right sector: cable from the rim end, turns, M3 screw.
    # Colour-coded materials here, so the black cable shows against the printed parts.
    for ob, e in asm_objs:
        ob.data.materials[0] = mats[e["material"]]
    joint = Vector((0.15, 0.0, 0.0))
    for k, (post, rim) in enumerate(man["anchors_right_mm"]):
        p, r = Vector((*post, 0)) * MM, Vector((*rim, 0)) * MM
        out = (p + r) / 2 - joint
        out.z = 0
        camera(((p.x + r.x) / 2, (p.y + r.y) / 2, 0.094), tuple(out.normalized() + Vector((0, 0, 1.1))), 0.14, lens=50)
        render(OUT / f"cable_anchor_{'ab'[k]}.jpg")
        remove_camera()
    for ob, e in asm_objs:
        ob.data.materials[0] = product[e["material"]]
    bpy.ops.wm.save_as_mainfile(filepath=str(BUILD / "assembly.blend"))

    # ---------------- exploded base joint, seen from the +x side
    asm.hide_render = True
    exp, objs = import_scene(man["scenes"]["exploded_joint"], mats, "exploded")
    cam = camera((0.0, -0.028, 0.082), tuple(man["exploded_view_dir"]), 2.0, ortho=0.86)
    draw_leaders(objs, cam, 0.015)
    render(OUT / "exploded_base_joint.jpg")
    clear_labels()
    remove_camera()

    # ---------------- cutaway: where the encoder sits
    exp.hide_render = True
    cut, objs = import_scene(man["scenes"]["cutaway_encoder"], mats, "cutaway")
    cam = camera((0.04, 0.0, 0.047), (0, -1, 0), 1.0, ortho=0.215)
    draw_leaders(objs, cam, 0.0042)
    render(OUT / "encoder_cutaway.jpg")
    clear_labels()
    remove_camera()

    # ---------------- r5: base unit with the lid pulled out and one guard lifted
    cut.hide_render = True
    import_scene(man["scenes"]["bay_open"], product, "bay_open")
    camera((0.0, -0.03, 0.03), (-0.35, 1.0, 1.05), 0.75, lens=50)
    render(OUT / "base_unit_open.jpg")
    remove_camera()
    camera((0.0, -0.09, 0.04), (0.5, -1.0, 0.6), 0.75, lens=50)
    render(OUT / "base_unit_rear.jpg")
    remove_camera()
    camera((0.0, -0.07, 0.0), (0, 0, 1), 1.0, ortho=0.46)
    render(OUT / "base_unit_top.jpg")


if __name__ == "__main__":      # Blender -P runs this as __main__; cad/desk imports the helpers
    main()
