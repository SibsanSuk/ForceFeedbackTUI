"""Render the desk unit (run desk.py first).

    /Applications/Blender.app/Contents/MacOS/Blender -b -P cad/desk/render_desk.py
    (add "-- gimbal" at the end for the two gimbal close-ups only, "-- balance" for the springs only,
     "-- frustum" for the workspace views only, or shot names such as "-- desk_front")
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import render_blender as RB  # noqa: E402

RB.BUILD = HERE / "build"
OUT = HERE.parent.parent / "docs" / "img"
MM = 0.001


ONLY = []


def frustum_material():
    """See-through blue for the workspace volume (d8)."""
    import bpy
    m = bpy.data.materials.new("frustum")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.0, 0.45, 0.70, 1)
    b.inputs["Roughness"].default_value = 0.6
    b.inputs["Alpha"].default_value = 0.22
    for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        try:
            setattr(m, attr, val)
        except Exception:
            pass
    m.use_backface_culling = False
    return m


def shot(man, key, product, target, direction, dist, name, lens=50, ortho=None, hide=()):
    if ONLY and name not in ONLY:
        return
    RB.reset()
    RB.lights()
    mats = RB.make_materials(RB.PRODUCT if product else None, "p" if product else "")
    mats["frustum"] = frustum_material()
    entries = [e for e in man[key] if e["name"] not in hide]
    RB.import_scene(entries, mats, key)
    RB.camera([v * MM for v in target], direction, dist, lens=lens, ortho=ortho)
    RB.render(OUT / f"{name}.jpg")


def main():
    import math
    man = json.loads((RB.BUILD / "manifest.json").read_text())
    only = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ONLY[:] = [o for o in only if o.startswith("desk_")]
    only = [o for o in only if not o.startswith("desk_")]
    al = math.radians(man.get("mount_deg", 26.0))        # d7: the tower sits turned on the base

    def tw(x, y, z):                                     # tower frame at yaw 0 -> world
        return (x * math.cos(al) - y * math.sin(al), x * math.sin(al) + y * math.cos(al), z)

    g = man["gimbal_world_mm"]
    h, t = man["handle_world_mm"], man["tower_world_mm"]
    mid = [(h[0] + t[0]) / 2, (h[1] + t[1]) / 2, 240.0]
    if "frustum" in man:                                 # d8: the workspace volume over the base
        c = man["handle_world_mm"]
        shot(man, "frustum", True, [c[0], c[1] * 0.5, 215.0], tw(1.0, -0.85, 0.6), 1.55, "desk_frustum")
        shot(man, "frustum", True, [c[0], c[1] * 0.45, 100.0], (0.0, -0.001, 1.0), 2.0, "desk_frustum_top", ortho=1.12)
        shot(man, "frustum", True, [c[0], c[1] * 0.45, 215.0], tw(0.0, -1.0, 0.0), 2.0, "desk_frustum_side", ortho=0.95)
        shot(man, "assembly", True, [-30.0, 0.0, 262.0], tw(1.0, 0.0, 0.04), 1.5, "desk_front")
    if "frustum" in only:
        return
    shot(man, "balance", False, tw(25.0, 30.0, 262.0), tw(0.25, -1.0, 0.2), 0.62, "desk_balance")
    if "balance" in only:
        return
    shot(man, "gimbal", True, g, tw(0.75, -1.0, 0.5), 0.5, "desk_gimbal")
    shot(man, "gimbal_open", False, g, tw(0.9, -0.8, 0.9), 0.42, "desk_gimbal_open")
    if "gimbal" in only:
        return
    shot(man, "assembly", True, mid, tw(1.0, 0.75, 0.42), 1.5, "desk_assembly")
    shot(man, "reach", True, mid, tw(0.9, -0.9, 0.4), 1.6, "desk_reach")
    shot(man, "assembly", True, mid, tw(0.8, -1.0, 0.45), 1.5, "desk_side")
    shot(man, "assembly", True, [mid[0] * 0.6, mid[1] * 0.6, 205.0], tw(-1.0, -0.6, 0.45), 1.5, "desk_rear")
    shot(man, "assembly", True, [mid[0], mid[1], 150.0], (0.0, -0.05, 1.0), 1.7, "desk_top")
    shot(man, "open", False, tw(-20.0, 30.0, 220.0), tw(-0.75, -1.0, 0.35), 0.8, "desk_open")
    shot(man, "base", False, (0.0, -30.0, 50.0), (0.3, -0.6, 1.0), 0.78, "desk_base_open")
    shot(man, "assembly", True, (40.0, -60.0, 150.0), (1.0, -0.25, 0.3), 1.05, "desk_estop")   # d10: e-stop on the tail wall
    if "encoder" in man:                                 # d12: motor encoders at the drum tips
        e = man["encoder_world_mm"]
        shot(man, "encoder", False, [(e[0][0] + e[1][0]) / 2, e[0][1], (e[0][2] + e[1][2]) / 2], (0.75, -0.7, 0.8), 0.34,
             "desk_encoder")
        shot(man, "encoder_yaw", False, e[2], (-0.5, -1.0, 0.75), 0.36, "desk_encoder_yaw")
    if "clamp_world_mm" in man:                          # d13: the clamp of the proximal hub on the arm shaft
        shot(man, "assembly", True, man["clamp_world_mm"], (-1.0, -0.2, 0.55), 0.15, "desk_clamp")
    if "cover_on" in man:                                # d14: joints without screws
        shot(man, "cover_on", False, [t[0], t[1], 270.0], tw(-1.0, 0.5, 0.12), 0.95, "desk_cover_on")
        shot(man, "cap", False, (0.0, 0.0, 9.0), (0.12, -0.5, 1.0), 0.17, "desk_cap")

main()
