"""Render the desk unit (run desk.py first).

    /Applications/Blender.app/Contents/MacOS/Blender -b -P cad/desk/render_desk.py
    (add "-- gimbal" at the end for the two gimbal close-ups only, "-- balance" for the springs only)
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


def shot(man, key, product, target, direction, dist, name, lens=50, ortho=None, hide=()):
    RB.reset()
    RB.lights()
    mats = RB.make_materials(RB.PRODUCT if product else None, "p" if product else "")
    entries = [e for e in man[key] if e["name"] not in hide]
    RB.import_scene(entries, mats, key)
    RB.camera([v * MM for v in target], direction, dist, lens=lens, ortho=ortho)
    RB.render(OUT / f"{name}.jpg")


def main():
    man = json.loads((RB.BUILD / "manifest.json").read_text())
    only = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    g = man["gimbal_world_mm"]
    shot(man, "balance", False, (25.0, 30.0, 262.0), (0.25, -1.0, 0.2), 0.62, "desk_balance")
    if "balance" in only:
        return
    shot(man, "gimbal", True, g, (0.8, 1.0, 0.5), 0.5, "desk_gimbal")
    shot(man, "gimbal_open", False, g, (0.25, 1.0, 0.85), 0.42, "desk_gimbal_open")
    if "gimbal" in only:
        return
    tgt = (130.0, 60.0, 240.0)
    shot(man, "assembly", True, tgt, (0.62, 1.0, 0.42), 1.35, "desk_assembly")
    shot(man, "reach", True, (150.0, 110.0, 245.0), (0.62, 1.0, 0.42), 1.3, "desk_reach")
    shot(man, "assembly", True, (40.0, 20.0, 205.0), (-0.9, -1.0, 0.45), 1.35, "desk_rear")
    shot(man, "open", False, (-20.0, 30.0, 220.0), (-0.75, -1.0, 0.35), 0.8, "desk_open")
    shot(man, "base", False, (0.0, -40.0, 50.0), (0.25, -0.6, 1.0), 0.65, "desk_base_open", hide=("e_stop",))

main()
