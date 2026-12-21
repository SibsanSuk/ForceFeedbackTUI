"""Render the flat test bench (run bench_xy.py first).

    /Applications/Blender.app/Contents/MacOS/Blender -b -P cad/desk/render_bench.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import render_blender as RB  # noqa: E402

RB.BUILD = HERE / "bench" / "build"
OUT = HERE / "bench" / "xy1" / "img"
MM = 0.001


def shot(man, key, target, direction, dist, name, lens=50, ortho=None, hide=()):
    RB.reset()
    RB.lights()
    mats = RB.make_materials(None, "")
    entries = [e for e in man[key] if e["name"] not in hide]
    RB.import_scene(entries, mats, key)
    RB.camera([v * MM for v in target], direction, dist, lens=lens, ortho=ortho)
    RB.render(OUT / f"{name}.jpg")


def main():
    man = json.loads((RB.BUILD / "manifest.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    h = man["handle_world_mm"]
    shot(man, "bench", [190.0, -10.0, 110.0], (1.0, -1.05, 0.95), 1.35, "bench_overview")
    shot(man, "bench", [185.0, -15.0, 100.0], (0.0, -0.001, 1.0), 2.0, "bench_top", ortho=0.95)
    shot(man, "bench_reach", [170.0, -10.0, 120.0], (-0.55, -1.0, 0.75), 1.3, "bench_reach")
    shot(man, "handle_cut", [h[0], 0.0, 180.0], (0.0, -1.0, 0.08), 0.42, "bench_handle_cut")
    shot(man, "cradle", [0.0, 0.0, 70.0], (-1.0, -0.75, 0.55), 0.85, "bench_cradle")


main()
