"""Render the passive mockup xy1m1 (run bench_mock.py first).

    /Applications/Blender.app/Contents/MacOS/Blender -b -P cad/desk/render_mock.py

Colours: pink = printed stand-in for hardware, green = new printed part of xy1m1, the rest as
in the pictures of xy1.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import render_blender as RB  # noqa: E402

RB.BUILD = HERE / "bench" / "build_m1"
OUT = HERE / "bench" / "xy1m1" / "img"
MM = 0.001
EXTRA = {"dummy": ((0.92, 0.22, 0.50, 1), 0.0, 0.45), "new": ((0.05, 0.62, 0.45, 1), 0.0, 0.45)}


def shot(man, key, target, direction, dist, name, lens=50, ortho=None, hide=()):
    RB.reset()
    RB.lights()
    mats = RB.make_materials(EXTRA, "")
    entries = [e for e in man[key] if not e["name"].startswith(tuple(hide))] if hide else man[key]
    RB.import_scene(entries, mats, key)
    RB.camera([v * MM for v in target], direction, dist, lens=lens, ortho=ortho)
    RB.render(OUT / f"{name}.jpg")


def main():
    man = json.loads((RB.BUILD / "manifest.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    j = man["joint0_world_mm"]
    shot(man, "mock", [190.0, -15.0, 100.0], (1.0, -1.05, 0.95), 1.4, "mock_overview")
    shot(man, "mock", [190.0, -10.0, 100.0], (0.0, -0.001, 1.0), 2.0, "mock_top", ortho=0.98)
    shot(man, "mock", [190.0, 0.0, 120.0], (0.0, -1.0, 0.0), 2.0, "mock_side", ortho=0.72)
    shot(man, "explode", [170.0, -20.0, 290.0], (1.0, -1.25, 0.42), 1.75, "mock_explode", lens=50)
    shot(man, "enc_cut", [j[0], j[1], 88.0], (1.0, 0.0, 0.10), 0.21, "mock_encoder_cut")
    shot(man, "under", [0.0, 0.0, 75.0], (0.75, -0.55, -0.8), 0.5, "mock_under")


main()
