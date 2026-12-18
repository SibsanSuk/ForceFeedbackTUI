"""Build the printable STLs, an assembly for the render, and run the fit checks.

    cd cad && ../.venv/bin/python build.py

Outputs
  stl/<part>.stl           printable parts, in print orientation, sitting on z = 0
  build/assembly/*.stl     every part placed in the world frame (for render_blender.py)
  build/manifest.json      which file is which part, its material and its scene
  base_plate_drill.svg     1:1 hole layout for the 540 x 320 mm plywood plate
Then prints the checks: print-bed size of each part, link clearances over the whole
workspace, cable travel on the sector and the bolt lengths to buy.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

import parts as P

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "sim"))
from fivebar import FiveBar  # noqa: E402

FB = FiveBar(P.L1 / 1000, P.L2 / 1000, P.BASE_D / 1000)
A = {"left": np.array([-P.BASE_D / 2, 0.0]), "right": np.array([P.BASE_D / 2, 0.0])}
RENDER_POSE = (0.0, 600.0)     # handle at the workspace centre [mm]

# parts that print better upside down
FLIP_FOR_PRINT = {"caster_leg"}


def to_trimesh(m) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts), process=True)


def place(m, angle_deg: float, xy) -> "P.Manifold":
    return m.rotate([0, 0, angle_deg]).translate([xy[0], xy[1], 0])


def pose(p_mm):
    """Joint angles and every joint position for the handle at p_mm."""
    q = FB.ik(np.array(p_mm) / 1000)
    if q is None:
        raise ValueError(f"{p_mm} is out of reach")
    B = FB.elbows(q) * 1000
    Pm = np.array(p_mm, float)
    phi = [math.degrees(math.atan2(*(Pm - B[i])[::-1])) for i in range(2)]
    return np.degrees(q), B, Pm, phi


# ------------------------------------------------------------------ printable STLs
def export_printables():
    out = HERE / "stl"
    out.mkdir(exist_ok=True)
    rows = []
    for name, (fn, qty) in P.PRINTED.items():
        m = fn()
        if name in FLIP_FOR_PRINT:
            m = m.rotate([180, 0, 0])
        tm = to_trimesh(m)
        tm.apply_translation(-tm.bounds[0] * [0, 0, 1] - [*tm.bounds.mean(axis=0)[:2], 0])
        assert tm.is_watertight, name
        tm.export(out / f"{name}.stl")
        ext = tm.extents
        rows.append((name, qty, ext, tm.volume / 1000))
    print("\nPrinted parts (bed footprint x by y, height, volume):")
    for name, qty, ext, vol in rows:
        flag = "  <-- needs a 256 mm bed" if max(ext[:2]) > 220 else ""
        print(f"  {name:16s} x{qty}  {ext[0]:6.1f} x {ext[1]:6.1f} mm, h {ext[2]:5.1f} mm, "
              f"{vol:6.1f} cm3{flag}")
    return rows


# ------------------------------------------------------------------ assembly
def assembly(p_mm=RENDER_POSE):
    """List of (name, material, Manifold) in the world frame."""
    q, B, Pm, phi = pose(p_mm)
    items = []

    def add(name, mat, m):
        items.append((name, mat, m))

    add("base_plate", "plywood", P.base_plate())
    for i, side in enumerate(("left", "right")):
        a = A[side]
        add(f"bearing_tower_{side}", "print", place(P.bearing_tower(), 0, a))
        add(f"encoder_mount_{side}", "print2", place(P.encoder_mount(), 0, a))
        add(f"mt6701_{side}", "pcb", place(P.board(P.ENC_BOARD, P.ENC_BOARD, P.ENC_BOARD_T,
                                                    P.SHAFT_BOTTOM_Z - 6 - 1.5 - P.ENC_BOARD_T), 0, a))
        add(f"magnet_holder_{side}", "print2", place(P.magnet_holder(), 0, a))
        add(f"shaft_{side}", "steel", place(P.shaft_base(), 0, a))
        add(f"shaft_spacer_{side}", "print2", place(P.shaft_spacer(), 0, a))
        for z in (28.0, P.TOWER_H - P.BRG_W):
            add(f"bearing_base_{side}_{int(z)}", "steel", place(P.bearing_608(z), 0, a))
        if side == "right":
            add("sector_right", "print", place(P.sector("right"), q[1], a))
            add("cable_sector_right", "cable", place(P.cable_on_sector(q[1]), 0, a))
        else:
            add("sector_left", "print", place(P.sector("left"), q[0] - 180, a))
            add("cable_sector_left", "cable",
                place(P.cable_on_sector(180 - q[0]).mirror([1, 0, 0]), 0, a))
        add(f"tube_proximal_{side}", "alu", place(P.tube(P.L1 - 2 * P.TUBE_START, P.LEV_A), q[i], a))
        mxy = a + P.CAPSTAN_C * np.array([0, -1])
        add(f"motor_tower_{side}", "print", place(P.motor_tower(), 0, mxy))
        add(f"motor_775_{side}", "motor", place(P.motor_775(), 0, mxy))
        add(f"drum_{side}", "print2", place(P.drum(), 0, mxy))
        add(f"cable_drum_{side}", "cable", place(P.cable_on_drum(), 0, mxy))
        # elbow
        add(f"elbow_bearing_{side}", "print", place(P.elbow_bearing(), q[i], B[i]))
        for z in (P.LEV_A["floor"], P.LEV_A["top"] - P.BRG_W):
            add(f"bearing_elbow_{side}_{int(z)}", "steel", place(P.bearing_608(z), 0, B[i]))
        lev = P.LEV_B if side == "left" else P.LEV_C
        add(f"elbow_pin_{side}", "print2", place(P.elbow_pin(lev), phi[i], B[i]))
        add(f"bolt_elbow_{side}", "steel",
            place(P.bolt_m8(lev["top"], lev["top"] - P.M8_HEAD_H - P.LEV_A["floor"] + 9), 0, B[i]))
        add(f"tube_distal_{side}", "alu", place(P.tube(P.L2 - 2 * P.TUBE_START, lev), phi[i], B[i]))
    # handle joint
    add("end_bearing", "print", place(P.end_bearing(), phi[0], Pm))
    for z in (P.LEV_B["floor"], P.LEV_B["top"] - P.BRG_W):
        add(f"bearing_end_{int(z)}", "steel", place(P.bearing_608(z), 0, Pm))
    add("end_pin", "print2", place(P.end_pin(), phi[1], Pm))
    add("caster_leg", "print", place(P.caster_leg(), phi[0], Pm))
    add("ball_unit", "steel", place(P.ball_unit(), 0, Pm))
    add("handle", "handle", place(P.handle(), 0, Pm))
    # electronics, placeholders on the back of the plate
    add("bts7960_left", "pcb", place(P.board(50, 50, 40), 0, (-60, -205)))
    add("bts7960_right", "pcb", place(P.board(50, 50, 40), 0, (60, -205)))
    add("esp32", "pcb2", place(P.board(55, 28, 12), 0, (0, -150)))
    add("e_stop", "estop", place(P.cyl(20, 0, 30) + P.cyl(14, 30, 45), 0, (230, -215)))
    return items, (q, B, Pm, phi)


def exploded_joint():
    """Right base joint (stack at x = 0) and its motor (stack at x = -170), pulled apart
    along z. The 4th field is the z offset, the 5th which side the label goes."""
    a = (0.0, 0.0)
    m = (-170.0, 0.0)
    q = 40.0
    qx, qy = math.cos(math.radians(q)), math.sin(math.radians(q))
    items = [
        ("encoder_mount", "print2", place(P.encoder_mount(), 0, a), -150, "R"),
        ("MT6701 board", "pcb", place(P.board(P.ENC_BOARD, P.ENC_BOARD, P.ENC_BOARD_T,
                                              P.SHAFT_BOTTOM_Z - 6 - 1.5 - P.ENC_BOARD_T), 0, a), -125, "R"),
        ("magnet_holder + magnet", "print2", place(P.magnet_holder(), 0, a), -95, "R"),
        ("608 bearing (lower)", "steel", place(P.bearing_608(28.0), 0, a), -70, "R"),
        ("bearing_tower", "print", place(P.bearing_tower(), 0, a), 0, "R"),
        ("608 bearing (top)", "steel", place(P.bearing_608(P.TOWER_H - P.BRG_W), 0, a), 30, "R"),
        ("shaft_spacer", "print2", place(P.shaft_spacer(), 0, a), 50, "R"),
        ("sector_right", "print", place(P.sector("right"), q, a), 85, "R"),
        ("8 mm shaft", "steel", place(P.shaft_base(), 0, a), 200, "R"),
        ("20x20 tube", "alu", place(P.tube(160, P.LEV_A), q, a).translate([60 * qx, 60 * qy, 0]), 130, "R"),
        ("motor_tower", "print", place(P.motor_tower(), 0, m), 0, "L"),
        ("RS-775 motor", "motor", place(P.motor_775(), 0, m), -120, "L"),
        ("drum", "print2", place(P.drum(), 0, m), 45, "L"),
        ("cable (4 turns)", "cable", place(P.cable_on_drum(), 0, m), 45, None),
    ]
    return [(n, mat, mm.translate([0, 0, dz]), side) for n, mat, mm, dz, side in items]


def cutaway_encoder():
    """Right base joint cut in half at y = 0, seen from the front, to show where the encoder
    sits. 4th field: (point on the part, label position) as (x, z) in mm."""
    keep = lambda m: m.trim_by_plane([0, 1, 0], 0)      # keeps y >= 0
    z_mag = P.SHAFT_BOTTOM_Z - 6.0
    chip_top = z_mag - 1.5
    items = [
        ("plate", "plywood", P.box(-60, 70, 0, 60, -P.PLATE_T, 0), None),
        ("encoder_mount", "print2", keep(P.encoder_mount()), ((13, 2.0), (60, -6))),
        ("MT6701 board (1.5 mm air gap)", "pcb",
         keep(P.board(P.ENC_BOARD, P.ENC_BOARD, P.ENC_BOARD_T, chip_top - P.ENC_BOARD_T)), ((7, chip_top - 0.8), (60, 3))),
        ("magnet 6 x 2.5 (diametric)", "magnet", keep(P.cyl(P.MAGNET_D / 2, z_mag, z_mag + P.MAGNET_H)),
         ((1.5, z_mag + 1.2), (60, 12))),
        ("magnet_holder (set screw on shaft)", "print2", keep(P.magnet_holder()), ((6.5, 17), (60, 21))),
        ("608 bearing (lower)", "steel", keep(P.bearing_608(28.0)), ((9, 31.5), (60, 31.5))),
        ("8 mm shaft", "steel", keep(P.shaft_base()), ((2, 52), (60, 52))),
        ("bearing_tower", "print", keep(P.bearing_tower()), ((24, 62), (60, 63))),
        ("608 bearing (top)", "steel", keep(P.bearing_608(P.TOWER_H - P.BRG_W)), ((9, 76.5), (60, 74))),
        ("shaft_spacer", "print2", keep(P.shaft_spacer()), ((5, 82.5), (60, 83))),
        ("sector hub (2 set screws)", "print", keep(P.sector("right").rotate([0, 0, 25])), ((12, 97), (60, 104))),
    ]
    return items


def export_scene(name, items, out_dir):
    files = []
    for k, it in enumerate(items):
        n, mat, m = it[:3]
        labels = it[3] if len(it) > 3 else None
        leader = None
        if isinstance(labels, tuple):
            leader, labels = labels, "leader"
        fn = f"{name}_{k:02d}.stl"
        to_trimesh(m).export(out_dir / fn)
        bb = m.bounding_box()
        files.append(dict(file=fn, name=n, material=mat,
                          bbox=[list(bb[:3]), list(bb[3:])], label=labels, leader=leader))
    return files


# ------------------------------------------------------------------ checks
def seg_dist(p, q, r, s):
    """Shortest distance between 2-D segments pq and rs."""
    def pt_seg(x, a, b):
        ab = b - a
        if ab @ ab < 1e-12:
            return float(np.linalg.norm(x - a))
        t = np.clip((x - a) @ ab / (ab @ ab), 0, 1)
        return np.linalg.norm(a + t * ab - x)
    d1, d2 = q - p, s - r
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) > 1e-12:
        t = ((r - p)[0] * d2[1] - (r - p)[1] * d2[0]) / den
        u = ((r - p)[0] * d1[1] - (r - p)[1] * d1[0]) / den
        if 0 <= t <= 1 and 0 <= u <= 1:
            return 0.0
    return min(pt_seg(p, r, s), pt_seg(q, r, s), pt_seg(r, p, q), pt_seg(s, p, q))


def clearance_checks(n=41):
    side = 600.0
    worst = {}
    for y in np.linspace(600 - side / 2, 600 + side / 2, n):
        for x in np.linspace(-side / 2, side / 2, n):
            q, B, Pm, _ = pose((x, y))
            AL, AR = A["left"], A["right"]
            checks = {
                # same height (level A): the two proximal tubes, ends carry a 34 mm housing
                "proximal L vs proximal R (need > 30)": seg_dist(AL, B[0], AR, B[1]),
                # right elbow pin boss (z up to level C) vs left distal tube (level B)
                "right elbow pin vs left distal (need > 29)": seg_dist(B[1], B[1], B[0], Pm),
                # caster leg (z 10..116) vs the proximal tubes (level A)
                "caster leg vs proximal tubes (need > 31)": min(seg_dist(Pm, Pm, AL, B[0]),
                                                                  seg_dist(Pm, Pm, AR, B[1])),
                # left distal sleeve at the handle joint vs right distal sleeve: different levels
                "distal angle at handle [deg] (singular near 0/180)":
                    math.degrees(FB.distal_angle(np.radians(q))),
            }
            for k, v in checks.items():
                lo, hi = worst.get(k, (math.inf, -math.inf))
                worst[k] = (min(lo, v), max(hi, v))
    print("\nClearances in plan over the 60 x 60 cm workspace (min .. max, mm):")
    for k, (lo, hi) in worst.items():
        need = float(k.split("need > ")[1].rstrip(")")) if "need >" in k else None
        ok = "" if need is None else ("  OK" if lo > need else "  <-- TOO CLOSE")
        print(f"  {k:55s} {lo:7.1f} .. {hi:7.1f}{ok}")


def capstan_report():
    a0, a1 = P._arc_limits_right()
    print(f"\nCapstan: sector R {P.SECTOR_R} mm, drum R {P.DRUM_R} mm, cable {P.CABLE_D} mm"
          f" -> ratio {P.RATIO:.2f}:1, motor axis {P.CAPSTAN_C:.1f} mm from the joint axis")
    print(f"  sector arc (link frame, right side) {a0:.1f} .. {a1:.1f} deg, "
          f"span {a1 - a0:.1f} deg for {P.Q_RIGHT[1] - P.Q_RIGHT[0]:.1f} deg of joint travel")
    travel = math.radians(a1 - a0) * P.SECTOR_R
    print(f"  cable on the rim {travel:.0f} mm, so cut ~{travel + 2 * 60 + 4 * 2 * math.pi * P.DRUM_R:.0f} mm "
          f"per joint (rim + anchors + 4 turns on the drum)")


def bolt_report():
    elbow_l = P.LEV_B["top"] - P.M8_HEAD_H - P.LEV_A["floor"] + 9
    elbow_r = P.LEV_C["top"] - P.M8_HEAD_H - P.LEV_A["floor"] + 9
    end = P.LEV_C["top"] + 4 - P.LEV_B["floor"] + 9
    print("\nM8 bolts (shank length incl. washer + nut): "
          f"left elbow {elbow_l:.0f} -> M8x60/65, right elbow {elbow_r:.0f} -> M8x90, "
          f"handle joint {end:.0f} -> M8x70 (head inside the handle socket)")
    print(f"Base shafts: 8 mm rod {P.SECTOR_Z0 + 16 - P.SHAFT_BOTTOM_Z:.0f} mm long x2")
    print(f"Tubes 20x20: proximal {P.L1 - 2 * P.TUBE_START:.0f} mm x2, distal {P.L2 - 2 * P.TUBE_START:.0f} mm x2")


def drill_template(path: Path):
    """1:1 SVG of the plate with every hole, for printing on A3 sheets or for a CNC shop."""
    w, y0, y1 = 540.0, -250.0, 70.0
    holes = []
    for side, a in A.items():
        for sx in (-1, 1):
            for sy in (-1, 1):
                holes.append((a[0] + 35 * sx, a[1] + 35 * sy, 5.5, "bearing tower M5"))
                mx, my = a[0] + 36 * sx, -P.CAPSTAN_C + 25 * sy
                holes.append((mx, my, 5.5, "motor tower M5 (slot +-5)"))
        holes.append((a[0], a[1], 0, "joint axis"))
        holes.append((a[0], -P.CAPSTAN_C, 0, "motor axis"))
    def X(x): return x + w / 2
    def Y(y): return y1 - y
    el = [f'<rect x="0" y="0" width="{w}" height="{y1 - y0}" fill="none" stroke="black" stroke-width="0.5"/>']
    for x, y, d, label in holes:
        if d:
            el.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="{d / 2}" fill="none" stroke="red" stroke-width="0.3"/>')
        el.append(f'<path d="M{X(x) - 4:.2f} {Y(y):.2f}h8M{X(x):.2f} {Y(y) - 4:.2f}v8" stroke="black" stroke-width="0.2"/>')
    for side, a in A.items():
        el.append(f'<text x="{X(a[0]) + 6:.1f}" y="{Y(a[1]) - 6:.1f}" font-size="5">{side} joint axis</text>')
        el.append(f'<text x="{X(a[0]) + 6:.1f}" y="{Y(-P.CAPSTAN_C) - 6:.1f}" font-size="5">{side} motor axis (slots, y +-5)</text>')
    el.append(f'<text x="5" y="{y1 - y0 - 5}" font-size="6">ForceFeedbackTUI base plate 1:1, 540 x 320 x 12 mm plywood. '
              f'Joint axes 300 mm apart; motor axes {P.CAPSTAN_C:.1f} mm behind. Holes 5.5 mm. Front edge (workspace side) is at the top.</text>')
    el.append(f'<path d="M10 10h100" stroke="black" stroke-width="0.5"/><text x="10" y="18" font-size="5">100 mm (check the print scale)</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{y1 - y0}mm" '
           f'viewBox="0 0 {w} {y1 - y0}">' + "".join(el) + "</svg>")
    path.write_text(svg)


def main():
    export_printables()
    items, (q, B, Pm, phi) = assembly()
    build = HERE / "build"
    shutil.rmtree(build, ignore_errors=True)
    (build / "assembly").mkdir(parents=True)
    manifest = {
        "pose": dict(handle_mm=list(Pm), q_deg=list(q), elbows_mm=B.tolist(), distal_deg=phi),
        "scenes": {
            "assembly": export_scene("asm", items, build / "assembly"),
            "exploded_joint": export_scene("exp", exploded_joint(), build / "assembly"),
            "cutaway_encoder": export_scene("cut", cutaway_encoder(), build / "assembly"),
        },
    }
    (build / "manifest.json").write_text(json.dumps(manifest, indent=1))
    drill_template(HERE / "base_plate_drill.svg")
    capstan_report()
    clearance_checks()
    bolt_report()


if __name__ == "__main__":
    main()
