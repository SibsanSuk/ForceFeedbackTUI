"""Build the printable STLs, an assembly for the render, and run the fit checks.

    cd cad && ../.venv/bin/python build.py

Outputs
  versions/<VERSION>/stl/<part>.stl   printable parts, in print orientation, sitting on z = 0
  versions/<VERSION>/checks.json      every check result of this release
  versions/<VERSION>/src/             the scripts that made it
  versions/<VERSION>/<VERSION>_stl.zip
  build/assembly/*.stl     every part placed in the world frame (for render_blender.py)
  build/manifest.json      which file is which part, its material and its scene
  base_plate_drill.svg     1:1 hole layout for the 540 x 320 mm board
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

import checks as C
import parts as P

HERE = Path(__file__).parent
RELEASE = HERE / "versions" / P.VERSION
sys.path.insert(0, str(HERE.parent / "sim"))
from fivebar import FiveBar  # noqa: E402

FB = FiveBar(P.L1 / 1000, P.L2 / 1000, P.BASE_D / 1000)
A = {"left": np.array([-P.BASE_D / 2, 0.0]), "right": np.array([P.BASE_D / 2, 0.0])}
RENDER_POSE = (0.0, 600.0)     # handle at the workspace centre [mm]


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
    out = RELEASE / "stl"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.stl"):
        old.unlink()
    report = {}
    for name, (fn, qty, flip) in P.PRINTED.items():
        m = fn()
        if flip:                                  # True = upside down, or a rotation [x, y, z]
            m = m.rotate([180, 0, 0] if flip is True else flip)
        tm = to_trimesh(m)
        tm.apply_translation(-tm.bounds[0] * [0, 0, 1] - [*tm.bounds.mean(axis=0)[:2], 0])
        assert tm.is_watertight, name
        tm.export(out / f"{name}.stl")
        report[name] = dict(quantity=qty, printed_upside_down=flip is True,
                            print_rotation=[180, 0, 0] if flip is True else (flip or [0, 0, 0]),
                            **C.print_report(name, tm))
    print(f"\nPrinted parts {P.VERSION}, in print orientation "
          "(size, ceilings, slopes over 45 deg, bed contact; * = brim advised):")
    for name, r in report.items():
        x, y, z = r["size_mm"]
        bed = "  needs a 256 mm bed" if max(x, y) > 220 and (x + y) / 2 ** 0.5 > 215 else \
              ("  diagonal on a 220 mm bed" if max(x, y) > 220 else "")
        assert r["bodies"] == 1, name
        print(f"  {name:16s} x{r['quantity']}  {x:6.1f} x {y:6.1f} x {z:5.1f} mm  ceil {r['overhang_flat_mm2']:5d}"
              f"  slope {r['overhang_sloped_mm2']:5d}  contact {r['bed_contact_mm2']:6d} mm2"
              f"{' *' if r['brim'] else ''}{'' if r['cg_over_contact'] else '  CG OUTSIDE CONTACT'}{bed}")
    return report


def compare_with_previous(report):
    """Byte-compare every STL with the previous release, so nobody reprints an unchanged part."""
    olds = sorted((p for p in (HERE / "versions").iterdir() if p.is_dir() and p.name != P.VERSION),
                  key=lambda p: int(p.name[1:]))
    if not olds:
        return None
    prev = olds[-1]
    same, changed, new = [], [], []
    for f in sorted((RELEASE / "stl").glob("*.stl")):
        o = prev / "stl" / f.name
        (new if not o.exists() else same if o.read_bytes() == f.read_bytes() else changed).append(f.stem)
    removed = sorted(o.stem for o in (prev / "stl").glob("*.stl") if not (RELEASE / "stl" / o.name).exists())
    print(f"\nCompared with {prev.name}: {len(same)} unchanged, {len(changed)} changed, {len(new)} new, "
          f"{len(removed)} removed")
    return dict(previous=prev.name, unchanged=same, changed=changed, new=new, removed=removed)


# ------------------------------------------------------------------ assembly
LINK_MATS = ("print3", "print4", "print3")


def add_link(add, name, segs, angle, xy):
    for k, seg in enumerate(segs):
        add(f"{name}_{'abc'[k]}", LINK_MATS[k], place(seg, angle, xy))


def enc_board():
    return P.board(P.ENC_BOARD, P.ENC_BOARD, P.ENC_BOARD_T, P.SHAFT_BOTTOM_Z - 6 - 1.5 - P.ENC_BOARD_T)


def assembly(p_mm=RENDER_POSE):
    """List of (name, material, Manifold) in the world frame."""
    q, B, Pm, phi = pose(p_mm)
    items = []

    def add(name, mat, m):
        items.append((name, mat, m))

    add("base_board", "plywood", P.base_plate())
    for i, side in enumerate(("left", "right")):
        a = A[side]
        add(f"joint_base_{side}", "print", place(P.joint_base(), 0, a))
        add(f"encoder_mount_{side}", "print2", place(P.encoder_mount(), 0, a))
        add(f"mt6701_{side}", "pcb", place(enc_board(), 0, a))
        add(f"magnet_holder_{side}", "print2", place(P.magnet_holder(), 0, a))
        add(f"shaft_{side}", "steel", place(P.shaft_base(), 0, a))
        add(f"shaft_spacer_{side}", "print2", place(P.shaft_spacer(), 0, a))
        for z in (28.0, P.TOWER_H - P.BRG_W):
            add(f"bearing_base_{side}_{int(z)}", "steel", place(P.bearing_608(z), 0, a))
        if side == "right":
            add("sector_right", "print", place(P.sector("right"), q[1], a))
            add("stop_screw_right", "steel", place(P.stop_screw("right"), q[1], a))
            add("anchor_screws_right", "steel", place(P.anchor_screws("right"), q[1], a))
            add("cable_sector_right", "cable", place(P.cable_on_sector(q[1]), 0, a))
        else:
            add("sector_left", "print", place(P.sector("left"), q[0] - 180, a))
            add("stop_screw_left", "steel", place(P.stop_screw("left"), q[0] - 180, a))
            add("anchor_screws_left", "steel", place(P.anchor_screws("left"), q[0] - 180, a))
            add("cable_sector_left", "cable",
                place(P.cable_on_sector(180 - q[0]).mirror([1, 0, 0]), 0, a))
        add_link(add, f"link_proximal_{side}", P.link_proximal(), q[i], a)
        mxy = a + P.CAPSTAN_C * np.array([0, -1])
        add(f"motor_775_{side}", "motor", place(P.motor_775(), 0, mxy))
        add(f"drum_{side}", "print2", place(P.drum(), 0, mxy))
        add(f"cable_drum_{side}", "cable", place(P.cable_on_drum(), 0, mxy))
        add(f"drum_guard_{side}", "print2", place(P.drum_guard(), 0, mxy))
        add(f"motor_screws_{side}", "steel", place(P.motor_screws(), 0, mxy))
        # elbow
        add(f"elbow_bearing_{side}", "print", place(P.elbow_bearing(), q[i], B[i]))
        for z in (P.LEV_A["floor"], P.LEV_A["top"] - P.BRG_W):
            add(f"bearing_elbow_{side}_{int(z)}", "steel", place(P.bearing_608(z), 0, B[i]))
        lev = P.LEV_B if side == "left" else P.LEV_C
        add(f"elbow_pin_{side}", "print2", place(P.elbow_pin(lev), phi[i], B[i]))
        add(f"pin_washer_{side}", "print", place(P.pin_washer(P.LEV_A["top"]), 0, B[i]))
        add(f"bolt_elbow_{side}", "steel",
            place(P.bolt_m8(lev["top"], lev["top"] - P.M8_HEAD_H - P.LEV_A["floor"] + 9), 0, B[i]))
        add_link(add, f"link_distal_{side}", P.link_distal(lev), phi[i], B[i])
    # handle joint
    add("end_bearing", "print", place(P.end_bearing(), phi[0], Pm))
    for z in (P.LEV_B["floor"], P.LEV_B["top"] - P.BRG_W):
        add(f"bearing_end_{int(z)}", "steel", place(P.bearing_608(z), 0, Pm))
    add("end_pin", "print2", place(P.end_pin(), phi[1], Pm))
    add("pin_washer_end", "print", place(P.pin_washer(P.LEV_B["top"]), 0, Pm))
    add("caster_leg", "print", place(P.caster_leg(), phi[0], Pm))
    add("ball_unit", "steel", place(P.ball_unit(), 0, Pm))
    add("handle_grip", "handle", place(P.handle_grip(), 0, Pm))
    for name, mat, m in electronics_bay():
        add(name, mat, m)
    return items, (q, B, Pm, phi)


def electronics_bay(lid=True):
    """Tray, lid and the bought parts inside it (placeholders), world frame."""
    out = [("ebox_tray", "shell", P.ebox_tray())]
    if lid:
        out.append(("ebox_lid", "shell2", P.ebox_lid()))
    for side, at in zip(("left", "right"), P.BTS_AT):
        pcb, sink = P.bts_model(*at)
        out += [(f"bts7960_{side}", "pcb", pcb), (f"bts7960_sink_{side}", "alu", sink)]
    out.append(("esp32", "pcb2", P.esp_model()))
    out.append(("e_stop", "estop", P.estop_model()))
    return out


def bay_open():
    """The base unit without the moving parts and with the lid pulled out to the front,
    to show what locks into what."""
    items = [("base_board", "plywood", P.base_plate())]
    for side in ("left", "right"):
        a = A[side]
        mxy = a + P.CAPSTAN_C * np.array([0, -1])
        items.append((f"joint_base_{side}", "print", place(P.joint_base(), 0, a)))
        items.append((f"motor_775_{side}", "motor", place(P.motor_775(), 0, mxy)))
        items.append((f"drum_{side}", "print2", place(P.drum(), 0, mxy)))
        items.append((f"motor_screws_{side}", "steel", place(P.motor_screws(), 0, mxy)))
        lift = 0.0 if side == "left" else 45.0
        items.append((f"drum_guard_{side}", "print2", place(P.drum_guard(), 0, mxy).translate([0, 0, lift])))
    for name, mat, m in electronics_bay():
        if name == "ebox_lid":
            m = m.translate([0, 150.0, 0])
        items.append((name, mat, m))
    return items


EXPLODED_VIEW_DIR = np.array([1.0, -0.12, 0.22])      # from the scene towards the camera


def exploded_joint():
    """Right base joint pulled apart along z, seen from the +x side: joint stack on the
    right (y = 0), motor stack on the left (y = -CAPSTAN_C).
    4th field: (point on the part, label position) as (x, y, z) in mm, or None.
    Leader points are given in the x = 0 plane and then moved towards the camera, which
    keeps them at the same place in the picture but in front of every part."""
    a = (0.0, 0.0)
    C = P.CAPSTAN_C
    m = (0.0, -C)
    q = sum(P.Q_RIGHT) / 2
    RY, LY = 150.0, -(C + 60)
    front = EXPLODED_VIEW_DIR / np.linalg.norm(EXPLODED_VIEW_DIR) * 300.0

    def pt(y, z):
        return tuple(float(v) for v in np.array([0.0, y, z]) + front)

    def R(z, y=20.0):
        return (pt(y, z), pt(RY, z))

    def L(z, y=-C - 25):
        return (pt(y, z), pt(LY, z))

    link_a = place(P.link_proximal()[0], q, a)
    items = [
        ("encoder_mount", "print2", place(P.encoder_mount(), 0, a), -150, R(-148)),
        ("MT6701 board", "pcb", place(enc_board(), 0, a), -125, R(-120)),
        ("magnet_holder + magnet", "print2", place(P.magnet_holder(), 0, a), -105, R(-88)),
        ("608 bearing (lower)", "steel", place(P.bearing_608(28.0), 0, a), -80, R(-48)),
        ("joint_base", "print", place(P.joint_base(), 0, a), 0, R(40, 50)),
        ("608 bearing (top)", "steel", place(P.bearing_608(P.TOWER_H - P.BRG_W), 0, a), 30, R(107)),
        ("shaft_spacer", "print2", place(P.shaft_spacer(), 0, a), 50, R(132)),
        ("sector_right + link socket", "print", place(P.sector("right"), q, a), 85, R(176, 60)),
        ("link_proximal_a", "print3", link_a, 125, R(226, 110)),
        ("8 mm shaft", "steel", place(P.shaft_base(), 0, a), 215, R(280, 8)),
        ("RS-775 motor (from below)", "motor", place(P.motor_775(), 0, m), -130, L(-90)),
        ("drum 14 mm", "print2", place(P.drum(), 0, m), 45, L(131, -C - 10)),
        ("cable, 4 turns", "cable", place(P.cable_on_drum(), 0, m), 45, None),
    ]
    return [(n, mat, mm.translate([0, 0, dz]), lead) for n, mat, mm, dz, lead in items]


def cutaway_encoder():
    """Right base joint cut in half at y = 0, seen from the front, to show where the encoder
    sits. 4th field: (point on the part, label position) as (x, y, z) in mm."""
    keep = lambda m: m.trim_by_plane([0, 1, 0], 0)      # keeps y >= 0
    z_mag = P.SHAFT_BOTTOM_Z - 6.0
    chip_top = z_mag - 1.5
    Y = -1.0

    def lead(px, pz, lz):
        return ((px, Y, pz), (62.0, Y, lz))

    return [
        ("board", "plywood", P.box(-60, 75, 0, 60, -P.PLATE_T, 0), None),
        ("encoder_mount", "print2", keep(P.encoder_mount()), lead(13, 2.0, -6)),
        ("MT6701 board (1.5 mm air gap)", "pcb", keep(enc_board()), lead(7, chip_top - 0.8, 3)),
        ("magnet 6 x 2.5 (diametric)", "magnet", keep(P.cyl(P.MAGNET_D / 2, z_mag, z_mag + P.MAGNET_H)),
         lead(1.5, z_mag + 1.2, 12)),
        ("magnet_holder (set screw on shaft)", "print2", keep(P.magnet_holder()), lead(6.5, 17, 21)),
        ("608 bearing (lower)", "steel", keep(P.bearing_608(28.0)), lead(9, 31.5, 31.5)),
        ("8 mm shaft", "steel", keep(P.shaft_base()), lead(2, 52, 52)),
        ("joint_base (bearing tower)", "print", keep(P.joint_base()), lead(26, 62, 63)),
        ("608 bearing (top)", "steel", keep(P.bearing_608(P.TOWER_H - P.BRG_W)), lead(9, 76.5, 74)),
        ("shaft_spacer", "print2", keep(P.shaft_spacer()), lead(5, 82.5, 83)),
        ("sector hub (2 set screws, captive nuts)", "print", keep(P.sector("right").rotate([0, 0, 25])),
         lead(12, 97, 106)),
    ]


def export_scene(name, items, out_dir):
    files = []
    for k, it in enumerate(items):
        n, mat, m = it[:3]
        leader = it[3] if len(it) > 3 else None
        fn = f"{name}_{k:02d}.stl"
        to_trimesh(m).export(out_dir / fn)
        files.append(dict(file=fn, name=n, material=mat, leader=leader))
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
            sector_reach = P.SECTOR_R + 2                       # sector rim and anchor ears
            w_prox = max(P.LINK_W_PROX)
            checks = {
                # same height (level A): the two printed proximal links
                f"proximal L vs proximal R (need > {w_prox:.0f})": seg_dist(AL, B[0], AR, B[1]),
                # each proximal link and its elbow vs the other side's sector (same height)
                f"proximal link vs other sector (need > {sector_reach + w_prox / 2:.0f})":
                    min(seg_dist(AL, B[0], AR, AR), seg_dist(AR, B[1], AL, AL)),
                # right elbow pin boss (z up to level C) vs left distal link (level B)
                "right elbow pin vs left distal (need > 29)": seg_dist(B[1], B[1], B[0], Pm),
                # caster leg (z 10..116) vs the proximal links and the sectors (level A)
                f"caster leg vs proximal links (need > {20 + w_prox / 2:.0f})":
                    min(seg_dist(Pm, Pm, AL, B[0]), seg_dist(Pm, Pm, AR, B[1])),
                f"caster leg vs sectors (need > {sector_reach + 20:.0f})":
                    min(np.linalg.norm(Pm - AL), np.linalg.norm(Pm - AR)),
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
    def std(length):                         # next common bolt length
        return next(x for x in (50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120) if x >= length)
    print("\nM8 bolts (needed length incl. washer + nut -> buy): "
          f"left elbow {elbow_l:.0f} -> M8x{std(elbow_l)}, right elbow {elbow_r:.0f} -> M8x{std(elbow_r)}, "
          f"handle joint {end:.0f} -> M8x{std(end)} (head inside the handle socket)")
    print(f"Base shafts: 8 mm rod {P.SECTOR_Z0 + 16 - P.SHAFT_BOTTOM_Z:.0f} mm long x2")
    print(f"Optional 20x20 aluminium profile instead of printed links: proximal {P.L1 - 2 * P.TUBE_START:.0f} mm x2, "
          f"distal {P.L2 - 2 * P.TUBE_START:.0f} mm x2, drill 4.5 mm holes "
          f"{P.SLEEVE_BOLTS[0] - P.TUBE_START:.0f} and {P.SLEEVE_BOLTS[1] - P.TUBE_START:.0f} mm from each end")
    link_stiffness()


def interference_check(items):
    """Volume shared by any two parts of the assembly. Press fits and cables are skipped."""
    skip = ("cable", "bearing", "bts7960", "esp32", "e_stop")
    solids = [(n, m, m.bounding_box()) for n, _, m in items if not n.startswith(skip)]
    bad = []
    for i, (na, ma, ba) in enumerate(solids):
        for nb, mb, bb in solids[i + 1:]:
            if any(ba[k] > bb[k + 3] or bb[k] > ba[k + 3] for k in range(3)):
                continue
            v = (ma ^ mb).volume()
            if v > 2.0:
                bad.append((v, na, nb))
    print("\nInterference between parts of the assembly (shared volume > 2 mm3):")
    if not bad:
        print("  none")
    for v, na, nb in sorted(bad, reverse=True):
        print(f"  {na} x {nb}: {v:.0f} mm3")


def link_stiffness():
    """Rough bending estimate of the printed proximal link under the full joint torque."""
    E_petg, E_alu = 3300.0, 69000.0            # MPa (printed part: typical PLA)
    tau = 4.5e3                                # N*mm, joint torque for 10 N at the handle
    L = P.L1
    F = tau / L
    # numerical integration along the taper; 0.6 = 5 walls + 40 % infill compared with solid
    xs = np.linspace(0, L, 400)
    w = np.interp(xs, [0, 100, L - 100, L], [P.TUBE + 2 * P.SLEEVE_WALL, P.LINK_W_PROX[0], P.LINK_W_PROX[1], P.TUBE + 2 * P.SLEEVE_WALL])
    I = P.TUBE * w ** 3 / 12 * 0.6
    defl_print = float(np.sum(F * (L - xs) ** 2 / (E_petg * I)) * (xs[1] - xs[0]))
    I_alu = 0.7e4                              # mm^4, 2020 T-slot profile (typical catalogue value)
    defl_alu = F * L ** 3 / (3 * E_alu * I_alu)
    print(f"  proximal link in plane at full joint torque: printed PLA ~{defl_print:.1f} mm at the elbow, "
          f"20x20 aluminium profile ~{defl_alu:.1f} mm (estimates)")


def drill_template(path: Path):
    """1:1 SVG of the plate with every hole, for printing on A3 sheets or for a CNC shop."""
    w, (y0, y1) = P.BOARD_W, P.BOARD_Y
    holes = []
    for side, a in A.items():
        for hx, hy in P.BASE_HOLES:
            holes.append((a[0] + hx, a[1] + hy, 5.5, "joint_base M5"))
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
        el.append(f'<text x="{X(a[0]) + 6:.1f}" y="{Y(-P.CAPSTAN_C) - 6:.1f}" font-size="5">{side} motor axis</text>')
    el.append(f'<text x="5" y="{y1 - y0 - 5}" font-size="6">ForceFeedbackTUI base plate 1:1, {w:.0f} x {y1 - y0:.0f} mm, 12 mm plywood or any flat board. '
              f'Joint axes 300 mm apart; motor axes {P.CAPSTAN_C:.1f} mm behind. Holes 5.5 mm. Front edge (workspace side) is at the top.</text>')
    el.append(f'<path d="M10 10h100" stroke="black" stroke-width="0.5"/><text x="10" y="18" font-size="5">100 mm (check the print scale)</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{y1 - y0}mm" '
           f'viewBox="0 0 {w} {y1 - y0}">' + "".join(el) + "</svg>")
    path.write_text(svg)


def main():
    results = dict(version=P.VERSION, material=P.MATERIAL,
                   note="Model checks only. Nothing here has been test printed.")
    results["parts"] = export_printables()
    results["files_vs_previous"] = compare_with_previous(results["parts"])
    items, (q, B, Pm, phi) = assembly()
    build = HERE / "build"
    shutil.rmtree(build, ignore_errors=True)
    (build / "assembly").mkdir(parents=True)
    manifest = {
        "pose": dict(handle_mm=list(Pm), q_deg=list(q), elbows_mm=B.tolist(), distal_deg=phi),
        "exploded_view_dir": EXPLODED_VIEW_DIR.tolist(),
        # each anchor post of the right sector and the rim end its cable comes from, world frame
        "anchors_right_mm": [[list(A["right"] + np.array(P.polar(math.hypot(*xy), math.degrees(math.atan2(xy[1], xy[0])) + q[1]))),
                              list(A["right"] + np.array(P.polar(P.SECTOR_R, a_end + q[1])))]
                             for xy, a_end in zip(P._anchor_points(), P._arc_limits_right())],
        "scenes": {
            "assembly": export_scene("asm", items, build / "assembly"),
            "exploded_joint": export_scene("exp", exploded_joint(), build / "assembly"),
            "cutaway_encoder": export_scene("cut", cutaway_encoder(), build / "assembly"),
            "bay_open": export_scene("bay", bay_open(), build / "assembly"),
        },
    }
    (build / "manifest.json").write_text(json.dumps(manifest, indent=1))
    drill_template(HERE / "base_plate_drill.svg")
    capstan_report()
    clearance_checks()
    bolt_report()
    interference_check(items)

    sw = C.sweep_workspace(assembly)
    results["sweep_workspace"] = sw
    print(f"\nWorkspace sweep, {sw['poses']} handle positions incl. edges and corners: "
          f"{len(sw['collisions'])} colliding pairs")
    for k, v in sw["collisions"].items():
        print(f"  {k}: {v['mm3']} mm3 at handle {v['handle_mm']}")
    sj = C.sweep_base_joint()
    results["sweep_base_joint"] = sj
    print(f"Base joint sweep, {sj['poses']} angles over {sj['range_deg']} deg: "
          f"{len(sj['collisions'])} colliding pairs")
    for k, v in sj["collisions"].items():
        print(f"  {k}: {v['mm3']} mm3 at q = {v['q_deg']} deg")
    results["must_collide"] = C.must_collide()
    print("Things that must be blocked:")
    for r in results["must_collide"]:
        print(f"  {'ok  ' if r['blocked'] else 'OPEN'}  {r['test']}: {r['note']}")
    results["stress"] = C.stress_report()
    print("Rough stress in loaded printed features (PLA):")
    for r in results["stress"]:
        print(f"  {r['feature']}: {r['stress_MPa']} MPa vs {r['allowable_MPa']} MPa {r['direction']}, "
              f"x{r['safety_factor']}  [{r['load']}]")

    (RELEASE / "checks.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    src = RELEASE / "src"
    src.mkdir(exist_ok=True)
    for f in ("parts.py", "build.py", "checks.py", "drawings.py", "render_blender.py"):
        shutil.copy(HERE / f, src / f)
    shutil.copy(HERE / "base_plate_drill.svg", RELEASE / "base_plate_drill.svg")
    zp = RELEASE / f"{P.VERSION}_stl"
    zp.with_suffix(".zip").unlink(missing_ok=True)
    shutil.make_archive(str(zp), "zip", RELEASE / "stl")


if __name__ == "__main__":
    main()
