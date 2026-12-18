"""Parametric parts for the 2-DoF five-bar haptic device, low-cost build:
RS-775 brushed motor + cable capstan (about 19:1) on each base joint.

Units: millimetres. World frame: x right, y forward (toward the workspace), z up.
The top of the base plate is z = 0.

Every part is built in its own joint frame (origin on the joint axis, z already at its
assembly height) so that build.py can place it with one rotation about z and one
translation. Parts are modelled for the RIGHT side; left-side parts that are not
symmetric about the x axis are mirrored in x.

Checked dimensions are marked VERIFY where they come from a shop listing, not a datasheet:
measure the real part and change the constant before printing.
"""
from __future__ import annotations

import math

import numpy as np
from manifold3d import CrossSection, Manifold

SEG = 96  # circle segments

# ---------------------------------------------------------------- mechanism (from sim/design.json)
L1 = 425.0          # proximal link, joint axis to elbow axis
L2 = 625.0          # distal link, elbow axis to handle axis
BASE_D = 300.0      # distance between the two base joints
Q_RIGHT = (-46.6, 96.3)  # right base joint range over the 60 x 60 cm workspace [deg]

# ---------------------------------------------------------------- bought parts
# RS-775 motor, ZTYD-775 24 V 3500 rpm (VERIFY all of these on the real motor)
M775_D = 42.0         # body diameter
M775_L = 66.7         # body length, face to rear end cap
M775_BOSS_D = 17.5    # front bearing boss
M775_BOSS_H = 4.5
M775_SHAFT_D = 5.0
M775_SHAFT_L = 17.0   # shaft length beyond the face
M775_HOLE_SPACING = 29.0  # two M4 holes on the face

# 608 bearing 8 x 22 x 7
BRG_OD, BRG_ID, BRG_W = 22.0, 8.0, 7.0
BRG_POCKET = 22.15    # press fit for PLA/PETG, tune for your printer

# aluminium square tube for the links
TUBE = 20.0           # 20 x 20 mm, wall 1.5 mm
TUBE_CLEAR = 0.6

# cable: braided PE (Dyneema) fishing line, 8-strand, 120 lb class (0.50 mm, ~55 kg)
CABLE_D = 0.5

# MT6701 magnetic encoder board and its diametric magnet (VERIFY board size)
ENC_BOARD = 20.0      # square board side, pocket is 0.4 mm larger
ENC_BOARD_T = 1.6
MAGNET_D, MAGNET_H = 6.0, 2.5

# ball transfer unit under the handle joint (CY-15A style, M8 stud)
BALL_UNIT_H = 22.0    # table surface to the top of the unit body (VERIFY)
PLATE_T = 12.0        # plywood base plate

# ---------------------------------------------------------------- capstan
SECTOR_R = 120.0                    # cable radius on the sector rim
DRUM_R = 6.0                        # drum radius on the motor shaft
CAPSTAN_C = SECTOR_R + DRUM_R + CABLE_D   # joint axis to motor axis
RATIO = (SECTOR_R + CABLE_D / 2) / (DRUM_R + CABLE_D / 2)
ARC_MARGIN = 11.0                   # extra degrees of rim at each end of the travel
MOTOR_WORLD_ANGLE = -90.0           # motors sit straight behind the joints

# ---------------------------------------------------------------- heights (z, world)
TOWER_H = 80.0                       # bearing tower and motor tower top
SECTOR_Z0, SECTOR_T = 85.0, 6.0      # sector plate
SLEEVE_WALL, SLEEVE_FLOOR, SLEEVE_ROOF = 3.5, 4.0, 3.5
SLEEVE_IN = TUBE + TUBE_CLEAR        # 20.6
SLEEVE_LEN = 74.0                    # tube engagement
SLEEVE_START = 14.0                  # distance from joint axis to the sleeve's inner end
TUBE_START = 20.0                    # tube ends this far from each joint axis


def level(floor_z: float) -> dict:
    """z values of one link layer, from the bottom of its sleeve floor."""
    tube_z = floor_z + SLEEVE_FLOOR
    roof_z = tube_z + SLEEVE_IN
    return dict(floor=floor_z, tube=tube_z, roof=roof_z, top=roof_z + SLEEVE_ROOF)


LEV_A = level(SECTOR_Z0 + SECTOR_T - SLEEVE_FLOOR)   # proximal tubes (floor = sector plate)
LEV_B = level(LEV_A["top"] + 0.9)                      # left distal tube
LEV_C = level(LEV_B["top"] + 1.0)                      # right distal tube
HUB_D = 30.0
BOSS_D = 24.0         # elbow pin boss
HOUSING_D = 34.0      # elbow bearing housing
END_HOUSING_D = 40.0  # handle-joint bearing housing (room for the caster leg screws)
HANDLE_D = 25.0       # hot-stick stand-in: 25 mm PVC or aluminium tube
M8_HEAD_D, M8_HEAD_H = 13.5, 5.5


# ================================================================ helpers
def box(x0, x1, y0, y1, z0, z1) -> Manifold:
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl(r, z0, z1, x=0.0, y=0.0, seg=SEG) -> Manifold:
    return Manifold.cylinder(z1 - z0, r, r, seg).translate([x, y, z0])


def hcyl(r, length, axis="x", center=(0, 0, 0), seg=48) -> Manifold:
    """Cylinder along x or y, centred on `center`."""
    c = Manifold.cylinder(length, r, r, seg, True)
    c = c.rotate([0, 90, 0]) if axis == "x" else c.rotate([90, 0, 0])
    return c.translate(list(center))


def hexagon(af, z0, z1, x=0.0, y=0.0) -> Manifold:
    """Hex prism with across-flats `af` (nut trap)."""
    r = af / math.sqrt(3)
    return Manifold.cylinder(z1 - z0, r, r, 6).translate([x, y, z0])


def pie(r, a0, a1, z0, z1, r_in=0.0) -> Manifold:
    n = max(8, int(abs(a1 - a0) / 2))
    outer = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
             for a in np.linspace(a0, a1, n)]
    if r_in > 0:
        inner = [(r_in * math.cos(math.radians(a)), r_in * math.sin(math.radians(a)))
                 for a in np.linspace(a1, a0, n)]
    else:
        inner = [(0.0, 0.0)]
    return CrossSection([outer + inner]).extrude(z1 - z0).translate([0, 0, z0])


def polar(r, deg):
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def sleeve(x0: float, x1: float, lev: dict, floor=True) -> tuple[Manifold, Manifold]:
    """Rectangular socket for a 20 x 20 tube along x, between x0 and x1.
    Returns (solid, cut) so callers can union several solids before cutting."""
    w = SLEEVE_IN / 2 + SLEEVE_WALL
    lo, hi = min(x0, x1), max(x0, x1)
    solid = box(lo, hi, -w, w, lev["floor"] if floor else lev["tube"], lev["top"])
    # the bore runs out through the end farther from the joint axis so the tube slides in
    out_lo, out_hi = (lo - 1, hi) if abs(lo) > abs(hi) else (lo, hi + 1)
    cut = box(out_lo, out_hi, -SLEEVE_IN / 2, SLEEVE_IN / 2, lev["tube"], lev["roof"])
    # two vertical M4 through-bolts
    for f in (0.3, 0.8):
        xb = x0 + (x1 - x0) * f
        cut = cut + cyl(2.2, lev["floor"] - 1, lev["top"] + 1, x=xb)
    return solid, cut


# ================================================================ printed parts
def bearing_tower() -> Manifold:
    """Holds the base-joint shaft in two 608 bearings. MT6701 sits in the cavity below."""
    s = box(-45, 45, -45, 45, 0, 6) + box(-28, 28, -28, 28, 0, TOWER_H)
    cut = cyl(4.6, -1, TOWER_H + 1)
    cut += cyl(BRG_POCKET / 2, TOWER_H - BRG_W - 0.2, TOWER_H + 1)          # top bearing
    cut += cyl(BRG_POCKET / 2, 28.0, 28.0 + BRG_W + 0.2)                     # lower bearing
    cut += box(-16, 16, -16, 16, -1, 28.01)                                  # encoder cavity
    cut += box(-10, 10, 10, 30, 6, 24)                                       # window (+y) for cable
    cut += box(-10, 10, -30, -10, 6, 24)                                     # window (-y)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cut += cyl(2.8, -1, 7, x=35 * sx, y=35 * sy)                     # M5 to plate
    return s - cut


SHAFT_BOTTOM_Z = 14.0  # bottom end of the 8 mm base-joint shaft


def magnet_holder() -> Manifold:
    """Clamps on the bottom end of the base-joint shaft, holds the diametric magnet."""
    z0 = SHAFT_BOTTOM_Z - 6.0
    z1 = 28.0 - 0.5                               # just below the lower bearing inner race
    s = cyl(7.0, z0, z1 - 1.0) + cyl(5.5, z1 - 1.0, z1)
    cut = cyl(4.05, SHAFT_BOTTOM_Z, z1 + 1)       # shaft
    cut += cyl(MAGNET_D / 2 + 0.1, z0 - 1, z0 + MAGNET_H + 0.1)
    cut += hcyl(1.25, 20, "x", (3.5, 0, SHAFT_BOTTOM_Z + 5))   # M3 set screw, tap into plastic
    return s - cut


def encoder_mount() -> Manifold:
    """Pad inside the tower cavity that holds the MT6701 board under the magnet."""
    chip_top = SHAFT_BOTTOM_Z - 6.0 - 1.5         # 1.5 mm air gap under the magnet
    pad_top = chip_top - ENC_BOARD_T
    s = box(-15.5, 15.5, -15.5, 15.5, 0, pad_top)
    p = ENC_BOARD / 2 + 0.2
    s -= box(-p, p, -p, p, pad_top - 1.0, pad_top + 1)  # board locating pocket
    s -= box(-4, 4, 6, 16, pad_top - 1.0, pad_top + 1)  # wire exit toward the window
    return s


def shaft_spacer() -> Manifold:
    """Between the top bearing inner race and the sector hub."""
    return cyl(6.0, TOWER_H + 0.2, SECTOR_Z0) - cyl(4.1, TOWER_H, SECTOR_Z0 + 1)


def motor_tower() -> Manifold:
    """Hangs the 775 from its face, shaft up. Slots let it slide along y to tension the cable."""
    top0 = TOWER_H - 5.0
    s = box(-45, 45, -35, 35, 0, 6) + box(-28, 28, -28, 28, 0, TOWER_H)
    cut = box(-23, 23, -23, 23, -1, top0)                     # motor space
    cut += box(-29, 29, -16, 16, 12, top0 - 6)                # side windows (x faces)
    cut += box(-16, 16, -29, 29, 12, top0 - 6)                # side windows (y faces)
    cut += cyl(M775_BOSS_D / 2 + 0.5, top0 - 1, TOWER_H + 1)  # boss
    for sx in (-1, 1):
        cut += cyl(2.2, top0 - 1, TOWER_H + 1, x=sx * M775_HOLE_SPACING / 2)   # M4 to motor
    for sx in (-1, 1):
        for sy in (-1, 1):                                    # M5 slots, +-5 mm along y
            cut += cyl(2.8, -1, 7, x=36 * sx, y=25 * sy - 5) + cyl(2.8, -1, 7, x=36 * sx, y=25 * sy + 5)
            cut += box(36 * sx - 2.8, 36 * sx + 2.8, 25 * sy - 5, 25 * sy + 5, -1, 7)
    return s - cut


def drum() -> Manifold:
    """Capstan drum on the 5 mm motor shaft. Wrap the cable 4 turns around it."""
    z0, z1 = TOWER_H + 0.8, TOWER_H - 5.0 + M775_SHAFT_L
    s = cyl(DRUM_R, z0, z1)
    cut = cyl(M775_SHAFT_D / 2 + 0.05, z0 - 1, z1 + 1)
    cut += hcyl(1.25, 10, "x", (DRUM_R / 2 + 1, 0, z0 + 2.0))   # M3 set screw: file a flat on the shaft
    return s - cut


def _arc_limits_right() -> tuple[float, float]:
    """Sector arc limits in the link frame (link along +x) for the right joint."""
    mid = sum(Q_RIGHT) / 2
    half = (Q_RIGHT[1] - Q_RIGHT[0]) / 2 + ARC_MARGIN
    centre = MOTOR_WORLD_ANGLE - mid
    return centre - half, centre + half


def sector(side: str = "right") -> Manifold:
    """Capstan sector, hub and the socket for the proximal tube, one print.
    The motor torque goes cable -> sector -> tube; the shaft only carries the bearings
    and the encoder magnet, so two set screws are enough to hold it."""
    a0, a1 = _arc_limits_right()
    z0, z1 = SECTOR_Z0, SECTOR_Z0 + SECTOR_T
    plate = pie(SECTOR_R, a0, a1, z0, z1) + cyl(26, z0, z1)
    plate += box(0, SLEEVE_START + SLEEVE_LEN, -(SLEEVE_IN / 2 + SLEEVE_WALL),
                 SLEEVE_IN / 2 + SLEEVE_WALL, z0, z1)
    # cable anchors: ears just past each arc end, inside the rim so they never reach the drum
    anchors = [polar(SECTOR_R - 17, a0 - 9), polar(SECTOR_R - 17, a1 + 9)]
    s = plate + cyl(HUB_D / 2, z0, z0 + 16)
    for (ax, ay), a in zip(anchors, (a0, a1)):
        s += Manifold.hull(cyl(9, z0, z1, ax, ay) + cyl(4, z0, z1, *polar(SECTOR_R - 30, a)))
        s += cyl(6, z1, z1 + 10, ax, ay)
    lev = dict(LEV_A)
    lev["floor"] = z0
    sl, sl_cut = sleeve(SLEEVE_START, SLEEVE_START + SLEEVE_LEN, lev)
    s += sl
    cut = sl_cut + cyl(4.05, z0 - 1, z0 + 17)
    for ang in (90, 180):                                     # M3 set screws into the shaft
        cx, cy = polar(9, ang)
        c = hcyl(1.25, 14, "x", (0, 0, 0)).rotate([0, 0, ang]).translate([cx, cy, z0 + 11])
        cut += c
    for ax, ay in anchors:                                    # M3 tension screws
        cut += cyl(1.25, z0 - 1, z1 + 11, ax, ay)
    # lightening holes
    mid = (a0 + a1) / 2
    for k in (-2, -1, 0, 1, 2):
        hx, hy = polar(72, mid + k * 29)
        cut += cyl(17, z0 - 1, z1 + 1, hx, hy)
    s = s - cut
    return s.mirror([1, 0, 0]) if side == "left" else s


def elbow_housing(lev: dict, housing_d: float, sleeve_dir: int = -1) -> Manifold:
    """Bearing housing (two 608) with a tube socket on the -x side (sleeve_dir=-1)."""
    z0, z1 = lev["floor"], lev["top"]
    s = cyl(housing_d / 2, z0, z1)
    x0 = sleeve_dir * (SLEEVE_START + SLEEVE_LEN)
    x1 = sleeve_dir * (SLEEVE_START - 4)
    sl, sl_cut = sleeve(x0, x1, lev)
    s += sl
    cut = sl_cut + cyl(4.6, z0 - 1, z1 + 1)
    cut += cyl(BRG_POCKET / 2, z0 - 1, z0 + BRG_W + 0.2)
    cut += cyl(BRG_POCKET / 2, z1 - BRG_W - 0.2, z1 + 1)
    return s - cut


def elbow_bearing() -> Manifold:
    """On the outer end of each proximal tube."""
    return elbow_housing(LEV_A, HOUSING_D)


def elbow_pin(lev: dict) -> Manifold:
    """On the inner end of a distal tube. The M8 bolt is clamped here and turns in the
    bearings of the elbow housing below. lev = LEV_B (left) or LEV_C (right)."""
    z0 = LEV_A["top"] + 0.3
    z1 = lev["top"]
    s = cyl(BOSS_D / 2, z0, z1) + cyl(5.5, z0 - 0.3, z0)     # ring touches the inner race only
    sl, sl_cut = sleeve(SLEEVE_START - 4, SLEEVE_START + SLEEVE_LEN, lev)
    s += sl
    cut = sl_cut + cyl(4.2, z0 - 2, z1 + 1)
    cut += cyl(M8_HEAD_D / 2 + 0.5, z1 - M8_HEAD_H, z1 + 1)  # recessed bolt head
    return s - cut


def end_bearing() -> Manifold:
    """Handle joint, on the end of the left distal tube. The caster leg screws under it."""
    s = elbow_housing(LEV_B, END_HOUSING_D)
    for k in range(3):
        x, y = polar(16.5, 90 + k * 120)
        s -= cyl(1.25, LEV_B["floor"] - 1, LEV_B["floor"] + 10, x, y)
    return s


HANDLE_SOCKET_DEPTH = 40.0


def end_pin() -> Manifold:
    """Handle joint, on the end of the right distal tube. Holds the M8 bolt and the handle."""
    z0 = LEV_B["top"] + 0.5
    floor_top = LEV_C["top"] + 4.0
    s = cyl(BOSS_D / 2, z0, LEV_C["top"]) + cyl(5.5, z0 - 0.3, z0)
    sl, sl_cut = sleeve(-(SLEEVE_START + SLEEVE_LEN), -(SLEEVE_START - 4), LEV_C)
    s += sl
    s += cyl(HANDLE_D / 2 + 4.5, LEV_C["top"] - 4, floor_top + HANDLE_SOCKET_DEPTH)
    cut = sl_cut + cyl(4.2, z0 - 2, floor_top + 1)
    cut += cyl(HANDLE_D / 2 + 0.3, floor_top, floor_top + HANDLE_SOCKET_DEPTH + 1)
    cut += hcyl(2.2, 60, "x", (0, 0, floor_top + HANDLE_SOCKET_DEPTH - 12))   # M4 cross bolt
    return s - cut


CASTER_BOTTOM_Z = -PLATE_T + BALL_UNIT_H


def caster_leg() -> Manifold:
    """Carries the handle joint on a ball transfer unit rolling on the table."""
    ztop = LEV_B["floor"]
    s = cyl(END_HOUSING_D / 2, ztop - 6, ztop) + cyl(14, CASTER_BOTTOM_Z, ztop - 6)
    cut = cyl(9.5, ztop - 16, ztop + 1)                               # room for nut + washer
    for k in range(3):
        x, y = polar(16.5, 90 + k * 120)
        cut += cyl(1.7, ztop - 7, ztop + 1, x, y)
        cut += cyl(3.2, ztop - 20, ztop - 6, x, y)                    # screw head access
    cut += cyl(4.2, CASTER_BOTTOM_Z - 1, CASTER_BOTTOM_Z + 30)        # ball unit M8 stud
    cut += hexagon(13.2, CASTER_BOTTOM_Z - 1, CASTER_BOTTOM_Z + 7)    # M8 nut trap
    return s - cut


PRINTED = {
    "bearing_tower": (bearing_tower, 2),
    "motor_tower": (motor_tower, 2),
    "drum": (drum, 2),
    "magnet_holder": (magnet_holder, 2),
    "encoder_mount": (encoder_mount, 2),
    "shaft_spacer": (shaft_spacer, 2),
    "sector_right": (lambda: sector("right"), 1),
    "sector_left": (lambda: sector("left"), 1),
    "elbow_bearing": (elbow_bearing, 2),
    "elbow_pin_left": (lambda: elbow_pin(LEV_B), 1),
    "elbow_pin_right": (lambda: elbow_pin(LEV_C), 1),
    "end_bearing": (end_bearing, 1),
    "end_pin": (end_pin, 1),
    "caster_leg": (caster_leg, 1),
}


# ================================================================ bought parts (for the render only)
def motor_775() -> Manifold:
    face = TOWER_H - 5.0
    s = cyl(M775_D / 2, face - M775_L, face)
    s += cyl(M775_BOSS_D / 2, face, face + M775_BOSS_H)
    s += cyl(M775_SHAFT_D / 2, face, face + M775_SHAFT_L)
    s += box(-3, 3, -9, 9, face - M775_L - 5, face - M775_L)   # rear terminals
    return s


def bearing_608(z0: float) -> Manifold:
    return cyl(BRG_OD / 2, z0, z0 + BRG_W) - cyl(BRG_ID / 2, z0 - 1, z0 + BRG_W + 1)


def tube(length: float, lev: dict) -> Manifold:
    t = TUBE / 2
    outer = box(TUBE_START, TUBE_START + length, -t, t, lev["tube"] + 0.3, lev["tube"] + 0.3 + TUBE)
    inner = box(TUBE_START - 1, TUBE_START + length + 1, -t + 1.5, t - 1.5,
                lev["tube"] + 1.8, lev["tube"] + TUBE - 1.2)
    return outer - inner


def shaft_base() -> Manifold:
    return cyl(4.0, SHAFT_BOTTOM_Z, SECTOR_Z0 + 16)


def bolt_m8(z_head_top: float, length: float, head_up=True) -> Manifold:
    if head_up:
        return cyl(M8_HEAD_D / 2, z_head_top - M8_HEAD_H, z_head_top) + \
            cyl(4.0, z_head_top - M8_HEAD_H - length, z_head_top - M8_HEAD_H)
    return cyl(M8_HEAD_D / 2, z_head_top - M8_HEAD_H, z_head_top) + \
        cyl(4.0, z_head_top, z_head_top + length)


def handle(length=300.0) -> Manifold:
    z0 = LEV_C["top"] + 4.0
    return cyl(HANDLE_D / 2, z0, z0 + length) - cyl(HANDLE_D / 2 - 2, z0 - 1, z0 + length + 1)


def ball_unit() -> Manifold:
    return cyl(12, CASTER_BOTTOM_Z - 14, CASTER_BOTTOM_Z) + \
        Manifold.sphere(7.9, 48).translate([0, 0, -PLATE_T + 7.9])


def cable_on_sector(q_link_deg: float) -> Manifold:
    """Cable along the rim from both arc ends to the drum, in the joint frame (right side,
    link along q_link_deg). Drawn thicker than real so it shows in the render."""
    a0, a1 = _arc_limits_right()
    zc = SECTOR_Z0 + SECTOR_T / 2
    contact = MOTOR_WORLD_ANGLE - q_link_deg
    r = SECTOR_R + CABLE_D / 2
    parts = Manifold()
    for lo, hi in ((a0, contact - 2), (contact + 2, a1)):
        if hi <= lo:
            continue
        ring = pie(r + 0.6, lo, hi, zc - 0.6, zc + 0.6, r_in=r - 0.6)
        parts += ring
    return parts.rotate([0, 0, q_link_deg])


def cable_on_drum() -> Manifold:
    zc = SECTOR_Z0 + SECTOR_T / 2
    m = Manifold()
    for k in range(4):
        z = zc - 1.8 + k * 1.2
        m += cyl(DRUM_R + 0.6, z - 0.4, z + 0.4) - cyl(DRUM_R - 0.1, z - 1, z + 1)
    return m


def base_plate(width=540.0, y0=-250.0, y1=70.0) -> Manifold:
    return box(-width / 2, width / 2, y0, y1, -PLATE_T, 0)


def board(w, d, h, z0=0.0) -> Manifold:
    return box(-w / 2, w / 2, -d / 2, d / 2, z0, z0 + h)
