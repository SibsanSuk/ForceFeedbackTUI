"""Parametric parts for the 2-DoF five-bar haptic device, low-cost build:
RS-775 brushed motor + cable capstan (about 18:1) on each base joint.

Design rule: everything structural is 3-D printed, and every interface is sized to a
real stock part so a printed part can be swapped for metal later without touching
its neighbours (links <-> 20x20 aluminium profile, handle <-> 1 inch PVC pipe,
drum <-> 14 mm round bar, sector plate thickness <-> 6 mm sheet).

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
VERSION = "r4"   # bump whenever any STL changes; build.py writes to versions/<VERSION>/
MATERIAL = "PLA"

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

# link section: printed links and 20 x 20 aluminium profile (2020 T-slot) fit the same sockets
TUBE = 20.0
TUBE_CLEAR = 0.4             # 0.2 mm per side, sliding fit in PLA
LINK_W_PROX = (60.0, 36.0)   # printed proximal link width at the base end / elbow end
LINK_W_DIST = (30.0, 30.0)   # printed distal link width
LAP = 60.0                   # half-lap length between printed link segments
SEG_MAX = 240.0              # longest printed segment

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
SECTOR_R = 130.0                    # cable radius on the sector rim
DRUM_R = 7.0                        # drum radius on the motor shaft (14 mm, same as round bar stock)
CAPSTAN_C = SECTOR_R + DRUM_R + CABLE_D + 0.2   # joint axis to motor axis, 0.2 mm running gap
RATIO = (SECTOR_R + CABLE_D / 2) / (DRUM_R + CABLE_D / 2)
ARC_MARGIN = 11.0                   # extra degrees of rim at each end of the travel
MOTOR_WORLD_ANGLE = -90.0           # motors sit straight behind the joints

# ---------------------------------------------------------------- heights (z, world)
TOWER_H = 80.0                       # bearing tower and motor tower top
SECTOR_Z0, SECTOR_T = 87.0, 6.0      # sector plate
# Cable track on the sector rim. The wraps on the drum travel along its axis by one cable
# diameter per turn, so the cable lies on the rim as a shallow helix and needs a wide flat
# track, not a narrow groove: (4 wraps + ~7 drum turns of travel) x 0.5 mm = 6.6 mm.
RIM_H = 10.0                         # height of the rim band
RIM_LIP, RIM_LIP_T = 0.6, 1.0        # guard lips at the top and bottom of the band
TRACK_Z = (SECTOR_Z0 + RIM_LIP_T, SECTOR_Z0 + RIM_H - RIM_LIP_T)
# End stop of the base joint: an M4 screw with its nut under the sector plate meets a
# block on top of the bearing tower just past each end of the joint range.
STOP_R = 24.0                        # radius of the stop screw from the joint axis
STOP_OVER = 3.0                      # degrees past the joint range where it touches
STOP_NUT_R = 3.5
STOP_Z = (TOWER_H, SECTOR_Z0 - 1.0)  # block on the tower
DRUM_NECK_R = 6.2                    # drum radius where the lips pass
DRUM_FLANGE_R = 9.0
SLEEVE_WALL, SLEEVE_FLOOR, SLEEVE_ROOF = 5.0, 5.0, 4.0
SLEEVE_IN = TUBE + TUBE_CLEAR        # 20.4
SLEEVE_LEN = 74.0                    # tube engagement
SLEEVE_START = 14.0                  # distance from joint axis to the sleeve's inner end
SLEEVE_BOLTS = (35.0, 70.0)          # M4 through-bolts, distance from the joint axis
TUBE_START = 20.0                    # tube ends this far from each joint axis


def level(floor_z: float) -> dict:
    """z values of one link layer, from the bottom of its sleeve floor."""
    tube_z = floor_z + SLEEVE_FLOOR
    roof_z = tube_z + SLEEVE_IN
    return dict(floor=floor_z, tube=tube_z, roof=roof_z, top=roof_z + SLEEVE_ROOF)


LEV_A = level(SECTOR_Z0 + SECTOR_T - SLEEVE_FLOOR)   # proximal tubes (floor = sector plate)
PIN_WASHER_T = 1.0                   # printed washer between a pin boss and the bearing below
LEV_B = level(LEV_A["top"] + PIN_WASHER_T)                      # left distal tube
LEV_C = level(LEV_B["top"] + PIN_WASHER_T)                      # right distal tube
HUB_D = 34.0
BOSS_D = 28.0         # elbow pin boss
HOUSING_D = 34.0      # elbow bearing housing
END_HOUSING_D = 40.0  # handle-joint bearing housing (room for the caster leg screws)
HANDLE_D = 34.0       # hot-stick stand-in: printed grip, same OD as 1 inch PVC pipe (34 mm)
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


def sleeve(direction: int, lev: dict, inner: float = SLEEVE_START, floor_z=None) -> tuple[Manifold, Manifold]:
    """Socket for a 20 x 20 link end, along +x (direction=1) or -x (direction=-1).
    It reaches from `inner` to SLEEVE_START + SLEEVE_LEN from the joint axis.
    Returns (solid, cut) so callers can union several solids before cutting."""
    w = SLEEVE_IN / 2 + SLEEVE_WALL
    outer = SLEEVE_START + SLEEVE_LEN
    z0 = lev["floor"] if floor_z is None else floor_z
    xs = sorted((direction * inner, direction * outer))
    solid = box(xs[0], xs[1], -w, w, z0, lev["top"])
    bs = sorted((direction * (TUBE_START - 0.6), direction * (outer + 1)))
    cut = box(bs[0], bs[1], -SLEEVE_IN / 2, SLEEVE_IN / 2, lev["tube"], lev["roof"])
    for xb in SLEEVE_BOLTS:                                   # vertical M4 through-bolts
        cut += cyl(2.2, z0 - 1, lev["top"] + 1, x=direction * xb)
    return solid, cut


def nut_slot(radius: float, angle: float, z_screw: float, z_top: float) -> Manifold:
    """Captive M3 nut + radial screw hole, so a set screw threads into steel, not plastic.
    The slot is open at z_top; the screw comes in from outside along `angle`."""
    slot = box(radius - 1.4, radius + 1.4, -2.9, 2.9, z_screw - 3.3, z_top + 1)
    hole = hcyl(1.7, 40, "x", (20, 0, z_screw))
    return (slot + hole).rotate([0, 0, angle])


# ================================================================ printed parts
def joint_base() -> Manifold:
    """Bearing tower + motor tower on one slab, so the capstan centre distance is set by the
    print and the cable tension stays inside one part. Same part for both sides.
    Joint axis at the origin, motor axis at (0, -CAPSTAN_C)."""
    C = CAPSTAN_C
    top0 = TOWER_H - 5.0
    s = box(-45, 45, -(C + 42), 45, 0, 8)                       # slab
    s += box(-30, 30, -30, 30, 0, TOWER_H)                      # bearing tower
    s += box(-29, 29, -C - 29, -C + 29, 0, TOWER_H)             # motor tower
    for sx in (-1, 1):                                          # side webs tie the towers together
        x0, x1 = sorted((sx * 24, sx * 30))
        s += box(x0, x1, -C + 28, -29, 0, 70)
    for blk in _stop_blocks():                                  # end stops, see STOP_R
        s += blk
    cut = cyl(4.6, -1, TOWER_H + 1)                             # shaft clearance
    cut += cyl(BRG_POCKET / 2, TOWER_H - BRG_W - 0.2, TOWER_H + 1)   # top bearing
    cut += cyl(BRG_POCKET / 2, 28.0, 28.0 + BRG_W + 0.2)        # lower bearing (from below)
    cut += box(-16, 16, -16, 16, -1, 28.01)                     # encoder cavity
    for sx in (-1, 1):                                          # encoder windows on the x faces
        x0, x1 = sorted((sx * 14, sx * 31))
        cut += box(x0, x1, -10, 10, 8, 24)
    # motor tower: the x faces carry the cable load, so they stay nearly solid
    cut += box(-23.5, 23.5, -C - 23.5, -C + 23.5, -1, top0)     # motor space, open below
    cut += box(-16, 16, -C - 30, -C - 22, 12, top0 - 9)         # back window: wires + air
    for sx in (-1, 1):
        x0, x1 = sorted((sx * 22, sx * 30))
        for y0 in (-14, 6):
            cut += box(x0, x1, -C + y0, -C + y0 + 8, 14, 60)    # vents
    cut += cyl(M775_BOSS_D / 2 + 0.5, top0 - 1, TOWER_H + 1, y=-C)
    for sx in (-1, 1):
        cut += cyl(2.2, top0 - 1, TOWER_H + 1, x=sx * M775_HOLE_SPACING / 2, y=-C)   # M4 to motor
    for hx, hy in BASE_HOLES:
        cut += cyl(2.8, -1, 9, x=hx, y=hy)                      # M5 to the board
    return s - cut


BASE_HOLES = [(sx * 38, y) for sx in (-1, 1) for y in (38, -CAPSTAN_C / 2, -(CAPSTAN_C + 35))]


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


def drum() -> Manifold:
    """Capstan drum on the 5 mm motor shaft. From the bottom: a collar with two M3 set
    screws at 90 deg (file two flats on the shaft), a neck where the lower rim lip passes,
    the 14 mm cable zone (wrap 4 turns), a second neck and a cone-shaped top flange.
    The collar and the flange keep slack wraps from dropping off the drum."""
    z0 = TOWER_H + 0.8
    collar_top = SECTOR_Z0 - 2.0
    zone0, zone1 = TRACK_Z[0] + 0.2, TRACK_Z[1] - 0.2
    neck_top = SECTOR_Z0 + RIM_H + 0.4
    cone_h = DRUM_FLANGE_R - 0.4 - DRUM_NECK_R
    s = cyl(DRUM_FLANGE_R, z0, collar_top)
    s += cyl(DRUM_NECK_R, collar_top, neck_top)
    lead = DRUM_R - DRUM_NECK_R                      # 45 deg lead-in, no flat overhang
    # half of the cone sits in the neck, so the full-radius zone only loses lead / 2
    s += Manifold.cylinder(lead, DRUM_NECK_R, DRUM_R, SEG).translate([0, 0, zone0 - lead / 2])
    s += cyl(DRUM_R, zone0 + lead / 2, zone1)
    s += Manifold.cylinder(cone_h, DRUM_NECK_R, DRUM_NECK_R + cone_h, SEG).translate([0, 0, neck_top])
    s += cyl(DRUM_NECK_R + cone_h, neck_top + cone_h, neck_top + cone_h + 0.6)
    cut = cyl(M775_SHAFT_D / 2 + 0.05, z0 - 1, neck_top + cone_h + 2)
    for ang in (0, 90):
        cut += hcyl(1.25, 10, "x", (6.0, 0, z0 + 2.1)).rotate([0, 0, ang])
    return s - cut


def _arc_limits_right() -> tuple[float, float]:
    """Sector arc limits in the link frame (link along +x) for the right joint."""
    mid = sum(Q_RIGHT) / 2
    half = (Q_RIGHT[1] - Q_RIGHT[0]) / 2 + ARC_MARGIN
    centre = MOTOR_WORLD_ANGLE - mid
    return centre - half, centre + half


def _stop_angle() -> float:
    """Link-frame angle of the stop screw: opposite the link, in the middle of the sector."""
    return -90.0 - sum(Q_RIGHT) / 2


def _stop_blocks() -> list:
    """Two blocks on the bearing tower, mirror images about the y axis, so one joint_base
    fits both sides. The stop nut touches a block STOP_OVER degrees past the joint range."""
    half = math.degrees(math.asin(STOP_NUT_R / STOP_R))
    near = _stop_angle() + Q_RIGHT[1] + STOP_OVER + half        # block face, world angle
    blk = pie(STOP_R + 6, near, near + 24, *STOP_Z, r_in=STOP_R - 6)
    return [blk, blk.mirror([1, 0, 0])]


def stop_screw(side: str = "right") -> Manifold:
    """M4 x 10 cap screw through the sector plate with a nut underneath (bought)."""
    x, y = polar(STOP_R, _stop_angle())
    z1 = SECTOR_Z0 + SECTOR_T
    m = cyl(3.5, z1, z1 + 4, x, y) + cyl(2.0, z1 - 10, z1, x, y)
    m += cyl(STOP_NUT_R, SECTOR_Z0 - 3.2, SECTOR_Z0, x, y)
    return m.mirror([1, 0, 0]) if side == "left" else m


def sector(side: str = "right") -> Manifold:
    """Capstan sector, hub and the socket for the proximal link, one print.
    The motor torque goes cable -> sector -> link; the shaft only carries the bearings
    and the encoder magnet. The plate is 6 mm (sheet-stock thickness) with ribs on top."""
    a0, a1 = _arc_limits_right()
    mid = (a0 + a1) / 2
    z0, z1 = SECTOR_Z0, SECTOR_Z0 + SECTOR_T
    w = SLEEVE_IN / 2 + SLEEVE_WALL
    s = pie(SECTOR_R, a0, a1, z0, z1)
    s += Manifold.hull(cyl(30, z0, z1) + box(60, SLEEVE_START + SLEEVE_LEN, -w, w, z0, z1))   # arm
    # ribs: one along the rim, radial ones between the lightening holes and on both edges
    rib_h = 6.0
    # rim band: a wide flat cable track with a guard lip above and below
    s += pie(SECTOR_R, a0, a1, z0, z0 + RIM_H, r_in=SECTOR_R - 8)
    s += pie(SECTOR_R + RIM_LIP, a0, a1, z0, z0 + RIM_LIP_T, r_in=SECTOR_R - 1)
    zl = z0 + RIM_H - RIM_LIP_T
    for k in (1, 2, 3):                       # upper lip in 0.2 mm steps (prints without support)
        s += pie(SECTOR_R + RIM_LIP * k / 3, a0, a1, zl + (k - 1) * 0.2, z0 + RIM_H, r_in=SECTOR_R - 1)
    for ang in (a0 + 2, mid - 43.5, mid - 14.5, mid + 14.5, mid + 43.5, a1 - 2):
        s += box(15, SECTOR_R - 7, -2, 2, z1, z1 + rib_h).rotate([0, 0, ang])
    # cable anchors: a post just past each arc end, inside the rim so it never reaches the
    # drum. The post is bare on the rim side over its whole height, so the cable can arrive
    # at any height of the track and be wound up the post to the screw.
    anchors = [polar(SECTOR_R - 17, a0 - 9), polar(SECTOR_R - 17, a1 + 9)]
    for (ax, ay), a in zip(anchors, (a0, a1)):
        s += Manifold.hull(cyl(6, z0, z1, ax, ay) + cyl(6, z0, z1, *polar(SECTOR_R - 32, a)))
        s += cyl(6, z1, z1 + 10, ax, ay)
    s += cyl(HUB_D / 2, z0, z0 + 16)
    sl, sl_cut = sleeve(+1, LEV_A, floor_z=z0)
    s += sl
    cut = sl_cut + cyl(4.05, z0 - 1, z0 + 17)
    for ang in (90, 135):                                     # M3 set screws with captive nuts
        cut += nut_slot(9.6, ang, z0 + 11, z0 + 16)
    for ax, ay in anchors:                                    # M3 tension screws
        cut += cyl(1.25, z0 - 1, z1 + 11, ax, ay)
    cut += cyl(2.2, z0 - 1, z1 + 1, *polar(STOP_R, _stop_angle()))   # end stop screw M4
    for k in (-2, -1, 0, 1, 2):                               # lightening holes
        hx, hy = polar(0.6 * SECTOR_R, mid + k * 29)
        cut += cyl(14, z0 - 1, z1 + 1, hx, hy)
    s = s - cut
    return s.mirror([1, 0, 0]) if side == "left" else s


def elbow_housing(lev: dict, housing_d: float, sleeve_dir: int = -1) -> Manifold:
    """Bearing housing (two 608) with a tube socket on the -x side (sleeve_dir=-1)."""
    z0, z1 = lev["floor"], lev["top"]
    s = cyl(housing_d / 2, z0, z1)
    sl, sl_cut = sleeve(sleeve_dir, lev, inner=SLEEVE_START - 4)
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
    z0 = LEV_A["top"] + PIN_WASHER_T         # flat underside; pin_washer sits on the inner race
    z1 = lev["top"]
    s = cyl(BOSS_D / 2, z0, z1)
    sl, sl_cut = sleeve(+1, lev, inner=SLEEVE_START - 4)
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
    z0 = LEV_B["top"] + PIN_WASHER_T         # flat underside, level with the socket floor
    floor_top = LEV_C["top"] + 4.0
    s = cyl(BOSS_D / 2, z0, LEV_C["top"])
    sl, sl_cut = sleeve(-1, LEV_C, inner=SLEEVE_START - 4)
    s += sl
    r_cup = HANDLE_D / 2 + 5.0
    s += cyl(r_cup, LEV_C["top"] - 4, floor_top + HANDLE_SOCKET_DEPTH)
    flare = r_cup - BOSS_D / 2                # 45 deg cone under the cup, so it prints upright
    s += Manifold.cylinder(flare, BOSS_D / 2, r_cup, SEG).translate([0, 0, LEV_C["top"] - 4 - flare])
    cut = sl_cut + cyl(4.2, z0 - 2, floor_top + 1)
    cut += cyl(HANDLE_D / 2 + 0.3, floor_top, floor_top + HANDLE_SOCKET_DEPTH + 1)
    cut += hcyl(2.2, 70, "x", (0, 0, floor_top + HANDLE_SOCKET_DEPTH - 12))   # M4 cross bolt
    return s - cut


def pin_washer(z: float) -> Manifold:
    """Printed washer on the bearing inner race, under a pin boss."""
    return cyl(5.5, z, z + PIN_WASHER_T) - cyl(4.2, z - 1, z + PIN_WASHER_T + 1)


CASTER_BOTTOM_Z = -PLATE_T + BALL_UNIT_H


def caster_leg() -> Manifold:
    """Carries the handle joint on a ball transfer unit rolling on the table."""
    ztop = LEV_B["floor"]
    s = cyl(END_HOUSING_D / 2, ztop - 6, ztop) + cyl(15, CASTER_BOTTOM_Z, ztop - 6)
    cut = cyl(9.5, ztop - 16, ztop + 1)                               # room for nut + washer
    for k in range(3):
        x, y = polar(16.5, 90 + k * 120)
        cut += cyl(1.7, ztop - 7, ztop + 1, x, y)
        cut += cyl(3.2, ztop - 20, ztop - 6, x, y)                    # screw head access
    cut += cyl(4.2, CASTER_BOTTOM_Z - 1, CASTER_BOTTOM_Z + 30)        # ball unit M8 stud
    cut += hexagon(13.2, CASTER_BOTTOM_Z - 1, CASTER_BOTTOM_Z + 7)    # M8 nut trap
    return s - cut


# ---------------------------------------------------------------- printed links
def link_lap_centres(axis_len: float) -> list[float]:
    """x of each half-lap centre, measured from the first joint axis."""
    length = axis_len - 2 * TUBE_START
    n = 1
    while (length + (n - 1) * LAP) / n > SEG_MAX:
        n += 1
    seg = (length + (n - 1) * LAP) / n
    return [TUBE_START + k * (seg - LAP) + LAP / 2 for k in range(1, n)]


def _link_width(x: float, axis_len: float, widths) -> float:
    x0, x1 = SLEEVE_START + SLEEVE_LEN + 12, axis_len - (SLEEVE_START + SLEEVE_LEN + 12)
    t = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
    return widths[0] + (widths[1] - widths[0]) * t


def printed_link(axis_len: float, lev: dict, widths) -> list[Manifold]:
    """Printed link between two joint axes `axis_len` apart, along +x, as bolted segments.
    Both ends are 20 x 20 spigots that fit the same sockets as 20 x 20 aluminium profile.
    The body is as tall as the profile (so the layer heights do not change) and wider in the
    plane of motion, where the bending is. Segments join with half-laps and 4 x M4."""
    z0 = lev["tube"] + 0.3
    z1 = z0 + TUBE
    t = TUBE / 2
    sock = SLEEVE_START + SLEEVE_LEN                      # 88: socket mouth
    e = 0.01

    def slab(x, w):
        return box(x, x + e, -w / 2, w / 2, z0, z1)

    body = Manifold.hull(slab(sock + 12, widths[0]) + slab(axis_len - sock - 12, widths[1]))
    def spigot(x0, x1, ch=0.5):               # chamfered long edges: no elephant foot in the socket
        return Manifold.hull(box(x0, x1, -t + ch, t - ch, z0, z1) + box(x0, x1, -t, t, z0 + ch, z1 - ch))

    full = spigot(TUBE_START, sock + e) + spigot(axis_len - sock, axis_len - TUBE_START)
    full += Manifold.hull(slab(sock, TUBE) + slab(sock + 12, widths[0])) + body
    full += Manifold.hull(slab(axis_len - sock - 12, widths[1]) + slab(axis_len - sock, TUBE))
    cut = Manifold()
    for xb in SLEEVE_BOLTS:                                # socket bolts at both ends
        cut += cyl(2.2, z0 - 1, z1 + 1, x=xb) + cyl(2.2, z0 - 1, z1 + 1, x=axis_len - xb)
    centres = link_lap_centres(axis_len)
    for c in centres:                                      # lap bolts: cap head on top, nut below
        dy = _link_width(c, axis_len, widths) / 4
        for dx in (-18, 18):
            for sy in (-1, 1):
                cut += cyl(2.2, z0 - 1, z1 + 1, c + dx, sy * dy)
                cut += cyl(4.0, z1 - 4.2, z1 + 1, c + dx, sy * dy)
                cut += hexagon(7.2, z0 - 1, z0 + 3.4, c + dx, sy * dy)
    full -= cut
    zm = (z0 + z1) / 2
    big = 200.0
    segs = []
    edges = [TUBE_START - 1] + centres + [axis_len - TUBE_START + 1]
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        first, last = k == 0, k == len(edges) - 2
        region = box(lo + (0 if first else LAP / 2), hi - (0 if last else LAP / 2), -big, big, z0 - 1, z1 + 1)
        # segments alternate: even ones keep the lower half of each lap, odd ones the upper half
        lower = k % 2 == 0
        if not first:
            region += box(lo - LAP / 2, lo + LAP / 2, -big, big, *((z0 - 1, zm) if lower else (zm, z1 + 1)))
        if not last:
            region += box(hi - LAP / 2, hi + LAP / 2, -big, big, *((z0 - 1, zm) if lower else (zm, z1 + 1)))
        seg = full ^ region
        # two dowels per lap take the shear, so the joint does not rely on bolt clearance
        for c in ([] if first else [lo]) + ([] if last else [hi]):
            dy = _link_width(c, axis_len, widths) / 4
            for sy in (-1, 1):
                if lower:
                    seg += cyl(3.0, zm - 0.01, zm + 2.0, c, sy * dy)
                else:
                    seg -= cyl(3.15, zm - 0.01, zm + 2.4, c, sy * dy)
        segs.append(seg)
    return segs


def link_proximal() -> list[Manifold]:
    return printed_link(L1, LEV_A, LINK_W_PROX)


def link_distal(lev: dict = None) -> list[Manifold]:
    return printed_link(L2, lev or LEV_B, LINK_W_DIST)


HANDLE_LEN = 180.0


def handle_grip() -> Manifold:
    """Printed hot-stick stand-in, 34 mm like 1 inch PVC pipe so either fits the socket."""
    z0 = LEV_C["top"] + 4.0
    s = cyl(HANDLE_D / 2, z0, z0 + HANDLE_LEN)
    r_in = HANDLE_D / 2 - 4
    cut = cyl(r_in, z0 - 1, z0 + HANDLE_LEN - 4 - r_in)
    cut += Manifold.cylinder(r_in, r_in, 0.01, SEG).translate([0, 0, z0 + HANDLE_LEN - 4 - r_in])   # 45 deg roof
    cut += hcyl(2.2, 70, "x", (0, 0, z0 + HANDLE_SOCKET_DEPTH - 12))
    return s - cut


# name -> (builder, quantity, flip upside down for printing)
PRINTED = {
    "joint_base": (joint_base, 2, False),
    "sector_right": (lambda: sector("right"), 1, False),
    "sector_left": (lambda: sector("left"), 1, False),
    "drum": (drum, 2, False),
    "magnet_holder": (magnet_holder, 2, False),
    "encoder_mount": (encoder_mount, 2, False),
    "shaft_spacer": (shaft_spacer, 2, False),
    "link_proximal_a": (lambda: link_proximal()[0], 2, False),
    "link_proximal_b": (lambda: link_proximal()[1], 2, True),
    "link_distal_end": (lambda: link_distal()[0], 4, False),
    "link_distal_mid": (lambda: link_distal()[1], 2, True),
    "elbow_bearing": (elbow_bearing, 2, False),
    "elbow_pin_left": (lambda: elbow_pin(LEV_B), 1, False),
    "elbow_pin_right": (lambda: elbow_pin(LEV_C), 1, True),
    "pin_washer": (lambda: pin_washer(0.0), 3, False),
    "end_bearing": (end_bearing, 1, False),
    "end_pin": (end_pin, 1, False),
    "caster_leg": (caster_leg, 1, True),
    "handle_grip": (handle_grip, 1, True),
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


def ball_unit() -> Manifold:
    return cyl(12, CASTER_BOTTOM_Z - 14, CASTER_BOTTOM_Z) + \
        Manifold.sphere(7.9, 48).translate([0, 0, -PLATE_T + 7.9])


def cable_on_sector(q_link_deg: float) -> Manifold:
    """Cable along the rim from both arc ends to the drum, in the joint frame (right side,
    link along q_link_deg). Drawn thicker than real so it shows in the render."""
    a0, a1 = _arc_limits_right()
    zc = sum(TRACK_Z) / 2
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
    zc = sum(TRACK_Z) / 2
    m = Manifold()
    for k in range(4):
        z = zc - 1.8 + k * 1.2
        m += cyl(DRUM_R + 0.6, z - 0.4, z + 0.4) - cyl(DRUM_R - 0.1, z - 1, z + 1)
    return m


def base_plate(width=540.0, y0=-260.0, y1=60.0) -> Manifold:
    return box(-width / 2, width / 2, y0, y1, -PLATE_T, 0)


def board(w, d, h, z0=0.0) -> Manifold:
    return box(-w / 2, w / 2, -d / 2, d / 2, z0, z0 + h)
