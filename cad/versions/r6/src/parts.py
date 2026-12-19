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
VERSION = "r6"   # bump whenever any STL changes; build.py writes to versions/<VERSION>/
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

# ---------------------------------------------------------------- electronics bay (r5)
# One tray between the two joint bases. Dovetail keys on its floor drop into sockets in the
# slabs, so the 300 mm joint spacing and the squareness come from the prints, and the tray
# flanges go under the same M5 screws that hold the joint bases down.
FIT = 0.2                            # clearance per side between printed parts
SLAB_HALF, SLAB_T = 45.0, 8.0        # joint_base slab
BAY_GAP = BASE_D / 2 - SLAB_HALF     # 105: half the gap between the two slabs
BAY_X = BASE_D / 2 - 30.0 - 0.5      # 119.5: outer half width, 0.5 mm from the tower faces
BAY_Y = (-(CAPSTAN_C + 42.0) + FIT, 45.0 - FIT)
BAY_WALL = 2.4                       # six 0.4 mm lines
BAY_FLOOR = 3.0
BAY_TOP = 72.0                       # top of the lid rails, below the sector plates
LID_T = 2.4
LID_Z = BAY_TOP - 0.5 - LID_T - 0.1  # underside of the lid
KEY_Y = (10.0, -120.0)               # dovetail keys, y of each
KEY_ROOT, KEY_TIP, KEY_LEN = 10.0, 16.0, 6.0
# boards (VERIFY every size on the real board before printing the tray)
PCB_T = 1.6
BOARD_Z = 31.0                       # underside of every PCB: room for the BTS7960 heatsink below
BTS_PCB = (50.0, 50.0)               # BTS7960 (IBT-2) driver, heatsink down
BTS_AT = ((-55.0, -40.0), (55.0, -40.0))
ESP_PCB = (28.0, 55.0)               # ESP32 DevKit, USB toward the rear wall
ESP_AT = (-60.0, BAY_Y[0] + BAY_WALL + 3.0 + ESP_PCB[1] / 2)
ESTOP_HOLE_D = 22.3                  # 22 mm panel e-stop in the rear wall
ESTOP_Z = 40.0
DC_HOLE_D, DC_AT = 12.0, (60.0, 30.0)   # panel DC socket (x, z) in the rear wall
SNAP_T, SNAP_BARB = 1.6, 1.0         # board snap blade thickness and barb
# drum guard: a hood over the drum and the point where the cable runs onto it
GUARD_X = 20.0                       # half width
GUARD_ROOF_Z = (102.0, 105.0)
GUARD_LEG_T, GUARD_BARB = 2.2, 1.5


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


BEVEL = 2.0     # r6: one bevel size for the outer edges of the body parts


def _outline(x0, x1, y0, y1, r, d, round_):
    """Plan outline of a rectangle moved inward by d: corners rounded with radius r, or cut."""
    x0, x1, y0, y1 = x0 + d, x1 - d, y0 + d, y1 - d
    if round_:
        rr = max(r - d, 0.05)
        return [(cx + rr * math.cos(math.radians(a)), cy + rr * math.sin(math.radians(a)))
                for cx, cy, a0 in ((x1 - rr, y1 - rr, 0), (x0 + rr, y1 - rr, 90),
                                   (x0 + rr, y0 + rr, 180), (x1 - rr, y0 + rr, 270))
                for a in np.linspace(a0, a0 + 90, 13)]
    c = max(r - 0.586 * d, 0.05)
    return [(x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1),
            (x0 + c, y1), (x0, y1 - c), (x0, y0 + c), (x0 + c, y0)]


def bbox(x0, x1, y0, y1, z0, z1, r=2 * BEVEL, top=BEVEL, bottom=0.0, round_=True, steep=1.03) -> Manifold:
    """Box with rounded (or cut) vertical corners and bevelled top and bottom edges. The
    bevels are a little steeper than 45 deg so they print without support either way up."""
    levels = [(z0, bottom), (z0 + bottom * steep, 0.0), (z1 - top * steep, 0.0), (z1, top)]
    pts = [(x, y, z) for z, d in levels for x, y in _outline(x0, x1, y0, y1, r, d, round_)]
    return Manifold.hull_points(pts)


def ccyl(r, z0, z1, top=0.0, bottom=0.0, x=0.0, y=0.0) -> Manifold:
    """Cylinder with bevelled end edges."""
    e, k = 0.01, 1.03
    m = cyl(r, z0 + bottom * k, z1 - top * k, x, y)
    if top:
        m += cyl(r - top, z1 - e, z1, x, y)
    if bottom:
        m += cyl(r - bottom, z0, z0 + e, x, y)
    return Manifold.hull(m)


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


def sleeve(direction: int, lev: dict, inner: float = SLEEVE_START, floor_z=None, bottom=1.0) -> tuple[Manifold, Manifold]:
    """Socket for a 20 x 20 link end, along +x (direction=1) or -x (direction=-1).
    It reaches from `inner` to SLEEVE_START + SLEEVE_LEN from the joint axis.
    Returns (solid, cut) so callers can union several solids before cutting."""
    w = SLEEVE_IN / 2 + SLEEVE_WALL
    outer = SLEEVE_START + SLEEVE_LEN
    z0 = lev["floor"] if floor_z is None else floor_z
    xs = sorted((direction * inner, direction * outer))
    solid = bbox(xs[0], xs[1], -w, w, z0, lev["top"], r=2.0, top=BEVEL, bottom=bottom)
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
    s = bbox(-SLAB_HALF, SLAB_HALF, -(C + 42), 45, 0, SLAB_T, r=8.0, top=1.5)      # slab
    s += bbox(-30, 30, -30, 30, 0, TOWER_H, r=6.0)              # bearing tower
    s += bbox(-29, 29, -C - 29, -C + 29, 0, TOWER_H, r=6.0)     # motor tower
    for sx in (-1, 1):                                          # side webs tie the towers together
        x0, x1 = sorted((sx * 24, sx * 29))
        s += bbox(x0, x1, -C + 20, -20, 0, 70, r=0.5)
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
    for ky in KEY_Y:                                            # dovetail sockets on both x faces
        sock = _key(-1, SLAB_T + 1, grow=FIT + 0.05).translate([-BASE_D / 2, ky, 0])
        cut += sock + sock.mirror([1, 0, 0])
    return s - cut


def _key(z0: float, z1: float, grow: float = 0.0) -> Manifold:
    """Dovetail key on the +x edge of the bay floor, in the world frame at y = 0: 10 mm wide
    at the root, 16 mm at the tip, so it only goes in from above. `grow` makes the socket."""
    x0 = BAY_GAP - FIT
    r, t = KEY_ROOT / 2 + grow, KEY_TIP / 2 + grow
    pts = [(x0 - 1, -r), (x0, -r), (x0 + KEY_LEN + grow, -t), (x0 + KEY_LEN + grow, t), (x0, r), (x0 - 1, r)]
    return CrossSection([pts]).extrude(z1 - z0).translate([0, 0, z0])


def prism_y(pts_xz, y0: float, y1: float) -> Manifold:
    """Polygon given in (x, z), swept along y."""
    return CrossSection([pts_xz]).extrude(y1 - y0).rotate([90, 0, 0]).translate([0, y1, 0])


def prism_x(pts_yz, x0: float, x1: float) -> Manifold:
    """Polygon given in (y, z), swept along x."""
    return CrossSection([pts_yz]).extrude(x1 - x0).rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x0, 0, 0])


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


ANCHOR_TOP = SECTOR_Z0 + SECTOR_T + 10.0   # top of the cable anchor posts
CABLE_WRAP_Z = (95.5, 96.8, 98.1)          # turns of cable round each post, below the screw


def _anchor_points() -> list:
    """Centres of the two cable anchor posts in the link frame (right side): just past each
    end of the sector arc, 17 mm inside the rim."""
    a0, a1 = _arc_limits_right()
    return [polar(SECTOR_R - 17, a0 - 9), polar(SECTOR_R - 17, a1 + 9)]


def anchor_screws(side: str = "right") -> Manifold:
    """M3 x 16 screws with washers on top of the anchor posts (bought), sector frame."""
    m = Manifold()
    for x, y in _anchor_points():
        m += cyl(3.5, ANCHOR_TOP, ANCHOR_TOP + 0.5, x, y)            # washer
        m += cyl(2.75, ANCHOR_TOP + 0.5, ANCHOR_TOP + 3.5, x, y)     # cap head
    return m.mirror([1, 0, 0]) if side == "left" else m


def _stop_angle() -> float:
    """Link-frame angle of the stop screw: opposite the link, in the middle of the sector."""
    return -90.0 - sum(Q_RIGHT) / 2


def _stop_blocks() -> list:
    """Two blocks on the bearing tower, mirror images about the y axis, so one joint_base
    fits both sides. The stop nut touches a block STOP_OVER degrees past the joint range."""
    half = math.degrees(math.asin(STOP_NUT_R / STOP_R))
    near = _stop_angle() + Q_RIGHT[1] + STOP_OVER + half        # block face, world angle
    blk = pie(STOP_R + 6, near, near + 24, STOP_Z[0] - BEVEL - 0.1, STOP_Z[1], r_in=STOP_R - 6)   # starts below the tower bevel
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
    anchors = _anchor_points()
    for (ax, ay), a in zip(anchors, (a0, a1)):
        s += Manifold.hull(cyl(6, z0, z1, ax, ay) + cyl(6, z0, z1, *polar(SECTOR_R - 32, a)))
        s += ccyl(6, z1, z1 + 10, top=1.0, x=ax, y=ay)
    s += cyl(HUB_D / 2, z0, z0 + 16)
    sl, sl_cut = sleeve(+1, LEV_A, floor_z=z0, bottom=0.0)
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
    # side mark on the socket roof: one dot = left, two dots = right (same marks on the lid)
    zt = LEV_A["top"]
    for mx in ((48.0, 56.0) if side == "right" else (52.0,)):
        s -= cyl(2.0, zt - 0.6, zt + 1, mx, 0.0)
    return s.mirror([1, 0, 0]) if side == "left" else s


def elbow_housing(lev: dict, housing_d: float, sleeve_dir: int = -1) -> Manifold:
    """Bearing housing (two 608) with a tube socket on the -x side (sleeve_dir=-1)."""
    z0, z1 = lev["floor"], lev["top"]
    s = ccyl(housing_d / 2, z0, z1, top=1.5, bottom=1.0)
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
    s = ccyl(BOSS_D / 2, z0, z1, top=1.5, bottom=0.8)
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
    s = ccyl(BOSS_D / 2, z0, LEV_C["top"], bottom=0.8)
    sl, sl_cut = sleeve(-1, LEV_C, inner=SLEEVE_START - 4)
    s += sl
    r_cup = HANDLE_D / 2 + 5.0
    s += ccyl(r_cup, LEV_C["top"] - 4, floor_top + HANDLE_SOCKET_DEPTH, top=1.5)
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
    s = ccyl(END_HOUSING_D / 2, ztop - 6, ztop, bottom=3.0) + ccyl(15, CASTER_BOTTOM_Z, ztop - 6, bottom=2.0)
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

    def slab(x, w, c=BEVEL):                  # bevelled long edges; c = 0.5 where it meets a spigot
        return box(x, x + e, -w / 2, w / 2, z0 + c * 1.03, z1 - c * 1.03) + box(x, x + e, -w / 2 + c, w / 2 - c, z0, z1)

    body = Manifold.hull(slab(sock + 12, widths[0]) + slab(axis_len - sock - 12, widths[1]))
    def spigot(x0, x1, ch=0.5):               # chamfered long edges: no elephant foot in the socket
        return Manifold.hull(box(x0, x1, -t + ch, t - ch, z0, z1) + box(x0, x1, -t, t, z0 + ch, z1 - ch))

    full = spigot(TUBE_START, sock + e) + spigot(axis_len - sock, axis_len - TUBE_START)
    full += Manifold.hull(slab(sock, TUBE, 0.5) + slab(sock + 12, widths[0])) + body
    full += Manifold.hull(slab(axis_len - sock - 12, widths[1]) + slab(axis_len - sock, TUBE, 0.5))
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


# ================================================================ electronics bay and guards (r5)
def _nest(cx: float, cy: float, size) -> Manifold:
    """Four corner posts carry a PCB at BOARD_Z and locate it; two snap blades on the x
    sides hold it down. The blades bend between layers, so they are long and thin."""
    hw, hd = size[0] / 2 + 0.3, size[1] / 2 + 0.3
    zt = BOARD_Z + PCB_T + 0.3
    s = Manifold()
    for sx in (-1, 1):
        for sy in (-1, 1):
            xs = sorted((sx * (hw - 3.5), sx * (hw + 2.0)))
            ys = sorted((sy * (hd - 3.5), sy * (hd + 2.0)))
            s += box(xs[0], xs[1], ys[0], ys[1], BAY_FLOOR - 0.1, BOARD_Z + 3.0)
    s -= box(-hw, hw, -hd, hd, BOARD_Z, BOARD_Z + 4.0)                   # the board itself
    blade = box(hw, hw + SNAP_T, -4.0, 4.0, BAY_FLOOR - 0.1, zt + 1.5)
    blade += prism_y([(hw, zt), (hw, zt + 1.5), (hw - SNAP_BARB, zt)], -4.0, 4.0)
    s += blade + blade.mirror([1, 0, 0])
    return s.translate([cx, cy, 0])


def ebox_tray() -> Manifold:
    """Electronics bay and the bridge between the two joint bases, one print, world frame.
    Floor between the slabs, flanges on top of the slabs under the joint-base screws,
    dovetail keys in the slab edges, rear wall with the e-stop, DC socket and USB opening."""
    y0, y1 = BAY_Y
    g = BAY_GAP - FIT
    zf = SLAB_T + FIT                                   # underside of the flanges
    wi = BAY_X - BAY_WALL                               # inner face of the side walls
    s = box(-BAY_X, BAY_X, y0, y1, 0, BAY_FLOOR)                            # floor
    for sx in (-1, 1):
        xs = sorted((sx * (g - 5.0), sx * BAY_X))
        s += box(xs[0], xs[1], y0, y1, 0, 12.0)                              # rail + flange
        xs = sorted((sx * wi, sx * BAY_X))
        s += box(xs[0], xs[1], y0, y1, 0, BAY_TOP)                           # side wall
    s += box(-BAY_X, BAY_X, y1 - BAY_WALL, y1, 0, LID_Z - 0.1)              # front wall
    s += box(-BAY_X, BAY_X, y0, y0 + BAY_WALL, 0, BAY_TOP)                  # rear wall
    # lid rails: 45 deg, on both sides and at the rear
    rail = prism_y([(wi, LID_Z - 0.1), (wi, BAY_TOP), (wi - 2.5, BAY_TOP), (wi - 2.5, BAY_TOP - 0.5)], y0, y1)
    s += rail + rail.mirror([1, 0, 0])
    yr = y0 + BAY_WALL
    s += prism_x([(yr, LID_Z - 0.1), (yr + 2.5, BAY_TOP - 0.5), (yr + 2.5, BAY_TOP), (yr, BAY_TOP)], -wi, wi)
    for cx, cy in BTS_AT:
        s += _nest(cx, cy, BTS_PCB)
    s += _nest(*ESP_AT, ESP_PCB)
    # everything above sits on the table between the slabs or on top of the slabs
    cut = Manifold()
    for sx in (-1, 1):
        xs = sorted((sx * g, sx * (BAY_X + 1)))
        cut += box(xs[0], xs[1], y0 - 1, y1 + 1, -1, zf)
        for _, hy in BASE_HOLES[:3]:                                         # M5, shared with joint_base
            cut += cyl(2.8, zf - 1, 13, sx * (BASE_D / 2 - 38.0), hy)
        for wy in (0.0, -(CAPSTAN_C - 10.0)):                                # wire slots: encoder, motor
            xs = sorted((sx * (wi - 3.5), sx * (BAY_X + 1)))
            cut += box(xs[0], xs[1], wy - 4.0, wy + 4.0, 14.0, BAY_TOP + 1)
    cut += hcyl(ESTOP_HOLE_D / 2, 12, "y", (0.0, y0, ESTOP_Z))
    cut += hcyl(DC_HOLE_D / 2, 12, "y", (DC_AT[0], y0, DC_AT[1]))
    zu = BOARD_Z + PCB_T + 1.5                                               # USB plug
    cut += box(ESP_AT[0] - 6.5, ESP_AT[0] + 6.5, y0 - 1, y0 + BAY_WALL + 1, zu - 4.5, zu + 4.5)
    for sx in (-1, 1):                                                       # the rounded outer corners need meat inside
        for ya, yb in ((y0 + BAY_WALL - 0.1, y0 + BAY_WALL + 3.0), (y1 - BAY_WALL - 3.0, y1 - BAY_WALL + 0.1)):
            xs = sorted((sx * (wi - 3.0), sx * (wi + 0.1)))
            s += box(xs[0], xs[1], ya, yb, 12.0, LID_Z - 0.1)
    s -= cut
    s ^= _bay_envelope()
    for ky in KEY_Y:
        k = _key(0, SLAB_T).translate([0, ky, 0])
        s += k + k.mirror([1, 0, 0])
    return s


def _bay_envelope() -> Manifold:
    """Outer shape of the tray and lid: rounded corners, bevelled top edge."""
    return bbox(-BAY_X, BAY_X, BAY_Y[0], BAY_Y[1], 0, BAY_TOP, r=5.0, top=1.0)


LID_HALF = BAY_X - BAY_WALL - 0.4          # half width of the lid underside
LATCH_W, LATCH_ROOT_Y = 6.0, 5.0           # half width of the latch finger, y of its root


def ebox_lid() -> Manifold:
    """Sliding lid: goes in from the front under the 45 deg rails and stops under the rear
    rail. A finger cut into the lid carries a bump that drops behind the front wall; lift
    the finger tip to pull the lid out. Printed flat with the top face on the bed."""
    y0, y1 = BAY_Y
    z0, z1 = LID_Z, LID_Z + LID_T
    yr = y0 + BAY_WALL + 0.4
    low = box(-LID_HALF, LID_HALF, yr, y1, z0, z0 + 0.01)
    e = LID_T - 0.03                                    # just under 45 deg
    top = box(-LID_HALF + e, LID_HALF - e, yr + e, y1, z1 - 0.01, z1)
    s = Manifold.hull(low + top) ^ _bay_envelope()
    for sx in (-1, 1):                                                       # slots around the finger
        xs = sorted((sx * LATCH_W, sx * (LATCH_W + 1.2)))
        s -= box(xs[0], xs[1], LATCH_ROOT_Y, y1 + 1, z0 - 1, z1 + 1)
    s += box(-LATCH_W, LATCH_W, y1 - 0.1, y1 + 6.0, z0, z1)                  # finger tip to lift
    yi = y1 - BAY_WALL - 0.3                                                 # catches the front wall
    s += prism_x([(yi - 3.0, z0 + 0.01), (yi - 1.0, z0 - 1.3), (yi, z0 - 1.3), (yi, z0 + 0.01)], -5.0, 5.0)
    for cx, cy in BTS_AT:                                                    # vents over the drivers
        for k in range(-2, 3):
            s -= box(cx + 8 * k - 1.5, cx + 8 * k + 1.5, cy - 22, cy + 22, z0 - 1, z1 + 1)
    for sx, n in ((-1, 1), (1, 2)):                                          # side marks, see sector()
        for k in range(n):
            s -= cyl(2.0, z1 - 0.6, z1 + 1, sx * (100.0 - 8.0 * k), y0 + 20.0)
    return s


def drum_guard() -> Manifold:
    """Hood over the drum, in the motor frame (motor axis at the origin). It stands on the
    rear half of the motor tower, sits over the two motor screw heads, and a leg down the
    back of the tower snaps into the top of the back window. Printed on its back."""
    gx = GUARD_X
    yb = -29.0                                           # back face of the motor tower
    ybk = yb - 0.3 - GUARD_LEG_T                          # back face of the guard
    s = box(-gx, gx, yb, 4.0, TOWER_H + 0.2, 86.0)                           # foot on the tower top
    s += box(-gx, gx, ybk, 4.0, 86.0, GUARD_ROOF_Z[1])                       # body
    for sx in (-1, 1):                                                       # foot down to the print bed
        xs = sorted((sx * 7.0, sx * gx))
        s += box(xs[0], xs[1], ybk, yb, TOWER_H + 0.2, 86.0)
    s += box(-gx, gx, ybk, 22.0, *GUARD_ROOF_Z)                              # roof over the rim
    cut = box(-11.5, 11.5, -12.0, 5.0, 86.0, GUARD_ROOF_Z[0])                # room for the drum
    cut += box(-10.5, 10.5, -10.5, 5.0, TOWER_H, 86.01)                      # ... and its collar
    for sx in (-1, 1):                                                       # motor screw heads
        cut += cyl(4.2, TOWER_H, TOWER_H + 5.0, sx * M775_HOLE_SPACING / 2, 0.0)
    # leg: part of the back plate, freed by two slots and a gap in front of it
    z_free = 97.0
    for sx in (-1, 1):
        xs = sorted((sx * 6.0, sx * 7.0))
        cut += box(xs[0], xs[1], ybk - 1, yb, 85.0, z_free)
    cut += box(-7.0, 7.0, ybk + GUARD_LEG_T, yb + 0.6, 85.0, z_free)
    s -= cut
    s ^= bbox(-gx, gx, ybk, 22.0, TOWER_H, GUARD_ROOF_Z[1], r=3.0, top=1.2, round_=False, steep=1.0)
    z_win = TOWER_H - 5.0 - 9.0                           # top of the back window, 66
    leg = box(-6.0, 6.0, ybk, ybk + GUARD_LEG_T, z_win - 4.5, 86.0)
    yl = ybk + GUARD_LEG_T
    leg += prism_x([(yl, z_win - 0.3), (yl, z_win - 3.8), (yl + GUARD_BARB, z_win - 2.0), (yl + GUARD_BARB, z_win - 0.3)],
                   -6.0, 6.0).translate([0, 0, 0])
    return s + leg


def motor_screws() -> Manifold:
    """Heads of the two M4 screws that hold the motor, on top of the motor tower (bought)."""
    h = M775_HOLE_SPACING / 2
    return cyl(3.5, TOWER_H, TOWER_H + 4.0, -h, 0.0) + cyl(3.5, TOWER_H, TOWER_H + 4.0, h, 0.0)


def estop_model() -> Manifold:
    y0 = BAY_Y[0]
    m = hcyl(20.0, 14.0, "y", (0.0, y0 - 25.0, ESTOP_Z)) + hcyl(14.0, 18.0, "y", (0.0, y0 - 9.0, ESTOP_Z))
    return m + hcyl(11.0, 45.0, "y", (0.0, y0 + 22.5, ESTOP_Z))


def bts_model(cx, cy):
    """(pcb, heatsink) of a BTS7960 driver, heatsink down."""
    pcb = board(*BTS_PCB, PCB_T, BOARD_Z) + board(40, 10, 12, BOARD_Z + PCB_T).translate([0, 15, 0])
    sink = board(40, 40, BOARD_Z - 8.0, 8.0)
    return pcb.translate([cx, cy, 0]), sink.translate([cx, cy, 0])


def esp_model() -> Manifold:
    return board(*ESP_PCB, PCB_T + 3.0, BOARD_Z).translate([ESP_AT[0], ESP_AT[1], 0])



def handle_grip() -> Manifold:
    """Printed hot-stick stand-in, 34 mm like 1 inch PVC pipe so either fits the socket."""
    z0 = LEV_C["top"] + 4.0
    s = ccyl(HANDLE_D / 2, z0, z0 + HANDLE_LEN, top=BEVEL, bottom=0.8)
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
    "ebox_tray": (ebox_tray, 1, False),
    "ebox_lid": (ebox_lid, 1, True),
    "drum_guard": (drum_guard, 2, [90, 0, 0]),      # on its back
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
    # from each end of the arc on to its anchor post, then a few turns round the post
    rc = 6.0 + 0.6
    for a_end, (px, py) in zip((a0, a1), _anchor_points()):
        ex, ey = polar(r, a_end)
        ang = math.atan2(ey - py, ex - px)
        tx, ty = px + rc * math.cos(ang), py + rc * math.sin(ang)
        parts += Manifold.hull(Manifold.sphere(0.6, 16).translate([ex, ey, zc]) +
                               Manifold.sphere(0.6, 16).translate([tx, ty, CABLE_WRAP_Z[0]]))
        for z in CABLE_WRAP_Z:
            parts += cyl(rc + 0.6, z - 0.6, z + 0.6, px, py) - cyl(rc - 0.6, z - 1, z + 1, px, py)
    return parts.rotate([0, 0, q_link_deg])


def cable_on_drum() -> Manifold:
    zc = sum(TRACK_Z) / 2
    m = Manifold()
    for k in range(4):
        z = zc - 1.8 + k * 1.2
        m += cyl(DRUM_R + 0.6, z - 0.4, z + 0.4) - cyl(DRUM_R - 0.1, z - 1, z + 1)
    return m


BOARD_W, BOARD_Y = 410.0, (-190.0, 55.0)      # mounting board, was 540 x 320 up to r4


def base_plate(width=BOARD_W, y0=BOARD_Y[0], y1=BOARD_Y[1]) -> Manifold:
    return box(-width / 2, width / 2, y0, y1, -PLATE_T, 0)


def board(w, d, h, z0=0.0) -> Manifold:
    return box(-w / 2, w / 2, -d / 2, d / 2, z0, z0 + h)
