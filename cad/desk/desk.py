"""Desk unit (line d): the five-bar stands upright beside a tower, and the whole tower turns
on its base, so the handle moves in 3-D like a 3-D mouse with force feedback on all axes.

    cd cad/desk && ../../.venv/bin/python desk.py

Frames (millimetres)
  world  the base: the round head is at +y (the front, toward the user), the tail runs to
         -y, z up, z = 0 under the base tray. The yaw axis is the z axis.
  tower  the world frame turned by MOUNT + the yaw angle about z. Everything above the base
         lid. Tower x is the reach direction of the arms (toward the user), tower y the side
         the arm plane is on.
  plane  the frame of the upright mechanism: x = tower x, y = tower z (up), and
         z = depth into the tower, measured from the outer face of the front plate.
         to_tower() turns a plane-frame part into the tower frame (tower y = Y0 - depth).

The mechanism is the same idea as the 60 x 60 cm unit (cad/parts.py): RS-775 motor, a
capstan of braided PE line on a printed sector, MT6701 encoder. Everything here is sized for
a 25 x 25 cm workspace and stays inside a printed shell; only the arms are outside.

d2 puts a passive three-axis gimbal with three MT6701 encoders on the handle, so the unit
reads the stylus orientation as well (6 axes read, 3 axes of force), see gimbal_items().
d3 widens the gimbal B axis from +-40 to +-70 deg: the A yoke plate sits above the inner
yoke, the B bearings move into that plate, and the gimbal centre moves 50 mm further out.
d4 adds a spring balance behind the rear plate for both base joints, see bal_lever() and
bal_rail(): the motors no longer hold the weight of the arms all the time.
d5 adds a 10 mm steel plate under the base, see ballast_plate(): the arms and the handle
reach far out to the arm side, and the base alone was too light to stand against 10 N.
d6 reshapes the shell and the base only (the mechanism is the same as d5): the cover stands
5 mm off the chassis with 28 mm top corners and 10 mm chamfers at the back, the pedestal
is a neck that lofts from a round foot to the tower, the lid has no screws on top (its posts
take the screws from below), a skirt ring hides the steel plate, the clamp ears are gone, the
e-stop sits in a cup, and the DC socket, the USB port and a power switch share one wall.
d7 turns the gimbal to the other side of the arm plane: the A hub now sits behind the
lower distal link, so the gimbal centre is 11 mm from the plane through the yaw axis instead
of 278 mm out to the side, and the yaw axis moves the handle purely sideways. The gimbal
needs room beside the tower, so the workspace starts 190 mm out (was 128) and the links grow
to 200 and 280 mm to keep it 250 mm square. The tower is mounted MOUNT round on the base and
the yaw range is +-30 deg: inside that window the arms pass the box of the base and the hand
never comes over it, see hand_sweep().
d8 gives the unit a base that is the same on the left and on the right: a round head of
97 mm radius about the yaw axis and a 114 mm wide tail behind it, with the tower square on
it (MOUNT 90) and moved 11.2 mm so the gimbal centre lies on the plane through the yaw axis.
The lower proximal link is held at or above PHI_LOW_MIN: below that the lower elbow swings
back behind the joint line, where the tail now is. That takes the near low corner off the
workspace and lets the tower turn +-40 deg again. workspace_volume() is the space the
gimbal centre reaches (the "frustum"); plan_svg() draws it over the base. The tower and
the arms put the centre of mass 30 mm to the arm side, so a stack of steel pieces sits in
the head on the other side, see counterweight(); tipping() now pushes in every direction.

d9: the yaw sector loses its five lightening holes (two of them cut the cable anchor arms)
and the anchor arms become webs joined to the plate; anchor_check() watches all six anchors.

d10: the e-stop leaves the top of the lid (it sat under the corner of the tower) for the side
wall of the tail, on the side away from the arms. It stays inside the width of the round
head. The estop_cup part is gone; estop_press() checks that a push on it does not tip the unit.

d11: the workspace is no longer a square. It runs from 112 to 437 mm above the base plate
(was 137 to 387) between the same near and far edges. Three things bound it: the lower joint
limit (near low corner, as in d8), and at the two far corners the angle between the distal
links, held at ANG_MIN or more so the arms never come closer to straight than they did at
the far corners of the d8 square. Sectors and joint stops follow the wider joint ranges.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Manifold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "sim"))
import checks as CK  # noqa: E402
import parts as P  # noqa: E402
from fivebar import FiveBar  # noqa: E402
from parts import BEVEL, bbox, box, ccyl, cyl, hcyl, hexagon, pie, polar  # noqa: E402

VERSION = "d14"
MATERIAL = "PLA"
RELEASE = HERE / "versions" / VERSION

# ---------------------------------------------------------------- mechanism
L1, L2, D = 200.0, 280.0, 90.0       # proximal, distal, distance between the two base joints
WS, WS_C = 250.0, 302.0              # reach of the workspace along the arm plane, and its centre from the base-joint line (near edge at plane x 190)
WS_Y = (112.0, 437.0)                # d11: lowest and highest handle position, plane y (was ZM -+ 125)
ANG_MIN = 46.0                       # d11: smallest angle between the distal links [deg]; the far corners of the d8 square had 46.5
PHI_LOW_MIN = -95.0                  # d8: the lower proximal link stays at or above this, so its elbow never swings back over the tail
FB = FiveBar(L1 / 1000, L2 / 1000, D / 1000)
XJ = 13.0                            # plane x of both base joints
ZM = 262.0                           # plane y (height) halfway between the base joints
ZL, ZU = ZM - D / 2, ZM + D / 2      # lower and upper base joint
Y0 = 101.2                           # tower y of the outer face of the front plate (d8: GC_DEPTH, the gimbal centre is on the yaw-axis plane)
YAW = (-40.0, 40.0)                  # range of the yaw axis [deg]
F_TARGET = 10.0                      # force at the handle [N]

# ---------------------------------------------------------------- capstans
CABLE_D, DRUM_R = 0.5, 7.0
SEC_R = 72.0                         # pitch sectors
C_P = SEC_R + DRUM_R + CABLE_D + 0.2
YAW_R = 92.0                         # yaw sector: it turns inside the round head of the base (d8)
C_Y = YAW_R + DRUM_R + CABLE_D + 0.2
YAW_DRUM_A = -105.0                  # world angle of the yaw drum and motor: in the tail, off the middle to leave room for the ESP32
YAW_MOTOR = (C_Y * math.cos(math.radians(YAW_DRUM_A)), C_Y * math.sin(math.radians(YAW_DRUM_A)))
RATIO_P = (SEC_R + CABLE_D / 2) / (DRUM_R + CABLE_D / 2)
RATIO_Y = (YAW_R + CABLE_D / 2) / (DRUM_R + CABLE_D / 2)
ARC_MARGIN = 11.0
RIM_H, RIM_LIP, RIM_LIP_T, SEC_T = 10.0, 0.6, 1.0, 5.0

# ---------------------------------------------------------------- depths in the plane frame
FRONT_T = 6.0                        # front plate z 0..6, bearing bosses to 9
S1 = 10.0                            # lower sector plate front face (rim band S1..S1+10)
S2 = 26.0                            # upper sector plate front face
REAR = (42.0, 48.0)                  # rear plate
F_LOW, F_UP = 28.0, 44.0             # motor faces (the shaft points to the front, -z)
LAYER = 16.0                         # arm layer thickness
GAP = 10.0                           # front plate to the first arm layer (room for the elbow nut)
LAY_A = (-GAP - LAYER, -GAP)                         # proximal links
LAY_B = (LAY_A[0] - 1 - LAYER, LAY_A[0] - 1)         # lower distal link
LAY_C = (LAY_B[0] - 1 - LAYER, LAY_B[0] - 1)         # upper distal link

# chassis outline in the plane frame (x, y): both sector discs, the motors and a wall
WALL = 3.0
CH_X = (XJ - C_P - 21.0 - 1.5 - WALL, XJ + SEC_R + 2.0 + WALL)
CH_Y = (ZL - SEC_R - 2.0 - WALL, ZU + SEC_R + 2.0 + WALL)
CH_R = 10.0                          # corner radius
DEPTH = F_UP + P.M775_L + 6.0 + 3.0  # back of the cover, behind the upper motor

# base
HB = 110.0                           # top of the base lid
LID_T = 6.0
BASE_X = 57.0                        # half width of the tail (d8)
BASE_Y = (-155.0, 0.0)               # back edge of the tail, and where the tail starts under the head
BASE_R = 12.0                        # corner radius of the tail
FRONT_R = 97.0                       # round head about the yaw axis: the arms pass 5 mm outside it at every yaw angle
FLOOR = 3.0
YAW_SEC_Z = 90.0                     # yaw sector plate bottom
F_YAW = 77.0                         # yaw motor face (shaft up)

BRG = P.BRG_POCKET
D_FLAT = 1.0                         # 8 mm D-shaft: flat 1 mm deep (d14, it was 0.5: the sector hubs had a factor of 1.4)

MASS_PLA = 1.24e-3 * 0.55            # g per mm3 of model: PLA at roughly 55 % fill on average


# ================================================================ helpers
def to_tower(m: Manifold) -> Manifold:
    """Plane frame -> tower frame."""
    return m.rotate([90, 0, 0]).translate([0, Y0, 0])


def d_bore(z0, z1, x=0.0, y=0.0) -> Manifold:
    """Bore for the 8 mm D-shaft, flat on the +x side (turned with the part)."""
    return cyl(4.1, z0, z1, x, y) - box(x + 4.1 - D_FLAT - 0.1, x + 5, y - 5, y + 5, z0 - 1, z1 + 1)


def bearing_pocket(z0, z1, x=0.0, y=0.0) -> Manifold:
    return cyl(BRG / 2, z0, z1, x, y)


# d13: how every axis is held. Two 608 per axis. Each outer ring sits against a shoulder that
# is only a 1 mm ring (the bore behind it is SEAT_R), so the printed part never touches an
# inner race. The two shoulders are between the bearings, and the inner races are pushed
# toward each other from outside: by the nut on the M8 pins, by the two hubs on the arm
# shafts, by the pedestal and a collar on the yaw shaft. That takes out the play of both
# bearings, and it can be set again after the parts have settled.
SEAT_R = 9.75                                 # 608: the outer ring face starts near r 9.6, the inner ring ends at r 6.05
HUB_R, ELB_R, PIN_R, END_R = 15.0, 17.0, 14.0, 17.0
ARM_BRG = (0.0, REAR[1] - P.BRG_W)            # arm shaft bearings: depth of the front face of each
YAW_BRG = (10.0, HB - P.BRG_W)                # yaw bearings: height of the bottom face of each
COLLAR = dict(r=10.7, w=8.0, boss=5.6, nut=7.4)   # d14: printed collar, two M3 set screws in captive nuts; the boss is on the inner race
PED_SCREW_Z = (10.0, 22.0)                    # heights of the pedestal set screws above its bottom face
CLAMP_X, CLAMP_Y = -8.5, 7.5                  # proximal hub clamp: bolt line and where the head sits
CLAMP_RING = 7.6                              # outer radius of the thin ring round the shaft (wall 3.5 mm)
CLAMP_WIN = (62.0, 120.0)                     # window on each side that leaves only that ring: the jaw bends there
FIT_BRG = (22.05, 22.15, 22.25)               # fit gauge: pocket diameters, one to three notches
FIT_BORE = (8.1, 8.2, 8.3)                    # fit gauge: D-bore diameters


def prox_clamp_cut(z0, z1) -> Manifold:
    """Slit from the D-bore out through the back of the proximal hub and two M3 across it,
    each with a nut slot open to the nearer face (link frame, axis at the origin)."""
    c = box(-HUB_R - 1.0, -3.0, -0.6, 0.6, z0 - 1, z1 + 1)
    a0, a1 = (math.radians(a) for a in CLAMP_WIN)
    am = (a0 + a1) / 2
    for sgn in (1, -1):                           # without the windows the jaws are 11 mm thick and two M3 cannot close them
        fan = [(0.0, 0.0)] + [(30 * math.cos(a), sgn * 30 * math.sin(a)) for a in (a0, am, a1)]
        c += Manifold.hull_points([(x, y, z) for z in (z0 - 1, z1 + 1) for x, y in fan]) - cyl(CLAMP_RING, z0 - 2, z1 + 2)
    for zc, lo, hi in ((z0 + 4.5, z0 - 1, z0 + 4.5 + 3.3), (z1 - 4.5, z1 - 4.5 - 3.3, z1 + 1)):
        c += hcyl(1.7, 40.0, "y", (CLAMP_X, 0.0, zc))
        c += hcyl(3.1, 12.0, "y", (CLAMP_X, CLAMP_Y + 6.0, zc))                      # head
        c += box(CLAMP_X - 2.9, CLAMP_X + 2.9, -CLAMP_Y - 1.7, -CLAMP_Y + 1.0, lo, hi)   # nut
    return c


def prox_clamp_bolts(z0, z1) -> Manifold:
    """M3 x 20 socket head screws and nuts of the hub clamp (link frame)."""
    m = Manifold()
    for zc in (z0 + 4.5, z1 - 4.5):
        m += hcyl(2.75, 3.0, "y", (CLAMP_X, CLAMP_Y + 1.5, zc)) + hcyl(1.5, 20.0, "y", (CLAMP_X, CLAMP_Y - 10.0, zc))
        m += box(CLAMP_X - 2.75, CLAMP_X + 2.75, -CLAMP_Y - 1.5, -CLAMP_Y + 0.9, zc - 2.75, zc + 2.75) - \
            hcyl(1.5, 6.0, "y", (CLAMP_X, -CLAMP_Y, zc))
    return m


def set_screw(z, r, angle=0.0, x=0.0, y=0.0) -> Manifold:
    """M3 set screw on the flat, with a captive nut slot open to the face at larger z."""
    return P.nut_slot(r, angle, z, z + 30).translate([x, y, 0])


def sim_to_plane(p_sim):
    """five-bar coordinates (m) -> plane (x, y) in mm"""
    return np.array([XJ + p_sim[1] * 1000, ZM + p_sim[0] * 1000])


def plane_to_sim(xy):
    return np.array([(xy[1] - ZM) / 1000, (xy[0] - XJ) / 1000])


def pose(xy):
    """Handle at plane (x, y): joint angles (plane, deg), elbows, handle."""
    q = FB.ik(plane_to_sim(xy))
    if q is None:
        raise ValueError(f"{xy} is out of reach")
    B = np.array([sim_to_plane(b) for b in FB.elbows(q)])
    A = np.array([[XJ, ZL], [XJ, ZU]])
    phi = np.degrees(np.arctan2(*(B - A).T[::-1]))          # proximal link angles in the plane
    P_ = np.array(xy, float)
    psi = np.degrees(np.arctan2(*(P_ - B).T[::-1]))          # distal link angles
    return q, A, B, P_, phi, psi


WS_X = (XJ + WS_C - WS / 2, XJ + WS_C + WS / 2)


def in_workspace(xy, lim=None) -> bool:
    """Inside the limits of the mechanism: the lower proximal link at or above the joint
    limit (d8), and the distal links at ANG_MIN or more to each other (d11)."""
    q = FB.ik(plane_to_sim(xy))
    if q is None or math.degrees(FB.distal_angle(q)) < ANG_MIN - 1e-6:
        return False
    return pose(xy)[4][0] >= (PHI_LOW_MIN if lim is None else lim) - 1e-6


def _edge(inside, outside, lim=None):
    """Point on the workspace boundary between an inside and an outside point (bisection)."""
    a, b = np.array(inside, float), np.array(outside, float)
    if in_workspace(b, lim):
        return b
    for _ in range(40):
        m = (a + b) / 2
        a, b = (m, b) if in_workspace(m, lim) else (a, m)
    return a


def _limit_x(y, lim=None):
    """Smallest plane x at height y that is inside the workspace."""
    return float(_edge((XJ + WS_C, y), (WS_X[0], y), lim)[0])


def _far_x(y, lim=None):
    """Largest plane x at height y that is inside the workspace."""
    return float(_edge((XJ + WS_C, y), (WS_X[1], y), lim)[0])


def _limit_y(lim=None):
    """Lowest height on the near edge that is inside the workspace."""
    return float(_edge((WS_X[0], ZM), (WS_X[0], WS_Y[0]), lim)[1])


def _far_y():
    """Lowest and highest height on the far edge that are inside the workspace."""
    return (float(_edge((WS_X[1], ZM), (WS_X[1], WS_Y[0]))[1]), float(_edge((WS_X[1], ZM), (WS_X[1], WS_Y[1]))[1]))


def workspace_profile(n=16, lim=None):
    """Outline of the workspace in the arm plane (plane x, height), counter-clockwise: the
    rectangle less the near low corner (lower joint limit) and the two far corners (the
    distal links come too close to straight)."""
    (x0, x1), (y0, y1) = WS_X, WS_Y
    fy0, fy1 = _far_y()
    pts = [(_far_x(y, lim), float(y)) for y in np.linspace(y0, fy0, n)] if fy0 > y0 + 1e-6 else [(x1, y0)]
    pts += [(_far_x(y, lim), float(y)) for y in np.linspace(fy1, y1, n)] if fy1 < y1 - 1e-6 else [(x1, y1)]
    pts.append((x0, y1))
    yc = _limit_y(lim)
    pts += [(_limit_x(y, lim), float(y)) for y in np.linspace(yc, y0, n)] if yc > y0 + 1e-6 else [(x0, y0)]
    return pts


def workspace_area(lim=None) -> float:
    pr = workspace_profile(48, lim)
    return sum(a * d - b * c for (a, b), (c, d) in zip(pr, pr[1:] + pr[:1])) / 2


def workspace_grid(n=7):
    """n columns over the reach and rows at the same pitch over the height, less the points
    outside the workspace, plus the points where each row and the near and far edges cross
    the cut corners."""
    xs = np.linspace(WS_X[0], WS_X[1], n)
    ys = np.linspace(WS_Y[0], WS_Y[1], max(n, int(round((n - 1) * (WS_Y[1] - WS_Y[0]) / WS)) + 1))
    pts = [(float(x), float(y)) for y in ys for x in xs if in_workspace((x, y))]
    for y in ys:
        for x in (_limit_x(y), _far_x(y)):
            if WS_X[0] + 1e-6 < x < WS_X[1] - 1e-6:
                pts.append((x, float(y)))
    yc = _limit_y()
    if yc > WS_Y[0] + 1e-6:
        pts.append((WS_X[0], yc))
    for y in _far_y():
        if WS_Y[0] + 1e-6 < y < WS_Y[1] - 1e-6:
            pts.append((WS_X[1], y))
    return pts


def _psi_low(n=21):
    return [pose(p)[5][0] for p in workspace_grid(n)]


def phi_range(i, n=41):
    ph = [pose(p)[4][i] for p in workspace_grid(n)]
    return min(ph), max(ph)


PHI = [phi_range(0), phi_range(1)]
PSI_REF = pose((XJ + WS_C, ZM))[5][0]      # lower distal link angle at the workspace centre (gimbal A = 0)
PSI_SPAN = (min(_psi_low()) - PSI_REF, max(_psi_low()) - PSI_REF)


def arc_limits(i) -> tuple[float, float]:
    """Sector arc in the link frame of joint i (link along +x); the drum is at plane 180 deg."""
    lo, hi = PHI[i]
    c = 180.0 - (lo + hi) / 2
    half = (hi - lo) / 2 + ARC_MARGIN
    return c - half, c + half


# ================================================================ chassis (plane frame)
def chassis_outline(z0, z1, grow=0.0, top=0.0, bottom=0.0) -> Manifold:
    return bbox(CH_X[0] - grow, CH_X[1] + grow, CH_Y[0] - grow, CH_Y[1] + grow, z0, z1,
                r=CH_R + grow, top=top, bottom=bottom)


JOINTS = ((XJ, ZL), (XJ, ZU))
MOTORS = ((XJ - C_P, ZL), (XJ - C_P, ZU))
CH_SPLIT = 24.0                      # depth where the front and rear chassis halves meet
CH_SCREWS = [(CH_X[0] + 7, CH_Y[0] + 7), (CH_X[1] - 7, CH_Y[0] + 7), (CH_X[0] + 7, CH_Y[1] - 7),
             (CH_X[1] - 7, CH_Y[1] - 7)]             # d14: four (six in d1 to d13); the lap round the wall takes the shear
LAP = dict(t=1.3, h=2.0, gap=0.15)   # d14: the inner part of the front wall rises into a rebate in the rear wall
COVER_SLIDE = 10.0                   # d14: the cover goes down this far back, then slides forward under the lugs
LUG = dict(z=((10.0, 16.0), (38.0, 44.0)), y=200.0, h=5.0, out=4.0, gap=0.2)   # lugs on both side walls, one per chassis half
DETENT = dict(y=(152.0, 172.0), z=10.0, h=3.15)   # ridge on each side wall of the front half; the cover has its mate


def cover_lug(k, grow=0.0) -> Manifold:
    """Lug k (0 on the front half, 1 on the rear half) on both side walls of the chassis: the
    ribs inside the cover slide under them. 45 deg on the side that is down in print."""
    z0, z1 = LUG["z"][k]
    y0, y1 = LUG["y"], LUG["y"] + LUG["h"]
    m = Manifold()
    for sgn, xw in ((-1, CH_X[0]), (1, CH_X[1])):
        zs = (z0 - LUG["out"], z1) if k == 0 else (z0, z1 + LUG["out"])
        root = box(*sorted((xw - sgn * 0.5, xw + sgn * 0.01)), y0, y1, *zs)
        tip = box(*sorted((xw + sgn * (LUG["out"] - 0.01), xw + sgn * LUG["out"])), y0, y1, z0, z1)
        m += Manifold.hull(root + tip)
    return m


def cover_ribs() -> Manifold:
    """Ribs inside the cover, under the chassis lugs when the cover is home (plane frame)."""
    y1 = LUG["y"] - LUG["gap"]
    y0 = y1 - 4.0
    m = Manifold()
    for z0, z1 in LUG["z"]:
        for sgn, xc in ((-1, CH_X[0] - G0), (1, CH_X[1] + G0)):
            root = box(*sorted((xc + sgn * 0.5, xc - sgn * 0.01)), y0, y1, z0, z1 + LUG["out"])
            tip = box(*sorted((xc - sgn * (LUG["out"] - 0.01), xc - sgn * LUG["out"])), y0, y1, z0, z1)
            m += Manifold.hull(root + tip)
    return m


def _ridge(xw, sgn, zpk, steep_toward) -> Manifold:
    """Ridge along y on a wall at x = xw, rising toward sgn. Its 45 deg face is the one that
    holds, on the side `steep_toward` (+1 or -1 along z); the other face is the 30 deg lead-in."""
    h = DETENT["h"]
    lead = h / math.tan(math.radians(30.0))
    st = 1.03 * h                             # a little steeper than 45 deg, so it prints either way up
    za, zb = (zpk - st, zpk + lead) if steep_toward < 0 else (zpk - lead, zpk + st)
    y0, y1 = DETENT["y"]
    if steep_toward < 0:                      # 0.3 mm into the wall, along the same slopes
        za, zb = za - 0.3 * st / h, zb + 0.3 * lead / h
    else:
        za, zb = za - 0.3 * lead / h, zb + 0.3 * st / h
    pts = [(xw - sgn * 0.3, y, z) for y in (y0, y1) for z in (za, zb)] + [(xw + sgn * h, y, zpk) for y in (y0, y1)]
    return Manifold.hull_points(pts)


def detent_chassis() -> Manifold:
    return _ridge(CH_X[0], -1, DETENT["z"] + DETENT["h"], -1) + _ridge(CH_X[1], 1, DETENT["z"] + DETENT["h"], -1)


def detent_cover() -> Manifold:
    """The cover's ridges end up in front of the chassis ridges: to slide back, they have to
    climb the 45 deg faces, which spreads the two side walls of the cover by 1 mm each."""
    zpk = DETENT["z"] + G0 - 0.3 - DETENT["h"]
    return _ridge(CH_X[0] - G0, 1, zpk, 1) + _ridge(CH_X[1] + G0, -1, zpk, 1)
STOP_OVER = 3.0                      # the stops meet this far past each end of the travel [deg]
STOP_BLK = dict(r=(20.0, 34.0), w=24.0)   # d14: blocks the straight edges of the pitch sectors run into (no stop screws)


def stop_faces(i):
    """Plane angles of the two stop faces of joint i: where the straight edges of its sector
    are STOP_OVER past each end of the travel. The sector never comes between hi and lo + 360."""
    lo, hi = PHI[i]
    a0, a1 = arc_limits(i)
    return a1 + hi + STOP_OVER, a0 + lo - STOP_OVER + 360.0


def stop_blocks(i, z0, z1) -> Manifold:
    """d14: blocks on the plate that the straight edges of sector i run into, STOP_OVER past
    each end of the travel. The edge is 5 mm of plate along 14 mm, loaded in its own plane, and
    it replaces the M4 screw and nut of d1 to d13. Where the two blocks would nearly meet
    they are one block."""
    e1, e0 = stop_faces(i)
    r0, r1 = STOP_BLK["r"]
    w = STOP_BLK["w"]
    jx, jy = JOINTS[i]
    if e0 - e1 < 2 * w + 10.0:
        m = pie(r1, e1, e0, z0, z1, r_in=r0)
    else:
        m = pie(r1, e1, e1 + w, z0, z1, r_in=r0) + pie(r1, e0 - w, e0, z0, z1, r_in=r0)
    return m.translate([jx, jy, 0])


def chassis_front() -> Manifold:
    """Front plate (the face the arms are on), the bearing bosses and the front half of the
    perimeter wall. Printed on its outer face."""
    s = chassis_outline(0, CH_SPLIT, bottom=1.2)
    s -= chassis_outline(FRONT_T, CH_SPLIT + 1, grow=-WALL)
    s += _cover_shape(G0 - SKIN, 0, FRONT_T, r=COVER_R - COVER_T - SKIN, bottom=1.2)   # flange that fills the cover opening (d6)
    for jx, jy in JOINTS:
        s += cyl(15.0, FRONT_T - 0.1, 9.2, jx, jy)
    s += stop_blocks(0, FRONT_T - 0.1, S1 + SEC_T - 0.5) + (chassis_feet(0, CH_SPLIT) ^ chassis_outline(0, CH_SPLIT))
    for x, y in CH_SCREWS:
        s += cyl(5.0, FRONT_T - 0.1, CH_SPLIT, x, y) ^ chassis_outline(0, CH_SPLIT)
    s += chassis_outline(CH_SPLIT - 0.1, CH_SPLIT + LAP["h"], grow=-(WALL - LAP["t"])) - \
        chassis_outline(CH_SPLIT - 1, CH_SPLIT + LAP["h"] + 1, grow=-WALL)                # d14: lap into the rear half
    s += cover_lug(0) + detent_chassis()
    cut = Manifold()
    for jx, jy in JOINTS:
        cut += bearing_pocket(-1, ARM_BRG[0] + P.BRG_W, jx, jy) + cyl(SEAT_R, ARM_BRG[0] + P.BRG_W - 0.1, 9.3, jx, jy)   # d13: in from the front
    for x, y in CH_SCREWS:
        cut += cyl(1.25, 10, CH_SPLIT + 1, x, y)                     # M3, tapped
    for k, (x, y) in enumerate(CH_SCREWS[:4]):
        cut += cyl(1.6, CH_SPLIT - 3, CH_SPLIT + 1, x + (4 if x < XJ else -4), y)   # dowel holes
    post, post_cut, post_add = enc_seat(enc_tip(1) - FRONT_T + 0.1)   # d12: post under the upper board; d14: the board snaps in
    s += enc_place(post, 1)
    pk_cut, pk_add = enc_pocket()                                     # d12: the lower board lies in the plate
    cut += enc_place(post_cut, 1) + enc_place(pk_cut, 0)
    s -= cut + chassis_feet_cut(0, CH_SPLIT)
    s += enc_place(post_add, 1) + enc_place(pk_add, 0)
    # recessed logo ring around the lower joint: two grooves 0.4 mm deep
    for r in (40.0, 44.0):
        s -= cyl(r + 0.6, -1, 0.4, XJ, ZL) - cyl(r, -2, 1, XJ, ZL)
    return s


def chassis_rear() -> Manifold:
    """Rear plate with the rear bearings, the upper motor seat and the rear half of the
    perimeter wall. The lower motor sits further forward in motor_cup(), screwed to this plate.
    Printed on its back."""
    s = chassis_outline(CH_SPLIT, REAR[1], top=1.2)
    s -= chassis_outline(CH_SPLIT - 1, REAR[0], grow=-WALL)
    for jx, jy in JOINTS:
        s += cyl(15.0, 38.8, REAR[0] + 0.1, jx, jy)
    s += stop_blocks(1, S2 + 0.5, REAR[0] + 0.1) + (chassis_feet(CH_SPLIT, REAR[1]) ^ chassis_outline(CH_SPLIT, REAR[1]))
    for x, y in CH_SCREWS:
        s += cyl(5.0, CH_SPLIT, REAR[0] + 0.1, x, y) ^ chassis_outline(CH_SPLIT, REAR[1])
    for k, (x, y) in enumerate(CH_SCREWS[:4]):                         # dowels into the front half
        s += cyl(1.5, CH_SPLIT - 2.6, CH_SPLIT + 0.1, x + (4 if x < XJ else -4), y)
    s += cover_lug(1)
    cut = chassis_outline(CH_SPLIT - 1, CH_SPLIT + LAP["h"] + 0.2, grow=-(WALL - LAP["t"] - LAP["gap"])) - \
        chassis_outline(CH_SPLIT - 2, CH_SPLIT + LAP["h"] + 1, grow=-WALL - 0.6)          # d14: rebate for the lap of the front half
    for jx, jy in JOINTS:
        cut += bearing_pocket(ARM_BRG[1], REAR[1] + 1, jx, jy) + cyl(SEAT_R, 38.5, ARM_BRG[1] + 0.1, jx, jy)   # d13: in from the back
    mx, my = MOTORS[0]
    cut += cyl(P.M775_D / 2 + 0.6, F_LOW, REAR[1] + 1, mx, my)         # lower motor body
    mx, my = MOTORS[1]
    cut += cyl(25.7, REAR[0] - 1, REAR[1] + 1, mx, my)                  # upper motor cup
    for a in UP_LUGS:
        x, y = polar(UP_LUG_R, a)
        cut += cyl(1.25, REAR[0] - 1, REAR[1] - 1, mx + x, my + y)      # M3 from the front, tapped
    mx, my = MOTORS[0]
    for a in CUP_LUGS:                                                  # M3 into the motor cup lugs
        x, y = polar(CUP_LUG_R, a)
        cut += cyl(1.7, REAR[0] - 1, REAR[1] + 1, mx + x, my + y) + cyl(3.0, REAR[1] - 2.5, REAR[1] + 1, mx + x, my + y)
    for x, y in CH_SCREWS:
        cut += cyl(1.7, CH_SPLIT - 1, REAR[1] + 1, x, y) + cyl(3.0, REAR[1] - 3, REAR[1] + 1, x, y)
    cut += box(CH_X[0] + 10, CH_X[0] + 30, CH_Y[0] - 1, CH_Y[0] + WALL + 1, 30, REAR[0])   # wire exit
    for i in range(2):
        for x, y in BAL_MOUNTS[i]:
            cut += cyl(1.25, REAR[1] - 5, REAR[1] + 1, x, y)                 # M3 for the balance rails, tapped
    return s - cut - chassis_feet_cut(CH_SPLIT, REAR[1])


CUP_LUGS = (0.0, 120.0, 240.0)
CUP_LUG_R = 28.0


def motor_cup() -> Manifold:
    """Holds the lower motor 14 mm in front of the rear plate, so its drum lines up with the
    lower sector. Three lugs with 45 deg undersides, screwed from behind the rear plate.
    Plane frame; printed on its front face (the motor face ring)."""
    mx, my = MOTORS[0]
    z0, z1 = F_LOW - 4, REAR[0]
    s = cyl(25.5, z0, z1)
    for a in CUP_LUGS:
        lug = Manifold.hull(box(23.0, 25.5, -6, 6, z1 - 6.5, z1 - 6.4) + box(23.0, CUP_LUG_R + 4.5, -6, 6, z1 - 0.5, z1))
        s += lug.rotate([0, 0, a])
    s ^= chassis_outline(z0 - 1, z1 + 1, grow=-WALL - 0.4).translate([-mx, -my, 0])
    cut = cyl(P.M775_D / 2 + 0.6, F_LOW, z1 + 1) + cyl(P.M775_BOSS_D / 2 + 0.5, z0 - 1, F_LOW + 0.1)
    for sy in (-1, 1):
        cut += cyl(2.2, z0 - 1, F_LOW + 0.1, 0, sy * P.M775_HOLE_SPACING / 2)      # M4 to the motor
    for k in range(4):                                                         # vents
        cut += pie(27, 20 + 90 * k, 60 + 90 * k, F_LOW + 4, z1 - 8, r_in=20)
    for a in CUP_LUGS:
        x, y = polar(CUP_LUG_R, a)
        cut += cyl(1.25, z1 - 9, z1 + 1, x, y)                                  # M3, tapped
    return (s - cut).translate([mx, my, 0])


UP_LUGS = (0.0, 120.0, 240.0)
UP_LUG_R = 29.0


def upper_cup() -> Manifold:
    """Seat of the upper motor: face ring 5 mm thick, a tube through the rear plate and three
    lugs that sit on the front of the plate (M3 from the front). Printed face ring down."""
    mx, my = MOTORS[1]
    z0, z1 = F_UP - 5, REAR[1]
    s = cyl(25.5, z0, z1)
    for a in UP_LUGS:
        s += Manifold.hull(cyl(5.0, z0, REAR[0], *polar(UP_LUG_R, a)) + box(20, 25, -5, 5, z0, REAR[0]).rotate([0, 0, a]))
    s ^= chassis_outline(z0 - 1, z1 + 1, grow=-WALL - 0.4).translate([-mx, -my, 0])
    cut = cyl(P.M775_D / 2 + 0.6, F_UP, z1 + 1) + cyl(P.M775_BOSS_D / 2 + 0.5, z0 - 1, F_UP + 0.1)
    for sy in (-1, 1):
        cut += cyl(2.2, z0 - 1, F_UP + 0.1, 0, sy * P.M775_HOLE_SPACING / 2)      # M4 to the motor
    for a in UP_LUGS:
        x, y = polar(UP_LUG_R, a)
        cut += cyl(1.7, z0 - 1, REAR[0] + 1, x, y)
    return (s - cut).translate([mx, my, 0])


# ================================================================ sectors (link frame, z = depth)
def sector(i) -> Manifold:
    """Capstan sector of joint i in its link frame (joint axis at the origin, link along +x).
    i = 0 lower joint (plate at S1, rim and posts to the rear), i = 1 upper joint (plate at S2)."""
    a0, a1 = arc_limits(i)
    mid = (a0 + a1) / 2
    z0 = S1 if i == 0 else S2
    z1 = z0 + SEC_T
    s = pie(SEC_R, a0, a1, z0, z1)
    s += pie(SEC_R, a0, a1, z0, z0 + RIM_H, r_in=SEC_R - 6)
    s += pie(SEC_R + RIM_LIP, a0, a1, z0, z0 + RIM_LIP_T, r_in=SEC_R - 1)
    zl = z0 + RIM_H - RIM_LIP_T
    for k in (1, 2, 3):
        s += pie(SEC_R + RIM_LIP * k / 3, a0, a1, zl + (k - 1) * 0.2, z0 + RIM_H, r_in=SEC_R - 1)
    r_rib = 12.0 if i == 0 else 32.0                 # upper: ribs stay outside the stop blocks
    for ang in (mid - 40, mid, mid + 40):
        s += box(r_rib, SEC_R - 5, -1.6, 1.6, z1, z1 + 4).rotate([0, 0, ang])
    anchors = anchor_points(i)
    post_top = z1 + (6.0 if i == 0 else 7.5)       # upper: stays clear of the motor seat
    for (ax, ay), a in zip(anchors, (a0, a1)):
        s += Manifold.hull(cyl(5, z0, z1, ax, ay) + cyl(5, z0, z1, *polar(SEC_R - 26, a)))
        s += ccyl(5, z1, post_top, top=0.8, x=ax, y=ay)
    hub = (S1, 26.0 - 0.6) if i == 0 else (S2, 38.3)       # both printed on the plate's front face
    s += ccyl(11.0, *hub, top=0.8, bottom=0.8)
    cut = d_bore(hub[0] - 1, hub[1] + 1)
    cut += P.nut_slot(7.5, 0, (hub[0] + hub[1]) / 2, hub[1] + 30)        # M3 set screw; d13: on the flat (it was 90 deg off)
    for ax, ay in anchors:
        cut += cyl(1.25, z0 - 1, post_top + 1, ax, ay)
    for k in (-1, 1):
        hx, hy = polar(0.6 * SEC_R, mid + k * 22)
        cut += cyl(10, z0 - 1, z1 + 1, hx, hy)
    return s - cut


def anchor_points(i):
    a0, a1 = arc_limits(i)
    return [polar(SEC_R - 14, a0 - 10), polar(SEC_R - 14, a1 + 10)]


def drum(face: float, track) -> Manifold:
    """Drum on the 5 mm motor shaft, in the motor frame with the face at plane depth `face`
    and the shaft pointing to the front (-z). `track` = (z0, z1) of the cable on the sector."""
    s0, s1 = face - track[1], face - track[0]            # distance from the face
    c0 = P.M775_BOSS_H + 0.8
    zone0, zone1 = s0 + 0.2, s1 - 0.2
    neck_top = s1 + 1.4
    cone_h = P.DRUM_FLANGE_R - 0.4 - P.DRUM_NECK_R
    m = cyl(P.DRUM_FLANGE_R, c0, zone0 - 1.4)
    m += cyl(P.DRUM_NECK_R, zone0 - 1.5, neck_top)
    lead = DRUM_R - P.DRUM_NECK_R
    m += Manifold.cylinder(lead, P.DRUM_NECK_R, DRUM_R, P.SEG).translate([0, 0, zone0 - lead / 2])
    m += cyl(DRUM_R, zone0 + lead / 2, zone1)
    m += Manifold.cylinder(cone_h, P.DRUM_NECK_R, P.DRUM_NECK_R + cone_h, P.SEG).translate([0, 0, neck_top])
    m += cyl(P.DRUM_NECK_R + cone_h, neck_top + cone_h, neck_top + cone_h + 0.6)
    cut = cyl(P.M775_SHAFT_D / 2 + 0.05, c0 - 1, neck_top + cone_h + 2)
    for ang in (0, 90):
        cut += hcyl(1.25, 10, "x", (6.0, 0, c0 + 1.6)).rotate([0, 0, ang])
    end = s1 + DRUM_TIP
    cut += cyl(MAG_D / 2 + 0.05, end - MAG_REC - MAG_H, end + 1)        # d12: encoder magnet, glued in
    m -= cut
    return m.mirror([0, 0, 1]).translate([0, 0, face])     # shaft toward -z


# ================================================================ motor encoders (d12)
# One MT6701 per motor, read through the end of the drum. A 6 x 2.5 mm diametric magnet is
# glued in a pocket in the drum tip, 1.8 mm past the end of the motor shaft, and the board
# sits on the fixed part that faces the tip: a pocket in the front plate (lower motor), a post
# on the front plate (upper motor), a pad under the base lid (yaw motor). The joint shafts
# were the other candidate: the balance line passes 2.3 mm from the rear tip of the lower
# shaft, the front tips are inside the arms, and the foot of the yaw shaft is in the steel plate.
MAG_D, MAG_H, MAG_REC = 6.0, 2.5, 0.1        # magnet, and how far its face is below the drum tip
DRUM_TIP = 1.4 + (P.DRUM_FLANGE_R - 0.4 - P.DRUM_NECK_R) + 0.6      # end of the cable track to the drum tip
ENC_AIR = 1.4                                # drum tip to the chip face
ENC_CHIP, ENC_PCB, ENC_SIDE, ENC_HOLE = 1.0, 1.6, 16.0, 6.5       # same board as in enc_cap
ENC_BACK = ENC_AIR + ENC_CHIP + ENC_PCB      # drum tip to the back of the board
NEST = dict(L=26.0, t=0.8, lip=0.45, fix=0.8, gap=0.9, relief=1.4, rise=ENC_PCB + 0.15 + 1.0)   # d14: snap nest of a board
ENC_NAMES = ("lower", "upper", "yaw")


def drum_magnet(face: float, track) -> Manifold:
    """The magnet in the tip of drum(face, track), same frame."""
    end = face - track[0] + DRUM_TIP
    return cyl(MAG_D / 2, end - MAG_REC - MAG_H, end - MAG_REC).mirror([0, 0, 1]).translate([0, 0, face])


def yaw_drum_track():
    zc = YS_Z0 + SEC_T - RIM_H / 2
    return (zc - 4.0, zc + 4.0)


def enc_tip(k) -> float:
    """Where the drum tip is: plane depth for the arm motors (k = 0, 1), height for yaw (k = 2)."""
    return track(k)[0] - DRUM_TIP if k < 2 else yaw_drum_track()[1] + DRUM_TIP


def enc_place(m: Manifold, k) -> Manifold:
    """From the local frame (origin on the axis at the drum tip, +z away from the drum) to the
    plane frame for the arm motors, where the board is in front of the drum, or to the base
    frame for yaw, where it is above."""
    if k < 2:
        return m.mirror([0, 0, 1]).translate([*MOTORS[k], enc_tip(k)])
    return m.rotate([0, 0, 90]).translate([*YAW_MOTOR, enc_tip(k)])


def menc_board() -> Manifold:
    """MT6701 board, chip toward the magnet (local frame)."""
    h, b0 = ENC_SIDE / 2, ENC_AIR + ENC_CHIP
    s = box(-h, h, -h, h, b0, ENC_BACK) + box(-1.5, 1.5, -1.5, 1.5, ENC_AIR, b0)
    for sy in (-1, 1):
        s -= cyl(1.1, b0 - 1, ENC_BACK + 1, 0, sy * ENC_HOLE)
    return s


def board_nest(L=None, clip=None) -> tuple:
    """d14: how an MT6701 board is held without screws. Nest frame: the back of the board lies
    on z = 0, the chip looks toward -z, the part that carries it is on the +z side (the bed
    side in print). Returns (cut, add): `cut` opens the room for the board in a solid part,
    `add` goes back in afterwards.
      +y  a fixed lip the board is tucked under first
      -y  a beam along the board edge, fixed at both ends, free underneath and behind: the
          board pushes it back as it comes down and the lip on the beam snaps over it
      +-x short walls at the two corners beside the fixed lip
    The beam lies along the print layers and is printed as a bridge over the relief below it.
    Its face is on the nominal board edge, so it holds the board against the fixed wall.
    `clip` (a solid) limits everything to the inside of a cup."""
    n = NEST
    L = n["L"] if L is None else L
    h = ENC_SIDE / 2
    top, face = -n["rise"], -(ENC_PCB + 0.15)
    yb, yw = -h, h + 0.1
    room = box(-L / 2, L / 2, yb - n["t"] - n["gap"], yw, top - 6.0, 0.0)
    relief = box(-L / 2 + 0.6, L / 2 - 0.6, yb - n["t"] - n["gap"], yb + 0.3, -0.01, n["relief"])
    beam = box(-L / 2 - 0.05, L / 2 + 0.05, yb - n["t"], yb, top, 0.0)
    lip = Manifold.hull(box(-4.0, 4.0, yb - 0.05, yb + n["lip"], face - 0.4, face) +
                        box(-4.0, 4.0, yb - 0.05, yb + 0.01, top, top + 0.01))          # lead-in above, flat face on the board
    fixed = box(-5.0, 5.0, yw - n["fix"], yw + 0.05, top, face)
    walls = Manifold()
    for sx in (-1, 1):
        walls += box(*sorted((sx * (h + 0.1), sx * (L / 2 + 0.05))), 4.0, yw + 0.05, face + 0.15, 0.05)
    add = beam + lip + fixed + walls
    if clip is not None:
        room, relief, add = room ^ clip, relief ^ clip, add ^ clip
    return room + relief, add


def enc_pocket() -> tuple:
    """(cut, add) in the inner face of the front plate for the lower board, with a slot for
    the wires on the side away from the sector (local frame)."""
    cut, add = board_nest()
    h = ENC_SIDE / 2
    cut += box(-NEST["L"] / 2 - 5.0, -h + 1.0, -3.5, 3.5, -NEST["rise"] - 6.0, -1.0)
    up = lambda m: m.translate([0, 0, ENC_BACK])                                    # noqa: E731
    return up(cut), up(add)


def enc_seat(z_far) -> tuple:
    """Block that carries a board, from the top of its lips to z_far, with its cut and the
    parts that go back in (local frame)."""
    n = NEST
    h = ENC_SIDE / 2
    x1 = n["L"] / 2 + 2.0
    y0, y1 = -h - n["t"] - n["gap"] - 1.2, h + 0.1 + 1.8
    s = bbox(-x1, x1, y0, y1, ENC_BACK - n["rise"], z_far, r=3.0, top=0.0, bottom=0.6)
    cut, add = board_nest()
    cut += box(-x1 - 1.0, -h + 1.0, -3.5, 3.5, -n["rise"] - 6.0, 0.0)               # the soldered wires leave here
    up = lambda m: m.translate([0, 0, ENC_BACK])                                    # noqa: E731
    return s, up(cut), up(add)


def enc_items(k) -> list:
    """Board of encoder k in the plane frame (k = 0, 1) or the base frame (k = 2). d14: no screws."""
    return [(f"encoder_m{k}", "pcb", enc_place(menc_board(), k))]


def enc_magnet(k) -> Manifold:
    if k < 2:
        f = F_LOW if k == 0 else F_UP
        return drum_magnet(f, track(k)).translate([*MOTORS[k], 0])
    tr = yaw_drum_track()
    return drum_magnet(-F_YAW, (-tr[1], -tr[0])).mirror([0, 0, 1]).translate([*YAW_MOTOR, 0])


def track(i):
    z0 = S1 if i == 0 else S2
    return (z0 + RIM_LIP_T, z0 + RIM_H - RIM_LIP_T)


def motor(face: float, toward=+1) -> Manifold:
    """RS-775 body behind the face (+z when toward=+1), shaft to the other side."""
    m = cyl(P.M775_D / 2, 0, P.M775_L) + box(-3, 3, -9, 9, P.M775_L, P.M775_L + 5)
    m += cyl(P.M775_BOSS_D / 2, -P.M775_BOSS_H, 0) + cyl(P.M775_SHAFT_D / 2, -P.M775_SHAFT_L, 0)
    if toward < 0:
        m = m.mirror([0, 0, 1])
    return m.translate([0, 0, face])


def cable_on_sector(i, phi) -> Manifold:
    """Cable along the rim from both arc ends to the drum and on to the anchor posts, plane
    frame for joint angle phi (drawn thicker than real)."""
    a0, a1 = arc_limits(i)
    zc = sum(track(i)) / 2
    contact = 180.0 - phi
    r = SEC_R + CABLE_D / 2
    m = Manifold()
    for lo, hi in ((a0, contact - 2), (contact + 2, a1)):
        if hi > lo:
            m += pie(r + 0.6, lo, hi, zc - 0.6, zc + 0.6, r_in=r - 0.6)
    z0 = S1 if i == 0 else S2
    zw = z0 + SEC_T + 2.0
    for a_end, (px, py) in zip((a0, a1), anchor_points(i)):
        ex, ey = polar(r, a_end)
        ang = math.atan2(ey - py, ex - px)
        tx, ty = px + 5.6 * math.cos(ang), py + 5.6 * math.sin(ang)
        m += Manifold.hull(Manifold.sphere(0.6, 12).translate([ex, ey, zc]) +
                           Manifold.sphere(0.6, 12).translate([tx, ty, zw]))
        for k in range(3):
            z = zw + k * 1.3
            m += cyl(6.2, z - 0.6, z + 0.6, px, py) - cyl(5.0, z - 1, z + 1, px, py)
    jx, jy = JOINTS[i]
    return m.rotate([0, 0, phi]).translate([jx, jy, 0])


def cable_on_drum(i) -> Manifold:
    zc = sum(track(i)) / 2
    m = Manifold()
    for k in range(4):
        z = zc - 1.8 + k * 1.2
        m += cyl(DRUM_R + 0.6, z - 0.4, z + 0.4) - cyl(DRUM_R - 0.1, z - 1, z + 1)
    mx, my = MOTORS[i]
    return m.translate([mx, my, 0])


# ================================================================ arms (plane frame)


def _bar(p0, r0, p1, r1, z0, z1, bevel=1.5) -> Manifold:
    a = ccyl(r0, z0, z1, top=bevel, bottom=bevel, x=p0[0], y=p0[1])
    b = ccyl(r1, z0, z1, top=bevel, bottom=bevel, x=p1[0], y=p1[1])
    return Manifold.hull(a + b)


def _bearings_cut(z0, z1, x, y) -> Manifold:
    return bearing_pocket(z0 - 1, z0 + P.BRG_W, x, y) + bearing_pocket(z1 - P.BRG_W, z1 + 1, x, y) + cyl(SEAT_R, z0 - 1, z1 + 1, x, y)


def proximal(i, phi) -> Manifold:
    """Proximal link of joint i at plane angle phi: D-bore hub on the shaft, two 608 at the elbow."""
    jx, jy = JOINTS[i]
    z0, z1 = LAY_A
    ex, ey = jx + L1 * math.cos(math.radians(phi)), jy + L1 * math.sin(math.radians(phi))
    s = _bar((jx, jy), HUB_R, (ex, ey), ELB_R, z0, z1)
    s += ccyl(5.5, z1 - 0.1, ARM_BRG[0], x=jx, y=jy)                   # shoulder, d13: it reaches the inner race of the front bearing
    cut = (d_bore(z0 - 1, ARM_BRG[0] + 0.1) + prox_clamp_cut(z0, z1)).rotate([0, 0, phi]).translate([jx, jy, 0])
    cut += _bearings_cut(z0, z1, ex, ey)          # D flat along the link; d13: the hub is a clamp, the old set screw could not be reached
    return s - cut


def distal_low(B, P_, psi) -> Manifold:
    """Lower distal link (layer B): M8 clamped at the lower elbow. At the handle a disc on its
    back face carries the A-axis end stops of the gimbal; the handle bolt clamps this link and
    runs on inward as the gimbal A axis (d7: the gimbal is behind the arm plane)."""
    z0, z1 = LAY_B
    s = _bar(B, PIN_R, P_, END_R, z0, z1)
    s += ccyl(DISC_R, z0, A_FACE, top=1.5, bottom=1.5, x=P_[0], y=P_[1])          # gimbal disc, full height so it prints flat
    for blk in a_stop_blocks():
        s += blk.rotate([0, 0, psi - PSI_REF]).translate([P_[0], P_[1], 0])
    cut = cyl(4.2, z0 - 1, z1 + 1, *B) + cyl(P.M8_HEAD_D / 2 + 0.5, z0 - 1, z0 + P.M8_HEAD_H, *B)
    cut += cyl(4.2, z0 - 1, A_FACE + 10, *P_)
    return s - cut


def distal_up(B, P_, psi) -> Manifold:
    """Upper distal link (layer C): M8 clamped at the upper elbow, two 608 at the handle. At
    the upper elbow a separate spacer (elbow_spacer) fills layer B, so this part prints flat."""
    z0, z1 = LAY_C
    s = _bar(B, PIN_R, P_, END_R, z0, z1)
    cut = cyl(4.2, z0 - 30, LAY_B[1] + 1, *B) + cyl(P.M8_HEAD_D / 2 + 0.5, z0 - 30, z0 + P.M8_HEAD_H, *B)
    cut += _bearings_cut(z0, z1, *P_)
    return s - cut


# ================================================================ gimbal at the handle (d2)
# Three passive axes that meet at the gimbal centre C, each read by an MT6701 under a cap:
#   A  along the handle joint axis (plane z): the handle bolt itself, the A yoke turns on it
#   B  along plane y at A = 0: pin fixed in the inner yoke, turning in two 608 in the A yoke plate
#   C  along plane x at A = B = 0: the stylus roll, pin fixed in the stylus
# Every joint is the same stack along its own axis w (outward from the part that holds the pin):
#   hub with two 608 [h, h+16] | nyloc nut | bolt tip + magnet holder | MT6701 board | cap
# For A the pin is held by the part inside (distal_low) and the hub turns; for B and C the pin
# is held by the part inside (inner yoke, stylus) and the hub stays with the part outside.
# G frame: origin at C, axes parallel to the plane frame.
# d7: the A stack runs inward (w = plane depth), behind the arms and beside the tower, so C
# lies close to the plane through the yaw axis.
A_FACE = LAY_B[1] + 4.0             # back face of the distal_low disc (plane depth)
DISC_R = 26.0
HUB_L, HUB_RG = 16.0, 16.0          # joint hub length and radius
NUT_GAP, NUT_H, TIP_OVER = 0.0, 6.5, 3.7     # d13: the nut sits on the inner race (it stood 0.5 mm off); the bolt tip stays where it was
CAP_L = 19.2                        # cap from the hub face to its outer face
GA_H0 = A_FACE + 1.0                # A hub, w = plane depth
GB_H0, GC_H0 = 48.5, 32.0           # B hub (in the A yoke plate) along G y, C hub along G -x
D_CAP = 88.0                        # gimbal centre to the outer face of cap A: the stylus end swings past it up to B = 74 deg
GC_DEPTH = GA_H0 + HUB_L + CAP_L + D_CAP         # plane z of C
assert abs(Y0 - GC_DEPTH) < 1e-6, "d8: the gimbal centre is on the plane through the yaw axis"
A_HEAD = LAY_C[0] - 0.8             # under the head of the handle bolt, in front of distal_up
PLATE_Y = (GB_H0, GB_H0 + 16.0)     # A yoke plate above the inner yoke: it is the B hub
PLATE_Z = -22.0                     # its reach along G z beyond C (the other end runs to the A hub)
PLATE_HW = 18.0
B_STOP = dict(r=(19.0, 26.0), y=38.0, w=6.0, at=42.0)      # blocks under the plate, see b_stop_blocks
BOSS_Y = (23.0, GB_H0 - 1.0)        # inner yoke boss on the B axis that holds the B bolt head
CAP_R = 15.0
STY_R, STY_X = 14.0, (-31.0, 80.0)  # stylus radius and extent along G x
# A is read against distal_low, and distal_low itself turns by PSI_SPAN over the workspace, so
# A needs about +-110 deg for the stylus to tilt +-60 deg from level everywhere.
GIMBAL = dict(A=(-110.0, 110.0), B=(-70.0, 70.0), C=None)   # encoder ranges [deg]; C turns freely
A_STOP = dict(r=(19.0, 25.5), w=6.0, at=266.0)              # stop blocks on the disc, see a_stop_blocks
BOLTS = dict(A=65.0, B=45.0, C=35.0)                         # bolt lengths under the head


def hub(h0) -> Manifold:
    """Joint hub, local frame: axis z, two 608 from both ends (hub_cut also has what the cap needs)."""
    s = ccyl(HUB_RG, h0, h0 + HUB_L, top=1.0, bottom=1.0)
    return s


CAP_IN = 13.3                       # d14: inside radius of the cap (12.2 before), so the latch beam is 20 mm long
CAP_SCREW_R = 18.5                  # d14: the one M3 of a cap, on the side where the hub has a web or a plate behind it
HOOK = dict(hw=4.0, r=(16.25, 18.0), tip=15.15, z=(2.2, 3.9), reach=4.4)   # the hook of a cap on the other side


def hub_cut(h0, flip=False) -> Manifold:
    """Bearings, and what the cap needs (d14): a tapped M3 hole at +y and a notch for the hook
    of the cap at -y, 2 mm under the face. `flip` turns both half a turn (hub A, whose web is
    at -y)."""
    c = bearing_pocket(h0 - 1, h0 + P.BRG_W) + bearing_pocket(h0 + HUB_L - P.BRG_W, h0 + HUB_L + 1)
    c += cyl(SEAT_R, h0 - 1, h0 + HUB_L + 1)                # d13: the land is a 1 mm ring under the outer rings
    z0 = h0 + HUB_L
    hw = HOOK["hw"] + 0.4
    k = cyl(1.25, z0 - 8.0, z0 + 1, 0.0, CAP_SCREW_R)                                 # M3, tapped
    k += box(-hw - 0.2, hw + 0.2, -24.0, -HUB_RG, z0 - HOOK["reach"] - 0.6, z0 + 1)   # clears the plate of hub B for the hook
    k += Manifold.hull(box(-hw, hw, -HUB_RG - 0.5, -(HOOK["tip"] - 0.15), z0 - HOOK["z"][0] - 1.0, z0 - HOOK["z"][0] + 0.3) +
                       box(-hw, hw, -HUB_RG - 0.5, -HUB_RG + 0.2, z0 - HOOK["z"][1] - 0.4, z0 - HOOK["z"][1] - 0.3))
    return c + (k.rotate([0, 0, 180]) if flip else k)


def enc_cap(h0) -> Manifold:
    """Cup over the nut, the magnet and the MT6701 board. d14: no M2. The board snaps into a
    nest under the top (board_nest). The cap hooks under a notch on one side of the hub and one
    M3 on the other side holds it down. The wires leave through a notch in the rim at -x.
    Printed top down: the nest, the ear and the hook all rise from it without support."""
    z0, z1 = h0 + HUB_L, h0 + HUB_L + CAP_L
    zc = z1 - 2.4                                         # the back of the board
    inside = cyl(CAP_IN, z0 - 1, zc)
    s = ccyl(CAP_R, z0, z1, top=1.5) - inside
    up = lambda m: m.translate([0, 0, zc])                                            # noqa: E731
    clip = cyl(CAP_IN + 0.1, -40.0, 40.0)
    cut, add = board_nest(L=2 * CAP_IN + 1.0, clip=clip)
    h = ENC_SIDE / 2
    fill = (box(-5.0, 5.0, h + 0.05, CAP_IN + 0.1, -NEST["rise"], 0.0) ^ clip)        # behind the fixed lip, out to the wall
    for sx in (-1, 1):
        fill += box(*sorted((sx * (h + 0.1), sx * (CAP_IN + 0.1))), 4.0, h + 0.1, -ENC_PCB, 0.0) ^ clip
    s = s - up(cut ^ box(-40, 40, -40, 40, -0.02, 10.0)) + up(add + fill)
    r = CAP_SCREW_R                                        # ear for the M3, with a 45 deg gusset down the side of the cup
    ear = Manifold.hull(cyl(4.6, z0, z0 + 3.0, 0.0, r) + box(-4.6, 4.6, CAP_R - 1.0, CAP_R, z0, z0 + 3.0))
    ear += Manifold.hull(cyl(4.6, z0 + 2.9, z0 + 3.0, 0.0, r) + box(-4.6, 4.6, CAP_R - 1.0, CAP_R, z0 + 2.9, z0 + 3.0 + r + 4.6 - CAP_R))
    hk = HOOK
    hook = box(-hk["hw"], hk["hw"], -hk["r"][1], -hk["r"][0], z0 - hk["reach"], z0 + 2.5)
    hook += Manifold.hull(box(-hk["hw"], hk["hw"], -hk["r"][1], -CAP_R + 1.0, z0, z0 + 2.5) +
                          box(-hk["hw"], hk["hw"], -CAP_R, -CAP_R + 1.0, z0 + 2.4, z0 + 2.5 + hk["r"][1] - CAP_R))
    hook += Manifold.hull(box(-hk["hw"], hk["hw"], -hk["r"][0] - 0.05, -hk["tip"], z0 - hk["z"][0] - 0.5, z0 - hk["z"][0]) +
                          box(-hk["hw"], hk["hw"], -hk["r"][0] - 0.05, -hk["r"][0], z0 - hk["z"][1], z0 - hk["z"][1] + 0.1))
    s += (ear + hook) - inside
    s -= cyl(1.7, z0 - 1, z0 + 4.0, 0.0, r) + cyl(3.1, z0 + 3.0, z1 + 1, 0.0, r)      # M3 x 10 and the way in for its head
    s -= box(-CAP_R - 2.0, -CAP_IN + 1.0, -3.5, 3.5, z0 - 1, z0 + 3.0)                 # wire exit
    return s


def cap_screw(h0) -> Manifold:
    """M3 x 10 socket head through the ear of the cap into the hub (local frame)."""
    z0 = h0 + HUB_L
    return cyl(2.75, z0 + 3.0, z0 + 6.0, 0.0, CAP_SCREW_R) + cyl(1.5, z0, z0 + 3.0, 0.0, CAP_SCREW_R) + \
        cyl(1.2, z0 - 7.0, z0, 0.0, CAP_SCREW_R)                                      # drawn at the thread core inside the hub


def enc_board(h0) -> Manifold:
    z1 = h0 + HUB_L + CAP_L - 2.4
    return box(-8, 8, -8, 8, z1 - 1.6, z1) + box(-1.5, 1.5, -1.5, 1.5, z1 - 2.6, z1 - 1.6)


def tip(h0):
    return h0 + HUB_L + NUT_GAP + NUT_H + TIP_OVER


def magnet_holder(h0) -> Manifold:
    """Pressed on the bolt tip; a 6 x 2.5 mm diametric magnet in its end."""
    t = tip(h0)
    s = ccyl(5.5, t - 2.9, t + 3.0, top=0.6)
    s -= cyl(4.0, t - 4, t)                       # press fit on the thread, tune on the printer
    s -= cyl(3.1, t + 0.5, t + 4)
    return s


def magnet(h0) -> Manifold:
    t = tip(h0)
    return cyl(3.0, t + 0.5, t + 3.0)


def stack_fixed(h0, head_face, hexhead=True) -> list:
    """Parts that stay with the pin: bolt, nut, magnet holder, magnet (local frame)."""
    L = tip(h0) - head_face
    head = hexagon(13.0, head_face - P.M8_HEAD_H, head_face) if hexhead else cyl(6.5, head_face - 8.0, head_face)
    bolt = head + cyl(4.0, head_face, tip(h0))
    nut = hexagon(13.0, h0 + HUB_L + NUT_GAP, h0 + HUB_L + NUT_GAP + NUT_H) - cyl(4.0, h0, h0 + 40)
    return [("bolt", "steel", bolt, L), ("nut", "steel", nut, 0), ("magnet_holder", "print2", magnet_holder(h0), 0),
            ("magnet", "steel", magnet(h0), 0)]


def stack_moving(h0, flip=False) -> list:
    t = (lambda m: m.rotate([0, 0, 180])) if flip else (lambda m: m)                  # noqa: E731
    out = [("bearing_a", "steel", cyl(P.BRG_OD / 2, h0, h0 + P.BRG_W) - cyl(4, h0 - 1, h0 + 8)),
           ("bearing_b", "steel", cyl(P.BRG_OD / 2, h0 + HUB_L - P.BRG_W, h0 + HUB_L) - cyl(4, h0, h0 + 20)),
           ("enc_cap", "print2", t(enc_cap(h0))), ("encoder", "pcb", t(enc_board(h0))),
           ("cap_screw", "steel", t(cap_screw(h0)))]
    return out


# local joint frame -> G frame
def to_g_a(m):      # w = plane depth (inward), G z = w - GC_DEPTH; half a turn keeps the cap's wire exit away from the web
    return m.rotate([0, 0, 180]).translate([0, 0, -GC_DEPTH])


def to_g_b(m):      # w = G y
    return m.rotate([-90, 0, 0])


def to_g_c(m):      # w = -G x
    return m.rotate([0, -90, 0])


def a_stop_blocks() -> list:
    """Blocks on the back face of the disc (link frame at PSI_REF, around the handle axis):
    the A yoke web runs into them just past the A range. The two overlap into one block."""
    r0, r1 = A_STOP["r"]
    out = []
    for a in (A_STOP["at"], 180.0 - A_STOP["at"]):
        blk = bbox(r0, r1, -A_STOP["w"] / 2, A_STOP["w"] / 2, A_FACE - 0.5, A_FACE + 6.0, r=1.0, top=1.0, bottom=0.0)
        out.append(blk.rotate([0, 0, a]))
    return out


def b_stop_blocks() -> list:
    """Blocks under the A yoke plate (G frame): the inner yoke arm runs into them just past
    the B range. Angle about the B axis from +x, the same sense as a B turn."""
    r0, r1 = B_STOP["r"]
    blk = box(r0, r1, B_STOP["y"], PLATE_Y[0] + 0.5, -B_STOP["w"] / 2, B_STOP["w"] / 2)
    return [blk.rotate([0, a, 0]) for a in (B_STOP["at"], -B_STOP["at"])]


def a_yoke() -> Manifold:
    """G frame. Hub on the A axis, a web up to the plate, the plate out over C. The plate is
    the B hub (two 608) and carries the B stop blocks underneath."""
    zA0, zA1 = GA_H0 - GC_DEPTH, GA_H0 + HUB_L - GC_DEPTH                  # the hub is on the -z side of C (d7)
    s = to_g_a(hub(GA_H0))
    s += bbox(-HUB_RG, HUB_RG, 0.0, PLATE_Y[1], zA0, zA1, r=3.0, top=1.0, bottom=1.0)                  # web
    s += bbox(-PLATE_HW, PLATE_HW, PLATE_Y[0], PLATE_Y[1], zA0, -PLATE_Z, r=0.6, top=0.6, bottom=0.6)  # plate
    s += to_g_b(ccyl(PLATE_HW, PLATE_Y[0], PLATE_Y[1], top=0.6, bottom=0.6))                           # round end
    for blk in b_stop_blocks():
        s += blk
    cut = to_g_a(hub_cut(GA_H0, flip=True)) + to_g_b(hub_cut(GB_H0))
    return s - cut


def inner_yoke() -> Manifold:
    """G frame. A boss on the B axis holding the B bolt head, an arm to the front, a leg down
    to the C hub. Everything stays under the A yoke plate, so it never meets the plate."""
    y0, y1 = 30.0, 46.0
    x0, x1 = -(GC_H0 + HUB_L), -GC_H0
    s = to_g_b(ccyl(HUB_RG, BOSS_Y[0], BOSS_Y[1], top=0.6, bottom=1.0)) + to_g_c(hub(GC_H0))
    s += box(x0, 0.0, y0, y1, -HUB_RG, HUB_RG)                                     # arm
    s += box(x0, x1, 0.0, y1, -HUB_RG, HUB_RG)                                     # leg
    face = tip(GB_H0) - BOLTS["B"]
    cut = to_g_b(cyl(4.2, BOSS_Y[0] - 1, BOSS_Y[1] + 1) + hexagon(13.3, BOSS_Y[0] - 1, face + 0.2))
    cut += to_g_c(hub_cut(GC_H0))
    return s - cut


def stylus() -> Manifold:
    """G frame. 28 mm grip along x; an M8 x 35 socket head inside clamps it to the C pin. A
    long hex key goes in from the back; the plug closes it. The groove on top shows the roll."""
    xf, xb = STY_X
    s = to_g_c(ccyl(STY_R, -xb, -xf, top=1.0, bottom=3.0))
    head_face = tip(GC_H0) - BOLTS["C"]
    s -= to_g_c(cyl(4.2, head_face - 1, -xf + 1) + cyl(7.0, -xb - 1, head_face))
    return s - stylus_groove()


def stylus_groove() -> Manifold:
    return box(-15.0, 60.0, STY_R - 1.0, STY_R + 1.0, -2.0, 2.0)


def stylus_plug() -> Manifold:
    xb = STY_X[1]
    s = to_g_c(ccyl(STY_R, -xb - 3.0, -xb, bottom=1.5) + cyl(6.9, -xb, -xb + 8.0))
    return s


def gimbal_items(A=0.0, B=0.0, C=0.0) -> list:
    """Gimbal parts in the G frame at the given angles (deg)."""
    RA = lambda m: m.rotate([0, 0, A])                                         # noqa: E731
    RB = lambda m: RA(m.rotate([0, B, 0]))                                     # noqa: E731
    RC = lambda m: RB(m.rotate([C, 0, 0]))                                     # noqa: E731
    it = [("a_yoke", "print3", RA(a_yoke())), ("inner_yoke", "print3", RB(inner_yoke())),
          ("stylus", "handle", RC(stylus())), ("stylus_plug", "handle", RC(stylus_plug()))]
    washer = lambda h0: cyl(5.5, h0 - 1.0, h0) - cyl(4.2, h0 - 2, h0 + 1)     # noqa: E731
    # (axis, hub, frame, turns the hub, turns the pin, bolt head face, hex head)
    joints = (("A", GA_H0, to_g_a, RA, lambda m: m, A_HEAD, True),
              ("B", GB_H0, to_g_b, RA, RB, tip(GB_H0) - BOLTS["B"], True),
              ("C", GC_H0, to_g_c, RB, RC, tip(GC_H0) - BOLTS["C"], False))
    for ax, h0, tg, Rhub, Rpin, face, hexhead in joints:
        for n, mat, m in stack_moving(h0, flip=(ax == "A")):
            it.append((f"{n}_g{ax}", mat, Rhub(tg(m))))
        for n, mat, m, _ in stack_fixed(h0, face, hexhead):
            it.append((f"{n}_g{ax}", mat, Rpin(tg(m))))
        it.append((f"pin_washer_g{ax}", "print3", Rpin(tg(washer(h0)))))
    return it


def to_plane_g(m, P_):
    return m.translate([P_[0], P_[1], GC_DEPTH])


GRIP_LEN = 105.0                    # d1 grip, kept for reference


def grip(P_) -> Manifold:
    """d1 hand grip, replaced by the gimbal in d2 (not in the assembly)."""
    z0 = LAY_C[0] - 4
    s = ccyl(15.0, z0 - GRIP_LEN, z0, bottom=4.0, x=P_[0], y=P_[1])
    s -= cyl(11.0, z0 - GRIP_LEN + 4 + 11, z0 + 1, *P_)
    return s


def elbow_spacer(xy) -> Manifold:
    return ccyl(10.0, LAY_C[1], LAY_B[1], top=0.6, bottom=0.6, x=xy[0], y=xy[1]) - cyl(4.2, LAY_C[1] - 1, LAY_B[1] + 1, *xy)


def pin_washer(xy, z, t=1.0) -> Manifold:
    """Printed washer on an inner race, below z. t = 0.8 (four layers) under the elbow nuts and
    under the head of the handle bolt, where d12 left a 0.8 mm gap."""
    return cyl(5.5, z - t, z, *xy) - cyl(4.2, z - t - 1, z + 1, *xy)


def fit_gauge() -> Manifold:
    """Print this first: three 608 pockets and three D-bores, marked by one to three notches.
    The pocket that holds the bearing by a light push and the bore the shaft slides into
    without play give P.BRG_POCKET and the bore of d_bore for this printer."""
    s = box(0.0, 84.0, 0.0, 44.0, 0.0, 9.0)
    for k in range(3):
        x = 15.0 + 27.0 * k
        s -= cyl(FIT_BRG[k] / 2, 9.0 - P.BRG_W, 10.0, x, 15.0) + cyl(SEAT_R, -1, 10.0, x, 15.0)
        r = FIT_BORE[k] / 2
        s -= cyl(r, -1, 10.0, x, 36.0) - box(x + 4.0 - D_FLAT, x + 6, 30.0, 42.0, -2, 11.0)
        for j in range(k + 1):
            s -= cyl(1.0, -1, 10.0, x - 3.0 * k / 2 + 3.0 * j, 0.0)
    return s


def bearing(xy, z0) -> Manifold:
    return cyl(P.BRG_OD / 2, z0, z0 + P.BRG_W, *xy) - cyl(P.BRG_ID / 2, z0 - 1, z0 + P.BRG_W + 1, *xy)


def d_shaft(z0, z1) -> Manifold:
    """8 mm shaft with the D flat on +x, D_FLAT deep (one long flat, ground or filed)."""
    return cyl(4.0, z0, z1) - box(4.0 - D_FLAT, 5, -5, 5, z0 - 1, z1 + 1)


def shaft(i, phi=0.0) -> Manifold:
    jx, jy = JOINTS[i]
    return d_shaft(LAY_A[0] + 1, LEV_HUB[1]).rotate([0, 0, phi]).translate([jx, jy, 0])   # d4: out the back for the lever


def m8(xy, z_head, z_end) -> Manifold:
    """M8 bolt, head at z_head (outer side, smaller z), with nut and washer at z_end."""
    return cyl(P.M8_HEAD_D / 2, z_head, z_head + P.M8_HEAD_H, *xy) + cyl(4.0, z_head, z_end + 8, *xy) + \
        hexagon(13.0, z_end, z_end + 6.5, *xy)


# ================================================================ tower shell and pedestal
PED_Z = (HB + 0.6, CH_Y[0])                       # pedestal under the chassis (tower z)
COVER_T = 2.4
SKIN = 0.3                                        # clearance between the cover and the chassis flange
COVER_GROW = 5.0                                  # the cover stands off the chassis, so its corners can be round
G0 = COVER_GROW + SKIN                            # chassis to the inside of the cover
G1 = G0 + COVER_T                                 # chassis to the outside of the cover
COVER_R = 28.0                                    # outer radius of the two top edges
COVER_BEVEL = 10.0                                # chamfer round the back face
FOOT_AT = [(CH_X[0] + 40, 12.0), (CH_X[1] - 30, 12.0), (CH_X[0] + 40, 36.0), (CH_X[1] - 30, 36.0)]


def _cover_shape(g, z0, z1, bevel=0.0, r=None, bottom=0.0) -> Manifold:
    """Chassis outline grown by g. Rounded at the top, square at the bottom where it sits on
    the pedestal (the rounded bottom of the helper box is cut away)."""
    r = CH_R + g if r is None else r
    m = bbox(CH_X[0] - g, CH_X[1] + g, CH_Y[0] - r - bevel - 2.0, CH_Y[1] + g, z0, z1, r=r, top=bevel, bottom=bottom)
    return m ^ box(CH_X[0] - g - 1, CH_X[1] + g + 1, CH_Y[0], CH_Y[1] + g + 1, z0 - 1, z1 + 1)


def tower_cover() -> Manifold:
    """Shell over the chassis and both motors, open at the front plate and at the bottom.
    Printed on its back (the chamfer round the back face prints without support). It slides
    down over the chassis onto the pedestal COVER_SLIDE behind its place, then forward: four
    ribs inside it go under four lugs on the side walls of the chassis, the flange of the front
    plate fills its opening, and a ridge on each side snaps past its mate (d14: no screws, and
    it comes off without lifting the tower off the base)."""
    outer = _cover_shape(G1, 0, DEPTH, bevel=COVER_BEVEL, r=COVER_R)
    s = outer - _cover_shape(G0, -1, DEPTH - COVER_T, bevel=COVER_BEVEL - 1.0, r=COVER_R - COVER_T)
    y0, y1 = MOTORS[0][1] - 16.0, MOTORS[1][1] + 16.0                  # one strip of vents beside both motors
    for k in range(int((y1 - y0) / 8.0) + 1):
        y = y0 + 8.0 * k
        s -= box(CH_X[0] - G1 - 1, CH_X[0] - G0 + 1, y - 1.6, y + 1.6, F_UP + 12, F_LOW + P.M775_L - 6)
    s += (cover_ribs() + detent_cover()) ^ outer
    return s


def chassis_feet(z0, z1) -> Manifold:
    """Two bosses on the bottom wall of each chassis half, tapped for M3 from the pedestal."""
    m = Manifold()
    for x, z in FOOT_AT:
        if z0 < z < z1:
            m += hcyl(5.0, 12.0, "y", (x, CH_Y[0] + 6.0, z))
    return m


def chassis_feet_cut(z0, z1) -> Manifold:
    m = Manifold()
    for x, z in FOOT_AT:
        if z0 < z < z1:
            m += hcyl(1.25, 26.0, "y", (x, CH_Y[0] + 1.0, z))
    return m


NECK_R = 90.0                                     # round foot of the pedestal (the head of the base is 97)
NECK_BACK = 2.0                                   # at the back the foot is only this far inside: the yaw hub sits 18 mm from that face
NECK_IN = 12.0                                    # the foot is this far inside the tower outline
NECK_BAND = 6.0                                   # upright part of the foot
PED_BAND = 6.0                                    # upright part under the cover
PED_WALL = 3.0


def _ped_rect(d=0.0, back=None):
    """Tower outline at the pedestal, moved inward by d (by `back` at the back face): square
    at the front plate, chamfered at the back like the cover. Tower frame, counter-clockwise."""
    x0, x1 = CH_X[0] - G1 + d, CH_X[1] + G1 - d
    y0, y1 = Y0 - DEPTH + (d if back is None else back), Y0 - d
    c = max(COVER_BEVEL - 0.586 * d, 0.5)
    return [(x0 + c, y0), (x1 - c, y0), (x1, y0 + 1.03 * c), (x1, y1), (x0, y1), (x0, y0 + 1.03 * c)]


def _prism(poly, z0, z1) -> Manifold:
    return Manifold.hull_points([(x, y, z) for z in (z0, z1) for x, y in poly])


def _ped_foot(d, z0, z1) -> Manifold:
    """Foot outline: the tower outline moved inward, cut to a circle about the yaw axis."""
    return _prism(_ped_rect(NECK_IN + d, back=NECK_BACK + d), z0, z1) ^ cyl(NECK_R - d, z0, z1)


def _ped_outer(z0, z1) -> Manifold:
    """Reveal step, upright foot, loft, upright band under the cover."""
    za, zb = z0 + 2.0 + NECK_BAND, z1 - PED_BAND
    loft = Manifold.hull(_ped_foot(0.0, za - 0.02, za) + _prism(_ped_rect(0.0), zb, z1))
    return _ped_foot(3.0, z0, z0 + 2.01) + _ped_foot(0.0, z0 + 2.0, za) + loft


def _ped_inner(z0, zt) -> Manifold:
    """Cavity: an upright pocket over the foot only. The loft outside it stays solid (the
    slicer fills it), because a thin wall leaning that far would need support. Narrow at the
    reveal step."""
    w = PED_WALL
    low = Manifold.hull(_ped_foot(w + 4.0, z0 - 1.0, z0 + 0.02) + _ped_foot(w, z0 + 5.0, z0 + 5.02))
    return low + _ped_foot(w, z0 + 5.0, zt)


def pedestal() -> Manifold:
    """Turns with the tower: a neck between the round foot on the base lid and the tower.
    The chassis stands on its top plate (four M3 from below), the cover sits on its rim (held
    by the chassis since d14), and its hub sits on the yaw shaft (D-bore and set
    screw) and on the inner race of the upper yaw bearing. The bottom 2 mm is stepped in, so
    a shadow line runs round the foot. Tower frame, printed top plate down: the neck narrows
    as it rises on the bed and the loft is solid, so nothing overhangs."""
    z0, z1 = PED_Z
    outer = _ped_outer(z0, z1)
    s = outer - _ped_inner(z0, z1 - 4.0)
    y0, y1 = Y0 - DEPTH, Y0
    x0, x1 = CH_X[0] - G1, CH_X[1] + G1
    ribs = box(-5.5, 5.5, y0 + 1, y1 - 1, z0 + 6, z1) + box(x0 + 1, x1 - 1, -5.5, 5.5, z0 + 6, z1)   # d13: wide enough for the screw channels
    for x, d in FOOT_AT:
        ribs += ccyl(5.0, z1 - 10, z1, x=x, y=Y0 - d)
    s += (ribs ^ outer) + ccyl(13.0, z0, z1, x=0, y=0)                  # ribs, screw bosses, hub on the yaw shaft
    cut = d_bore(z0 - 1, z1 + 1)
    for dz in PED_SCREW_Z:                        # d13: four M3 in captive nuts, two on the flat and two at 90 deg, at two heights
        for ang, reach in ((0.0, 60.0), (-90.0, 150.0)):
            cut += P.nut_slot(9.0, ang, -(z0 + dz), -z0).mirror([0, 0, 1])
            cut += hcyl(3.0, reach, "x", (13.0 + reach / 2, 0, z0 + dz)).rotate([0, 0, ang])   # the key comes in through the rib
    cut = cut.rotate([0, 0, -MOUNT])                                       # the D flat stays where the yaw sector has it
    cut += pie(48, 60, 120, z1 - 6, z1 + 1, r_in=34)                    # wire pass from the chassis
    cut += box(CH_X[0] + 9, CH_X[0] + 31, Y0 - 43, Y0 - 29, z0 - 1, z1 + 1)       # second wire pass, down through the solid loft
    for x, d in FOOT_AT:
        cut += cyl(1.7, z1 - 12, z1 + 1, x, Y0 - d) + cyl(3.1, z0 - 1, z1 - 4.5, x, Y0 - d)
    s -= cut
    s += ccyl(5.5, HB + 0.0, z0 + 0.1, x=0, y=0) - cyl(4.2, HB - 1, z0 + 1)   # shoulder on the inner race
    return s


# ================================================================ base (world frame)
def base_outline(z0, z1, grow=0.0, top=0.0, bottom=0.0) -> Manifold:
    """Round head of radius FRONT_R about the yaw axis, and a narrower tail to the back,
    the same on both sides (d8). The arms come down beside the base: the head keeps clear of
    them at every yaw angle, and the tail is narrow enough for the lower elbow to pass it at
    the end of the yaw range, see stop_clearance()."""
    def head(g, za, zb):
        return cyl(FRONT_R + g, za, zb)

    def tail(g, za, zb):
        m = Manifold()
        for sx in (-1, 1):
            for cy in (BASE_Y[0] + BASE_R, BASE_Y[1]):
                m += cyl(BASE_R + g, za, zb, sx * (BASE_X - BASE_R), cy)
        return Manifold.hull(m)

    out = Manifold()
    for layer in (head, tail):
        m = layer(grow, z0 + bottom, z1 - top)
        if top:
            m = Manifold.hull(m + layer(grow - top, z1 - 0.01, z1))
        if bottom:
            m = Manifold.hull(m + layer(grow - bottom, z0, z0 + 0.01))
        out += m
    return out


BTS_AT = ((-50.0, -15.0), (-28.0, 45.0), (28.0, 45.0))    # in the head: one on the arm side, two at the front
ESP_AT = (23.0, -122.5)                # in the tail, USB toward the back wall
ESTOP_AT = (-112.0, 66.0)              # d10: on the side wall of the tail away from the arms (world y, z); it points to +x
LID_VENT = (-28.0, -116.0)             # vent slots on the tail, over the yaw motor
LID_POSTS = [(-45.0, -145.0), (45.0, -145.0), (-68.0, 52.0), (68.0, 52.0)]   # posts under the lid, M3 from below
POST_R = 5.0
SWITCH = dict(x=-4.0, z=58.0, w=13.2, h=19.4)     # KCD1 rocker switch, 13 x 19 mm cut-out, on the back wall
DC_AT = (-30.0, 58.0)                  # DC socket on the back wall (x, z)
BASE_BEVEL = 3.0                       # chamfer under the tray; the skirt ring hooks under it
LID_BEVEL = 4.0

# ---- counterweight (d8): steel on the side away from the arms, inside the head
CW = dict(x0=24.0, y=(-74.0, 14.0), r=91.0, layers=6, bolts=((50.0, -50.0), (50.0, -8.0)))   # six pieces of the 10 mm plate


def cw_shape(z0, z1, g=0.0) -> Manifold:
    return cyl(CW["r"] + g, z0, z1) ^ box(CW["x0"] - g, 200.0, CW["y"][0] - g, CW["y"][1] + g, z0, z1)


def counterweight() -> Manifold:
    """Stack of steel pieces on the tray floor, on the side away from the arms: the tower and
    the arms put the centre of mass 30 mm to the arm side, and this brings it back to the
    middle. Two M4 bolts come up through the base plate, the tray floor and the stack."""
    s = cw_shape(FLOOR, FLOOR + CW["layers"] * PLATE_T)
    for x, y in CW["bolts"]:
        s -= cyl(2.25, FLOOR - 1, FLOOR + CW["layers"] * PLATE_T + 1, x, y)
    return s


# ---- ballast plate (d5), skirt and pad (d6)
PLATE_T = 10.0                         # mild steel, laser cut; two 5 mm plates stacked also work
PLATE_SCREW_IN = 12.0                  # tapped depth in the lid posts (M3)
STEEL = 7.85e-3                        # g / mm3
SKIRT_T = 2.4                          # printed ring round the plate
PLATE_IN = SKIRT_T + 0.4               # plate edge inside the base outline
PAD_T, PAD_IN = 2.0, 5.5               # rubber sheet glued under the plate, and its edge inside the base outline


def base_tray() -> Manifold:
    """Floor and walls of the base, with the lower yaw bearing, the yaw motor cup and the
    board nests. One wall carries the DC socket, the USB opening and the power switch. The
    lid posts stand in four cups on the floor; the screws come up through the floor.
    Printed on its floor."""
    zt = HB - LID_T
    outline = base_outline(0, zt, bottom=BASE_BEVEL)
    s = outline - base_outline(FLOOR, zt + 1, grow=-2.4, bottom=1.5)
    s += ccyl(15.0, FLOOR - 0.1, YAW_BRG[0] + P.BRG_W + 3.0, top=0.8)    # lower yaw bearing boss
    mx, my = YAW_MOTOR
    s += cyl(25.5, FLOOR - 0.1, F_YAW, mx, my)                          # motor stand
    for cx, cy in BTS_AT:
        s += P._nest(cx, cy, P.BTS_PCB)
    s += P._nest(*ESP_AT, P.ESP_PCB)
    for x, y in LID_POSTS:                                             # cups that locate the lid posts
        s += (ccyl(POST_R + 2.2, FLOOR - 0.1, FLOOR + 5.0, top=1.0, x=x, y=y) ^ outline) - cyl(POST_R + 0.25, FLOOR, FLOOR + 6, x, y)
    s += ((cw_shape(FLOOR - 0.1, FLOOR + 14.0, g=2.4) - cw_shape(FLOOR - 0.2, FLOOR + 15.0, g=0.4)) ^ outline)   # kerb round the counterweight
    s += estop_pad() ^ outline
    cut = bearing_pocket(-1, YAW_BRG[0] + P.BRG_W) + cyl(SEAT_R, YAW_BRG[0] + P.BRG_W - 0.1, YAW_BRG[0] + P.BRG_W + 4)   # d13: bearing and collar go in from below
    cut += cyl(P.M775_D / 2 + 0.6, FLOOR + 6, F_YAW + 1, mx, my)        # motor body (from above)
    cut += cyl(9.5, -1, FLOOR + 6.1, mx, my)                           # terminals
    for k in range(4):
        cut += pie(27, 20 + 90 * k, 60 + 90 * k, FLOOR + 10, F_YAW - 8, r_in=20).translate([mx, my, 0])
    # port wall (the back, -y): DC socket, power switch and USB, in a panel recessed 0.8 mm
    yb = BASE_Y[0]
    cut += box(-40.0, 40.0, yb - 1, yb + 0.8, 22.0, 74.0)
    cut += hcyl(P.DC_HOLE_D / 2, 10, "y", (DC_AT[0], yb, DC_AT[1]))
    cut += box(ESP_AT[0] - 6.5, ESP_AT[0] + 6.5, yb - 2, yb + 4, P.BOARD_Z - 3, P.BOARD_Z + 6)
    cut += box(SWITCH["x"] - SWITCH["w"] / 2, SWITCH["x"] + SWITCH["w"] / 2, yb - 2, yb + 4,
               SWITCH["z"] - SWITCH["h"] / 2, SWITCH["z"] + SWITCH["h"] / 2)
    cut += estop_hole()
    for x, y in CW["bolts"]:
        cut += cyl(2.25, -1, FLOOR + 1, x, y)                          # M4 through the floor into the counterweight
    for side in (90.0, 180.0):                                         # vents in the head wall beside the drivers (front, arm side)
        for k in range(-2, 3):
            cut += box(FRONT_R - 4, FRONT_R + 2, -1.5, 1.5, 38.0, 70.0).rotate([0, 0, side + 8.0 * k])
    for x, y in LID_POSTS:
        cut += cyl(1.7, -1, FLOOR + 1, x, y)                           # M3 from the steel plate into the lid post
    return s - cut


def ballast_plate() -> Manifold:
    """Steel plate under the tray floor, inside the skirt ring. Four M3 countersunk screws
    (M3 x 25) go up through it and the tray floor into the lid posts: they hold the plate,
    the tray and the lid together. Holes under the yaw bearing bolt and the yaw motor
    terminals keep both reachable from below."""
    s = base_outline(-PLATE_T, 0, grow=-PLATE_IN)
    s -= cyl(6.0, -PLATE_T - 1, 1)                                     # yaw bearing bolt
    s -= cyl(10.5, -PLATE_T - 1, 1, *YAW_MOTOR)                        # yaw motor terminals
    for x, y in LID_POSTS:
        s -= cyl(1.7, -PLATE_T - 1, 1, x, y)
        s -= Manifold.cylinder(1.6, 3.3, 1.7, 48).translate([x, y, -PLATE_T - 0.01])   # 90 deg countersink
    for x, y in CW["bolts"]:
        s -= cyl(2.25, -PLATE_T - 1, 1, x, y)
        s -= Manifold.cylinder(2.1, 4.35, 2.25, 48).translate([x, y, -PLATE_T - 0.01])  # M4 countersink
    return s


def base_skirt() -> Manifold:
    """Printed ring round the steel plate, flush with the tray wall. A wedge on its top edge
    sits under the chamfer of the tray and a lip on its bottom edge sits under the plate, so
    the ring is held when the plate is screwed on. Printed lip down."""
    zb = -PLATE_T - 1.0
    s = base_outline(zb, 0) - base_outline(zb - 1, 1, grow=-SKIRT_T)
    s += base_outline(0, BASE_BEVEL - 0.8) - base_outline(-0.25, BASE_BEVEL + 5, bottom=BASE_BEVEL)   # wedge
    s += base_outline(zb, zb + 1.0, grow=-SKIRT_T + 0.01) - base_outline(zb - 1, zb + 2, grow=-SKIRT_T - 3.0)   # lip
    return s


def base_pad() -> Manifold:
    """Rubber sheet glued under the plate (not printed): the unit stands on it."""
    s = base_outline(-PLATE_T - PAD_T, -PLATE_T, grow=-PAD_IN)
    for x, y in LID_POSTS + list(CW["bolts"]):
        s -= cyl(5.0, -PLATE_T - PAD_T - 1, 1, x, y)
    return s - cyl(7.0, -PLATE_T - PAD_T - 1, 1) - cyl(11.5, -PLATE_T - PAD_T - 1, 1, *YAW_MOTOR)


def ballast_plate_svg(fn: Path):
    """1:1 drawing of the plate for the laser cutter (millimetres)."""
    cs = ballast_plate().slice(-PLATE_T / 2)
    polys = cs.to_polygons()
    pts = np.vstack(polys)
    cw = counterweight().slice(FLOOR + 1.0).to_polygons()             # one counterweight piece, drawn beside the plate
    shift = np.array([pts[:, 0].max() + 15.0, pts[:, 1].min()]) - np.vstack(cw).min(axis=0)
    polys = list(polys) + [poly + shift for poly in cw]
    size = np.ptp(pts, axis=0)
    pts = np.vstack(polys)
    x0, y0 = pts.min(axis=0) - 10
    x1, y1 = pts.max(axis=0) + 10
    w, h = x1 - x0, y1 - y0 + 30
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.1f}mm" height="{h:.1f}mm" viewBox="0 0 {w:.1f} {h:.1f}">']
    d = ""
    for poly in polys:
        d += "M" + " L".join(f"{x - x0:.2f},{y1 - y:.2f}" for x, y in poly) + " Z "
    out.append(f'<path d="{d}" fill="none" stroke="#000" stroke-width="0.2"/>')
    out.append(f'<text x="5" y="{h - 18:.1f}" font-size="5" font-family="sans-serif">desk {VERSION}, mild steel '
               f'{PLATE_T:.0f} mm, 1:1, mm. Left: base plate, cut 1, {size[0]:.1f} x {size[1]:.1f} mm, '
               f'{ballast_plate().volume() * STEEL / 1000:.2f} kg; 4 holes 3.4 mm (M3) and 2 holes 4.5 mm (M4), '
               f'countersunk 90 deg on the bottom face.</text>')
    out.append(f'<text x="5" y="{h - 10:.1f}" font-size="5" font-family="sans-serif">Right: counterweight, cut '
               f'{CW["layers"]}, {counterweight().volume() * STEEL / 1000 / CW["layers"]:.2f} kg each, 2 holes 4.5 mm. '
               f'The bar below is 50 mm.</text>')
    out.append(f'<line x1="5" y1="{h - 4:.1f}" x2="55" y2="{h - 4:.1f}" stroke="#000" stroke-width="0.5"/>')
    out.append("</svg>")
    fn.write_text("\n".join(out))


ESTOP_PAD = 2.6                        # the wall is this much thicker round the e-stop (5 mm in all)


def estop_pad() -> Manifold:
    """Thicker patch inside the tail wall where the e-stop is mounted, down to the floor."""
    y, z = ESTOP_AT
    x1 = BASE_X - 2.4
    return box(x1 - ESTOP_PAD, x1 + 0.1, y - 24.0, y + 24.0, FLOOR - 0.1, z + 24.0)


def estop_hole() -> Manifold:
    """22 mm panel hole through the side wall, with a 45 degree roof so it prints without support."""
    y, z = ESTOP_AT
    r = P.ESTOP_HOLE_D / 2
    c = hcyl(r, 16.0, "x", (BASE_X - 3.0, y, z))
    return Manifold.hull(c + box(BASE_X - 11.0, BASE_X + 5.0, y - 0.3, y + 0.3, z + 1.38 * r, z + 1.414 * r))


def estop_model() -> Manifold:
    """The 22 mm e-stop on the tail wall: body inside, 40 mm collar and the button outside."""
    y, z = ESTOP_AT
    return (hcyl(11.0, 46.0, "x", (BASE_X - 23.0, y, z)) + hcyl(20.0, 14.0, "x", (BASE_X + 7.0, y, z)) +
            hcyl(14.0, 18.0, "x", (BASE_X + 23.0, y, z)))


def base_lid() -> Manifold:
    """Top of the base: upper yaw bearing, the yaw stops and a wire slot (d10: nothing else
    on top, the e-stop is on the tail wall). No screws on top: four posts reach down to the tray floor and take M3
    screws from below. Printed upside down (top face on the bed)."""
    zt = HB - LID_T
    s = base_outline(zt, HB, top=LID_BEVEL)
    s += ccyl(15.0, zt - 6.0, zt + 0.1, bottom=0.8)                     # upper yaw bearing boss
    s += stop_blocks_yaw()
    pad, pad_cut, pad_add = enc_seat(zt + 0.1 - enc_tip(2))             # d12: pad over the yaw drum for the board; d14: it snaps in
    s += enc_place(pad, 2)
    for x, y in LID_POSTS:
        s += cyl(POST_R, FLOOR + 0.3, zt + 0.1, x, y)
        s += Manifold.cylinder(8.0, POST_R, POST_R + 2.0, 48).translate([x, y, zt - 7.95])   # wider where it meets the lid
    cut = bearing_pocket(YAW_BRG[1], HB + 1) + cyl(SEAT_R, zt - 7, YAW_BRG[1] + 0.1)   # d13: in from the top, the shoulder below carries the tower
    cut += pie(48, 60 + MOUNT, 120 + MOUNT, zt - 1, HB + 1, r_in=34)    # wire slot (tower turns +-40)
    for x, y in LID_POSTS:
        cut += cyl(1.25, FLOOR - 1, FLOOR + 0.3 + PLATE_SCREW_IN, x, y)   # M3 tapped from below
    vx, vy = LID_VENT                                                   # vents on the tail, never under the foot of the tower
    for k in range(-2, 4):                                              # d12: six shorter slots, none over the encoder
        cut += box(vx + 8 * k - 1.5, vx + 8 * k + 1.5, vy - 18, vy + 4.0, zt - 1, HB + 1)   # d14: 3.5 mm shorter, the board nest is longer
    return s - (cut + enc_place(pad_cut, 2)) + enc_place(pad_add, 2)


def yaw_arc_limits():
    """Yaw sector arc in its own frame (it turns with the yaw shaft); the drum is at world YAW_DRUM_A."""
    c = YAW_DRUM_A - (YAW[0] + YAW[1]) / 2
    half = (YAW[1] - YAW[0]) / 2 + 8.0
    return c - half, c + half


YS_Z0 = YAW_SEC_Z
YS_HUB = (70.0, YS_Z0 + SEC_T)


def yaw_track():
    return (YS_Z0 + RIM_LIP_T, YS_Z0 + RIM_H - RIM_LIP_T)


def yaw_anchor_points():
    a0, a1 = yaw_arc_limits()
    return [polar(YAW_R - 16, a0 - 9), polar(YAW_R - 16, a1 + 9)]


def yaw_anchor_arm(ax, ay, a) -> Manifold:
    """Web that carries a cable anchor post: a triangle from the post to the plate, joined to
    the plate along the whole arc end (the cable runs below it, at the plate's lower face)."""
    z0, z1 = YS_Z0, YS_Z0 + SEC_T
    return Manifold.hull(cyl(6, z0, z1, ax, ay) + cyl(6, z0, z1, *polar(YAW_R - 32, a)) + cyl(4, z0, z1, *polar(YAW_R - 9, a)))


YAW_STOP = dict(r=(20.0, 32.0), w=28.0)                     # d14: blocks under the lid for the edges of the yaw sector (the wire slot starts at r 34)


def yaw_sector() -> Manifold:
    """Yaw capstan sector on the yaw shaft, inside the base. Tower frame, rim downward."""
    a0, a1 = yaw_arc_limits()
    mid = (a0 + a1) / 2
    z0, z1 = YS_Z0, YS_Z0 + SEC_T
    s = pie(YAW_R, a0, a1, z0, z1)
    s += pie(YAW_R, a0, a1, z1 - RIM_H, z1, r_in=YAW_R - 7)
    s += pie(YAW_R + RIM_LIP, a0, a1, z1 - RIM_LIP_T, z1, r_in=YAW_R - 1)
    zl = z1 - RIM_H + RIM_LIP_T
    for k in (1, 2, 3):                                   # lower lip in steps (printed rim up)
        s += pie(YAW_R + RIM_LIP * k / 3, a0, a1, z1 - RIM_H, zl - (k - 1) * 0.2, r_in=YAW_R - 1)
    for ang in (mid - 45, mid, mid + 45):
        s += box(14, YAW_R - 6, -1.8, 1.8, z0 - 5, z0).rotate([0, 0, ang])
    for (ax, ay), a in zip(yaw_anchor_points(), (a0, a1)):
        s += yaw_anchor_arm(ax, ay, a)
        s += ccyl(6, z0 - 10, z0, bottom=0.8, x=ax, y=ay)
    s += ccyl(12.0, *YS_HUB, bottom=0.8, top=0.8)
    cut = d_bore(YS_HUB[0] - 1, YS_HUB[1] + 1)
    cut += P.nut_slot(8.0, 0, YS_HUB[0] + 6, YS_HUB[1] + 1)
    for ax, ay in yaw_anchor_points():
        cut += cyl(1.25, z0 - 11, z1 + 1, ax, ay)
    # d1 to d8 had five 24 mm lightening holes here. The two outer ones lay on the arc ends and
    # cut away more than half of each anchor arm; all five together saved 11 cm3 (14 g). Removed in d9.
    return s - cut


def stop_blocks_yaw() -> Manifold:
    """d14: two blocks under the lid that the straight edges of the yaw sector run into, 3 deg
    past each end of the yaw range (no stop screw)."""
    zt = HB - LID_T
    a0, a1 = yaw_arc_limits()
    r0, r1 = YAW_STOP["r"]
    w = YAW_STOP["w"]
    e1, e0 = a1 + YAW[1] + 3.0, a0 + YAW[0] - 3.0
    return pie(r1, e1, e1 + w, YS_Z0 + 0.5, zt + 0.1, r_in=r0) + pie(r1, e0 - w, e0, YS_Z0 + 0.5, zt + 0.1, r_in=r0)


def yaw_cable(theta) -> Manifold:
    a0, a1 = yaw_arc_limits()
    zc = YS_Z0 + SEC_T - RIM_H / 2
    contact = YAW_DRUM_A - theta
    r = YAW_R + CABLE_D / 2
    m = Manifold()
    for lo, hi in ((a0, contact - 2), (contact + 2, a1)):
        if hi > lo:
            m += pie(r + 0.6, lo, hi, zc - 0.6, zc + 0.6, r_in=r - 0.6)
    return m.rotate([0, 0, theta])


def yaw_drum() -> Manifold:
    """Same drum, shaft pointing up from the yaw motor face."""
    tr = yaw_drum_track()
    # drum() builds with the shaft toward -z from `face`; mirror for a shaft pointing up
    d = drum(-F_YAW, (-tr[1], -tr[0])).mirror([0, 0, 1])
    return d.translate([*YAW_MOTOR, 0])


def yaw_shaft(theta=0.0) -> Manifold:
    return d_shaft(YAW_BRG[0] - 1.0 - COLLAR["w"], PED_Z[1] - 2).rotate([0, 0, theta])


def yaw_collar() -> Manifold:
    """Printed collar under the lower yaw bearing (d14, it was a bought steel collar and a
    printed washer). D-bore, one M3 set screw on the flat and one at 90 deg, both in captive
    nuts whose slots open toward the bearing. The boss on top reaches the inner race only.
    Printed as it stands, boss up."""
    z1 = YAW_BRG[0] - 1.0
    z0 = z1 - COLLAR["w"]
    s = ccyl(COLLAR["r"], z0, z1, bottom=0.6) + cyl(COLLAR["boss"], z1 - 0.1, YAW_BRG[0])
    cut = d_bore(z0 - 1, YAW_BRG[0] + 1)
    for ang in (0.0, 90.0):
        cut += P.nut_slot(COLLAR["nut"], ang, z0 + 4.2, z1)
    return s - cut



# ================================================================ gravity balance (d4, behind the rear plate)
# Each base joint gets a lever on the back end of its shaft. A braided line runs from an M4
# pin in the lever, round a pulley (624 bearing in a printed tyre) and on to an extension
# spring along the rail; the far end of the spring hooks on an M4 screw whose head sets the
# preload. The pin goes in one of four holes on the lever, chosen from the measured spring
# rate (table in checks.json, force.balance). The spring pulls the arm up hardest when the
# arm is near level, where its weight pulls down hardest.
BAL_HOLES = (20.0, 25.0, 30.0, 35.0)          # pin radius on the lever [mm]
BAL_ALPHA = (-120.3, -52.9)                   # pin row angle from the link direction, per joint
BAL_PULLEY = ((66.0, 172.0), (46.0, 362.0))   # pulley centre (plane x, y)
BAL_R = 8.0                                   # radius of the line on the pulley
BAL_EXIT = (0.0, 90.0)                        # angle on the pulley where the line leaves (it wraps CCW)
BAL_DIR = ((0.0, 1.0), (-1.0, 0.0))           # then it runs up (lower joint) or to the left (upper joint)
BAL_PILLAR = ((58.0, 186.0), (32.0, 356.0))   # post that holds the ear over the pulley
BAL_MOUNTS = (((62.0, 300.0), (76.0, 162.0)), ((-60.0, 377.0), (30.0, 377.0)))   # d14: four M3 for the one frame (six for two rails)
BAL_NOM = dict(k=(0.6, 0.6), a=(20.0, 30.0), L0=(17.7, 29.4), free=(50.0, 30.0))   # spring for the checks and pictures
BAL_SCREW_L, BAL_HEAD = 20.0, 2.8             # M4 x 20 tension screw, head height
LEV_Z, LEV_HUB, CORD_Z = (49.0, 56.0), (49.0, 60.0), 63.5
TYRE_Z, TYRE_R = (61.0, 66.0), 10.0
RAIL_Z = (REAR[1], REAR[1] + 5.0)
EAR_Z = (67.0, 71.5)
RAIL = (dict(x=(56.0, 80.0), y=(158.0, 348.0), block=dict(x=(64.0, 82.0), y=(336.0, 348.0))),
        dict(x=(-90.0, 58.0), y=(350.0, 382.0), block=dict(x=(-90.0, -76.0), y=(361.0, 379.0))))
CH_SCREW_ACCESS = (CH_X[0] + 7, CH_Y[1] - 7)  # chassis screw under the upper rail block


def bal_pin_xy(i, phi, a):
    jx, jy = JOINTS[i]
    t = math.radians(phi + BAL_ALPHA[i])
    return jx + a * math.cos(t), jy + a * math.sin(t)


def bal_line(i, phi, a):
    """Length of line from the pin to the point where it leaves the pulley [mm], the
    tangent point and the wrap angle [rad]."""
    px, py = bal_pin_xy(i, phi, a)
    cx, cy = BAL_PULLEY[i]
    d = math.hypot(px - cx, py - cy)
    th = math.atan2(py - cy, px - cx) + math.acos(BAL_R / d)
    w = (math.radians(BAL_EXIT[i]) - th) % (2 * math.pi)
    return math.sqrt(d * d - BAL_R ** 2) + BAL_R * w, (cx + BAL_R * math.cos(th), cy + BAL_R * math.sin(th)), w


def bal_exit(i):
    cx, cy = BAL_PULLEY[i]
    e = math.radians(BAL_EXIT[i])
    return cx + BAL_R * math.cos(e), cy + BAL_R * math.sin(e)


def bal_head_at(i):
    """Distance from the exit point to the tension screw head (nominal spring at full stretch
    plus 12 mm of line, which keeps the spring end clear of the pulley)."""
    k, L0, free = BAL_NOM["k"][i], BAL_NOM["L0"][i], BAL_NOM["free"][i]
    Lmax = max(bal_line(i, ph, BAL_NOM["a"][i])[0] for ph in np.linspace(*PHI[i], 41))
    return 12.0 + free + (Lmax - L0)


def bal_lever(i) -> Manifold:
    """Link frame of joint i (axis at the origin, link along +x). D-bore with an M3 set screw
    on the flat, four holes for the M3 pin; printed front face down."""
    z0, z1 = LEV_Z
    end = polar(BAL_HOLES[-1], BAL_ALPHA[i])
    s = _bar((0.0, 0.0), 10.0, end, 6.0, z0, z1, bevel=1.0)
    s += ccyl(9.0, LEV_HUB[0], LEV_HUB[1], top=0.8, bottom=0.8)
    cut = d_bore(LEV_HUB[0] - 1, LEV_HUB[1] + 1) + hcyl(1.25, 12.0, "x", (7.0, 0.0, 58.0))
    for a in BAL_HOLES:
        x, y = polar(a, BAL_ALPHA[i])
        cut += cyl(2.15, z0 - 1, z1 + 1, x, y) + cyl(3.8, z0 - 1, z0 + 4.4, x, y)       # M4 socket head
    return s - cut


def bal_pin(i, a) -> Manifold:
    """M4 x 16 socket head from the front of the lever, a nut on the back and a second nut
    above the line (link frame)."""
    x, y = polar(a, BAL_ALPHA[i])
    h0 = LEV_Z[0] + 0.2
    m = cyl(3.5, h0, h0 + 4.0, x, y) + cyl(2.0, h0 + 4.0, h0 + 20.0, x, y)
    nut = hexagon(7.0, LEV_Z[1], LEV_Z[1] + 3.2, x, y) + hexagon(7.0, CORD_Z + 1.5, CORD_Z + 4.7, x, y)
    return m + (nut - cyl(2.0, LEV_Z[1] - 1, CORD_Z + 6, x, y))


def bal_tyre() -> Manifold:
    """Printed tyre pressed on a 624 bearing; the line runs in its groove (centre at the origin)."""
    z0, z1 = TYRE_Z
    rg = BAL_R - 0.25                                   # groove bottom; 45 deg sides print without support
    h = TYRE_R - rg
    s = cyl(TYRE_R, z0, CORD_Z - h) + Manifold.cylinder(h, TYRE_R, rg, P.SEG).translate([0, 0, CORD_Z - h])
    s += Manifold.cylinder(h, rg, TYRE_R, P.SEG).translate([0, 0, CORD_Z]) + cyl(TYRE_R, CORD_Z + h, z1)
    return s - cyl(6.5, z0 - 1, z1 + 1)


def bal_rail(i) -> Manifold:
    """Strip screwed to the back of the rear plate: the post under the pulley, the post for the
    ear, and the block for the tension screw at the far end of the spring. Printed flat."""
    r = RAIL[i]
    z0, z1 = RAIL_Z
    cx, cy = BAL_PULLEY[i]
    s = bbox(*r["x"], *r["y"], z0, z1, r=3.0, top=0.8)
    s += ccyl(4.5, z1 - 0.1, TYRE_Z[0], top=0.4, x=cx, y=cy)                  # on the inner race
    px, py = BAL_PILLAR[i]
    s += ccyl(4.0, z1 - 0.1, EAR_Z[0], top=0.4, x=px, y=py)
    b = r["block"]
    s += bbox(*b["x"], *b["y"], z0, CORD_Z + 11.5, r=2.0, top=1.0)
    ex, ey = bal_exit(i)
    cut = cyl(2.2, z0 - 1, TYRE_Z[0] + 1, cx, cy) + hexagon(7.3, z0 - 1, z0 + 3.0, cx, cy)    # M4 axle, head captive
    s += cyl(1.9, EAR_Z[0] - 0.1, EAR_Z[1] - 0.5, px, py)                                      # d14: peg for the ear (it was an M3)
    if i == 0:
        cut += hcyl(2.2, 40.0, "y", (ex, sum(b["y"]) / 2, CORD_Z))                          # M4 tension screw
        yn = b["y"][0] + 4.0
        cut += box(ex - 4.3, ex + 4.3, yn, yn + 3.5, CORD_Z - 4.3, CORD_Z + 20)               # M4 nut, dropped in
    else:
        cut += hcyl(2.2, 40.0, "x", (sum(b["x"]) / 2, ey, CORD_Z))
        xn = b["x"][1] - 7.5
        cut += box(xn, xn + 3.5, ey - 4.3, ey + 4.3, CORD_Z - 4.3, CORD_Z + 20)
        cut += cyl(3.5, z0 - 1, CORD_Z + 20, *CH_SCREW_ACCESS)                               # hex key to the chassis screw
    for x, y in BAL_MOUNTS[i]:
        cut += cyl(1.7, z0 - 1, z1 + 1, x, y) + cyl(3.0, z1 - 3.0, z1 + 1, x, y)
    return s - cut


def bal_ear(i) -> Manifold:
    """Holds the top of the pulley axle; a peg on the post keeps it from turning (plane frame)."""
    cx, cy = BAL_PULLEY[i]
    px, py = BAL_PILLAR[i]
    s = Manifold.hull(ccyl(7.0, *EAR_Z, top=0.6, bottom=0.6, x=cx, y=cy) + ccyl(4.5, *EAR_Z, top=0.6, bottom=0.6, x=px, y=py))
    s += cyl(4.5, TYRE_Z[1] + 0.0, EAR_Z[0] + 0.1, cx, cy)                     # on the inner race
    cut = cyl(2.2, TYRE_Z[1] - 1, EAR_Z[1] + 1, cx, cy) + cyl(2.05, EAR_Z[0] - 1, EAR_Z[1] + 1, px, py)   # d14: on the peg, held by the axle nut
    return s - cut


def bal_frame() -> Manifold:
    """d14: both rails as one L-shaped part, four M3 into the rear plate. They cannot be part
    of the rear plate itself: that prints on its back face, where the rails stand."""
    z0, z1 = RAIL_Z
    return bal_rail(0) + bal_rail(1) + bbox(56.0, 76.0, 340.0, 382.0, z0, z1, r=3.0, top=0.8)


def bal_hardware(i) -> list:
    """Fixed hardware: axle M4 x 30 (head captive in the rail) with its nyloc nut, the 624
    bearing, and the tension screw M4 x 20 with its nut (plane frame)."""
    cx, cy = BAL_PULLEY[i]
    z0 = RAIL_Z[0]
    axle = hexagon(7.0, z0 + 0.1, z0 + 2.9, cx, cy) + cyl(2.0, z0 + 2.9, z0 + 32.9, cx, cy)
    axle += hexagon(7.0, EAR_Z[1], EAR_Z[1] + 5.0, cx, cy) - cyl(2.0, EAR_Z[1] - 1, EAR_Z[1] + 6, cx, cy)
    axle += cyl(2.0, EAR_Z[1], z0 + 32.9, cx, cy)
    brg = cyl(6.5, *TYRE_Z, cx, cy) - cyl(2.0, TYRE_Z[0] - 1, TYRE_Z[1] + 1, cx, cy)
    ex, ey = bal_exit(i)
    dx, dy = BAL_DIR[i]
    h = bal_head_at(i)
    hx, hy = ex + dx * h, ey + dy * h
    screw = hexagon(7.0, -BAL_HEAD, 0.0) + cyl(2.0, 0.0, BAL_SCREW_L)
    if i == 0:
        b = RAIL[0]["block"]
        nut = (hexagon(7.0, 0, 3.2) - cyl(2.0, -1, 5)).rotate([-90, 0, 0]).translate([ex, b["y"][0] + 4.15, CORD_Z])
        screw = screw.rotate([-90, 0, 0]).translate([hx, hy + BAL_HEAD, CORD_Z])
    else:
        b = RAIL[1]["block"]
        nut = (hexagon(7.0, 0, 3.2) - cyl(2.0, -1, 5)).rotate([0, -90, 0]).translate([b["x"][1] - 4.15, ey, CORD_Z])
        screw = screw.rotate([0, -90, 0]).translate([hx - BAL_HEAD, hy, CORD_Z])
    return [(f"bal_axle_{i}", "steel", axle), (f"bal_bearing_{i}", "steel", brg),
            (f"bal_screw_{i}", "steel", screw), (f"bal_nut_{i}", "steel", nut)]


def bal_spring_line(i, phi) -> list:
    """Line from the pin round the pulley to the spring, and the spring (nominal spring with
    no initial tension: length = free length + stretch). Plane frame."""
    a = BAL_NOM["a"][i]
    L, (tx, ty), w = bal_line(i, phi, a)
    px, py = bal_pin_xy(i, phi, a)
    ex, ey = bal_exit(i)
    dx, dy = BAL_DIR[i]
    stretch = max(L - BAL_NOM["L0"][i], 0.0)
    h = bal_head_at(i)
    s_len = BAL_NOM["free"][i] + stretch
    c = h - s_len                                    # line from the exit point to the spring
    sph = lambda x, y: Manifold.sphere(0.5, 10).translate([x, y, CORD_Z])     # noqa: E731
    line = Manifold.hull(sph(px, py) + sph(tx, ty))
    cx, cy = BAL_PULLEY[i]
    r = BAL_R + 0.25
    th0 = math.degrees(math.atan2(ty - cy, tx - cx))
    line += pie(r + 0.5, th0, th0 + math.degrees(w), CORD_Z - 0.5, CORD_Z + 0.5, r_in=r - 0.5).translate([cx, cy, 0])
    sx, sy = ex + dx * c, ey + dy * c
    line += Manifold.hull(sph(ex, ey) + sph(sx, sy))
    tube = cyl(5.0, 0.0, s_len - 0.3) - cyl(4.0, -1, s_len + 1)
    if i == 0:
        spring = tube.rotate([-90, 0, 0]).translate([sx, sy, CORD_Z])
    else:
        spring = tube.rotate([0, -90, 0]).translate([sx, sy, CORD_Z])
    return [(f"cable_bal_{i}", "cable", line), (f"bal_spring_{i}", "steel", spring)]


def bal_items(phi) -> list:
    """Balance parts for both joints at joint angles phi (plane frame)."""
    it = []
    for i in range(2):
        jx, jy = JOINTS[i]
        place = lambda m: m.rotate([0, 0, phi[i]]).translate([jx, jy, 0])     # noqa: E731
        it.append((f"bal_lever_{i}", "print2", place(bal_lever(i))))
        it.append((f"bal_pin_{i}", "steel", place(bal_pin(i, BAL_NOM["a"][i]))))
        it.append((f"bal_tyre_{i}", "print2", bal_tyre().translate([*BAL_PULLEY[i], 0])))
        it.append((f"bal_ear_{i}", "shell2", bal_ear(i)))
        it += bal_hardware(i)
        it += bal_spring_line(i, phi[i])
    it.append(("bal_frame", "shell2", bal_frame()))
    return it


def bal_clearance() -> list:
    """2-D clearances over the whole joint range plus the stop overtravel, for every hole:
    pin nut to the pulley tyre and to the ear post, the line to the ear post, and the lever
    to the other rail strip (they share depth)."""
    out = []
    for i in range(2):
        cx, cy = BAL_PULLEY[i]
        px, py = BAL_PILLAR[i]
        lo, hi = PHI[i]
        worst = dict(tyre=1e9, post=1e9, line_post=1e9, lever_strip=1e9)
        for a in BAL_HOLES:
            for ph in np.linspace(lo - STOP_OVER, hi + STOP_OVER, 61):
                x, y = bal_pin_xy(i, ph, a)
                worst["tyre"] = min(worst["tyre"], math.hypot(x - cx, y - cy) - TYRE_R - 4.1)
                worst["post"] = min(worst["post"], math.hypot(x - px, y - py) - 4.0 - 4.1)
                _, (tx, ty), _ = bal_line(i, ph, a)
                vx, vy = tx - x, ty - y
                t = max(0.0, min(1.0, ((px - x) * vx + (py - y) * vy) / (vx * vx + vy * vy)))
                worst["line_post"] = min(worst["line_post"], math.hypot(x + t * vx - px, y + t * vy - py) - 4.0)
        for ph in np.linspace(lo - STOP_OVER, hi + STOP_OVER, 61):
            for f in np.linspace(0, 1, 15):
                x, y = bal_pin_xy(i, ph, f * BAL_HOLES[-1])
                rr = 10.0 + (6.0 - 10.0) * f
                for j in range(2):
                    (x0, x1), (y0, y1) = RAIL[j]["x"], RAIL[j]["y"]
                    dx_, dy_ = max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)
                    worst["lever_strip"] = min(worst["lever_strip"], math.hypot(dx_, dy_) - rr)
        out.append(dict(joint=("lower", "upper")[i], **{f"{k}_mm": round(v, 1) for k, v in worst.items()}))
    return out


# ================================================================ assembly
MOUNT = 90.0                           # the tower sits this far round on the base at yaw 0: its reach (tower x) points to the front, +y (d8)


def place_tower(m: Manifold, theta: float) -> Manifold:
    return m.rotate([0, 0, theta + MOUNT])


def arm_items(xy, gim=(0.0, 0.0, 0.0)):
    """Arm parts in the plane frame for the handle at plane xy, gimbal angles gim (A, B, C)."""
    q, A, B, P_, phi, psi = pose(xy)
    it = []
    it.append(("proximal_lower", "print3", proximal(0, phi[0])))
    it.append(("proximal_upper", "print3", proximal(1, phi[1])))
    for i in range(2):
        it.append((f"clamp_bolt_{i}", "steel", prox_clamp_bolts(*LAY_A).rotate([0, 0, phi[i]]).translate([*JOINTS[i], 0])))
    it.append(("distal_lower", "print4", distal_low(B[0], P_, psi[0])))
    it.append(("distal_upper", "print4", distal_up(B[1], P_, psi[1])))
    link = psi[0] - PSI_REF                    # distal_low turned from its angle at the workspace centre
    for n, mat, m in gimbal_items(*gim):
        it.append((n, mat, to_plane_g(m.rotate([0, 0, link]), P_)))
    it.append(("elbow_spacer", "print3", elbow_spacer(B[1])))
    for k, b in enumerate(B):
        for z in (LAY_A[0], LAY_A[1] - P.BRG_W):
            it.append((f"bearing_elbow_{k}_{int(z)}", "steel", bearing(b, z)))
    for z in (LAY_C[0], LAY_C[1] - P.BRG_W):
        it.append((f"bearing_handle_{int(z)}", "steel", bearing(P_, z)))
    it.append(("pin_washer_lower", "print3", pin_washer(B[0], LAY_A[0])))
    it.append(("pin_washer_upper", "print3", pin_washer(B[1], LAY_A[0])))
    it.append(("pin_washer_handle", "print3", pin_washer(P_, LAY_B[0])))
    for k, b in enumerate(B):                                     # d13: washers that d12 left out
        it.append((f"thin_washer_elbow_{k}", "print3", pin_washer(b, LAY_A[1] + 0.8, 0.8)))
    it.append(("thin_washer_handle", "print3", pin_washer(P_, LAY_C[0], 0.8)))
    it.append(("bolt_elbow_lower", "steel", m8(B[0], LAY_B[0], LAY_A[1] + 0.8)))
    it.append(("bolt_elbow_upper", "steel", m8(B[1], LAY_C[0], LAY_A[1] + 0.8)))
    return it, (q, A, B, P_, phi, psi)


def tower_items(phi):
    """Parts that turn with the tower and do not depend on the handle, plane frame."""
    it = [("chassis_front", "shell2", chassis_front()), ("chassis_rear", "shell2", chassis_rear()),
          ("tower_cover", "shell", tower_cover())]
    for i in range(2):
        jx, jy = JOINTS[i]
        it.append((f"sector_{i}", "print", sector(i).rotate([0, 0, phi[i]]).translate([jx, jy, 0])))
        it.append((f"shaft_{i}", "steel", shaft(i, phi[i])))
        for z in ARM_BRG:
            it.append((f"bearing_base_{i}_{int(z)}", "steel", bearing((jx, jy), z)))
        it.append((f"pin_washer_base_{i}", "print3", pin_washer((jx, jy), LEV_HUB[0])))   # d13: between the rear inner race and the lever hub
        mx, my = MOTORS[i]
        f = F_LOW if i == 0 else F_UP
        it.append((f"motor_{i}", "motor", motor(f).translate([mx, my, 0])))
        it.append((("motor_cup", "upper_cup")[i], "shell2", (motor_cup, upper_cup)[i]()))
        it.append((f"drum_{i}", "print2", drum(f, track(i)).translate([mx, my, 0])))
        it.append((f"magnet_m{i}", "steel", enc_magnet(i)))
        it += enc_items(i)
        it.append((f"cable_drum_{i}", "cable", cable_on_drum(i)))
        it.append((f"cable_sector_{i}", "cable", cable_on_sector(i, phi[i])))
    return it + bal_items(phi)


def base_items(theta, lid=True, enc=None):
    """`enc` shows the yaw encoder board, which hangs under the lid (default: with the lid)."""
    it = [("base_tray", "shell", base_tray()), ("base_skirt", "shell", base_skirt()), ("base_pad", "cable", base_pad())]
    if lid:
        it.append(("base_lid", "shell", base_lid()))
    it.append(("yaw_sector", "print", yaw_sector().rotate([0, 0, theta])))
    it.append(("yaw_shaft", "steel", yaw_shaft(theta)))
    for z in YAW_BRG:
        it.append((f"bearing_yaw_{int(z)}", "steel", cyl(P.BRG_OD / 2, z, z + P.BRG_W) - cyl(4, z - 1, z + 8)))
    it.append(("yaw_collar", "print3", yaw_collar().rotate([0, 0, theta])))
    it.append(("ballast_plate", "steel", ballast_plate()))
    it.append(("ballast_counterweight", "steel", counterweight()))
    it.append(("motor_yaw", "motor", motor(F_YAW, toward=-1).translate([*YAW_MOTOR, 0])))
    it.append(("drum_yaw", "print2", yaw_drum()))
    it.append(("magnet_m2", "steel", enc_magnet(2)))
    if lid if enc is None else enc:
        it += enc_items(2)
    it.append(("cable_yaw", "cable", yaw_cable(theta)))
    for k, at in enumerate(BTS_AT):
        pcb, sink = P.bts_model(*at)
        it += [(f"bts7960_{k}", "pcb", pcb), (f"bts7960_sink_{k}", "alu", sink)]
    w, d = P.ESP_PCB[0], P.ESP_PCB[1]                  # board, and the module 3 mm in from the edges
    esp = P.board(w, d, P.PCB_T, P.BOARD_Z) + P.board(w - 6, d - 6, 3.0, P.BOARD_Z + P.PCB_T)
    it.append(("esp32", "pcb2", esp.translate([*ESP_AT, 0])))
    it.append(("e_stop", "estop", estop_model()))
    return it


def assembly(xy=None, theta=0.0, lid=True, cover=True, gim=(0.0, 0.0, 0.0)):
    """Everything in the world frame. xy = handle in the plane frame (default: workspace centre),
    gim = gimbal angles A, B, C in degrees."""
    xy = xy if xy is not None else (XJ + WS_C, ZM)
    arms, st = arm_items(xy, gim)
    phi = st[4]
    out = []
    for n, mat, m in tower_items(phi) + arms:
        if n == "tower_cover" and not cover:
            continue
        out.append((n, mat, place_tower(to_tower(m), theta)))
    out.append(("pedestal", "shell", place_tower(pedestal(), theta)))
    out += base_items(theta, lid)
    return out, st


# ================================================================ printable parts
PRINTED = {
    # name: (builder in the frame it is printed in, quantity, rotation for printing)
    "chassis_front": (chassis_front, 1, None),
    "chassis_rear": (chassis_rear, 1, [180, 0, 0]),
    "tower_cover": (tower_cover, 1, [180, 0, 0]),
    "pedestal": (pedestal, 1, [180, 0, 0]),
    "motor_cup": (lambda: motor_cup().translate([-MOTORS[0][0], -MOTORS[0][1], 0]), 1, None),
    "upper_cup": (lambda: upper_cup().translate([-MOTORS[1][0], -MOTORS[1][1], 0]), 1, None),
    "sector_lower": (lambda: sector(0), 1, None),
    "sector_upper": (lambda: sector(1), 1, None),
    "drum": (lambda: drum(F_LOW, track(0)), 3, [180, 0, 0]),
    "proximal": (lambda: proximal(0, 0.0).translate([-XJ, -ZL, 0]), 2, None),
    "distal_lower": (lambda: distal_low((0, 0), (L2, 0), 0), 1, [0, 0, 45]),      # diagonal: 320 mm long, disc on top
    "distal_upper": (lambda: distal_up((0, 0), (L2, 0), 0), 1, [0, 0, 45]),
    "a_yoke": (a_yoke, 1, [-90, 0, 0]),                                  # plate top face on the bed
    "inner_yoke": (inner_yoke, 1, None),                               # flat side on the bed
    "stylus": (stylus, 1, [0, -90, 0]),                                # standing, front face down
    "stylus_plug": (stylus_plug, 1, [0, 90, 0]),
    "enc_cap": (lambda: enc_cap(0.0), 3, [180, 0, 0]),
    "magnet_holder": (lambda: magnet_holder(0.0), 3, [180, 0, 0]),
    "pin_washer": (lambda: pin_washer((0, 0), 1.0), 8, None),
    "yaw_collar": (yaw_collar, 1, None),                               # d14: printed, it was bought
    "pin_washer_thin": (lambda: pin_washer((0, 0), 0.8, 0.8), 3, None),
    "fit_gauge": (fit_gauge, 1, None),                                 # d13: print it first
    "elbow_spacer": (lambda: elbow_spacer((0, 0)), 1, None),
    "bal_lever_lower": (lambda: bal_lever(0), 1, None),                # front face down
    "bal_lever_upper": (lambda: bal_lever(1), 1, None),
    "bal_tyre": (bal_tyre, 2, None),
    "bal_frame": (bal_frame, 1, None),                                 # d14: both rails in one
    "bal_ear_lower": (lambda: bal_ear(0), 1, [180, 0, 0]),
    "bal_ear_upper": (lambda: bal_ear(1), 1, [180, 0, 0]),
    "base_tray": (base_tray, 1, None),
    "base_skirt": (base_skirt, 1, None),                               # lip down
    "base_lid": (base_lid, 1, [180, 0, 0]),
    "yaw_sector": (yaw_sector, 1, [180, 0, 0]),
}


def to_trimesh(m) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts), process=True)


# ================================================================ checks
KT, MOTOR_FRICTION, CAPSTAN_EFF = 0.030, 0.0135, 0.90     # RS-775 24 V, see DESIGN.md
STALL = 0.72
G = 9.81
DESK = box(-500, 500, -500, 700, -PLATE_T - PAD_T - 10, -PLATE_T - PAD_T)    # desk top under the rubber pad
NOT_SOLID = ("cable",)


def overlaps(items, limit=0.5):
    solids = [(n, m, m.bounding_box()) for n, _, m in items if not n.startswith(NOT_SOLID)]
    bad = []
    for k, (na, ma, ba) in enumerate(solids):
        for nb, mb, bb in solids[k + 1:]:
            if any(ba[j] > bb[j + 3] or bb[j] > ba[j + 3] for j in range(3)):
                continue
            v = (ma ^ mb).volume()
            if v > limit:
                bad.append((round(v, 1), na, nb))
    return sorted(bad, reverse=True)


def sweep(n=7, yaws=(YAW[0], 0.0, YAW[1])) -> dict:
    """Handle on an n x n grid over the workspace, at each yaw angle, with the desk top."""
    worst, hits = {}, 0
    for th in yaws:
        for xy in workspace_grid(n):
            items, _ = assembly(xy, th)
            items.append(("desk", "plywood", DESK))
            for v, a, b in overlaps(items):
                hits += 1
                key = f"{a} / {b}"
                if v > worst.get(key, (0,))[0]:
                    worst[key] = (v, [round(xy[0]), round(xy[1])], th)
    return dict(poses=len(workspace_grid(n)) * len(yaws), yaw_deg=list(yaws), colliding_pairs=hits,
                worst={k: dict(mm3=v[0], handle_plane_mm=v[1], yaw_deg=v[2]) for k, v in worst.items()})


PLANE_DESK = box(-500, 500, -PLATE_T - PAD_T - 10, -PLATE_T - PAD_T, -500, 500)   # the desk top in the plane frame (plane y = height)


def gimbal_sweep(n=3, angles_a=(-110.0, -55.0, 0.0, 55.0, 110.0), angles_b=(-70.0, -35.0, 0.0, 35.0, 70.0)) -> dict:
    """Gimbal at the corners of its range, at n x n handle positions: against the arms,
    the chassis front, the cover and the desk (plane frame, any yaw)."""
    fixed = [("chassis_front", "", chassis_front()), ("tower_cover", "", tower_cover()), ("desk", "", PLANE_DESK)]
    worst, hits, poses = {}, 0, 0
    for xy in workspace_grid(n):
        for a in angles_a:
            for b in angles_b:
                items, _ = arm_items(xy, (a, b, 0.0))
                poses += 1
                for v, na, nb in overlaps(items + fixed):
                    hits += 1
                    key = f"{na} / {nb}"
                    if v > worst.get(key, (0,))[0]:
                        worst[key] = (v, [round(xy[0]), round(xy[1])], a, b)
    return dict(poses=poses, gimbal_A_deg=list(angles_a), gimbal_B_deg=list(angles_b), colliding_pairs=hits,
                worst={k: dict(mm3=v[0], handle_plane_mm=v[1], A=v[2], B=v[3]) for k, v in worst.items()})


HAND = dict(r=45.0, x=(5.0, 75.0))      # a fist round the stylus, for the clearance check


def hand_sweep(n=5, angles_a=(-110.0, -55.0, 0.0, 55.0, 110.0), angles_b=(-70.0, 0.0, 70.0)) -> dict:
    """The gimbal with a fist round the stylus, at n x n handle positions and every gimbal
    corner: against the tower, the pedestal and the arms, and at both ends of the yaw range
    against the base and the desk. d7 puts the hand beside the tower and near the base."""
    gnames = {n for n, _, _ in gimbal_items()}
    fist = to_g_c(cyl(HAND["r"], -HAND["x"][1], -HAND["x"][0]))
    shapes = {}
    for a in angles_a:
        for b in angles_b:
            g = fist.rotate([0, b, 0]).rotate([0, 0, a])
            for nm, _, m in gimbal_items(a, b, 0.0):
                if not nm.startswith(NOT_SOLID):
                    g += m
            shapes[(a, b)] = g
    fixed = [("chassis_front", chassis_front()), ("tower_cover", tower_cover())]
    ped = pedestal()
    base = [(nm, m) for nm, _, m in base_items(0.0) if nm in ("base_tray", "base_lid", "base_skirt", "estop_cup", "e_stop")]
    base.append(("desk", DESK))
    worst, hits, poses = {}, 0, 0

    def note(key, v, xy, a, b, th=None):
        nonlocal hits
        if v > 0.5:
            hits += 1
            if v > worst.get(key, (0,))[0]:
                worst[key] = (round(v, 1), [round(xy[0]), round(xy[1])], a, b, th)

    def shared(p, q):
        bp, bq = p.bounding_box(), q.bounding_box()
        if any(bp[j] > bq[j + 3] or bq[j] > bp[j + 3] for j in range(3)):
            return 0.0
        return (p ^ q).volume()

    for xy in workspace_grid(n):
        items, st = arm_items(xy)
        link = st[5][0] - PSI_REF
        others = fixed + [(nm, m) for nm, _, m in items if nm not in gnames and not nm.startswith(NOT_SOLID)]
        others += [(nm, m) for nm, _, m in bal_items(st[4]) if not nm.startswith(NOT_SOLID)]
        for (a, b), g0 in shapes.items():
            poses += 1
            g = to_plane_g(g0.rotate([0, 0, link]), st[3])
            for nm, m in others:
                note(f"hand / {nm}", shared(g, m), xy, a, b)
            gt = to_tower(g)
            note("hand / pedestal", shared(gt, ped), xy, a, b)
            for th in YAW:
                gw = place_tower(gt, th)
                for nm, m in base:
                    note(f"hand / {nm}", shared(gw, m), xy, a, b, th)
    return dict(poses=poses, hand_radius_mm=HAND["r"], yaw_deg=list(YAW), colliding_pairs=hits,
                worst={k: dict(mm3=v[0], handle_plane_mm=v[1], A=v[2], B=v[3], yaw_deg=v[4]) for k, v in worst.items()})


def must_collide() -> list:
    out = []

    def add(name, v, note):
        out.append(dict(test=name, blocked=bool(v > 0.05), note=f"shared volume {v:.1f} mm3 ({note})"))

    front, rear, lid = chassis_front(), chassis_rear(), base_lid()
    for i, fixed in ((0, front), (1, rear)):
        lo, hi = PHI[i]
        jx, jy = JOINTS[i]
        for over in (0.0, 6.0, 15.0):
            vs = [(sector(i).rotate([0, 0, ph]).translate([jx, jy, 0]) ^ fixed).volume() for ph in (lo - over, hi + over)]
            name = f"{'lower' if i == 0 else 'upper'} joint {over:.0f} deg past its range"
            if over == 0.0:
                out.append(dict(test=name + " (must NOT touch)", blocked=bool(max(vs) <= 0.05),
                                note=f"shared volume {max(vs):.1f} mm3"))
            else:
                add(name, min(vs), "d14: the edge of the sector against the block, the smaller of the two ends")
    ys = yaw_sector()
    for over in (0.0, 6.0, 15.0):
        vs = [(ys.rotate([0, 0, th]) ^ lid).volume() for th in (YAW[0] - over, YAW[1] + over)]
        name = f"yaw {over:.0f} deg past +-{YAW[1]:.0f}"
        if over == 0.0:
            out.append(dict(test=name + " (must NOT touch)", blocked=bool(max(vs) <= 0.05), note=f"shared volume {max(vs):.1f} mm3"))
        else:
            add(name, min(vs), "d14: the edge of the yaw sector against the block under the lid, the smaller of the two ends")
    chassis = front + rear
    cover = tower_cover()
    for d in ((1.0, 0, 0), (-1.0, 0, 0), (0, -1.0, 0)):
        add(f"cover shifted {d} mm against the chassis", (chassis ^ cover.translate(list(d))).volume(), "0.3 mm gap")
    # d14: the cover is held by lugs and a detent, the chassis halves by a lap, the boards and caps by snaps
    add("cover lifted 1 mm", (chassis ^ cover.translate([0, 1.0, 0])).volume(), "its ribs are 0.2 mm under the chassis lugs")
    add("cover pulled 2 mm back", (chassis ^ cover.translate([0, 0, 2.0])).volume(), "its ridges are 0.2 mm in front of the chassis ridges")
    v = max((chassis ^ cover.translate([0, float(dy), COVER_SLIDE])).volume() for dy in range(0, 255, 5))
    out.append(dict(test=f"cover {COVER_SLIDE:.0f} mm back, on its way down in 5 mm steps from 250 mm up (must NOT touch)",
                    blocked=bool(v <= 0.05), note=f"largest shared volume {v:.1f} mm3"))
    v = max(((pedestal() + to_tower(chassis)) ^ to_tower(cover.translate([0, 0, float(dz)]))).volume() for dz in (COVER_SLIDE, 7.0))
    out.append(dict(test="cover on the pedestal, before it meets the ridges (must NOT touch)", blocked=bool(v <= 0.05),
                    note=f"largest shared volume {v:.1f} mm3"))
    for d in ((1.0, 0, 0), (0, 1.0, 0)):
        add(f"rear half of the chassis shifted {d} mm against the front half", (front ^ rear.translate(list(d))).volume(),
            "the lap round the wall and the four dowels")
    for k in range(3):
        host = front if k < 2 else lid
        add(f"{ENC_NAMES[k]} motor board 1 mm off its seat", (enc_place(menc_board().translate([0, 0, -1.0]), k) ^ host).volume(),
            "the fixed lip and the latch are 0.15 mm over the board")
    cap, brd = enc_cap(0.0), enc_board(0.0)
    add("gimbal board 1 mm off its seat in the cap", (brd.translate([0, 0, -1.0]) ^ cap).volume(), "the fixed lip and the latch")
    v = (brd ^ cap).volume()
    out.append(dict(test="gimbal board at home in the cap (must NOT touch)", blocked=bool(v <= 0.5), note=f"shared volume {v:.2f} mm3"))
    ayk, iyk = a_yoke(), inner_yoke()
    for ax, h0, tg, part, flip in (("A", GA_H0, to_g_a, ayk, True), ("B", GB_H0, to_g_b, ayk, False), ("C", GC_H0, to_g_c, iyk, False)):
        c = enc_cap(h0).rotate([0, 0, 180]) if flip else enc_cap(h0)
        add(f"cap {ax} lifted 1 mm off its hub", (tg(c.translate([0, 0, 1.0])) ^ part).volume(), "the hook is 0.3 mm under its notch")
        v = (tg(c) ^ part).volume()
        out.append(dict(test=f"cap {ax} at home on its hub (must NOT touch)", blocked=bool(v <= 0.05), note=f"shared volume {v:.2f} mm3"))
    # gimbal stops: the A yoke web against the blocks on the disc, the inner yoke leg against the plate
    xy = (XJ + WS_C, ZM)
    _, _, Bq, P_, _, psi = pose(xy)
    du, ay = distal_low(Bq[0], P_, psi[0]), a_yoke()
    iy = inner_yoke()
    for ax, (lo, hi) in (("A", GIMBAL["A"]), ("B", GIMBAL["B"])):
        for over in (0.0, 3.0, 6.0):
            if ax == "A":
                v = max((to_plane_g(ay.rotate([0, 0, a]), P_) ^ du).volume() for a in (lo - over, hi + over))
                what = "A yoke web against the block on the distal_low disc"
            else:
                v = max((iy.rotate([0, b, 0]) ^ ay).volume() for b in (lo - over, hi + over))
                what = "inner yoke arm against the block under the A yoke plate"
            name = f"gimbal {ax} {over:.0f} deg past +-{hi:.0f}"
            if over == 0.0:
                out.append(dict(test=name + " (must NOT touch)", blocked=bool(v <= 0.05), note=f"shared volume {v:.1f} mm3"))
            elif over == 6.0:
                add(name, v, what)
    for k in range(3):                                   # d12: the drum must reach the board if it sits 1.5 mm too far out
        if k < 2:
            f = F_LOW if k == 0 else F_UP
            turning = drum(f, track(k)).translate([*MOTORS[k], 0]) + enc_magnet(k)
            turning = turning.translate([0, 0, -1.5])
        else:
            turning = (yaw_drum() + enc_magnet(k)).translate([0, 0, 1.5])
        fixed = enc_items(k)[0][2] + (front if k < 2 else lid)
        add(f"{ENC_NAMES[k]} drum 1.5 mm toward its encoder board", (turning ^ fixed).volume(),
            "1.25 mm to the lips that hold the board, 1.5 mm from the magnet to the chip")
    # d13: every bearing stands on a shoulder, and the parts that set the play reach the inner races
    tray, pedm = base_tray(), pedestal()
    seats = []
    for i, (jx, jy) in enumerate(JOINTS):
        seats += [(f"arm shaft {i} front bearing", front, bearing((jx, jy), ARM_BRG[0]), (0, 0, 1.0)),
                  (f"arm shaft {i} rear bearing", rear, bearing((jx, jy), ARM_BRG[1]), (0, 0, -1.0))]
    seats += [("yaw lower bearing", tray, bearing((0, 0), YAW_BRG[0]), (0, 0, 1.0)),
              ("yaw upper bearing", lid, bearing((0, 0), YAW_BRG[1]), (0, 0, -1.0))]
    for name, part, brg, d in seats:
        add(f"{name} 1 mm past its shoulder", (part ^ brg.translate(list(d))).volume(), "1 mm ring under the outer ring")
        race = brg ^ cyl(6.3, -500, 500, *[float(v) for v in to_trimesh(brg).centroid[:2]])
        v = (part ^ race).volume()
        out.append(dict(test=f"{name}: housing against the inner race (must NOT touch)", blocked=bool(v <= 0.05),
                        note=f"shared volume {v:.1f} mm3"))
    add("pedestal 0.5 mm down on the upper yaw bearing", (pedm.translate([0, 0, -0.5]) ^ bearing((0, 0), YAW_BRG[1])).volume(),
        "its hub stands on the inner race")
    v = (pedm.translate([0, 0, -0.5]) ^ lid).volume()
    out.append(dict(test="pedestal 0.5 mm down against the lid (must NOT touch)", blocked=bool(v <= 0.05), note=f"shared volume {v:.1f} mm3"))
    jx, jy = JOINTS[0]
    add("proximal hub 0.5 mm inward on the front bearing",
        (proximal(0, 0.0).translate([0, 0, 0.5]) ^ bearing((jx, jy), ARM_BRG[0])).volume(), "its shoulder is on the inner race")
    lev = bal_lever(0).translate([jx, jy, 0])
    add("balance lever hub 1.5 mm forward on the rear bearing", (lev.translate([0, 0, -1.5]) ^ bearing((jx, jy), ARM_BRG[1])).volume(),
        "a 1 mm printed washer is between them")
    add("yaw collar 0.5 mm up on the lower yaw bearing", (yaw_collar().translate([0, 0, 0.5]) ^ bearing((0, 0), YAW_BRG[0])).volume(),
        "d14: its boss is on the inner race")
    v = (yaw_collar() ^ (bearing((0, 0), YAW_BRG[0]) - cyl(6.3, -5, 40))).volume() + (yaw_collar() ^ tray).volume()
    out.append(dict(test="yaw collar against the outer ring and the tray (must NOT touch)", blocked=bool(v <= 0.05),
                    note=f"shared volume {v:.1f} mm3"))
    ped = to_tower(chassis)
    for d in ((0, 0, -0.5),):
        add("chassis pushed 0.5 mm down into the pedestal", (ped.translate(list(d)) ^ pedestal()).volume(), "it stands on the top plate")
    return out


def _mass(name, m) -> float:
    v = m.volume()
    if name.startswith(("bearing", "bal_bearing")):
        return v * 7.85e-3 * 0.65
    if name.startswith(("bolt", "nut", "magnet_g", "magnet_m", "clamp_bolt", "cap_screw", "shaft", "yaw_shaft", "bal_pin", "bal_axle",
                        "bal_screw", "bal_nut", "bal_spring", "ballast")):
        return v * 7.85e-3
    if name.startswith("motor"):
        return 350.0
    if name.startswith("base_pad"):
        return v * 1.2e-3
    if name.startswith(("bts7960", "esp32", "e_stop", "cable", "encoder")):
        return v * 1.5e-3 * 0.3
    return v * 1.24e-3 * 0.6                              # printed parts, walls plus 25 % infill


def arm_energy(xy) -> float:
    items, _ = arm_items(xy)
    u = 0.0
    for n, _, m in items:
        tm = to_trimesh(m)
        u += _mass(n, m) / 1000 * G * tm.center_mass[1] / 1000     # plane y is height
    return u


def force_map(n=9) -> dict:
    """Joint and motor torque for 10 N in any direction in the arm plane plus the weight of
    the arms, and the yaw torque for 10 N sideways at the handle, over the workspace."""
    h = 1e-3
    rows = []
    grid = workspace_grid(n)
    lines = np.zeros((2, len(BAL_HOLES), 2, len(grid)))     # joint, hole, (L, dL/dq), grid point
    for g, xy in enumerate(grid):
        q = FB.ik(plane_to_sim(xy))
        J = FB.jacobian(q)
        tau_f = F_TARGET * np.linalg.norm(J, axis=0)        # worst direction, per joint
        tau_g = np.zeros(2)
        for i in range(2):
            dq = np.zeros(2)
            dq[i] = h
            xp, xm = sim_to_plane(FB.fk(q + dq)), sim_to_plane(FB.fk(q - dq))
            up = arm_energy(xp)
            dn = arm_energy(xm)
            tau_g[i] = (up - dn) / (2 * h)
            ph0, php, phm = pose(xy)[4][i], pose(xp)[4][i], pose(xm)[4][i]
            for k, a in enumerate(BAL_HOLES):
                lines[i, k, 0, g] = bal_line(i, ph0, a)[0]
                lines[i, k, 1, g] = (bal_line(i, php, a)[0] - bal_line(i, phm, a)[0]) / (2 * h)
        rows.append((xy, tau_f, tau_g))
    tj = np.array([np.abs(r[1]) + np.abs(r[2]) for r in rows])
    tg = np.array([np.abs(r[2]) for r in rows])
    G = np.array([r[2] for r in rows]).T                    # gravity torque per joint and grid point [N m]
    bal = balance(G, lines)
    tb = np.array([bal["nominal"][i]["torque_left"] for i in range(2)]).T
    tjb = np.array([np.abs(r[1]) for r in rows]) + np.abs(tb)
    tm = tj / (RATIO_P * CAPSTAN_EFF) + MOTOR_FRICTION
    # yaw: the force acts at the gimbal centre, beside the arm plane
    hand_depth = GC_DEPTH                                  # force goes in at the gimbal centre
    radii = [math.hypot(xy[0], Y0 - hand_depth) for xy in workspace_grid(n)]
    ty = F_TARGET * max(radii) / 1000
    tmy = ty / (RATIO_Y * CAPSTAN_EFF) + MOTOR_FRICTION
    k = int(np.argmax(tj.max(axis=1)))
    return dict(
        grid=f"{n} x {n} less the cut corner, {len(grid)} points", force_N=F_TARGET,
        joint_torque_worst_Nm=round(float(tj.max()), 2),
        joint_torque_from_gravity_worst_Nm=round(float(tg.max()), 2),
        worst_at_plane_mm=[round(v) for v in rows[k][0]],
        motor_torque_worst_Nm=round(float(tm.max()), 3),
        motor_current_worst_A=round(float(tm.max() / KT), 1),
        motor_current_gravity_only_worst_A=round(float((tg / (RATIO_P * CAPSTAN_EFF) + MOTOR_FRICTION).max() / KT), 1),
        with_springs=dict(
            joint_torque_from_gravity_worst_Nm=round(float(np.abs(tb).max()), 3),
            motor_current_gravity_only_worst_A=round(float((np.abs(tb) / (RATIO_P * CAPSTAN_EFF) + MOTOR_FRICTION).max() / KT), 2),
            motor_current_worst_A=round(float((tjb / (RATIO_P * CAPSTAN_EFF) + MOTOR_FRICTION).max() / KT), 1),
            note="nominal springs of force.balance.nominal; motor friction alone is 0.45 A"),
        balance=dict(nominal=[{k: v for k, v in b.items() if k != "torque_left"} for b in bal["nominal"]],
                     table=bal["table"]),
        stall_fraction=round(float(tm.max() / STALL), 2),
        yaw_reach_mm=round(max(radii)), yaw_torque_Nm=round(ty, 2),
        yaw_motor_torque_Nm=round(tmy, 3), yaw_motor_current_A=round(tmy / KT, 1),
        ratios=dict(pitch=round(RATIO_P, 2), yaw=round(RATIO_Y, 2)),
    )


def _bal_fit(g, L, dL, k):
    """Preload (L0) that leaves the least gravity torque for spring rate k [N/mm]; the line
    must stay tight (L >= L0)."""
    from scipy.optimize import minimize_scalar  # noqa: E402

    def left(L0):
        return g + k * (L - L0) * dL / 1000
    r = minimize_scalar(lambda L0: np.abs(left(L0)).max(), bounds=(L.min() - 400, L.min()), method="bounded")
    return r.x, left(r.x)


def balance(G, lines) -> dict:
    """Spring balance: the nominal setting, and for spring rates from 0.3 to 1.2 N/mm the hole
    that leaves the least weight on each motor."""
    def cur(t):
        return (abs(t) / (RATIO_P * CAPSTAN_EFF) + MOTOR_FRICTION) / KT
    nominal = []
    for i in range(2):
        k, a = BAL_NOM["k"][i], BAL_NOM["a"][i]
        h = BAL_HOLES.index(a)
        L, dL = lines[i, h]
        L0, left = _bal_fit(G[i], L, dL, k)
        F = k * (L - L0)
        nominal.append(dict(joint=("lower", "upper")[i], hole_mm=a, k_N_per_mm=k, L0_mm=round(float(L0), 1),
                            gravity_torque_left_worst_Nm=round(float(np.abs(left).max()), 3),
                            line_force_N=[round(float(F.min())), round(float(F.max()))],
                            line_travel_mm=round(float(L.max() - L.min()), 1), torque_left=left))
    table = []
    for k in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2):
        row = dict(k_N_per_mm=k)
        for i in range(2):
            best = None
            for h, a in enumerate(BAL_HOLES):
                L, dL = lines[i, h]
                L0, left = _bal_fit(G[i], L, dL, k)
                r = float(np.abs(left).max())
                if best is None or r < best[0]:
                    F = k * (L - L0)
                    best = (r, a, F)
            r, a, F = best
            row[("lower", "upper")[i]] = dict(hole_mm=a, gravity_torque_left_Nm=round(r, 3), current_A=round(cur(r), 2),
                                              line_force_N=[round(float(F.min())), round(float(F.max()))],
                                              stretch_without_initial_tension_mm=round(float(F.max() / k)))
        table.append(row)
    return dict(nominal=nominal, table=table)


def tipping() -> dict:
    """Centre of pressure on the desk for 10 N at the hand: pressed down, lifted, and pushed
    level in eight directions, at every handle position of a grid and five yaw angles. The
    base stays where it is; the tower turns, and the arms and the gimbal move with the
    handle. The margin is the distance from the centre of pressure to the edge of the rubber
    pad (its convex hull); negative means the unit tips."""
    from scipy.spatial import ConvexHull  # noqa: E402

    def lump(items):                                   # mass [g] and mass * xy of a list of parts
        m, c = 0.0, np.zeros(2)
        for n, _, part in items:
            mm = _mass(n, part)
            m += mm
            c += mm * to_trimesh(part).center_mass[:2]
        return m, c

    mb, cb = lump(base_items(0.0))                                   # world frame
    centre = (XJ + WS_C, ZM)
    fixed = [(n, mat, to_tower(m)) for n, mat, m in tower_items(pose(centre)[4])] + [("pedestal", "shell", pedestal())]
    mf, cf = lump(fixed)                                             # tower frame
    grid = workspace_grid(5)
    arms = {xy: lump([(n, mat, to_tower(m)) for n, mat, m in arm_items(xy)[0]]) for xy in grid}
    ma = arms[grid[0]][0]
    M = mb + mf + ma
    W = M / 1000 * G
    foot = np.asarray(to_trimesh(base_outline(0, 1, grow=-PAD_IN)).vertices)[:, :2]      # it stands on the rubber pad
    hull = foot[ConvexHull(foot).vertices]

    def margin(pt):
        d = []
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):
            e = b - a
            nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            d.append(-(pt - a) @ nrm)
        return min(d)

    def turn(deg):
        a = math.radians(deg)
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    r2 = math.sqrt(0.5)
    by_case, worst, cgs = {}, (1e9, None), []
    for th in (YAW[0], YAW[0] / 2, 0.0, YAW[1] / 2, YAW[1]):
        R = turn(th + MOUNT)
        for xy in grid:
            cg = (cb + R @ (cf + arms[xy][1])) / M
            cgs.append(cg)
            Hh = R @ np.array([xy[0], Y0 - GC_DEPTH])
            z = xy[1] + PLATE_T + PAD_T                              # height of the hand above the desk
            ur = Hh / np.linalg.norm(Hh)
            ut = np.array([-ur[1], ur[0]])
            cases = [("10 N down", (W * cg + F_TARGET * Hh) / (W + F_TARGET)),
                     ("10 N up", (W * cg - F_TARGET * Hh) / (W - F_TARGET))]
            for name, u in (("10 N away from the tower", ur), ("10 N toward the tower", -ur),
                            ("10 N sideways", ut), ("10 N sideways", -ut),
                            ("10 N diagonal", r2 * (ur + ut)), ("10 N diagonal", r2 * (ur - ut)),
                            ("10 N diagonal", r2 * (-ur + ut)), ("10 N diagonal", r2 * (-ur - ut))):
                cases.append((name, cg + F_TARGET * z / W * u))
            for name, cop in cases:
                mg = margin(cop)
                info = dict(margin_mm=round(float(mg), 1), handle_plane_mm=[round(v) for v in xy], yaw_deg=th)
                if mg < by_case.get(name, dict(margin_mm=1e9))["margin_mm"]:
                    by_case[name] = info
                if mg < worst[0]:
                    worst = (mg, dict(case=name, handle_plane_mm=[round(v) for v in xy], yaw_deg=th))
    cgs = np.array(cgs)
    cg0 = (cb + turn(MOUNT) @ (cf + arms[min(grid, key=lambda q: abs(q[0] - centre[0]) + abs(q[1] - centre[1]))][1])) / M
    return dict(mass_kg=round(M / 1000, 2), turning_mass_kg=round((mf + ma) / 1000, 2),
                cg_world_mm=[round(float(v), 1) for v in cg0],
                cg_sideways_range_mm=[round(float(cgs[:, 0].min()), 1), round(float(cgs[:, 0].max()), 1)],
                cg_front_back_range_mm=[round(float(cgs[:, 1].min()), 1), round(float(cgs[:, 1].max()), 1)],
                support_mm=dict(front=round(float(hull[:, 1].max()), 1), back=round(float(hull[:, 1].min()), 1),
                                half_width=round(float(hull[:, 0].max()), 1)),
                worst_margin_mm=round(float(worst[0]), 1), worst=worst[1], by_case=by_case,
                stable_without_clamp=bool(worst[0] > 0),
                ballast_plate_kg=round(ballast_plate().volume() * STEEL / 1000, 2),
                note="world x is sideways (the arms are at -x), world y is front (+) and back (-); "
                     "negative margin: the centre of pressure leaves the pad and the unit tips")


def workspace_volume() -> Manifold:
    """The space the gimbal centre reaches, world frame: the workspace profile turned about
    the yaw axis over the yaw range (the frustum of the unit)."""
    from manifold3d import CrossSection  # noqa: E402
    m = Manifold.revolve(CrossSection([workspace_profile(24)]), 160, YAW[1] - YAW[0])
    return m.rotate([0, 0, YAW[0] + MOUNT])


def _low_arm(xy, ztop):
    """The arm parts below ztop for the handle at plane xy, one solid, tower frame."""
    slab = box(-700, 800, -700, 700, -60, ztop)
    out = Manifold()
    for n, _, m in arm_items(xy)[0]:
        if not n.startswith(NOT_SOLID):
            out += to_tower(m) ^ slab
    return out


def stop_clearance() -> dict:
    """How far the arms stay from the base where they come closest: the lower proximal link
    on its limit with the tower at the end of the yaw range, and the same at the hard stops
    (STOP_OVER past the joint limit, 3 deg past the yaw range). The gap is found by growing
    the base outline until it touches the arms."""
    out = {}
    y0 = WS_Y[0]
    for name, lim, over in (("at_the_limits", PHI_LOW_MIN, 0.0), ("at_the_hard_stops", PHI_LOW_MIN - STOP_OVER, 3.0)):
        arms = []
        for y in np.linspace(y0, _limit_y(lim), 7):
            arms.append(_low_arm((_limit_x(y, lim), float(y)), HB + 8.0))
        gap = None
        for g in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
            body = base_outline(-PLATE_T, HB, grow=g)
            hit = any((place_tower(a, th) ^ body).volume() > 0.05 for a in arms for th in (YAW[0] - over, YAW[1] + over))
            if hit:
                break
            gap = g
        estop = [m for n, _, m in base_items(0.0) if n == "e_stop"][0]
        tower = pedestal() + to_tower(tower_cover())
        v = max((place_tower(tower, th) ^ estop).volume() for th in (YAW[0] - over, YAW[1] + over))
        out[name] = dict(lower_joint_deg=lim, yaw_deg=YAW[1] + over, touches=gap is None,
                         gap_at_least_mm=gap, tower_over_e_stop_mm3=round(v, 1))
    return out


def plan_svg(fn: Path):
    """Drawing of the workspace over the base: the plan (seen from above, the user at the
    bottom) and the section in the arm plane. Millimetres."""
    from manifold3d import CrossSection  # noqa: E402
    out = []
    W_, H_ = 1340.0, 700.0
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W_:.0f} {H_:.0f}" width="{W_:.0f}" '
               f'font-family="sans-serif" font-size="13">')
    out.append(f'<rect width="{W_:.0f}" height="{H_:.0f}" fill="#fff"/>')

    def path(polys, tf, fill, stroke, sw=1.2, dash=None, op=1.0):
        d = ""
        for poly in polys:
            d += "M" + " L".join("%.1f,%.1f" % tf(x, y) for x, y in poly) + " Z "
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="{d}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}"{extra}/>')

    def text(x, y, t, anchor="start", col="#222", size=13):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{col}" font-size="{size}">{t}</text>')

    # ---- plan: page x = -world x (the arms are on the right, as the user sees them), page y = world y
    cx, cy = 360.0, 210.0
    plan = lambda x, y: (cx - x, cy + y)                             # noqa: E731
    a0, a1 = math.radians(YAW[0] + MOUNT), math.radians(YAW[1] + MOUNT)
    r0, r1 = WS_X
    wedge = [(r1 * math.cos(a), r1 * math.sin(a)) for a in np.linspace(a0, a1, 60)]
    wedge += [(r0 * math.cos(a), r0 * math.sin(a)) for a in np.linspace(a1, a0, 60)]
    zone = CrossSection()
    for xy in workspace_grid(7):
        low = _low_arm(xy, HB + 6.0)
        if low.volume() > 0.01:
            zone += low.project()
    swept = CrossSection()
    for th in np.linspace(YAW[0], YAW[1], 41):
        swept += zone.rotate(float(th + MOUNT))
    swept = swept ^ CrossSection.circle(r0 - 5.0, 180)                # outside this it is the handle itself, not the links
    path(swept.simplify(0.4).to_polygons(), plan, "#d55e00", "none", 0, op=0.3)
    path([wedge], plan, "#0072b2", "#0072b2", 1.5, op=0.14)
    base = base_outline(0, 1).slice(0.5).to_polygons()
    path(base, plan, "#3a3d42", "#111", 1.2, op=0.9)
    pad = np.asarray(to_trimesh(base_outline(0, 1, grow=-PAD_IN)).vertices)[:, :2]
    from scipy.spatial import ConvexHull  # noqa: E402
    path([pad[ConvexHull(pad).vertices]], plan, "none", "#f0e442", 1.4, dash="6 4")
    tower = CrossSection([_ped_rect(0.0)]).rotate(MOUNT).to_polygons()
    path(tower, plan, "#8a8f98", "#111", 1.0, op=0.55)
    for a in (a0, (a0 + a1) / 2, a1):
        x, y = plan(r1 * math.cos(a) * 1.04, r1 * math.sin(a) * 1.04)
        out.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#0072b2" stroke-width="0.8" stroke-dasharray="3 4"/>')
    out.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="#fff" stroke="#111"/>')
    tp = tipping()
    gx, gy = plan(*tp["cg_world_mm"])
    out.append(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="5" fill="#f0e442" stroke="#111"/>')
    text(40, 30, f"Plan, seen from above (desk {VERSION})", size=16)
    text(cx, cy + r1 + 40, "user", "middle")
    text(cx, cy + 330, f"workspace: {r0:.0f} to {r1:.0f} mm from the yaw axis, yaw +-{YAW[1]:.0f} deg", "middle", "#0072b2")
    text(cx, cy + 348, f"{2 * r1 * math.sin(math.radians(YAW[1])):.0f} mm wide at the far edge, the same on both sides", "middle", "#0072b2")
    text(cx - 350, cy - 150, "red: where the arms pass below the", "start", "#b34e00")
    text(cx - 350, cy - 134, "top of the base (links and elbow,", "start", "#b34e00")
    text(cx - 350, cy - 118, "inside the near edge of the workspace)", "start", "#b34e00")
    text(cx + 110, cy - 150, f"base {2 * FRONT_R:.0f} mm head, {2 * BASE_X:.0f} mm tail,", "start")
    text(cx + 110, cy - 134, f"{FRONT_R - BASE_Y[0]:.0f} mm long; dashed: support outline", "start")
    text(cx + 110, cy - 118, f"(hull of the rubber pad); yellow dot:", "start")
    text(cx + 110, cy - 102, f"centre of mass, {abs(tp['cg_world_mm'][0]):.0f} mm to the arm side", "start")
    x, y = plan(0, -r1 * 0.0)
    out.append(f'<line x1="{cx - 320}" y1="{H_ - 40}" x2="{cx - 220}" y2="{H_ - 40}" stroke="#111" stroke-width="2"/>')
    text(cx - 270, H_ - 22, "100 mm", "middle")

    # ---- section in the arm plane: page x = plane x, page y = -height
    sx0, sy0 = 860.0, 640.0
    sec = lambda x, y: (sx0 + x, sy0 - y - PLATE_T - PAD_T)          # noqa: E731
    out.append(f'<line x1="{sx0 - 190}" y1="{sy0}" x2="{sx0 + 470}" y2="{sy0}" stroke="#111" stroke-width="1.5"/>')
    path([[(BASE_Y[0], -PLATE_T), (FRONT_R, -PLATE_T), (FRONT_R, HB), (BASE_Y[0], HB)]], sec, "#3a3d42", "#111", 1.0, op=0.9)
    path([[(CH_X[0] - G1, PED_Z[1]), (CH_X[1] + G1, PED_Z[1]), (CH_X[1] + G1, CH_Y[1] + G1), (CH_X[0] - G1, CH_Y[1] + G1)]],
         sec, "#8a8f98", "#111", 1.0, op=0.55)
    path([workspace_profile(24)], sec, "#0072b2", "#0072b2", 1.5, op=0.14)
    path([[(WS_X[0], WS_Y[0]), (WS_X[1], WS_Y[0]), (WS_X[1], WS_Y[1]), (WS_X[0], WS_Y[1])]], sec, "none", "#0072b2", 0.8, dash="3 4")
    d8 = [(WS_X[0], ZM - WS / 2), (WS_X[1], ZM - WS / 2), (WS_X[1], ZM + WS / 2), (WS_X[0], ZM + WS / 2)]
    path([d8], sec, "none", "#888", 0.8, dash="1 3")
    q, A, B, P_, phi, psi = pose((XJ + WS_C, ZM))
    for i in range(2):
        pts = [sec(*A[i]), sec(*B[i]), sec(*P_)]
        out.append('<polyline points="%s" fill="none" stroke="#555" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.6"/>'
                   % " ".join("%.1f,%.1f" % p for p in pts))
    for jx, jy in JOINTS:
        x, y = sec(jx, jy)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#fff" stroke="#111"/>')
    x, y = sec(*P_)
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#f2b632" stroke="#111"/>')
    text(sx0 - 180, 30, "Section in the arm plane", size=16)
    box_ = WS * (WS_Y[1] - WS_Y[0])
    text(sx0 - 150, 58, f"workspace {WS:.0f} x {WS_Y[1] - WS_Y[0]:.0f} mm less three corners, "
         f"{workspace_area() / 100:.0f} cm2 ({100 * workspace_area() / box_:.0f} % of the rectangle); grey dots: the d8 square", "start", "#0072b2")
    text(sx0 - 150, 76, f"far corners: the distal links are held at {ANG_MIN:.0f} deg or more to each other", "start", "#0072b2")
    text(sx0 + 215, sy0 - 96, "near low corner: the lower link", "start", "#0072b2")
    text(sx0 + 215, sy0 - 80, f"is held at {PHI_LOW_MIN:.0f} deg or above", "start", "#0072b2")
    text(sx0 + 200, sy0 + 20, "desk", "start")
    text(sx0 - 150, sy0 - 60, "base", "start", "#fff")
    text(sx0 - 60, sy0 - 300, "tower", "start", "#111")
    out.append("</svg>")
    fn.write_text("\n".join(out))


def estop_press(force=40.0) -> dict:
    """A push on the e-stop (sideways, toward the arms) must neither tip the unit nor slide
    it. The force is an assumed hard slap, not a datasheet value."""
    tp = tipping()
    w = tp["mass_kg"] * 9.81
    h = ESTOP_AT[1] + PLATE_T + PAD_T
    shift = force * h / w
    lo, hi = tp["cg_sideways_range_mm"]
    return dict(force_N=force, height_above_desk_mm=round(h, 1), pressure_point_moves_mm=round(shift, 1),
                margin_mm=round(tp["support_mm"]["half_width"] + lo - shift, 1), friction_needed=round(force / w, 2),
                note="margin to the edge of the support outline on the arm side, with the centre of mass at its worst; "
                     "the rubber pad has to give at least the friction coefficient shown or the unit slides")


def encoder_check() -> dict:
    """Motor encoders (d12): gaps along the axis, what one count is worth at the handle, and
    how many turns the motor makes over the range (the MT6701 is absolute within one turn)."""
    counts = 16384
    reach = dict(lower=L1 + L2, upper=L1 + L2, yaw=WS_X[1])            # longest lever from each axis to the handle
    spans = dict(lower=PHI[0][1] - PHI[0][0], upper=PHI[1][1] - PHI[1][0], yaw=YAW[1] - YAW[0])
    out = dict(sensor="MT6701, 14 bit, on the drum of each motor", counts_per_turn=counts,
               magnet_mm=[MAG_D, MAG_H], air_gap_magnet_to_chip_mm=round(ENC_AIR + MAG_REC, 2),
               air_gap_guide_mm=[0.5, 2.0],
               air_gap_guide_source="secondary sources, not checked against the MagnTek datasheet; the chip reports "
                                    "field too strong or too weak in its status bits, read them on the first power-up",
               shaft_tip_to_magnet_mm=round(DRUM_TIP - MAG_REC - MAG_H, 2),
               drum_tip_to_latch_lips_mm=round(ENC_BACK - NEST["rise"], 2),
               drum_tip_to_front_plate_mm=round(enc_tip(0) - FRONT_T, 2),
               lower_board_skin_left_mm=round(enc_tip(0) - ENC_BACK, 2),
               lower_board_skin_under_the_latch_mm=round(enc_tip(0) - ENC_BACK - NEST["relief"], 2),
               upper_post_height_mm=round(enc_tip(1) - ENC_BACK - FRONT_T, 2),
               lid_pad_height_mm=round(HB - LID_T - enc_tip(2) - ENC_BACK, 2), axes={})
    hosts = (chassis_front(), base_lid())
    for k, name in enumerate(ENC_NAMES):
        ratio = RATIO_P if k < 2 else RATIO_Y
        step = 360.0 / counts / ratio                                    # joint angle per count [deg]
        if k < 2:
            f = F_LOW if k == 0 else F_UP
            turning = drum(f, track(k)).translate([*MOTORS[k], 0]) + enc_magnet(k)
        else:
            turning = yaw_drum() + enc_magnet(k)
        fixed = enc_items(k)[0][2]
        out["axes"][name] = dict(
            ratio=round(ratio, 2), joint_deg_per_count=round(step, 5),
            handle_mm_per_count=round(math.radians(step) * reach[name], 4),
            handle_mm_per_count_if_on_the_joint=round(math.radians(360.0 / counts) * reach[name], 3),
            motor_turns_over_range=round(spans[name] * ratio / 360.0, 2),
            start_window_deg=round(180.0 / ratio, 1),
            drum_to_board_mm=round(float(turning.min_gap(fixed, 10.0)), 2),
            drum_to_the_part_that_holds_the_board_mm=round(float(turning.min_gap(hosts[0 if k < 2 else 1], 10.0)), 2))
    return out


def anchor_check() -> list:
    """Each cable anchor: how much of its arm is left after all the cuts in the sector (only
    the screw hole may be missing), and the bending of the post under the cable pull."""
    out = []
    fm = force_map(5)
    jobs = []                                                # part name, part, arm, post radius, post length, motor torque
    for i, name in ((0, "sector_lower"), (1, "sector_upper")):
        a0, a1 = arc_limits(i)
        z0 = S1 if i == 0 else S2
        for (ax, ay), a in zip(anchor_points(i), (a0, a1)):
            arm = Manifold.hull(cyl(5, z0, z0 + SEC_T, ax, ay) + cyl(5, z0, z0 + SEC_T, *polar(SEC_R - 26, a)))
            jobs.append((name, sector(i), arm, 5.0, 6.0 if i == 0 else 7.5, fm["motor_torque_worst_Nm"]))
    a0, a1 = yaw_arc_limits()
    for (ax, ay), a in zip(yaw_anchor_points(), (a0, a1)):
        jobs.append(("yaw_sector", yaw_sector(), yaw_anchor_arm(ax, ay, a), 6.0, 10.0, fm["yaw_motor_torque_Nm"]))
    for name, part, arm, r, length, tq in jobs:
        kept = 100.0 * (arm ^ part).volume() / arm.volume()
        pull = 1.5 * tq / (DRUM_R / 1000.0)                  # cable tension at full torque, x1.5 for the preload
        z = math.pi / 4 * (r ** 4 - 1.25 ** 4) / r           # post with the 2.5 mm screw hole
        sigma = pull * length / z                            # worst case: the cable pulls at the tip of the post
        out.append(dict(part=name, arm_kept_percent=round(kept, 1), cable_pull_N=round(pull), post_bending_MPa=round(sigma, 1),
                        factor=round(25.0 / sigma, 1), ok=bool(kept > 95.0),
                        note="limit 25 MPa: the post bends across the print layers, half of the 50 MPa used elsewhere"))
    return out


BRG_608 = dict(d=8, D=22, B=7, C0r_N=1370, source="NSK listing for 608ZZ")
BRG_MINI4WD = {"520": dict(d=2, D=5), "620": dict(d=2, D=6, B=2.5), "830": dict(d=3, D=8), "850": dict(d=5, D=8, B=2.5, C0r_N=[91, 131]),
               "1350 roller": dict(d=5, D=13, B=3)}
SLACK = 0.02                                   # radial slack of one unloaded bearing or of a loose pocket [mm], for the play figures


def bearing_check() -> dict:
    """Hand check of every axis (d13): the worst radial load on one bearing against the static
    rating of a 608 and of the largest Mini 4WD ball bearing, and how far the handle would
    move if each bearing of the pair had SLACK of radial play. All loads are added as if they
    acted in the same direction, which is on the safe side."""
    fm = force_map(5)
    T, Ty = fm["joint_torque_worst_Nm"], fm["yaw_torque_Nm"]
    F = F_TARGET
    line = max(max(b["line_force_N"]) for b in fm["balance"]["nominal"]) * 1.5
    reach = L1 + L2
    c0, c0_mini = BRG_608["C0r_N"], max(BRG_MINI4WD["850"]["C0r_N"])
    axes = {}

    def row(name, span, loads, lever, preload):
        """loads: (what, force on the worst bearing [N])."""
        tot = sum(v for _, v in loads)
        axes[name] = dict(bearing_span_mm=round(span, 1), loads_N={k: round(v) for k, v in loads}, worst_bearing_N=round(tot),
                          factor_608=round(c0 / tot, 1), factor_mini4wd_850=round(c0_mini / tot, 2),
                          pocket_stress_MPa=round(tot / (P.BRG_OD * P.BRG_W), 2), lever_to_handle_mm=round(lever),
                          handle_play_mm_without_preload=round(2 * SLACK / span * lever, 2), preload=preload)

    # arm shafts: bearings in the front and rear plate, sector between them, link and lever overhung
    span = ARM_BRG[1] - ARM_BRG[0]
    zf, zr = ARM_BRG[0] + P.BRG_W / 2, ARM_BRG[1] + P.BRG_W / 2
    cable = 2 * T / (SEC_R / 1000)                                    # drive tension plus as much pretension
    link = 25.0                                                       # link force at the hub, 10 N at the hand and the arm weight
    for i, zs in ((0, (S1 + 25.4) / 2), (1, (S2 + 38.3) / 2)):
        loads = [("10 N across the arm plane at full reach", F * reach / span),
                 ("balance line x 1.5, behind the rear plate", line * (CORD_Z - zf) / span),
                 ("cable on the sector", cable * (zs - zf) / span),
                 ("link force, in front of the front plate", link * (zf - (LAY_A[0] + LAY_A[1]) / 2) / span)]
        row(f"arm shaft {'lower' if i == 0 else 'upper'}", span, loads, reach,
            "proximal hub clamp in front, balance lever hub and a printed washer behind, pushed together on the inner races")
    # pin joints: two 608 side by side in one link
    pin = LAYER - P.BRG_W
    row("elbow pins", pin, [("10 N across the arm plane at the handle", F * L2 / pin), ("link force", link / 2)], L2,
        "M8 nut on the inner races through printed washers, held by thread locker")
    arm_a = GC_DEPTH - (LAY_C[0] + LAY_C[1]) / 2
    row("handle joint (distal_upper on the handle bolt)", pin, [("10 N at the gimbal centre", F * arm_a / pin), ("link force", link / 2)], arm_a,
        "the handle bolt: one nut behind the A hub loads this pair and the A pair")
    row("gimbal A", pin, [("10 N at the gimbal centre", F * (GC_DEPTH - (GA_H0 + HUB_L / 2)) / pin)], GC_DEPTH - (GA_H0 + HUB_L / 2),
        "the same nut")
    row("gimbal B", pin, [("10 N at the gimbal centre", F * (GB_H0 + HUB_L / 2) / pin)], GB_H0 + HUB_L / 2, "M8 nut on the inner race")
    row("gimbal C", pin, [("10 N at the middle of the grip", F * (GC_H0 + HUB_L / 2 + STY_X[1] / 2) / pin)], GC_H0 + HUB_L / 2 + STY_X[1] / 2,
        "M8 nut on the inner race")
    # yaw: bearings in the tray floor and in the lid
    span_y = YAW_BRG[1] - YAW_BRG[0]
    zmid = (YAW_BRG[0] + YAW_BRG[1] + P.BRG_W) / 2
    centre = (XJ + WS_C, ZM)
    tower = [(n, mat, to_tower(m)) for n, mat, m in tower_items(pose(centre)[4])] + [("pedestal", "shell", pedestal())]
    m_t = sum(_mass(n, m) for n, _, m in tower) / 1000
    arms = [(n, mat, to_tower(m)) for n, mat, m in arm_items((WS_X[1], ZM))[0]]
    m_a = sum(_mass(n, m) for n, _, m in arms) / 1000
    r_a = sum(_mass(n, m) * math.hypot(*to_trimesh(m).center_mass[:2]) for n, _, m in arms) / 1000 / m_a
    r_t = math.hypot(*(sum(_mass(n, m) * to_trimesh(m).center_mass[:2] for n, _, m in tower) / 1000 / m_t))
    mom = F * max(WS_X[1], WS_Y[1] - zmid) / 1000 + (m_a * r_a + m_t * r_t) * G / 1000 / 1000 * 1000
    cable_y = 2 * Ty / (YAW_R / 1000)
    loads = [("10 N at the hand and the weight of tower and arms off the axis", mom * 1000 / span_y),
             ("cable on the yaw sector", cable_y * (YS_Z0 + SEC_T / 2 - (YAW_BRG[0] + P.BRG_W / 2)) / span_y)]
    row("yaw (tower)", span_y, loads, max(WS_X[1], WS_Y[1] - zmid),
        "pedestal hub on the upper inner race and a printed collar with two set screws under the lower one; set with the unit standing on the shaft end")
    axes["yaw (tower)"].update(tower_and_arms_kg=round(m_t + m_a, 2), axial_on_upper_bearing_N=round((m_t + m_a) * G),
                               moment_Nm=round(mom, 2))
    # the proximal hub clamp: one jaw is a 3.5 mm ring over the window
    h = CLAMP_RING - 4.1
    rm = (CLAMP_RING + 4.1) / 2
    arc = math.radians(CLAMP_WIN[1] - CLAMP_WIN[0]) * rm
    EI = 3000.0 * LAYER * h ** 3 / 12
    arm_c = abs(CLAMP_X) - rm * math.cos(math.radians(sum(CLAMP_WIN) / 2))
    close = 0.15
    flat_w = 2 * math.sqrt(4.0 ** 2 - (4.0 - D_FLAT) ** 2)
    clamp = dict(ring_wall_mm=round(h, 2), hinge_length_mm=round(arc, 1), jaw_closes_mm=close,
                 bolt_force_to_close_N=round(EI / arc * (close / arm_c) / arm_c), strain_percent=round(100 * h * (close / arm_c) / (2 * arc), 2),
                 turn_of_a_loose_D_bore_deg=round(math.degrees(0.1 / (flat_w / 2)), 1),
                 handle_mm_for_that_turn=round(0.1 / (flat_w / 2) * reach, 1),
                 note="a D-bore 0.1 mm loose on the round lets the shaft turn until a corner of the flat meets the bore; "
                      "the clamp, or a set screw on the flat, takes that out")
    return dict(bearing=BRG_608, mini4wd_sizes_mm=BRG_MINI4WD, static_rating_used_for_mini4wd_N=c0_mini,
                seat=dict(pocket_diameter_mm=BRG, shoulder_ring_inner_radius_mm=SEAT_R, ring_width_mm=round(BRG / 2 - SEAT_R, 2),
                          hub_shoulder_radius_mm=5.5, inner_ring_outer_radius_mm=6.05,
                          note="608 ring diameters from memory of the catalogues, measure the bearings bought"),
                slack_assumed_mm=SLACK, axes=axes, proximal_clamp=clamp,
                preload_guide_N=[20, 50], axial_static_limit_N=round(0.5 * c0))


def stress() -> list:
    """Hand checks of the parts that carry the joint torque."""
    fm = force_map(5)
    T = fm["joint_torque_worst_Nm"]
    out = []
    # D flat on the 8 mm shaft in a PLA hub: bearing stress on the flat
    flat_w = 2 * math.sqrt(4.0 ** 2 - (4.0 - D_FLAT) ** 2)
    hub_len = LAYER
    force = T / (flat_w / 2 / 1000)                     # couple with the arm of half the flat
    sigma = force / (flat_w * hub_len)
    out.append(dict(part="proximal hub on the D flat", load=f"{T} N m", stress_MPa=round(sigma, 1),
                    limit_MPa=50.0, factor=round(50.0 / sigma, 1),
                    note="bearing stress of the flat on PLA; d13: the clamp holds the flat seated"))
    for name, length, load in (("upper pitch sector hub on the D flat", 38.3 - S2, T),
                               ("yaw sector hub on the D flat", YS_HUB[1] - YS_HUB[0], fm["yaw_torque_Nm"]),
                               ("pedestal hub on the D flat", PED_Z[1] - 2 - PED_Z[0], fm["yaw_torque_Nm"])):
        sg = load / (flat_w / 2 / 1000) / (flat_w * length)
        out.append(dict(part=name, load=f"{load} N m", stress_MPa=round(sg, 1), limit_MPa=50.0, factor=round(50.0 / sg, 1),
                        note=f"as the proximal hub, {length:.1f} mm long; d14: the flat is 1 mm deep (0.5 before)"))
    # d14: the stops are blocks the sector edges run into. The block bends across its print layers.
    rm = sum(STOP_BLK["r"]) / 2
    rad = STOP_BLK["r"][1] - STOP_BLK["r"][0]
    e1, e0 = stop_faces(1)
    jobs = (("lower stop block on the front plate", T, rm, rad, STOP_BLK["w"], (S1 + S1 + SEC_T - 0.5) / 2 - FRONT_T, SEC_T - 0.5),
            ("upper stop block on the rear plate", T, rm, rad, e0 - e1, REAR[0] - (S2 + 0.5 + S2 + SEC_T) / 2, SEC_T - 0.5),
            ("yaw stop block under the lid", fm["yaw_torque_Nm"], sum(YAW_STOP["r"]) / 2, YAW_STOP["r"][1] - YAW_STOP["r"][0],
             YAW_STOP["w"], HB - LID_T - (YS_Z0 + 0.5 + YS_Z0 + SEC_T) / 2, SEC_T - 0.5))
    for name, tq, r, radial, wdeg, lever, face in jobs:
        Fs = tq / (r / 1000)
        w = 2 * r * math.sin(math.radians(min(wdeg, 120.0)) / 2)
        sg = Fs * lever / (radial * w ** 2 / 6)
        out.append(dict(part=name, load=f"{Fs:.0f} N at r {r:.0f} mm", stress_MPa=round(sg, 1), limit_MPa=25.0, factor=round(25.0 / sg, 1),
                        note=f"bending at the root of the block, across the print layers (half of 50 MPa); the sector edge bears on "
                             f"{radial * face:.0f} mm2 at {Fs / (radial * face):.1f} MPa; joint torque at full motor torque, no impact"))
    # d4 balance lever on the D flat: the spring torque is at most the arm weight torque
    Tb = fm["joint_torque_from_gravity_worst_Nm"] + 0.3
    sigma_b = Tb / (flat_w / 2 / 1000) / (flat_w * (LEV_HUB[1] - LEV_HUB[0]))
    out.append(dict(part="balance lever hub on the D flat", load=f"{Tb:.2f} N m", stress_MPa=round(sigma_b, 1),
                    limit_MPa=50.0, factor=round(50.0 / sigma_b, 1), note="as the proximal hub, 11 mm long"))
    Fl = max(max(b["line_force_N"]) for b in fm["balance"]["nominal"]) * 1.5
    w_m4 = math.pi * 3.24 ** 3 / 32
    sm3 = Fl * (CORD_Z - LEV_Z[1]) / w_m4
    out.append(dict(part="balance pin M4 at the lever face", load=f"{Fl:.0f} N x {CORD_Z - LEV_Z[1]:.1f} mm", stress_MPa=round(sm3, 1),
                    limit_MPa=640.0, factor=round(640.0 / sm3, 1), note="steel 8.8, line force x 1.5 for a stiffer spring"))
    # sector arm root: cable tension on the rim
    t_cable = T / (SEC_R / 1000)
    sec_arm = SEC_T * 2 * (SEC_R * 0.4)
    out.append(dict(part="pitch sector plate", load=f"cable {t_cable:.0f} N", stress_MPa=round(t_cable / sec_arm * 3, 2),
                    limit_MPa=50.0, factor=round(50.0 / (t_cable / sec_arm * 3), 1), note="shear across the plate, x3 for the holes"))
    # proximal link in bending: 10 N at the handle through the elbow, link section 16 x 30
    Mb = T * 1000                                       # N mm at the hub
    wsec = 16 * 30 ** 2 / 6
    out.append(dict(part="proximal link at the hub", load=f"{T} N m", stress_MPa=round(Mb / wsec, 1),
                    limit_MPa=50.0, factor=round(50.0 / (Mb / wsec), 1), note="bending, solid section"))
    # gimbal (d2): 10 N at the gimbal centre in any direction
    F = F_TARGET
    lever = GC_DEPTH - A_FACE                           # distal_low disc face to the gimbal centre
    w_bolt = math.pi * 6.47 ** 3 / 32                   # M8 root section
    sb = F * lever / w_bolt
    out.append(dict(part="handle bolt M8 at the distal_low disc", load=f"{F:.0f} N x {lever:.0f} mm", stress_MPa=round(sb, 1),
                    limit_MPa=640.0, factor=round(640.0 / sb, 1), note="steel 8.8, bending at the thread root"))
    zc_hub = GA_H0 + HUB_L / 2
    arm = GC_DEPTH - zc_hub
    pitch = HUB_L - P.BRG_W                             # bearing centre to centre
    fb = F * (arm / pitch + 0.5)
    pb = fb / (P.BRG_OD * P.BRG_W)
    out.append(dict(part="A hub: 608 pockets in PLA", load=f"{fb:.0f} N on one bearing", stress_MPa=round(pb, 2),
                    limit_MPa=20.0, factor=round(20.0 / pb, 1), note="couple of the two bearings, projected area"))
    zA0 = GC_DEPTH - GA_H0 - HUB_L                      # plate length from the web to the B axis
    wp = (2 * PLATE_HW) * (PLATE_Y[1] - PLATE_Y[0]) ** 2 / 6
    sp = F * zA0 / wp
    out.append(dict(part="A yoke plate at the web", load=f"{F:.0f} N x {zA0:.0f} mm", stress_MPa=round(sp, 2),
                    limit_MPa=50.0, factor=round(50.0 / sp, 1), note="bending, solid section (print it 100 % or 6 walls)"))
    return out


def snap_check() -> dict:
    """d14: the printed latches that took the place of screws. Hand formulas, PLA with
    E = 3 GPa; a beam fixed at both ends and pushed at the middle has its largest strain
    12 t d / L^2 and needs 192 E I d / L^3."""
    n = NEST
    E, hb = 3000.0, n["rise"]
    out = {}
    jobs = (("motor board nest", n["L"] - 1.2), ("gimbal cap nest", 2 * math.sqrt(CAP_IN ** 2 - (ENC_SIDE / 2 + n["t"]) ** 2)))
    for name, L in jobs:
        d = n["lip"]
        inertia = hb * n["t"] ** 3 / 12
        out[name] = dict(beam_length_thickness_height_mm=[round(L, 1), n["t"], round(hb, 2)], pushed_back_mm=d,
                         strain_percent=round(100 * 12 * n["t"] * d / L ** 2, 2), limit_percent=1.5,
                         force_N=round(192 * E * inertia * d / L ** 3, 1), board_play_along_the_axis_mm=0.15,
                         note="the beam lies along the print layers and is printed as a bridge; a board more than 0.2 mm "
                              "narrower than 16 mm is held by the fixed lip alone")
    out["cover"] = dict(lugs=4, rib_under_lug_mm2=round((LUG["out"] * 2 - G0) * (LUG["z"][0][1] - LUG["z"][0][0]), 1),
                        lift_by_the_cover_N=round(tipping()["mass_kg"] * G), each_side_wall_spreads_mm=round(2 * DETENT["h"] - G0, 2),
                        slide_mm=COVER_SLIDE,
                        note="the four lugs carry the unit if it is lifted by the cover; the two ridges only keep the cover "
                             "from sliding back, and a firm pull to the rear takes it off")
    base = sum(_mass(nm, m) for nm, _, m in base_items(0.0) if nm not in ("yaw_shaft", "yaw_sector", "yaw_collar")) / 1000
    screw, mu = 250.0, 0.15 + 0.25
    out["yaw_collar"] = dict(set_screws=2, screw_force_assumed_N=screw, friction_tip_plus_bore=mu, holds_N=round(2 * screw * mu),
                             base_hangs_on_it_if_lifted_by_the_tower_N=round(base * G), factor=round(2 * screw * mu / (base * G), 1),
                             note="an estimate, not a test: the collar only has friction on the shaft, as the pedestal hub above it; "
                                  "a 2.5 mm dimple drilled in the flat under the screw would make it positive")
    return out


def fasteners() -> dict:
    """Screws to drive, by where they are, d13 against d14 (counted by hand from the model)."""
    rows = [  # where, size, d13, d14
        ("gimbal caps to their hubs", "M2 / M3 x 10", 6, 3),
        ("MT6701 boards in the gimbal caps", "M2", 6, 0),
        ("MT6701 boards at the motors", "M2", 6, 0),
        ("chassis halves", "M3", 6, 4),
        ("chassis to the pedestal", "M3", 4, 4),
        ("tower cover", "M3", 2, 0),
        ("motor cups", "M3", 6, 6),
        ("cable anchors on the sectors", "M3", 6, 6),
        ("drums on the motor shafts", "M3 set screw", 6, 6),
        ("set screws on the D flats (sectors, levers, yaw collar)", "M3 set screw", 5, 7),
        ("balance rails to the rear plate", "M3", 6, 4),
        ("balance pulley ears", "M3", 2, 0),
        ("proximal hub clamps", "M3 x 20", 4, 4),
        ("pedestal hub on the yaw shaft", "M3 x 12", 4, 4),
        ("lid posts through the steel plate", "M3 x 25", 4, 4),
        ("motors", "M4", 6, 6),
        ("end stops", "M4", 3, 0),
        ("balance pins, pulley axles and tension screws", "M4", 6, 6),
        ("counterweight", "M4 x 80", 2, 2),
        ("pins of the joints", "M8", 5, 5),
    ]
    return dict(rows=[dict(where=w, size=sz, d13=a, d14=b) for w, sz, a, b in rows],
                total_d13=sum(r[2] for r in rows), total_d14=sum(r[3] for r in rows),
                m2_d13=18, m2_d14=0, nuts_d13=31, nuts_d14=30,
                bought_parts_now_printed=["8 mm shaft collar"],
                note="nuts: three M4 stop nuts are gone, two M3 nuts came with the printed collar")


# ================================================================ export
def export():
    import hashlib
    RELEASE.mkdir(parents=True, exist_ok=True)
    stl = RELEASE / "stl"
    stl.mkdir(exist_ok=True)
    report = {}
    for name, (build, qty, rot) in PRINTED.items():
        m = build()
        if rot:
            m = m.rotate(rot)
        lo = m.bounding_box()
        m = m.translate([-lo[0], -lo[1], -lo[2]])
        tm = to_trimesh(m)
        fn = stl / f"{name}.stl"
        tm.export(fn)
        r = CK.print_report(name, tm)
        r["qty"] = qty
        r["sha1"] = hashlib.sha1(fn.read_bytes()).hexdigest()[:12]
        report[name] = r
    return report


def export_scenes(out: Path):
    """STLs and a manifest for render_desk.py."""
    if out.exists():
        shutil.rmtree(out)
    (out / "assembly").mkdir(parents=True)
    man = {}

    def scene(key, items):
        files = []
        for k, (n, mat, m) in enumerate(items):
            fn = f"{key}_{k:02d}.stl"
            to_trimesh(m).export(out / "assembly" / fn)
            files.append(dict(file=fn, name=n, material=mat))
        man[key] = files

    items, st = assembly()
    scene("assembly", items)
    scene("frustum", items + [("workspace", "frustum", workspace_volume())])
    man["workspace"] = dict(profile_mm=[[round(x, 1), round(y, 1)] for x, y in workspace_profile(24)], yaw_deg=list(YAW),
                            mount_deg=MOUNT)
    reach = (WS_X[1] - 15, ZM + WS / 2 - 15)
    items_r, _ = assembly(reach, YAW[1])
    scene("reach", items_r)
    items_o, _ = assembly(None, 0.0, lid=False, cover=False)
    scene("open", [it for it in items_o if it[0] not in ("chassis_rear", "upper_cup", "motor_1")])
    scene("base", [it for it in base_items(0.0, lid=False)])
    hide = ("chassis_rear", "upper_cup", "motor_cup", "motor_0", "motor_1", "drum_0", "cable_drum_0", "tower_cover")
    scene("encoder", [it for it in items_o if it[0] not in hide and not it[0].startswith(("bal_", "cable_bal"))])
    scene("encoder_yaw", [it for it in base_items(0.0, lid=False, enc=True)])
    man["encoder_world_mm"] = [[float(v) for v in place_tower(to_tower(cyl(1, 0, 1).translate([*MOTORS[k], enc_tip(k)])), 0.0)
                                .bounding_box()[:3]] for k in range(2)] + [[*YAW_MOTOR, enc_tip(2)]]
    man["clamp_world_mm"] = [float(v) for v in place_tower(to_tower(cyl(1, 0, 1).translate([*JOINTS[0], LAY_A[0]])), 0.0)
                             .bounding_box()[:3]]                      # d13: the proximal hub clamp of the lower arm
    scene("balance", [it for it in items_o if it[0] not in ("upper_cup",)])
    tilt = (25.0, -55.0, 40.0)
    items_g, _ = assembly(None, 15.0, gim=tilt)
    scene("gimbal", items_g)
    scene("gimbal_open", [it for it in items_g if not it[0].startswith(("enc_cap", "tower_cover", "chassis_rear"))])
    man["gimbal_world_mm"] = [float(v) for v in place_tower(to_tower(cyl(1, 0, 1).translate([XJ + WS_C, ZM, GC_DEPTH])), 15.0)
                              .bounding_box()[:3]]
    man["handle_world_mm"] = [float(v) for v in place_tower(to_tower(cyl(1, 0, 1).translate([XJ + WS_C, ZM, GC_DEPTH])), 0.0)
                              .bounding_box()[:3]]
    man["tower_world_mm"] = [float(v) for v in place_tower(cyl(1, 0, 1).translate([0.0, Y0 - DEPTH / 2, (HB + CH_Y[1]) / 2]), 0.0)
                             .bounding_box()[:3]]
    man["mount_deg"] = MOUNT
    # d14: the cover on its way down (10 mm back, lifted), and a gimbal cap with its board, open side up
    scene("cover_on", items_o + [("tower_cover", "print2", place_tower(to_tower(tower_cover().translate([0, 95.0, COVER_SLIDE])), 0.0))])
    up = lambda m, dx, dz=0.0: m.rotate([180, 0, 0]).translate([dx, 0, HUB_L + CAP_L + dz])      # noqa: E731
    scene("cap", [("enc_cap", "shell2", up(enc_cap(0.0), -21.0)), ("encoder", "pcb", up(enc_board(0.0), -21.0)),
                  ("enc_cap", "shell2", up(enc_cap(0.0), 21.0))])
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


def main():
    import time
    t = time.time()
    res = dict(version=VERSION, material=MATERIAL, status="model checks only, nothing printed or bought yet",
               geometry=dict(L1=L1, L2=L2, d=D, workspace=f"{WS:.0f} mm reach x {WS_Y[1] - WS_Y[0]:.0f} mm high upright, less the near low corner and the two far corners",
                             workspace_plane_x_mm=list(WS_X), workspace_height_mm=list(WS_Y),
                             lower_joint_min_deg=PHI_LOW_MIN, distal_angle_min_deg=ANG_MIN,
                             workspace_area_cm2=round(workspace_area() / 100, 1),
                             workspace_area_vs_d10_percent=round(100 * workspace_area() / 59764.0 - 100, 1),
                             workspace_kept_percent=round(100 * workspace_area() / (WS * (WS_Y[1] - WS_Y[0])), 1),
                             far_edge_height_mm=[round(v, 1) for v in _far_y()], near_edge_from_height_mm=round(_limit_y(), 1),
                             workspace_volume_litre=round(workspace_volume().volume() / 1e6, 1),
                             base_mm=dict(head_diameter=2 * FRONT_R, tail_width=2 * BASE_X, length=FRONT_R - BASE_Y[0]),
                             yaw_deg=list(YAW), base_joint_height_mm=[ZL, ZU],
                             joint_range_deg=[[round(a, 1) for a in r] for r in PHI],
                             gimbal_deg=dict(A=list(GIMBAL["A"]), B=list(GIMBAL["B"]), C="free"),
                             distal_lower_turn_over_workspace_deg=[round(v, 1) for v in PSI_SPAN],
                             stylus_tilt_from_level_everywhere_deg=round(min(GIMBAL["A"][1] - PSI_SPAN[1],
                                                                             -GIMBAL["A"][0] + PSI_SPAN[0]), 1),
                             gimbal_centre_depth_mm=round(GC_DEPTH, 1), gimbal_centre_tower_y_mm=round(Y0 - GC_DEPTH, 1),
                             tower_mount_deg=MOUNT,
                             bolts_mm=dict(handle_A=round(tip(GA_H0) - A_HEAD, 1), B=BOLTS["B"], C=BOLTS["C"])))
    res["print"] = export()
    ballast_plate_svg(RELEASE / "ballast_plate.svg")
    to_trimesh(ballast_plate()).export(RELEASE / "ballast_plate_steel.stl")
    to_trimesh(counterweight()).export(RELEASE / "counterweight_steel.stl")
    print("print report", round(time.time() - t, 1))
    res["interference_centre_pose"] = overlaps(assembly()[0])
    res["sweep"] = sweep()
    print("sweep", round(time.time() - t, 1), res["sweep"]["colliding_pairs"])
    res["gimbal_sweep"] = gimbal_sweep()
    print("gimbal sweep", round(time.time() - t, 1), res["gimbal_sweep"]["colliding_pairs"])
    res["hand_sweep"] = hand_sweep()
    print("hand sweep", round(time.time() - t, 1), res["hand_sweep"]["colliding_pairs"])
    res["stop_clearance"] = stop_clearance()
    res["anchors"] = anchor_check()
    res["estop_press"] = estop_press()
    res["encoders"] = encoder_check()
    res["bearings"] = bearing_check()
    res["snaps"] = snap_check()
    res["fasteners"] = fasteners()
    res["must_collide"] = must_collide()
    res["balance_clearance"] = bal_clearance()
    res["force"] = force_map()
    res["tipping"] = tipping()
    res["stress"] = stress()
    plan_svg(RELEASE / "workspace_plan.svg")
    (RELEASE / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    export_scenes(HERE / "build")
    print(json.dumps({k: res[k] for k in ("interference_centre_pose", "stop_clearance", "must_collide", "balance_clearance", "encoders", "bearings", "snaps", "fasteners", "force", "tipping", "stress")},
                     indent=1, default=float))
    print("sweep", json.dumps(res["sweep"], indent=1))
    print("gimbal sweep", json.dumps(res["gimbal_sweep"], indent=1))
    print("hand sweep", json.dumps(res["hand_sweep"], indent=1))
    for n, r in res["print"].items():
        print(f"{n:16s} {r['size_mm']} {r['volume_cm3']:6.1f} cm3 wt={r['watertight']} b={r['bodies']} "
              f"flat={r['overhang_flat_mm2']} slope={r['overhang_sloped_mm2']} bed={r['bed_contact_mm2']} brim={r['brim']}")
    print("done", round(time.time() - t, 1))


if __name__ == "__main__":
    main()
