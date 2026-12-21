"""Two-axis test bench, laid flat (xy1): the arm drive of d14 on its back on a board.

    cd cad/desk && ../../.venv/bin/python bench_xy.py

The tower of d14 (both chassis halves, both motors, sectors, drums, encoders, shafts, arms) is
used unchanged and laid on its back, so the arm plane is level. Gravity then acts along the
joint axes: no spring balance is needed, and what the bench measures (capstan friction,
encoder readings after power-up, force at the handle, heat at 12 V or 24 V) belongs to the
drive alone. Not used here: tower cover, pedestal, base and yaw axis, spring balance, gimbal.

New parts
  bench_wall      stands beside the bottom wall of the chassis; four M3 go through it into the
                  feet that hold the chassis on the pedestal in d14, and a shelf under the
                  rear plate carries that end
  bench_rest      shelf and lip under the other end of the rear plate
  bench_knob      upright grip on two 608 on the handle bolt, so it turns freely and no
                  torque reaches the arms; a groove for a cord to a luggage scale
  bench_knob_cap  plug on top of the knob (the bolt head is under it)
  bench_pointer   cone under the handle; its tip runs 1 mm over a paper template on the deck
  bench_leg       four legs under the deck board
  yaw_collar      two more of the d14 part: they hold the arm shafts where the spring levers were

Frames: everything is built in the plane frame of desk.py (x reach, y "height" in d14, z depth
into the tower) and turned for the bench by to_bench(): world X = plane x, world Y = ZM -
plane y, world Z = ZP - plane z, with world Z = 0 on the top of the base board.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import desk as D  # noqa: E402
from desk import P, CK, Manifold, box, ccyl, cyl, hcyl, hexagon  # noqa: E402

VERSION = "xy1"
RELEASE = HERE / "bench" / VERSION
BUILD = HERE / "bench" / "build"

ZP = 124.0                         # base board top to plane z = 0 (the outer face of the front plate)
REAR = D.REAR[1]                   # 48: the back face of the rear plate rests here (world 76)
GAP = 0.1                          # printed support faces stand this far off the chassis in the model
PLATE_T = 6.0                      # upright plates of the cradle pieces
SHELF_T = 6.0
FOOT_T = 5.0
WX = (D.CH_X[0] - 8.8, D.CH_X[1] + 9.0)          # cradle width (-101, 99): past the lugs on the side walls
CY0, CY1 = D.CH_Y                                 # bottom and top wall of the chassis (plane y 140, 384)
WALL_Y = (CY0 - GAP - PLATE_T, CY0 - GAP)         # bench_wall plate
REST_Y = (389.4, 389.4 + PLATE_T)                 # bench_rest plate, clear of the front-plate flange (y 389)
WALL_TOP = 6.0                                    # plane z of the top of bench_wall (world 118)
REST_TOP = 36.0                                   # plane z of the top of the lip of bench_rest (world 88)
SHELF_W = (30.0, 34.0)                            # how far each shelf runs in under the rear plate
RIB_X = (-75.0, 0.0, 75.0)          # three shelf pads and the ribs under them
PAD_W = 44.0

DECK_T = 9.0                       # deck board (MDF or plywood), bought
DECK_TOP = 3.0                     # plane z of its top face (world 121); the template lies on it
DECK = dict(x=(158.0, 488.0), y=(55.0, 500.0))
LEG_IN = 28.0
LEG_AT = [(x, y) for x in (DECK["x"][0] + LEG_IN, DECK["x"][1] - LEG_IN) for y in (DECK["y"][0] + LEG_IN, DECK["y"][1] - LEG_IN)]
BOARD = dict(x=(-115.0, 495.0), y=(D.ZM - 210.0, D.ZM + 250.0), t=12.0)   # base board under everything, bought

# handle stack, local frame of the knob: w up from the top face of distal_upper (plane z = LAY_C[0] - w)
NUT_H, NUT_AF = 6.5, 13.0
W_NUT1 = 0.8                       # on the 0.8 mm washer that d14 already has under the bolt head
KH0 = W_NUT1 + NUT_H + 1.0         # lower knob bearing, on a 1 mm washer on nut 1
W_HEAD = KH0 + D.HUB_L + 1.0       # under the bolt head, on a 1 mm washer on the upper knob bearing
HEAD = (13.0, 8.0)                 # M8 socket head: diameter, height
BOLT_L = 75.0
KNOB = dict(r=17.0, skirt=1.5, top=62.0, bore=11.2, groove=(40.0, 43.0), cap=(15.0, 2.0, 5.0))
POINTER = dict(r=10.0, tip=2.0, tip_r=0.5)          # tip at plane z +2, 1 mm over the deck
W_DISC = D.A_FACE                                   # -23: the face of the distal_lower disc that nut 2 sits under


def to_bench(m: Manifold) -> Manifold:
    return m.rotate([180, 0, 0]).translate([0, D.ZM, ZP])


def knob_frame(m: Manifold, P_) -> Manifold:
    return m.rotate([180, 0, 0]).translate([P_[0], P_[1], D.LAY_C[0]])


# ================================================================ parts
def _wood_screw(x, y, z_top, depth) -> Manifold:
    """Countersunk wood screw hole, 4 mm, head at z_top (plane frame: the head is toward -z... built in +z)."""
    return cyl(2.2, z_top - depth - 1, z_top + 1, x, y) + Manifold.hull(cyl(4.2, z_top - 0.01, z_top + 1, x, y) + cyl(2.2, z_top - 2.2, z_top, x, y))


def shelf(y0, y1, y_in) -> Manifold:
    """Three pads under the rear plate, from the upright plate (y0..y1) to y_in. Their
    undersides slope at about 45 deg down to the plate, so they print standing (foot on the bed)."""
    reach = max(abs(y_in - y0), abs(y_in - y1))
    s = box(WX[0], WX[1], y0, y1, REAR + GAP, REAR + GAP + reach + 4.0)               # the plate is thicker along the shelf
    for x in RIB_X:
        top = box(x - PAD_W / 2, x + PAD_W / 2, min(y0, y_in), max(y1, y_in), REAR + GAP, REAR + GAP + 2.0)
        root = box(x - PAD_W / 2, x + PAD_W / 2, y0, y1, REAR + GAP, REAR + GAP + reach + 4.0)
        s += Manifold.hull(top + root)
    return s


def window(x0, x1, y0, y1, z_low, z_high) -> Manifold:
    """Window through an upright plate (plane z: z_low is the bottom edge in the bench, larger
    z is lower). Its top is a 45 deg roof, so it prints without support."""
    w = (x1 - x0) / 2
    pts = [(x0, z_low), (x1, z_low), (x1, z_high + w), (x0 + w, z_high), (x0, z_high + w)]
    return Manifold.hull_points([(x, y, z) for x, z in pts for y in (y0 - 1, y1 + 1)])


def bench_wall() -> Manifold:
    """Plane frame. Upright plate along the bottom wall of the chassis with windows for wires,
    a shelf under the rear plate, ribs, and a foot with two screws into the base board."""
    y0, y1 = WALL_Y
    z_foot = ZP - FOOT_T
    s = box(WX[0], WX[1], y0, y1, WALL_TOP, ZP)
    s -= window(-94.0, -67.0, y0, y1, 47.0, 22.0)                                     # the wire pass of the chassis is behind it
    s += shelf(y0, y1, CY0 + SHELF_W[0])                                             # under the rear plate
    s += box(WX[0], WX[1], y0 - 24.0, CY0 + SHELF_W[0], z_foot, ZP)                   # foot
    for x in RIB_X:                                                                  # ribs under the shelf
        s += box(x - 2.5, x + 2.5, y1 - 0.1, CY0 + SHELF_W[0] - 2.0, REAR + GAP + SHELF_T - 0.1, z_foot + 0.1)
    for x in (-57.2, 60.0):                                                          # gussets outside, under the screws
        s += Manifold.hull(box(x - 3, x + 3, y0 - 22.0, y0, z_foot - 0.01, z_foot) + box(x - 3, x + 3, y0 - 0.01, y0, 64.0, z_foot))
    cut = Manifold()
    for x, z in D.FOOT_AT:                                                           # M3 x 12 into the feet of the chassis
        cut += hcyl(1.7, 20.0, "y", (x, y1, z)) + hcyl(3.2, 2 * 3.0, "y", (x, y0, z))
    for x in (-85.0, 85.0):
        cut += _wood_screw(x, y0 - 12.0, z_foot, 10.0).mirror([0, 0, 1]).translate([0, 0, 2 * z_foot])
    return s - cut


def bench_rest() -> Manifold:
    """Plane frame. Shelf under the top end of the rear plate, a lip up the top wall, ribs and
    a foot with two screws into the base board."""
    y0, y1 = REST_Y
    z_foot = ZP - FOOT_T
    s = box(WX[0], WX[1], y0, y1, REST_TOP, ZP)
    s += shelf(y0, y1, CY1 - SHELF_W[1])
    s += box(WX[0], WX[1], CY1 - SHELF_W[1], y1 + 24.0, z_foot, ZP)
    for x in RIB_X:
        s += box(x - 2.5, x + 2.5, CY1 - SHELF_W[1] + 2.0, y0 + 0.1, REAR + GAP + SHELF_T - 0.1, z_foot + 0.1)
    for x in (-60.0, 60.0):
        s += Manifold.hull(box(x - 3, x + 3, y1, y1 + 22.0, z_foot - 0.01, z_foot) + box(x - 3, x + 3, y1, y1 + 0.01, 64.0, z_foot))
    for x in (-85.0, 85.0):
        s -= _wood_screw(x, y1 + 12.0, z_foot, 10.0).mirror([0, 0, 1]).translate([0, 0, 2 * z_foot])
    return s


def bench_knob() -> Manifold:
    """Knob frame (w up). Two 608 from both ends with the d13 shoulders between them; a skirt
    over nut 1; the bore above is open for the bolt head and the hex key, closed by the cap."""
    k = KNOB
    s = ccyl(k["r"], k["skirt"], k["top"], top=1.5, bottom=1.0)
    c = D.bearing_pocket(KH0 - 1.0, KH0 + P.BRG_W) + D.bearing_pocket(KH0 + D.HUB_L - P.BRG_W, KH0 + D.HUB_L + 0.01)
    c += cyl(D.SEAT_R, KH0, KH0 + D.HUB_L)
    c += cyl(11.6, k["skirt"] - 1.0, KH0 - 0.99)                                     # over nut 1 and its washer
    c += cyl(k["bore"], KH0 + D.HUB_L, k["top"] + 1.0)                               # the way in for bearing 2 and the bolt head
    r_cap, t_cap, _ = k["cap"]
    c += cyl(r_cap + 0.3, k["top"] - t_cap, k["top"] + 1.0)
    g0, g1 = k["groove"]
    c += cyl(k["r"] + 1.0, g0, g1) - cyl(k["r"] - 1.5, g0 - 1, g1 + 1)                # cord groove
    return s - c


def bench_knob_cap() -> Manifold:
    """Knob frame. Flange flush with the top of the knob and a plug into the bore."""
    k = KNOB
    r_cap, t_cap, plug = k["cap"]
    s = ccyl(r_cap, k["top"] - t_cap, k["top"], top=0.8) + cyl(k["bore"] - 0.1, k["top"] - t_cap - plug, k["top"] - t_cap + 0.01)
    s -= box(-1.0, 1.0, r_cap - 3.0, r_cap + 1.0, k["top"] - 1.0, k["top"] + 1.0)   # notch to lift it out
    return s


def bench_pointer() -> Manifold:
    """Plane frame at the handle axis (x = y = 0). Over nut 2, pressed on the bolt tail like
    the magnet holders; a cone with its tip 1 mm over the deck."""
    z_nut = W_DISC + 1.0                                   # nut 2 under a 1 mm washer
    z0 = z_nut + 0.3                                       # top face of the pointer, 0.3 mm under the washer
    z_tail = bolt_end()
    zc = z_tail + 1.5                                      # cone starts below the bolt tail
    r, tip, tr = POINTER["r"], POINTER["tip"], POINTER["tip_r"]
    s = cyl(r, z0, zc) + Manifold.hull(cyl(r, zc - 0.01, zc) + cyl(tr, tip - 0.01, tip))
    s -= hexagon(NUT_AF + 0.25, z0 - 1, z_nut + NUT_H + 0.2)                        # nut 2
    s -= cyl(4.0, z0, z_tail + 0.4)                                                  # press fit on the thread, tune on the printer
    return s


def bench_leg() -> Manifold:
    """World frame of the leg (z up from the base board): a column with a flange and three
    wood screws; one wood screw from the deck into its top."""
    h = ZP - DECK_TOP - DECK_T
    s = ccyl(13.0, 0.0, h, top=1.0) + ccyl(22.0, 0.0, 4.0, top=1.5)
    for a in (90.0, 210.0, 330.0):
        x, y = 17.0 * math.cos(math.radians(a)), 17.0 * math.sin(math.radians(a))
        s -= _wood_screw(x, y, 4.0, 4.0)
    s -= cyl(1.6, h - 18.0, h + 1.0)
    return s


def bolt_end() -> float:
    """Plane z of the end of the M8 handle bolt."""
    return D.LAY_C[0] - W_HEAD + BOLT_L


def handle_items(P_) -> list:
    """Bolt, nuts, washers, knob bearings, knob, cap and pointer at the handle (plane frame)."""
    kf = lambda m: knob_frame(m, P_)                                      # noqa: E731
    ring = lambda r, w0, w1: cyl(r, w0, w1) - cyl(4.2, w0 - 1, w1 + 1)   # noqa: E731
    brg = lambda w0: cyl(P.BRG_OD / 2, w0, w0 + P.BRG_W) - cyl(4.0, w0 - 1, w0 + 8)   # noqa: E731
    end_w = D.LAY_C[0] - bolt_end()                                       # w of the bolt end (negative: below)
    bolt = cyl(HEAD[0] / 2, W_HEAD, W_HEAD + HEAD[1]) + cyl(4.0, end_w, W_HEAD)
    it = [("bolt_handle", "steel", kf(bolt)),
          ("nut_1", "steel", kf(hexagon(NUT_AF, W_NUT1, W_NUT1 + NUT_H) - cyl(4.0, 0, 20))),
          ("washer_knob_low", "print3", kf(ring(5.5, KH0 - 1.0, KH0))),
          ("bearing_knob_a", "steel", kf(brg(KH0))),
          ("bearing_knob_b", "steel", kf(brg(KH0 + D.HUB_L - P.BRG_W))),
          ("washer_knob_high", "print3", kf(ring(5.5, W_HEAD - 1.0, W_HEAD))),
          ("bench_knob", "handle", kf(bench_knob())),
          ("bench_knob_cap", "handle", kf(bench_knob_cap()))]
    x, y = P_
    it.append(("washer_disc", "print3", D.pin_washer(P_, W_DISC + 1.0)))
    it.append(("nut_2", "steel", hexagon(NUT_AF, W_DISC + 1.0, W_DISC + 1.0 + NUT_H, x, y) - cyl(4.0, -100, 100, x, y)))
    it.append(("bench_pointer", "print2", bench_pointer().translate([x, y, 0])))
    return it


def collar(i, phi) -> Manifold:
    """yaw_collar of d14 on the back end of arm shaft i: boss on the 1 mm washer behind the
    rear bearing, flat of the D bore on the flat of the shaft."""
    m = D.yaw_collar().rotate([180, 0, 0]).translate([0, 0, D.LEV_HUB[0] + D.YAW_BRG[0]])
    return m.rotate([0, 0, phi]).translate([*D.JOINTS[i], 0])


def leg_plane(x, y) -> Manifold:
    return bench_leg().rotate([180, 0, 0]).translate([x, y, ZP])


GIMBAL_PARTS = ("a_yoke", "inner_yoke", "stylus", "stylus_plug")


def bench_items(xy=None, phi=None, deck=True):
    """Everything in the plane frame. xy = handle (plane), or phi = the two joint angles."""
    if phi is not None:
        P_, B = fk_plane(*phi)
        xy = P_
    xy = xy if xy is not None else (D.XJ + D.WS_C, D.ZM)
    arms, st = arm_items_any(xy)
    phi = st[4]
    out = []
    for n, mat, m in D.tower_items(phi):
        if n.startswith(("bal_", "cable_bal")) or n == "tower_cover":
            continue
        out.append((n, mat, m))
    for i in range(2):
        out.append((f"collar_{i}", "print3", collar(i, phi[i])))
    for n, mat, m in arms:
        if n in GIMBAL_PARTS or n[-3:] in ("_gA", "_gB", "_gC"):
            continue
        out.append((n, mat, m))
    out += handle_items(st[3])
    out += [("bench_wall", "print", bench_wall()), ("bench_rest", "print", bench_rest())]
    if deck:
        out.append(("deck", "plywood", box(*DECK["x"], *DECK["y"], DECK_TOP, DECK_TOP + DECK_T)))
        for k, (x, y) in enumerate(LEG_AT):
            out.append((f"bench_leg_{k}", "print", leg_plane(x, y)))
    out.append(("base_board", "plywood", box(*BOARD["x"], *BOARD["y"], ZP, ZP + BOARD["t"])))
    return out, st


def fk_plane(p0, p1):
    """Handle and elbows (plane) for proximal link angles p0, p1 (deg), working mode of d14."""
    J = np.array(D.JOINTS)
    B = J + D.L1 * np.array([[math.cos(math.radians(p)), math.sin(math.radians(p))] for p in (p0, p1)])
    d = B[1] - B[0]
    dist = float(np.hypot(*d))
    if dist > 2 * D.L2:
        return None, None
    m = (B[0] + B[1]) / 2
    h = math.sqrt(D.L2 ** 2 - (dist / 2) ** 2)
    n = np.array([d[1], -d[0]]) / dist
    P1, P2 = m + h * n, m - h * n
    return (P1 if P1[0] > P2[0] else P2), B


def arm_items_any(xy):
    """arm_items for any handle point the stops allow (pose() only knows the d14 working mode,
    which is the same)."""
    return D.arm_items(tuple(float(v) for v in xy))


PRINTED = {
    "bench_wall": (bench_wall, 1, [180, 0, 0]),            # foot on the bed, as it stands
    "bench_rest": (bench_rest, 1, [180, 0, 0]),
    "bench_knob": (bench_knob, 1, None),                   # skirt down
    "bench_knob_cap": (bench_knob_cap, 1, [180, 0, 0]),    # flange down
    "bench_pointer": (bench_pointer, 1, None),             # nut pocket down, tip up
    "bench_leg": (bench_leg, 4, None),
}
FROM_D14 = [("chassis_front", 1), ("chassis_rear", 1), ("motor_cup", 1), ("upper_cup", 1), ("sector_lower", 1),
            ("sector_upper", 1), ("drum", 2), ("proximal", 2), ("distal_lower", 1), ("distal_upper", 1),
            ("elbow_spacer", 1), ("pin_washer", 8), ("pin_washer_thin", 3), ("yaw_collar", 2), ("fit_gauge", 1)]


# ================================================================ checks
def poses():
    """The 7 x 7 workspace grid of d14, and the joint-angle grid out to the stops (3 deg past
    the ranges), where the handle can go by hand with the power off."""
    out = [("workspace", tuple(map(float, xy))) for xy in D.workspace_grid(7)]
    lo0, hi0 = D.PHI[0][0] - D.STOP_OVER, D.PHI[0][1] + D.STOP_OVER
    lo1, hi1 = D.PHI[1][0] - D.STOP_OVER, D.PHI[1][1] + D.STOP_OVER
    for p0 in np.linspace(lo0, hi0, 6):
        for p1 in np.linspace(lo1, hi1, 6):
            P_, B = fk_plane(p0, p1)
            if P_ is None:
                continue
            ang = abs(math.degrees(math.atan2(*(B[0] - P_)[::-1]) - math.atan2(*(B[1] - P_)[::-1])))
            ang = min(ang, 360 - ang)
            if ang < 8.0:                                   # nearly straight: the arms cannot get there smoothly
                continue
            try:
                ph = D.pose((float(P_[0]), float(P_[1])))[4]
            except ValueError:
                continue
            if max(abs(ph[0] - p0), abs(ph[1] - p1)) > 0.5:  # pose() found the other elbow branch: not this pose
                continue
            out.append(("to the stops", (float(P_[0]), float(P_[1]))))
    return out


def sweep() -> dict:
    hits, worst, bench_hits = 0, {}, 0
    ps = poses()
    for kind, xy in ps:
        items, _ = bench_items(xy)
        for v, a, b in D.overlaps(items):
            hits += 1
            new = any(n.startswith(("bench_", "collar_", "deck", "base_board", "bolt_handle", "nut_", "washer_", "bearing_knob"))
                      for n in (a, b))
            bench_hits += int(new)
            key = f"{a} / {b}"
            if v > worst.get(key, (0,))[0]:
                worst[key] = (v, [round(xy[0]), round(xy[1])], kind, new)
    return dict(poses=len(ps), workspace_poses=sum(1 for k, _ in ps if k == "workspace"), colliding_pairs=hits,
                pairs_with_a_bench_part=bench_hits,
                worst={k: dict(mm3=v[0], handle_plane_mm=v[1], poses=v[2], bench_part=v[3]) for k, v in worst.items()})


def clearances() -> dict:
    """Smallest gaps that matter, from the model."""
    out = {}
    deck = box(*DECK["x"], *DECK["y"], DECK_TOP, DECK_TOP + DECK_T)
    items, st = bench_items()
    get = {n: m for n, _, m in items}
    out["pointer_tip_to_deck_mm"] = round(DECK_TOP - POINTER["tip"], 2)
    low = max(m.bounding_box()[5] for n, _, m in items if n.startswith(("bolt_elbow", "distal", "elbow_", "thin_washer_elbow", "bearing_elbow")))
    out["lowest_arm_part_to_deck_mm"] = round(DECK_TOP - low, 2)
    out["knob_skirt_to_distal_upper_mm"] = round(KNOB["skirt"], 2)
    out["knob_to_nut_1_radial_mm"] = round(11.6 - NUT_AF / math.sqrt(3), 2)
    out["bolt_tail_past_nut_2_mm"] = round(bolt_end() - (W_DISC + 1.0 + NUT_H), 2)
    out["motor_tab_to_base_board_mm"] = round(ZP - max(get["motor_0"].bounding_box()[5], get["motor_1"].bounding_box()[5]), 1)
    out["bench_wall_top_to_proximal_links_mm"] = round(WALL_TOP - D.LAY_A[1], 2)   # only the proximal links pass over it
    # closest approach of the pointer to the chassis over the poses that reach toward it
    best = (1e9, None)
    ch = D.chassis_front() + D.chassis_rear()
    for kind, xy in poses():
        if xy[0] > 160:
            continue
        p = bench_pointer().translate([xy[0], xy[1], 0])
        g = p.min_gap(ch, 30.0)
        if g < best[0]:
            best = (g, [round(xy[0], 1), round(xy[1], 1)])
    out["pointer_to_chassis_closest_mm"] = dict(gap=round(best[0], 2), handle_plane_mm=best[1])
    return out


def must_collide() -> list:
    """Each of these must touch, or the clearance checks would not catch a real problem."""
    items, st = bench_items()
    get = {n: m for n, _, m in items}
    ch = get["chassis_front"] + get["chassis_rear"]
    P_ = st[3]
    tests = []

    def add(name, a, b, note):
        v = (a ^ b).volume()
        tests.append(dict(test=name, blocked=bool(v > 0.05), note=f"shared volume {v:.1f} mm3 ({note})"))
    add("bench_wall 1 mm into the chassis", get["bench_wall"].translate([0, 1.0, 0]), ch, "the plate against the bottom wall")
    add("bench_rest shelf 1 mm up", get["bench_rest"].translate([0, 0, -1.0]), ch, "the shelf against the rear plate")
    add("knob 2 mm lower", knob_frame(bench_knob(), P_).translate([0, 0, 2.0]), get["distal_upper"], "the skirt on distal_upper")
    add("deck 5 mm higher", get["deck"].translate([0, 0, -5.0]), get["bolt_elbow_upper"] + get["bolt_elbow_lower"] + get["bench_pointer"],
        "the elbow bolt tails and the pointer")
    near = fk_plane(D.PHI[0][0] - D.STOP_OVER, D.PHI[1][1] + D.STOP_OVER)[0]
    add("pointer 10 mm longer, handle folded in to the stops", bench_pointer().translate([near[0], near[1], 10.0]), ch,
        f"handle at plane {near[0]:.0f}, {near[1]:.0f}")
    return tests


def force() -> dict:
    """10 N in the worst direction at the handle, no gravity in the arm plane. Motor current,
    and the largest force the motor can give at a stall-limited 12 V and 24 V supply."""
    R_LOOP = 0.98 + 0.03 + 0.05                                 # winding (DESIGN.md), BTS7960 both switches, wires
    rows = []
    for xy in D.workspace_grid(9):
        q = D.FB.ik(D.plane_to_sim(xy))
        J = D.FB.jacobian(q)
        tau = D.F_TARGET * np.linalg.norm(J, axis=0)             # worst direction, per joint
        cur = (tau / (D.RATIO_P * D.CAPSTAN_EFF) + D.MOTOR_FRICTION) / D.KT
        fmax = {}
        for v in (12.0, 24.0):
            i_max = v / R_LOOP
            t_mot = i_max * D.KT - D.MOTOR_FRICTION
            fmax[v] = float(np.min(t_mot * D.RATIO_P * D.CAPSTAN_EFF / np.linalg.norm(J, axis=0)))
        rows.append((float(cur.max()), fmax[12.0], fmax[24.0]))
    a = np.array(rows)
    return dict(note="no gravity torque in the arm plane; worst direction at each point; stall-limited current (standstill)",
                loop_resistance_ohm=R_LOOP, motor_current_for_10N_A=dict(worst=round(a[:, 0].max(), 1), median=round(float(np.median(a[:, 0])), 1)),
                stall_current_A={"12V": round(12.0 / R_LOOP, 1), "24V": round(24.0 / R_LOOP, 1)},
                max_force_worst_direction_N={"12V": dict(worst=round(a[:, 1].min(), 1), median=round(float(np.median(a[:, 1])), 1)),
                                             "24V": dict(worst=round(a[:, 2].min(), 1), median=round(float(np.median(a[:, 2])), 1))})


def export() -> dict:
    RELEASE.mkdir(parents=True, exist_ok=True)
    stl = RELEASE / "stl"
    if stl.exists():
        shutil.rmtree(stl)
    stl.mkdir()
    rep = {}
    for name, (build, qty, rot) in PRINTED.items():
        m = build()
        if rot:
            m = m.rotate(rot)
        lo = m.bounding_box()
        m = m.translate([-lo[0], -lo[1], -lo[2]])
        tm = D.to_trimesh(m)
        fn = stl / f"{name}.stl"
        tm.export(fn)
        r = CK.print_report(name, tm)
        r["qty"] = qty
        r["fits_256_bed"] = bool(sorted(r["size_mm"])[1] <= 256.0 and sorted(r["size_mm"])[0] <= 256.0 and r["size_mm"][2] <= 256.0)
        r["sha1"] = hashlib.sha1(fn.read_bytes()).hexdigest()[:12]
        rep[name] = r
    return rep


def template_svg(fn: Path):
    """A3 template, 1:1, for the deck: the workspace of d14, a cross every 25 mm inside it
    (labelled with plane x, y), the centre pose, and two 200 mm bars to check the print scale.
    Seen from above: page right = plane +x, page down = plane +y (toward the lower joint is up)."""
    W, H = 297.0, 420.0
    cx, cy = D.XJ + D.WS_C, (D.WS_Y[0] + D.WS_Y[1]) / 2
    X0, Y0 = cx - W / 2, cy - H / 2
    # the page is seen from above with plane +y running down the page (world Y = ZM - y points up)
    px = lambda x: x - X0                                          # noqa: E731
    py = lambda y: y - Y0                                          # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}mm" height="{H}mm" viewBox="0 0 {W} {H}" '
         f'font-family="IBM Plex Sans Thai, Tahoma, sans-serif">',
         '<rect x="0.5" y="0.5" width="296" height="419" fill="none" stroke="#999" stroke-width="0.2"/>']
    prof = D.workspace_profile(48)
    pts = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in prof)
    o.append(f'<polygon points="{pts}" fill="#eef4fa" stroke="#0072b2" stroke-width="0.35"/>')
    for x in np.arange(200.0, 441.0, 25.0):
        for y in np.arange(125.0, 437.0, 25.0):
            if not D.in_workspace((x, y)):
                continue
            a, b = px(x), py(y)
            o.append(f'<path d="M{a - 3:.2f} {b:.2f}H{a + 3:.2f}M{a:.2f} {b - 3:.2f}V{b + 3:.2f}" stroke="#000" stroke-width="0.15"/>')
            o.append(f'<text x="{a + 0.8:.2f}" y="{b - 0.8:.2f}" font-size="1.8" fill="#555">{x:.0f},{y:.0f}</text>')
    a, b = px(D.XJ + D.WS_C), py(D.ZM)
    o.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="4" fill="none" stroke="#d55e00" stroke-width="0.35"/>')
    o.append(f'<text x="{a + 5:.2f}" y="{b + 6:.2f}" font-size="3" fill="#d55e00">ท่าเริ่มต้น {D.XJ + D.WS_C:.0f},{D.ZM:.0f}</text>')
    # scale bars, 200 mm, ticks every 10 mm
    bx, by = 20.0, H - 18.0
    o.append(f'<path d="M{bx} {by}H{bx + 200}" stroke="#000" stroke-width="0.3"/>')
    for k in range(21):
        t = 2.5 if k % 5 == 0 else 1.2
        o.append(f'<path d="M{bx + 10 * k} {by}V{by - t}" stroke="#000" stroke-width="0.2"/>')
    o.append(f'<text x="{bx}" y="{by + 6}" font-size="3.2">แถบ 200 มม. วัดด้วยไม้บรรทัดเหล็กก่อนใช้ ถ้าไม่ตรงให้ตั้งพิมพ์ใหม่ที่ขนาดจริง 100%</text>')
    vx, vy = W - 12.0, 60.0
    o.append(f'<path d="M{vx} {vy}V{vy + 200}" stroke="#000" stroke-width="0.3"/>')
    for k in range(21):
        t = 2.5 if k % 5 == 0 else 1.2
        o.append(f'<path d="M{vx} {vy + 10 * k}H{vx - t}" stroke="#000" stroke-width="0.2"/>')
    o.append(f'<text x="12" y="14" font-size="4.2">แท่นทดสอบ xy1: แผ่นเทียบตำแหน่ง (A3 ขนาดจริง)</text>')
    o.append(f'<text x="12" y="20" font-size="2.8">ตัวเลขข้างกากบาทคือพิกัดของมือจับในระนาบแขน (x, y) หน่วยมม. ตามแบบ d14 '
             f'กรอบสีฟ้าคือพื้นที่ทำงาน</text>')
    o.append(f'<text x="12" y="25" font-size="2.8">วางกระดาษให้ขอบซ้ายหันเข้าหาตัวเครื่อง และหัวกระดาษอยู่ฝั่ง bench_wall ไม่ต้องวางให้ตรงเป๊ะ ตำแหน่งของกระดาษหาได้จากจุดที่วัด</text>')
    o.append(f'<path d="M6 {H / 2 - 12}L2 {H / 2}L6 {H / 2 + 12}" fill="none" stroke="#000" stroke-width="0.3"/>')
    o.append(f'<text x="8" y="{H / 2 + 1}" font-size="3">ตัวเครื่อง</text>')
    o.append("</svg>")
    fn.write_text("\n".join(o), encoding="utf-8")


def export_scenes():
    """STLs and a manifest for render_bench.py, in the bench world frame."""
    if BUILD.exists():
        shutil.rmtree(BUILD)
    (BUILD / "assembly").mkdir(parents=True)
    man = {}

    def scene(key, items):
        files = []
        for k, (n, mat, m) in enumerate(items):
            if m.is_empty():
                continue
            fn = f"{key}_{k:02d}.stl"
            D.to_trimesh(to_bench(m)).export(BUILD / "assembly" / fn)
            files.append(dict(file=fn, name=n, material=mat))
        man[key] = files

    items, st = bench_items()
    scene("bench", items)
    reach = (D.WS_X[1] - 20.0, D.ZM + 100.0)
    items_r, st_r = bench_items(reach)
    scene("bench_reach", items_r)
    # the handle stack cut in half along plane y through the handle
    P_ = st[3]
    half = box(-1000, 1000, P_[1], 2000, -1000, 1000)
    keep = ("bolt_handle", "nut_", "washer_", "bearing_knob", "bench_knob", "bench_pointer", "distal_", "bearing_handle",
            "pin_washer_handle", "thin_washer_handle")
    cut = [(n, mat, m - half) for n, mat, m in items if n.startswith(keep)]
    cut.append(("deck", "plywood", box(P_[0] - 40, P_[0] + 40, P_[1] - 40, P_[1], DECK_TOP, DECK_TOP + DECK_T)))
    scene("handle_cut", cut)
    # the cradle: chassis and motors on the two cradle pieces, no arms
    cradle = [it for it in items if not it[0].startswith(("proximal", "distal", "bolt_elbow", "elbow_", "bearing_elbow",
                                                          "pin_washer_lower", "pin_washer_upper", "thin_washer_elbow",
                                                          "clamp_bolt", "deck", "bench_leg", "bolt_handle", "nut_",
                                                          "washer_", "bearing_knob", "bench_knob", "bench_pointer",
                                                          "bearing_handle", "thin_washer_handle"))]
    scene("cradle", cradle)
    man["handle_world_mm"] = [float(P_[0]), float(D.ZM - P_[1]), float(ZP - D.LAY_C[0])]
    man["tower_world_mm"] = [0.0, float(D.ZM - (D.CH_Y[0] + D.CH_Y[1]) / 2), float(ZP - 40.0)]
    (BUILD / "manifest.json").write_text(json.dumps(man, indent=1))


def main():
    import time
    t = time.time()
    res = dict(version=VERSION, material="PLA", status="model checks only, nothing printed yet",
               uses="the arm drive of desk d14, unchanged (see cad/desk/versions/d14)",
               geometry=dict(base_board_to_front_plate_mm=ZP, base_board_to_handle_bolt_head_mm=round(ZP - D.LAY_C[0] + W_HEAD + HEAD[1], 1),
                             base_board_to_knob_top_mm=round(ZP - D.LAY_C[0] + KNOB["top"], 1),
                             deck_top_world_mm=round(ZP - DECK_TOP, 1), leg_height_mm=round(ZP - DECK_TOP - DECK_T, 1),
                             deck_board_mm=[DECK["x"][1] - DECK["x"][0], DECK["y"][1] - DECK["y"][0], DECK_T],
                             base_board_mm=[BOARD["x"][1] - BOARD["x"][0], BOARD["y"][1] - BOARD["y"][0], BOARD["t"]],
                             handle_bolt=f"M8 x {BOLT_L:.0f} socket head", workspace="as d14, 250 x 325 mm, level"))
    res["print"] = export()
    print("print", round(time.time() - t, 1))
    template_svg(RELEASE / "template_a3.svg")
    res["interference_centre_pose"] = D.overlaps(bench_items()[0])
    res["sweep"] = sweep()
    print("sweep", round(time.time() - t, 1), res["sweep"]["colliding_pairs"])
    res["clearance"] = clearances()
    res["must_collide"] = must_collide()
    res["force"] = force()
    res["from_d14"] = dict(FROM_D14)
    (RELEASE / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    export_scenes()
    print(json.dumps({k: res[k] for k in ("geometry", "interference_centre_pose", "sweep", "clearance", "must_collide", "force")},
                     indent=1, default=float, ensure_ascii=False))
    for n, r in res["print"].items():
        print(f"{n:16s} {r['size_mm']} {r['volume_cm3']:6.1f} cm3 wt={r['watertight']} b={r['bodies']} "
              f"flat={r['overhang_flat_mm2']} slope={r['overhang_sloped_mm2']} bed={r['bed_contact_mm2']} brim={r['brim']} fit={r['fits_256_bed']}")
    print("done", round(time.time() - t, 1))


if __name__ == "__main__":
    main()
