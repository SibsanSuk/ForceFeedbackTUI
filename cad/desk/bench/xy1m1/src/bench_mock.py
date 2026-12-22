"""Passive two-axis mockup on the flat bench (xy1m1): no power, moved by hand.

    cd cad/desk && ../../.venv/bin/python bench_mock.py

Everything of xy1 and of the d14 arm drive is used unchanged. This script adds
  dummies (mk_*)   printed stand-ins for hardware that has not arrived: 608 bearings, the two
                   8 mm D-shafts, the three M8 bolts and their nuts, the two RS-775 motors, the
                   MT6701 boards and magnets. Each has the envelope of the real part and comes
                   out again without touching the frame.
  joint encoders   one MT6701 per base joint, on the back end of the arm shaft (not on the
                   drum, which turns several times over the travel): enc_collar (the d14 collar
                   with a magnet cup), enc_bridge (fixed plate on the rear plate), enc_carrier
                   (slides in the bridge, holds the board), enc_shim (sets the air gap),
                   enc_center (gauge that centres the bridge on the magnet cups)
  controller       ctrl_base (stays on the base board), ctrl_plate (replaceable), ctrl_claw
                   (four, they grip a board by its edges, so no hole pattern is fixed)
  mk_glide         stands in for bench_pointer: a dome that rests on the deck and carries the
                   handle, because printed bushings have more play than 608 bearings
  mk_gauge         fit tests for the new parts, printed first

Frames are those of bench_xy.py: parts are built in the plane frame of desk.py and turned by
bench_xy.to_bench() for pictures.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import desk as D  # noqa: E402
import bench_xy as B  # noqa: E402
from desk import P, CK, Manifold, box, ccyl, cyl, hcyl, hexagon  # noqa: E402

VERSION = "xy1m1"
RELEASE = HERE / "bench" / VERSION
BUILD = HERE / "bench" / "build_m1"
D14_STL = HERE / "versions" / "d14" / "stl"
XY1_STL = HERE / "bench" / "xy1" / "stl"

# ---------------------------------------------------------------- dummies
MB = dict(od=21.9, bore=8.3, w=6.9)          # 608 stand-in: a plain bushing, a hand push in the 22.15 pocket
PIN_R, FLAT_X = 3.95, 3.0                    # printed pins and shafts: 7.9 mm, lying on a flat 3 mm from the axis
NECK_R = 2.75                                # neck that a nut clip snaps on
NUT_H = B.NUT_H                              # 6.5
CLIP = dict(h=6.3, bore=3.0, slot=5.3, hinge=1.8)

# ---------------------------------------------------------------- joint encoders
ZS = D.LEV_HUB[0] + D.YAW_BRG[0]             # 59: plane z = ZS - z of the collar's own frame
SHAFT_END = D.LEV_HUB[1]                     # 60
CAP_TIP = SHAFT_END + 0.3 + 0.5 + D.MAG_H + D.MAG_REC     # 63.4: end of the magnet cup
CAP_TIP_R = 4.7
CAP_ROOT_R = 9.9                             # 44 deg cone from here (at the collar body) to the tip
ZMAG = CAP_TIP - D.MAG_REC                   # 63.3: face of the magnet
SHIM_T, N_SHIM = 0.4, 1                      # one shim is the nominal build
CAR = dict(r=18.95, in_r=14.5, low_r=12.0, low_x=10.2, board=23.0, board_t=1.6, chip_h=1.5, gap0=0.6, pocket=1.5,
           screw_x=13.4, taper=(9.8, 14.1))
CAR_L = ZMAG + CAR["gap0"] + CAR["chip_h"] + CAR["pocket"] - D.REAR[1]        # 18.9
BR_Z = (D.REAR[1] + 0.1, D.REAR[1] + 6.1, D.REAR[1] + 10.1)                   # plate and bosses of the bridge
BR_BOSS_R, BR_BORE, BR_SCREW_A, BR_SCREW_Z, BR_NUT_R, BR_LUG = 25.5, 19.1, 20.0, 54.0, 22.0, 28.5
MOUNTS = (D.BAL_MOUNTS[0][0], D.BAL_MOUNTS[1][1], (D.MOTORS[0][0] + D.CUP_LUG_R, D.MOTORS[0][1]))
STRUTS = (((36.0, 304.0), 6.0, 5.5), ((29.0, 326.0), 5.0, 5.0), ((-10.0, 217.0), 6.0, 4.4))

# ---------------------------------------------------------------- controller mount
CT = dict(L=126.0, W=100.0, t=3.0, post=(55.0, 30.0), post_h=14.0, slots_x=(-42.0, -20.0, 20.0, 42.0), slot_y=42.3)
CTRL_AT = (20.0, 466.0)                      # plane x, y of its centre: on the base board beyond bench_rest
CLAW = dict(shelf=4.0, lip=5.9, top=10.0, face=-5.0)
GLIDE = dict(r=10.0, ball=6.0, lift=0.3)     # dome 0.3 mm over the deck in the model


def _union(ms) -> Manifold:
    out = Manifold()
    for m in ms:
        out += m
    return out


# ================================================================ dummies
def mk_bearing() -> Manifold:
    """608 stand-in, one piece: outside 21.9, bore 8.3, 6.9 wide. The pin turns in the bore."""
    return ccyl(MB["od"] / 2, 0, MB["w"], top=0.4, bottom=0.4) - cyl(MB["bore"] / 2, -1, MB["w"] + 1)


def _flat(z0, z1) -> Manifold:
    return box(FLAT_X, 30, -30, 30, z0 - 1, z1 + 1)


def mk_shaft() -> Manifold:
    """8 x 85 mm D-shaft stand-in (plane frame, axis at the origin, flat on +x as d_shaft)."""
    z0, z1 = D.LAY_A[0] + 1, SHAFT_END
    return ccyl(PIN_R, z0, z1, top=0.5, bottom=0.5) - _flat(z0, z1)


def mk_pin(z_head, head_h, head_r, z_nut, z_tail) -> Manifold:
    """M8 bolt stand-in in the plane frame, axis at the origin: head at z_head (the upper end
    in the bench), a neck where the nut is, and a flat along one side to print it lying down."""
    s = cyl(head_r, z_head, z_head + head_h) + ccyl(PIN_R, z_head, z_tail, top=0.5)
    s -= cyl(PIN_R + 1, z_nut, z_nut + NUT_H) - cyl(NECK_R, z_nut - 1, z_nut + NUT_H + 1)
    return s - _flat(z_head, z_tail)


Z_NUT_E = D.LAY_A[1] + 0.8                   # elbow nuts, under the 0.8 mm washer
Z_NUT_H = B.W_DISC + 1.0                     # nut 2 at the handle, under the 1 mm washer on the disc


def mk_pin_elbow(k) -> Manifold:
    return mk_pin((D.LAY_B[0], D.LAY_C[0])[k], P.M8_HEAD_H, 6.6, Z_NUT_E, Z_NUT_E + NUT_H + 1.5)


def mk_pin_handle() -> Manifold:
    return mk_pin(D.LAY_C[0] - B.W_HEAD - B.HEAD[1], B.HEAD[1], B.HEAD[0] / 2, Z_NUT_H, B.bolt_end())


def mk_nut() -> Manifold:
    """M8 nut stand-in: a hexagon 13 across flats that snaps sideways on the neck of a pin.
    A notch behind the bore leaves a 1.8 mm hinge, so the jaws open 0.1 mm each."""
    c = CLIP
    s = hexagon(B.NUT_AF, 0, c["h"]).rotate([0, 0, 30])
    s -= cyl(c["bore"], -1, c["h"] + 1) + box(0, 10, -c["slot"] / 2, c["slot"] / 2, -1, c["h"] + 1)
    s -= box(4.6, 10, -3.3, 3.3, -1, c["h"] + 1)                                     # lead-in
    s -= box(-10, -c["bore"] - c["hinge"], -1.0, 1.0, -1, c["h"] + 1)                # hinge notch
    return s


def mk_spacer() -> Manifold:
    """Nut 1 of the handle stand-in: it is inside the skirt of the knob, where a clip cannot go
    in sideways, so it is a plain ring that goes on along the pin. The knob rests on it."""
    return hexagon(B.NUT_AF, 0, NUT_H) - cyl(4.2, -1, NUT_H + 1)


def mk_motor() -> Manifold:
    """RS-775 stand-in in the motor frame of desk.motor(): face at z = 0, body to +z, shaft to
    -z. No terminal tabs (the real motor is 5 mm longer there). Two holes for M4 x 8, self-tapping."""
    m = cyl(P.M775_D / 2, 0, P.M775_L) + cyl(P.M775_BOSS_D / 2, -P.M775_BOSS_H, 0) + cyl(2.45, -P.M775_SHAFT_L, 0)
    for sy in (-1, 1):
        m -= cyl(1.75, -1, 8.0, 0, sy * P.M775_HOLE_SPACING / 2)
    return m


def mk_magnet() -> Manifold:
    return cyl(2.95, 0, D.MAG_H)


def mk_mt6701() -> Manifold:
    """MT6701 board stand-in: 23 x 23 x 1.6 with the chip in the middle, on the -z face. The
    hole positions are a guess from the shop photos; nothing here depends on them."""
    b = CAR["board"] / 2
    s = box(-b, b, -b, b, 0, CAR["board_t"]) + box(-2.45, 2.45, -1.95, 1.95, -CAR["chip_h"], 0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            s -= cyl(1.6, -1, 3, sx * 8.5, sy * 8.5)
    return s


def mk_glide() -> Manifold:
    """Stand-in for bench_pointer while the joints run on printed bushings: same seat on nut 2
    and the pin tail, but a dome that rests on the deck and carries the handle."""
    z_nut = Z_NUT_H
    z0 = z_nut + 0.3
    z_tail = B.bolt_end()
    zc = z_tail + 1.5
    r, rb = GLIDE["r"], GLIDE["ball"]
    ball = Manifold.sphere(rb, 64).translate([0, 0, B.DECK_TOP - GLIDE["lift"] - rb])
    s = cyl(r, z0, zc) + Manifold.hull(cyl(r, zc - 0.01, zc) + ball)
    s -= hexagon(B.NUT_AF + 0.25, z0 - 1, z_nut + NUT_H + 0.2)
    s -= cyl(4.0, z0, z_tail + 0.4)
    return s


def mk_gauge() -> Manifold:
    """Fit tests for the new parts, printed first: the bore of the bridge (carrier, shim and
    centring gauge go in it), the board pocket, the hexagon and bore of the pointer or glide
    (nut clip and pin tail), and the magnet pocket."""
    s = box(0, 72, 0, 46, 0, 9)
    s -= cyl(BR_BORE, -1, 10, 22.0, 23.0)
    p = CAR["board"] / 2 + 0.2
    s -= box(56 - p, 56 + p, 14 - p, 14 + p, 9 - CAR["pocket"], 10) + cyl(8.0, -1, 10, 56, 14)
    s -= hexagon(B.NUT_AF + 0.25, 9 - 6.7, 10, 50, 36) + cyl(4.0, -1, 10, 50, 36)
    s -= cyl(D.MAG_D / 2 + 0.05, 9 - D.MAG_H - D.MAG_REC, 10, 64, 36)
    return s


# ================================================================ joint encoders
def enc_collar() -> Manifold:
    """yaw_collar of d14 with a magnet cup: the same D-bore, boss and two M3 set screws in
    captive nuts, and below it a 45 deg cone over the end of the shaft with a pocket for the
    6 x 2.5 mm magnet. Own frame as yaw_collar (boss up); printed tip down."""
    z1 = D.YAW_BRG[0] - 1.0
    z0 = z1 - D.COLLAR["w"]
    zt = ZS - CAP_TIP
    s = cyl(D.COLLAR["r"], z0, z1) + cyl(D.COLLAR["boss"], z1 - 0.1, D.YAW_BRG[0])
    s += Manifold.hull(cyl(CAP_ROOT_R, z0 - 0.01, z0 + 0.01) + cyl(CAP_TIP_R, zt, zt + 0.01))
    cut = D.d_bore(ZS - SHAFT_END - 0.3, D.YAW_BRG[0] + 1)
    cut += cyl(D.MAG_D / 2 + 0.05, zt - 1, zt + D.MAG_REC + D.MAG_H)
    for ang in (0.0, 90.0):
        cut += P.nut_slot(D.COLLAR["nut"], ang, z0 + 4.2, z1)
    return s - cut


def collar_plane(i, phi) -> Manifold:
    return enc_collar().rotate([180, 0, 0]).translate([0, 0, ZS]).rotate([0, 0, phi]).translate([*D.JOINTS[i], 0])


def cap_r(z):
    """Radius of the magnet cup at plane z (58 .. CAP_TIP)."""
    return CAP_ROOT_R - (z - (ZS - 1.0)) * (CAP_ROOT_R - CAP_TIP_R) / (CAP_TIP - (ZS - 1.0))


def enc_bridge() -> Manifold:
    """Plane frame. A plate on the back of the rear plate, held by two of the M3 holes of the
    balance frame (not used on the bench) and one screw of the lower motor cup. A boss round
    each arm shaft has a 38.2 mm bore for a carrier and one M3 in a captive nut that holds it."""
    z0, z1, z2 = BR_Z
    J = D.JOINTS
    s = Manifold.hull(cyl(16.0, z0, z1, *J[0]) + cyl(16.0, z0, z1, *J[1]))
    for jx, jy in J:
        lug = box(20.0, BR_LUG, -6.5, 6.5, z0, z2).rotate([0, 0, BR_SCREW_A])
        s += Manifold.hull(cyl(BR_BOSS_R, z0, z2) + lug).translate([jx, jy, 0])
    for (a, ra, rb), b in zip(STRUTS, MOUNTS):
        s += Manifold.hull(cyl(ra, z0, z1, *a) + cyl(rb, z0, z1, *b))
    cut = Manifold()
    for jx, jy in J:
        cut += cyl(BR_BORE, z0 - 1, z2 + 1, jx, jy)
        cut += P.nut_slot(BR_NUT_R, BR_SCREW_A, BR_SCREW_Z, z2).translate([jx, jy, 0])
    for x, y in MOUNTS:
        cut += cyl(2.0, z0 - 1, z1 + 1, x, y)               # oversize: the centring gauges set the position
    return s - cut


def _low_bore(z0, z1) -> Manifold:
    return cyl(CAR["low_r"], z0, z1) ^ box(-CAR["low_x"], CAR["low_x"], -20, 20, z0 - 1, z1 + 1)


def enc_carrier() -> Manifold:
    """Own frame: z = 0 is the end that seats on the rear plate (or on shims), z grows away
    from the chassis. A ring that slides in the bridge; the board lies in a square pocket in
    the far end, chip toward the magnet, held by the heads of two M3 x 6 beside it."""
    c, L = CAR, CAR_L
    s = ccyl(c["r"], 0, L, bottom=0.5)
    t0, t1 = c["taper"]
    cut = cyl(c["in_r"], -1, t0) + Manifold.hull(cyl(c["in_r"], t0 - 0.01, t0) + _low_bore(t1 - 0.01, t1))
    cut += _low_bore(t1 - 0.005, L - c["pocket"] + 0.01)
    p = c["board"] / 2 + 0.2
    cut += box(-p, p, -p, p, L - c["pocket"], L + 1)
    for sx in (-1, 1):
        cut += cyl(1.25, 12.3, L + 1, sx * c["screw_x"], 0)
    cut += box(-1.0, 1.0, 17.0, 20.0, L - 1.0, L + 1)                               # mark: this side up
    return s - cut


def enc_shim() -> Manifold:
    return cyl(18.8, 0, SHIM_T) - cyl(14.6, -1, SHIM_T + 1)


def enc_center() -> Manifold:
    """Plane frame at a joint axis. Goes in the bore of the bridge and sits on the cone of the
    magnet cup, so the bore is centred on the magnet while the three screws are tightened."""
    za = ZS - 1.0 + 0.8                                     # 58.8
    s = cyl(CAR["r"], D.REAR[1] + 0.6, 66.0)
    cut = cyl(CAR["in_r"], 40, za) + Manifold.hull(cyl(cap_r(za), za - 0.01, za) + cyl(cap_r(62.5), 62.49, 62.5))
    cut += cyl(cap_r(62.5), 62.4, 67.0)
    return s - cut


def gap_at(shims) -> float:
    """Air gap magnet face to chip face with this many shims."""
    return CAR["gap0"] + shims * SHIM_T


# ================================================================ controller mount
def ctrl_base() -> Manifold:
    """Own frame (z up from the base board). Two beams with four posts on a 110 x 60 mm
    rectangle, M3 self-tapping from above, and one wood screw in each beam."""
    px, py = CT["post"]
    h = CT["post_h"]
    s = Manifold()
    for sx in (-1, 1):
        s += box(sx * px - 8, sx * px + 8, -py - 6, py + 6, 0, 5)
        for sy in (-1, 1):
            s += ccyl(5.5, 0, h, top=0.6, x=sx * px, y=sy * py)
    for sy in (-1, 1):
        s += box(-px, px, sy * py - 4, sy * py + 4, 0, 3)
    cut = Manifold()
    for sx in (-1, 1):
        for sy in (-1, 1):
            cut += cyl(1.25, h - 10, h + 1, sx * px, sy * py)
        cut += B._wood_screw(sx * px, 0, 5.0, 6.0)
    return s - cut


def ctrl_plate() -> Manifold:
    """Own frame, on the posts. The replaceable part: four slots across it for the claws, so
    a board is held by its long edges and no hole pattern is fixed; slots for cable ties."""
    L, W, t, h = CT["L"], CT["W"], CT["t"], CT["post_h"]
    s = Manifold.hull(_union([cyl(4.0, h, h + t, sx * (L / 2 - 4), sy * (W / 2 - 4)) for sx in (-1, 1) for sy in (-1, 1)]))
    px, py = CT["post"]
    cut = Manifold()
    for sx in (-1, 1):
        for sy in (-1, 1):
            cut += cyl(1.7, h - 1, h + t + 1, sx * px, sy * py)
    for x in CT["slots_x"]:
        cut += Manifold.hull(cyl(1.7, h - 1, h + t + 1, x, -CT["slot_y"]) + cyl(1.7, h - 1, h + t + 1, x, CT["slot_y"]))
    for x in (-31.0, 0.0, 31.0):
        for sy in (-1, 1):
            cut += box(x - 2.5, x + 2.5, sy * 46.5 - 1.0, sy * 46.5 + 1.0, h - 1, h + t + 1)
    return s - cut


def ctrl_claw() -> Manifold:
    """Own frame: screw axis at the origin, z up from the plate, jaw toward -y. The board edge
    lies on the 4 mm shelf under the lip. Printed on its side."""
    c = CLAW
    s = box(-6, 6, c["face"], 7, 0, c["top"]) + box(-6, 6, c["face"] - 3, c["face"], 0, c["shelf"])
    s += box(-6, 6, c["face"] - 2, c["face"], c["lip"], c["top"])
    return s - cyl(1.7, -1, c["top"] + 1)


def ctrl_to_plane(m: Manifold) -> Manifold:
    return m.rotate([180, 0, 0]).translate([CTRL_AT[0], CTRL_AT[1], B.ZP])


# ================================================================ assembly
def _axis(m):
    b = m.bounding_box()
    return ((b[0] + b[3]) / 2, (b[1] + b[4]) / 2), b[2], b[5]


def mock_items(xy=None, deck=True, shims=N_SHIM, glide=True, ctrl=True):
    """The bench of xy1 with the hardware replaced by the stand-ins and the joint encoders and
    the controller mount added. Plane frame. Materials: dummy = stand-in, new = new printed part."""
    items, st = B.bench_items(xy, deck=deck)
    q, A, Bp, P_, phi, psi = st
    out = []
    for n, mat, m in items:
        if n.startswith(("cable", "magnet_m", "encoder_m")):
            continue                                        # no cable, and no encoders on the drums in this plan
        if n.startswith("bearing"):
            c, z0, _ = _axis(m)
            out.append((n.replace("bearing", "mk_bearing"), "dummy", mk_bearing().translate([c[0], c[1], z0 + 0.05])))
        elif n in ("shaft_0", "shaft_1"):
            i = int(n[-1])
            out.append((f"mk_shaft_{i}", "dummy", mk_shaft().rotate([0, 0, phi[i]]).translate([*D.JOINTS[i], 0])))
        elif n in ("motor_0", "motor_1"):
            i = int(n[-1])
            out.append((f"mk_motor_{i}", "dummy", mk_motor().translate([*D.MOTORS[i], (D.F_LOW, D.F_UP)[i]])))
        elif n.startswith("collar_"):
            i = int(n[-1])
            out.append((f"enc_collar_{i}", "new", collar_plane(i, phi[i])))
        elif n in ("bolt_elbow_lower", "bolt_elbow_upper"):
            k = 0 if n.endswith("lower") else 1
            out.append((f"mk_pin_elbow_{k}", "dummy", mk_pin_elbow(k).translate([*Bp[k], 0])))
            out.append((f"mk_nut_elbow_{k}", "dummy", mk_nut().rotate([0, 0, phi[k] + 90]).translate([*Bp[k], Z_NUT_E + 0.1])))
        elif n == "bolt_handle":
            out.append(("mk_pin_handle", "dummy", mk_pin_handle().translate([*P_, 0])))
        elif n == "nut_1":
            out.append(("mk_spacer", "dummy", B.knob_frame(mk_spacer().translate([0, 0, B.W_NUT1]), P_)))
        elif n == "nut_2":
            out.append(("mk_nut_handle", "dummy", mk_nut().rotate([0, 0, 30]).translate([*P_, Z_NUT_H + 0.1])))   # flats as the pocket of the glide
        elif n == "bench_pointer" and glide:
            out.append(("mk_glide", "dummy", mk_glide().translate([*P_, 0])))
        else:
            out.append((n, mat, m))
    out.append(("enc_bridge", "new", enc_bridge()))
    for i, (jx, jy) in enumerate(D.JOINTS):
        zt = D.REAR[1] + shims * SHIM_T
        for k in range(shims):
            out.append((f"enc_shim_{i}_{k}", "new", enc_shim().translate([jx, jy, D.REAR[1] + k * SHIM_T])))
        out.append((f"enc_carrier_{i}", "new", enc_carrier().translate([jx, jy, zt])))
        zb = zt + CAR_L - CAR["pocket"]
        out.append((f"mk_mt6701_{i}", "dummy", mk_mt6701().translate([jx, jy, zb])))
        out.append((f"mk_magnet_{i}", "dummy", mk_magnet().translate([jx, jy, ZMAG - D.MAG_H])))
        heads = Manifold()
        for sx in (-1, 1):
            heads += cyl(2.75, zb + CAR["board_t"], zb + CAR["board_t"] + 3.0, jx + sx * CAR["screw_x"], jy)
        out.append((f"screw_board_{i}", "steel", heads))
    if ctrl:
        out.append(("ctrl_base", "new", ctrl_to_plane(ctrl_base())))
        out.append(("ctrl_plate", "new", ctrl_to_plane(ctrl_plate())))
        k = 0
        for x in (-20.0, 20.0):
            for sy in (-1, 1):
                claw = ctrl_claw() if sy > 0 else ctrl_claw().rotate([0, 0, 180])
                out.append((f"ctrl_claw_{k}", "new", ctrl_to_plane(claw.translate([x, sy * 31.0, CT["post_h"] + CT["t"]]))))
                k += 1
    return out, st


# print orientation: None = as built
PRINTED = {
    # name: (build, quantity, rotation, kind, note)
    "mk_gauge": (mk_gauge, 1, None, "tool", "fit tests, print first"),
    "mk_bearing": (mk_bearing, 14, None, "dummy", "608 bearing, 12 needed and 2 spare"),
    "mk_shaft": (mk_shaft, 2, [0, 90, 0], "dummy", "8 x 85 mm D-shaft"),
    "mk_pin_elbow_lower": (lambda: mk_pin_elbow(0), 1, [0, 90, 0], "dummy", "M8 elbow bolt, lower"),
    "mk_pin_elbow_upper": (lambda: mk_pin_elbow(1), 1, [0, 90, 0], "dummy", "M8 elbow bolt, upper"),
    "mk_pin_handle": (mk_pin_handle, 1, [0, 90, 0], "dummy", "M8 x 75 handle bolt"),
    "mk_nut": (mk_nut, 4, None, "dummy", "M8 nut, 3 needed and 1 spare"),
    "mk_spacer": (mk_spacer, 1, None, "dummy", "M8 nut 1 inside the knob"),
    "mk_motor": (mk_motor, 2, [180, 0, 0], "dummy", "RS-775 motor"),
    "mk_magnet": (mk_magnet, 2, None, "dummy", "6 x 2.5 mm magnet"),
    "mk_mt6701": (mk_mt6701, 2, [180, 0, 0], "dummy", "MT6701 board 23 x 23 mm"),
    "mk_glide": (mk_glide, 1, None, "dummy", "stands in for bench_pointer"),
    "enc_collar": (enc_collar, 2, None, "new", "replaces yaw_collar on the bench"),
    "enc_bridge": (enc_bridge, 1, None, "new", "fixed sensor plate"),
    "enc_carrier": (enc_carrier, 2, None, "new", "board carrier, reprint when the board is measured"),
    "enc_shim": (enc_shim, 6, None, "new", "0.4 mm, two layers"),
    "enc_center": (enc_center, 2, [180, 0, 0], "tool", "centring gauge for the bridge"),
    "ctrl_base": (ctrl_base, 1, None, "new", "stays on the base board"),
    "ctrl_plate": (ctrl_plate, 1, None, "new", "replaceable plate"),
    "ctrl_claw": (ctrl_claw, 4, [0, 90, 0], "new", "edge clamp for the controller board"),
}
FROM_D14 = [("fit_gauge", 1), ("chassis_front", 1), ("chassis_rear", 1), ("motor_cup", 1), ("upper_cup", 1), ("sector_lower", 1),
            ("sector_upper", 1), ("drum", 2), ("proximal", 2), ("distal_lower", 1), ("distal_upper", 1), ("elbow_spacer", 1),
            ("pin_washer", 8), ("pin_washer_thin", 3)]
FROM_XY1 = [("bench_wall", 1), ("bench_rest", 1), ("bench_knob", 1), ("bench_knob_cap", 1), ("bench_pointer", 1), ("bench_leg", 4)]

# plates for a 256 x 256 mm bed, in the order to print them
PLATES = [
    ("1_fit", "fit tests: check these before the rest",
     [("fit_gauge", 1), ("mk_gauge", 1), ("mk_bearing", 2), ("mk_shaft", 1), ("mk_pin_elbow_lower", 1), ("mk_nut", 1),
      ("enc_collar", 1), ("enc_carrier", 1), ("enc_shim", 2), ("pin_washer", 2)]),
    ("2_joints", "pivots, handle and encoder parts",
     [("mk_bearing", 12), ("mk_shaft", 1), ("mk_pin_elbow_upper", 1), ("mk_pin_handle", 1), ("mk_nut", 3), ("mk_spacer", 1),
      ("pin_washer", 6), ("pin_washer_thin", 3), ("elbow_spacer", 1), ("enc_collar", 1), ("enc_carrier", 1), ("enc_shim", 4),
      ("enc_center", 2), ("mk_magnet", 2), ("mk_mt6701", 2), ("bench_knob", 1), ("bench_knob_cap", 1), ("mk_glide", 1),
      ("bench_pointer", 1), ("ctrl_claw", 4), ("proximal", 2)]),
    ("3_distal_lower", "lower distal link, on the diagonal", [("distal_lower", 1)]),
    ("4_distal_upper", "upper distal link, on the diagonal", [("distal_upper", 1)]),
    ("5_front", "front half of the box", [("chassis_front", 1)]),
    ("6_rear", "rear half of the box", [("chassis_rear", 1)]),
    ("7_inside", "sectors (they carry the joint stops), motor cups, sensor plate",
     [("sector_lower", 1), ("sector_upper", 1), ("motor_cup", 1), ("upper_cup", 1), ("enc_bridge", 1), ("drum", 2)]),
    ("8_cradle", "the two cradle pieces", [("bench_wall", 1), ("bench_rest", 1)]),
    ("9_last", "size dummies, controller mount and deck legs: not needed to move the arms",
     [("mk_motor", 2), ("bench_leg", 4), ("ctrl_base", 1), ("ctrl_plate", 1)]),
]
BED, BED_MARGIN, PART_GAP = 256.0, 3.0, 3.0


# ================================================================ checks
def sweep() -> dict:
    hits, worst = 0, {}
    ps = B.poses()
    for kind, xy in ps:
        items, _ = mock_items(xy)
        for v, a, b in D.overlaps(items):
            hits += 1
            key = f"{a} / {b}"
            if v > worst.get(key, (0,))[0]:
                worst[key] = (v, [round(xy[0]), round(xy[1])], kind)
    return dict(poses=len(ps), workspace_poses=sum(1 for k, _ in ps if k == "workspace"), colliding_pairs=hits,
                worst={k: dict(mm3=v[0], handle_plane_mm=v[1], poses=v[2]) for k, v in worst.items()})


def _gap(a: Manifold, b: Manifold, reach=40.0) -> float:
    return round(float(a.min_gap(b, reach)), 2)


def clearances() -> dict:
    items, st = mock_items()
    get = {n: m for n, _, m in items}
    out = {}
    out["air_gap_magnet_to_chip_mm"] = {f"{k}_shims": round(gap_at(k), 2) for k in range(4)}
    rot = get["enc_collar_0"] + get["mk_magnet_0"]
    out["carrier_to_collar_and_magnet_cup_mm"] = _gap(get["enc_carrier_0"], rot)
    out["board_to_magnet_cup_mm"] = _gap(get["mk_mt6701_0"], rot)
    out["bridge_to_collar_mm"] = _gap(get["enc_bridge"], get["enc_collar_0"] + get["enc_collar_1"])
    out["bridge_to_lower_motor_mm"] = _gap(get["enc_bridge"], get["mk_motor_0"])
    out["bridge_to_upper_motor_cup_mm"] = _gap(get["enc_bridge"], get["upper_cup"] + get["mk_motor_1"])
    out["bridge_to_cradle_mm"] = _gap(get["enc_bridge"], get["bench_wall"] + get["bench_rest"])
    low = max(get[f"screw_board_{i}"].bounding_box()[5] for i in range(2))
    out["under_the_boards_to_base_board_mm"] = round(B.ZP - low, 1)
    out["glide_to_deck_mm"] = round(GLIDE["lift"], 2)
    top = min(get[f"ctrl_claw_{k}"].bounding_box()[2] for k in range(4))            # smallest plane z = highest
    out["controller_claws_top_above_base_board_mm"] = round(B.ZP - top, 1)
    out["arms_above_base_board_mm"] = round(B.ZP - D.LAY_A[1], 1)                    # underside of the proximal links
    out["ctrl_base_to_bench_rest_mm"] = _gap(get["ctrl_base"] + get["ctrl_plate"], get["bench_rest"], 60.0)
    px = ctrl_to_plane(ctrl_plate()).bounding_box()
    out["ctrl_plate_end_to_base_board_edge_for_usb_mm"] = round(px[0] - B.BOARD["x"][0], 1)
    out["ctrl_plate_past_base_board_edge_mm"] = round(max(0.0, px[4] - B.BOARD["y"][1]), 1)
    return out


def assembly_paths() -> list:
    """Parts that must come out without taking anything else apart: slide each one along its
    way out and report what it runs into."""
    items, st = mock_items()
    rows = []

    def run(name, moving, others, direction, dist, note, step=1.0):
        worst, hit = 0.0, ""
        mb = moving.bounding_box()
        for d in np.arange(step, dist + 0.01, step):
            mv = moving.translate([direction[0] * d, direction[1] * d, direction[2] * d])
            b = mv.bounding_box()
            for n, m in others:
                ob = m.bounding_box()
                if any(b[j] > ob[j + 3] or ob[j] > b[j + 3] for j in range(3)):
                    continue
                v = (mv ^ m).volume()
                if v > worst:
                    worst, hit = v, n
        rows.append(dict(part=name, way=note, travel_mm=dist, free=bool(worst < 0.5), hits=hit if worst >= 0.5 else "",
                         shared_mm3=round(worst, 1)))

    for i in range(2):
        group = [n for n, _, _ in items if n in (f"enc_carrier_{i}", f"mk_mt6701_{i}", f"screw_board_{i}")]
        moving = _union([m for n, _, m in items if n in group])
        others = [(n, m) for n, _, m in items if n not in group and not n.startswith("cable")]
        run(f"enc_carrier_{i} with its board", moving, others, (0, 0, 1), 30.0, "straight out of the bridge, away from the box")
    gone = ("enc_carrier", "mk_mt6701", "screw_board", "enc_shim", "enc_bridge")
    others = [(n, m) for n, _, m in items if not n.startswith(gone)]
    run("enc_bridge", dict((n, m) for n, _, m in items)["enc_bridge"], others, (0, 0, 1), 25.0,
        "off the rear plate with both collars and magnets in place")
    a = math.radians(BR_SCREW_A)
    for i, (jx, jy) in enumerate(D.JOINTS):
        key = hcyl(2.2, 110.0, "x", (BR_LUG + 55.0, 0, BR_SCREW_Z)).rotate([0, 0, BR_SCREW_A]).translate([jx, jy, 0])
        hit = [(n, round((key ^ m).volume(), 1)) for n, _, m in items if (key ^ m).volume() > 0.5]
        rows.append(dict(part=f"hex key to the carrier screw of joint {i}", way=f"110 mm straight out at {BR_SCREW_A:.0f} deg, box on the cradle",
                         travel_mm=110.0, free=not hit, hits=", ".join(n for n, _ in hit), shared_mm3=sum(v for _, v in hit)))
    for k in range(2):
        nut = dict((n, m) for n, _, m in items)[f"mk_nut_elbow_{k}"]
        d = st[4][k] + 90.0
        others = [(n, m) for n, _, m in items if n not in (f"mk_nut_elbow_{k}", f"mk_pin_elbow_{k}")]
        run(f"mk_nut_elbow_{k}", nut, others, (-math.cos(math.radians(d)), -math.sin(math.radians(d)), 0), 16.0,
            "sideways off the neck of the pin")
    return rows


def envelopes() -> list:
    """Each stand-in must stay inside the real part it replaces, so the frame that takes the
    stand-in takes the real part."""
    rows = []

    def add(name, dummy, real, note):
        rows.append(dict(dummy=name, outside_the_real_part_mm3=round((dummy - real).volume(), 2), note=note))
    add("mk_bearing", mk_bearing().translate([0, 0, 0.05]), cyl(P.BRG_OD / 2, 0, P.BRG_W), "608: 22 x 7 (the bore is compared below)")
    add("mk_shaft", mk_shaft(), D.d_shaft(D.LAY_A[0] + 1, SHAFT_END), "8 mm D-shaft, 85 mm, flat 1 mm deep")
    real_m = D.motor(0.0)
    add("mk_motor", mk_motor(), real_m, "RS-775 without its terminal tabs")
    add("mk_magnet", mk_magnet(), cyl(D.MAG_D / 2, 0, D.MAG_H), "6 x 2.5 mm")
    add("mk_pin_elbow_lower + nut", mk_pin_elbow(0) + mk_nut().translate([0, 0, Z_NUT_E + 0.1]),
        D.m8((0, 0), D.LAY_B[0], Z_NUT_E) + cyl(7.6, Z_NUT_E, Z_NUT_E + NUT_H), "M8 bolt and the circle round its nut")
    rows.append(dict(dummy="bores", note=f"mk_bearing bore {MB['bore']} mm (608: 8.0), pins and shafts {2 * PIN_R} mm (real: 8.0)"))
    return rows


def must_collide() -> list:
    items, st = mock_items()
    get = {n: m for n, _, m in items}
    tests = []

    def add(name, a, b, note):
        v = (a ^ b).volume()
        tests.append(dict(test=name, blocked=bool(v > 0.05), note=f"shared volume {v:.1f} mm3 ({note})"))
    sensor = get["enc_carrier_0"] + get["mk_mt6701_0"]
    add("carrier with no shim pushed 1 mm past its seat", sensor.translate([0, 0, -SHIM_T * N_SHIM - 1.0]),
        get["mk_magnet_0"] + get["enc_collar_0"] + get["chassis_rear"], "the chip on the magnet, the ring on the rear plate")
    add("bridge 4 mm toward the lower motor", get["enc_bridge"].translate([-4.0, 0, 0]), get["mk_motor_0"], "the tab on the motor body")
    add("bridge 30 mm toward bench_wall", get["enc_bridge"].translate([0, -30.0, 0]), get["bench_wall"], "the boss on a shelf pad")
    add("carrier 0.5 mm off centre", get["enc_carrier_0"].translate([0.5, 0, 0]), get["enc_bridge"], "the ring in the bore")
    add("deck 5 mm higher", get["deck"].translate([0, 0, -5.0]), get["mk_pin_elbow_0"] + get["mk_pin_elbow_1"] + get["mk_glide"],
        "the pin tails and the glide")
    near = B.fk_plane(D.PHI[0][0] - D.STOP_OVER, D.PHI[1][1] + D.STOP_OVER)[0]
    add("glide 10 mm longer, handle folded in to the stops", mk_glide().translate([near[0], near[1], 10.0]),
        get["chassis_front"] + get["chassis_rear"], f"handle at plane {near[0]:.0f}, {near[1]:.0f}")
    top = ctrl_to_plane(ctrl_plate().translate([0, 0, 125.0]))
    arms = Manifold()
    for kind, xy in B.poses():
        for n, _, m in D.arm_items(xy)[0]:
            if n.startswith("proximal"):
                arms += m
    add("controller plate lifted 125 mm", top, arms, "the upper proximal link sweeps over it")
    return tests


def kinematics() -> dict:
    """What two encoders on the base joints give at the handle (from the model)."""
    step = math.radians(360.0 / 16384)
    per, err = [], []
    for xy in D.workspace_grid(9):
        q = D.FB.ik(D.plane_to_sim(xy))
        J = D.FB.jacobian(q)
        per.append(float(np.linalg.norm(J, axis=0).max()) * 1000.0)       # mm per rad of one joint
        ph = D.pose(tuple(map(float, xy)))[4]
        err.append(float(np.hypot(*(B.fk_plane(*ph)[0] - np.array(xy)))))
    per = np.array(per)
    return dict(joint_ranges_deg=[[round(float(v), 1) for v in r] for r in D.PHI],
                stops_past_each_end_deg=D.STOP_OVER,
                handle_mm_per_count_14bit=dict(median=round(float(np.median(per)) * step, 3), worst=round(float(per.max()) * step, 3)),
                handle_mm_per_degree_of_sensor_error=dict(median=round(float(np.median(per)) * math.radians(1.0), 2),
                                                          worst=round(float(per.max()) * math.radians(1.0), 2)),
                forward_kinematics_round_trip_max_mm=round(max(err), 6),
                note="angles are the plane angles of the two proximal links; fk_plane() in bench_xy.py turns them into x, y")


def play() -> dict:
    """Estimate of the sag at the handle from the play of printed bushings (no deck under it)."""
    out = {}
    for c in (0.15, 0.3, 0.5):
        shaft = c / 48.0 * 450.0                # two bushings 48 mm apart (outer edges), handle up to 450 mm out
        elbow = c / 16.0 * D.L2                 # two bushings 16 mm apart, 280 mm link
        out[f"clearance_{c}_mm"] = dict(from_base_joint=round(shaft, 1), from_elbow=round(elbow, 1), total=round(shaft + elbow, 1))
    return dict(estimate_mm=out, note="diametral clearance pin to bushing; 608 bearings have about 0.02 mm. "
                "With the deck in place the glide carries the handle and the sag does not show.")


# ================================================================ export
def _oriented(build, rot) -> Manifold:
    m = build()
    if rot:
        m = m.rotate(rot)
    lo = m.bounding_box()
    return m.translate([-lo[0], -lo[1], -lo[2]])


def estimate(tm) -> dict:
    """Rough filament and time, NOT a slice: two walls and top and bottom as a 0.9 mm skin, 15 %
    infill inside, and 6 to 12 mm3/s averaged over the job."""
    skin = min(float(tm.volume), float(tm.area) * 0.9)
    ext = skin + 0.15 * max(0.0, float(tm.volume) - skin)
    return dict(filament_g=round(ext * 1.24e-3, 1), hours_low=round(ext / 12.0 / 3600, 2), hours_high=round(ext / 6.0 / 3600, 2))


def export() -> dict:
    RELEASE.mkdir(parents=True, exist_ok=True)
    stl = RELEASE / "stl"
    if stl.exists():
        shutil.rmtree(stl)
    stl.mkdir()
    rep = {}
    for name, (build, qty, rot, kind, note) in PRINTED.items():
        tm = D.to_trimesh(_oriented(build, rot))
        fn = stl / f"{name}.stl"
        tm.export(fn)
        r = CK.print_report(name, tm)
        r.update(qty=qty, kind=kind, note=note, sha1=hashlib.sha1(fn.read_bytes()).hexdigest()[:12],
                 fits_256_bed=bool(max(r["size_mm"][:2]) <= BED - 2 * BED_MARGIN), estimate_each=estimate(tm))
        rep[name] = r
    return rep


def load_part(name) -> trimesh.Trimesh:
    for folder in (RELEASE / "stl", XY1_STL, D14_STL):
        fn = folder / f"{name}.stl"
        if fn.exists():
            return trimesh.load_mesh(fn)
    raise FileNotFoundError(name)


def _hull2(pts):
    pts = sorted(set(map(tuple, np.round(pts, 3))))
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(reversed(pts))
    return np.array(lo[:-1] + up[:-1])


def _apart(A, Bq, gap) -> bool:
    """True if two convex polygons are at least `gap` apart along one of their edge normals."""
    for poly in (A, Bq):
        e = np.roll(poly, -1, axis=0) - poly
        nrm = np.stack([e[:, 1], -e[:, 0]], axis=1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        pa, pb = A @ nrm.T, Bq @ nrm.T
        if np.any(pb.min(axis=0) - pa.max(axis=0) >= gap) or np.any(pa.min(axis=0) - pb.max(axis=0) >= gap):
            return True
    return False


def pack(parts):
    """Greedy placing of convex footprints on the bed. parts: list of (name, mesh). Returns the
    placements (name, angle, dx, dy, hull) or None if one does not fit."""
    placed = []
    todo = sorted(parts, key=lambda p: -max(p[1].extents[:2]))
    lo_, hi_ = BED_MARGIN, BED - BED_MARGIN
    for name, tm in todo:
        best = None
        angs = (0.0, 90.0, 45.0, 135.0) if max(tm.extents[:2]) > hi_ - lo_ else (0.0, 90.0)
        for ang in angs:
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            h = _hull2(tm.vertices[:, :2] @ np.array([[c, s], [-s, c]]))
            h = h - h.min(axis=0)
            w = h.max(axis=0)
            if w[0] > hi_ - lo_ or w[1] > hi_ - lo_:
                continue
            for y in np.arange(lo_, hi_ - w[1] + 0.01, 3.0):
                if best is not None and y >= best[0]:
                    break
                for x in np.arange(lo_, hi_ - w[0] + 0.01, 3.0):
                    q = h + (x, y)
                    ok = True
                    for _, _, _, _, hp in placed:
                        if q[:, 0].min() > hp[:, 0].max() + PART_GAP or hp[:, 0].min() > q[:, 0].max() + PART_GAP or \
                                q[:, 1].min() > hp[:, 1].max() + PART_GAP or hp[:, 1].min() > q[:, 1].max() + PART_GAP:
                            continue
                        if not _apart(q, hp, PART_GAP):
                            ok = False
                            break
                    if ok:
                        best = (y, x, ang, q)
                        break
                if best is not None and best[0] == y:
                    break
        if best is None:
            return None
        y, x, ang, q = best
        placed.append((name, ang, float(x), float(y), q))
    return placed


def write_3mf(fn: Path, meshes):
    """Minimal 3MF (core spec): one object per piece, already in place on the bed, in mm."""
    import zipfile
    obj, build = [], []
    for k, (name, tm) in enumerate(meshes, start=1):
        v = "".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in tm.vertices)
        t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tm.faces)
        obj.append(f'<object id="{k}" type="model" name="{name}"><mesh><vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>')
        build.append(f'<item objectid="{k}"/>')
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(obj)}</resources><build>{"".join(build)}</build></model>')
    types = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(fn, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


def plates(print_rep) -> list:
    """Arrange every plate, write one 3MF (or STL) per plate and a plan as SVG."""
    out_dir = RELEASE / "plates"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rows, svg = [], []
    cols = 3
    cell = BED + 24.0
    for k, (key, title, content) in enumerate(PLATES):
        parts = []
        for name, qty in content:
            tm = load_part(name)
            parts += [(name, tm)] * qty
        placed = pack(parts)
        if placed is None:
            rows.append(dict(plate=key, title=title, fits=False, parts=dict(content)))
            continue
        meshes, vol, ext = [], 0.0, 0.0
        by = dict(parts)
        for name, ang, x, y, q in placed:
            tm = by[name].copy()
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            v = tm.vertices.copy()
            xy = v[:, :2] @ np.array([[c, s], [-s, c]])
            xy = xy - xy.min(axis=0) + (x, y)
            tm.vertices = np.column_stack([xy, v[:, 2] - v[:, 2].min()])
            meshes.append((name, tm))
            vol += float(tm.volume)
            e = estimate(tm)
            ext += e["filament_g"]
        fn = out_dir / f"plate_{key}.3mf"
        write_3mf(fn, meshes)
        hmax = max(float(tm.extents[2]) for _, tm in meshes)
        mm3 = ext / 1.24e-3
        rows.append(dict(plate=key, title=title, fits=True, file=fn.name, parts=dict(content), pieces=len(meshes),
                         model_volume_cm3=round(vol / 1000, 1), tallest_mm=round(hmax, 1),
                         estimate=dict(filament_g=round(ext), hours_low=round(mm3 / 12.0 / 3600, 1), hours_high=round(mm3 / 6.0 / 3600, 1)),
                         sliced=False))
        ox, oy = 12 + (k % cols) * cell, 30 + (k // cols) * (cell + 16)
        svg.append(f'<rect x="{ox}" y="{oy}" width="{BED}" height="{BED}" fill="#fff" stroke="#000" stroke-width="0.6"/>')
        svg.append(f'<text x="{ox}" y="{oy - 6}" font-size="9">plate {key}: {len(meshes)} pieces, tallest {hmax:.0f} mm</text>')
        for name, ang, x, y, q in placed:
            kind = PRINTED[name][3] if name in PRINTED else "have"
            col = {"dummy": "#f2a7c3", "new": "#8fd3c0", "tool": "#ffe08a", "have": "#cfd4da"}[kind]
            pts = " ".join(f"{ox + px:.1f},{oy + BED - py:.1f}" for px, py in q)
            svg.append(f'<polygon points="{pts}" fill="{col}" stroke="#333" stroke-width="0.4"/>')
            cx, cy = q.mean(axis=0)
            if max(q.max(axis=0) - q.min(axis=0)) > 34:
                svg.append(f'<text x="{ox + cx:.1f}" y="{oy + BED - cy + 2:.1f}" font-size="6" text-anchor="middle">{name}</text>')
    n_rows = (len(PLATES) + cols - 1) // cols
    W, H = 24 + cols * cell, 40 + n_rows * (cell + 16) + 20
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif">',
            f'<rect width="{W}" height="{H}" fill="#f6f7f8"/>',
            f'<text x="12" y="14" font-size="10">xy1m1 plates for a 256 x 256 mm bed (footprints seen from above). '
            f'pink = stand-in, green = new part, yellow = gauge or tool, grey = existing d14 or xy1 part</text>']
    (out_dir / "plate_plan.svg").write_text("\n".join(head + svg + ["</svg>"]), encoding="utf-8")
    return rows


def plan_svg(fn: Path):
    """Top view with the outer sizes, the pivots, the travel and where the hardware goes.
    Seen from above the bench: page right = plane +x, page down = plane +y."""
    X0, Y0 = B.BOARD["x"][0] - 40.0, B.BOARD["y"][0] - 46.0
    W, H = B.BOARD["x"][1] - B.BOARD["x"][0] + 80.0, B.BOARD["y"][1] - B.BOARD["y"][0] + 96.0
    px = lambda x: x - X0                                          # noqa: E731
    py = lambda y: y - Y0                                          # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W * 2}" height="{H * 2}" font-family="Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#fff"/>']

    def rect(x0, x1, y0, y1, fill, stroke="#333", sw=0.6, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<rect x="{px(x0):.1f}" y="{py(y0):.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def text(x, y, s, size=7, anchor="start", fill="#000"):
        o.append(f'<text x="{px(x):.1f}" y="{py(y):.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}">{s}</text>')

    def dim_h(x0, x1, y, s):
        o.append(f'<path d="M{px(x0):.1f} {py(y):.1f}H{px(x1):.1f}M{px(x0):.1f} {py(y) - 3:.1f}v6M{px(x1):.1f} {py(y) - 3:.1f}v6" stroke="#06c" stroke-width="0.5" fill="none"/>')
        text((x0 + x1) / 2, y - 2.5, s, 7, "middle", "#06c")

    def dim_v(y0, y1, x, s):
        o.append(f'<path d="M{px(x):.1f} {py(y0):.1f}V{py(y1):.1f}M{px(x) - 3:.1f} {py(y0):.1f}h6M{px(x) - 3:.1f} {py(y1):.1f}h6" stroke="#06c" stroke-width="0.5" fill="none"/>')
        o.append(f'<text x="{px(x) - 3:.1f}" y="{py((y0 + y1) / 2):.1f}" font-size="7" text-anchor="middle" fill="#06c" '
                 f'transform="rotate(-90 {px(x) - 3:.1f} {py((y0 + y1) / 2):.1f})">{s}</text>')
    bd = B.BOARD
    rect(*bd["x"], *bd["y"], "#f3e6cf")
    rect(*B.DECK["x"], *B.DECK["y"], "#ead7b5", dash="4 2")
    prof = D.workspace_profile(48)
    o.append('<polygon points="' + " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in prof) + '" fill="#dcebf7" stroke="#0072b2" stroke-width="0.7"/>')
    rect(B.WX[0], B.WX[1], B.WALL_Y[0] - 24, B.WALL_Y[1], "#f5b98a")
    rect(B.WX[0], B.WX[1], B.REST_Y[0], B.REST_Y[1] + 24, "#f5b98a")
    rect(*D.CH_X, *D.CH_Y, "#c9cdd3")
    cx, cy = CTRL_AT
    rect(cx - CT["L"] / 2, cx + CT["L"] / 2, cy - CT["W"] / 2, cy + CT["W"] / 2, "#8fd3c0")
    q, A, Bp, P_, phi, psi = D.pose((D.XJ + D.WS_C, D.ZM))
    for i in range(2):
        o.append(f'<path d="M{px(A[i][0]):.1f} {py(A[i][1]):.1f}L{px(Bp[i][0]):.1f} {py(Bp[i][1]):.1f}L{px(P_[0]):.1f} {py(P_[1]):.1f}" '
                 f'stroke="#555" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" fill="none" opacity="0.75"/>')
        o.append(f'<circle cx="{px(Bp[i][0]):.1f}" cy="{py(Bp[i][1]):.1f}" r="3" fill="#fff" stroke="#000" stroke-width="0.6"/>')
    for i, (jx, jy) in enumerate(D.JOINTS):
        o.append(f'<circle cx="{px(jx):.1f}" cy="{py(jy):.1f}" r="{CAR["r"]:.1f}" fill="#8fd3c0" stroke="#0a6" stroke-width="0.6" opacity="0.8"/>')
        o.append(f'<circle cx="{px(jx):.1f}" cy="{py(jy):.1f}" r="3" fill="#000"/>')
    for i, (mx, my) in enumerate(D.MOTORS):
        o.append(f'<circle cx="{px(mx):.1f}" cy="{py(my):.1f}" r="{P.M775_D / 2:.1f}" fill="#f2a7c3" stroke="#a03" stroke-width="0.6" opacity="0.85"/>')
    o.append(f'<circle cx="{px(P_[0]):.1f}" cy="{py(P_[1]):.1f}" r="{B.KNOB["r"]:.1f}" fill="#f4d21f" stroke="#000" stroke-width="0.6"/>')
    text(D.JOINTS[0][0] + 24, D.JOINTS[0][1] - 8, "joint 0: shaft, MT6701 under the box", 6.5)
    text(D.JOINTS[1][0] + 24, D.JOINTS[1][1] + 12, "joint 1: shaft, MT6701 under the box", 6.5)
    text(D.MOTORS[0][0], D.MOTORS[0][1] + 2, "motor", 6, "middle")
    text(D.MOTORS[1][0], D.MOTORS[1][1] + 2, "motor", 6, "middle")
    text(cx, cy + 2, "controller plate 126 x 100", 6.5, "middle")
    text(cx - CT["L"] / 2 - 4, cy + 14, "USB this way", 6, "end")
    text(P_[0] + 20, P_[1] + 2, "handle, centre pose", 6.5)
    text((D.WS_X[0] + D.WS_X[1]) / 2, D.WS_Y[1] - 6, "travel of the handle 250 x 325", 7, "middle", "#0072b2")
    text(B.DECK["x"][0] + 6, B.DECK["y"][0] + 10, "deck board 330 x 445 (under the arms)", 6.5)
    text(D.CH_X[0] + 4, D.CH_Y[0] + 10, "box 187 x 244", 6.5)
    text(B.WX[0] + 4, B.WALL_Y[0] - 10, "bench_wall", 6.5)
    text(B.WX[0] + 4, B.REST_Y[1] + 14, "bench_rest", 6.5)
    dim_h(bd["x"][0], bd["x"][1], bd["y"][0] - 14, f'base board {bd["x"][1] - bd["x"][0]:.0f}')
    dim_v(bd["y"][0], bd["y"][1], bd["x"][0] - 14, f'{bd["y"][1] - bd["y"][0]:.0f}')
    dim_h(D.WS_X[0], D.WS_X[1], D.WS_Y[0] - 8, "250")
    dim_v(D.WS_Y[0], D.WS_Y[1], D.WS_X[1] + 18, "325")
    dim_h(D.XJ, D.WS_X[0], D.ZM + 70, f"{D.WS_X[0] - D.XJ:.0f} joints to near edge")
    dim_v(D.ZL, D.ZU, D.XJ - 30, "90")
    text(bd["x"][0], bd["y"][1] + 16, "Top view, 1 : 1 in mm. Heights above the base board: front plate 124, knob top 246, deck top 121, "
         "sensor boards 58, controller plate 17.", 7)
    text(bd["x"][0], bd["y"][1] + 27, "pink = stand-in for hardware, green = new printed part, grey = d14 box, orange = xy1 cradle", 7)
    o.append("</svg>")
    fn.write_text("\n".join(o), encoding="utf-8")


def export_scenes():
    if BUILD.exists():
        shutil.rmtree(BUILD)
    (BUILD / "assembly").mkdir(parents=True)
    man = {}

    def scene(key, items, explode=0.0):
        files = []
        for k, (n, mat, m) in enumerate(items):
            if m.is_empty():
                continue
            w = B.to_bench(m)
            if explode:
                b = w.bounding_box()
                w = w.translate([0, 0, explode * max(0.0, (b[2] + b[5]) / 2)])
            fn = f"{key}_{k:03d}.stl"
            D.to_trimesh(w).export(BUILD / "assembly" / fn)
            files.append(dict(file=fn, name=n, material=mat))
        man[key] = files

    items, st = mock_items()
    scene("mock", items)
    scene("explode", [it for it in items if it[0] not in ("deck",) and not it[0].startswith("bench_leg")], explode=1.6)
    jx, jy = D.JOINTS[0]
    half = box(jx, 2000, -1000, 2000, -1000, 1000)
    keep = ("enc_", "mk_mt6701", "mk_magnet", "screw_board", "mk_shaft_0", "mk_bearing_base_0", "chassis_rear", "pin_washer_base_0",
            "sector_0", "chassis_front", "proximal_lower")
    near = box(-1000, 2000, jy - 45, jy + 45, -1000, 1000)
    scene("enc_cut", [(n, mat, (m - half) ^ near) for n, mat, m in items if n.startswith(keep) and not n.endswith("_1")])
    under = [it for it in items if it[0] not in ("base_board", "deck", "ctrl_base", "ctrl_plate") and
             not it[0].startswith(("bench_leg", "ctrl_claw", "bench_wall", "bench_rest"))]
    scene("under", under)
    P_ = st[3]
    man["handle_world_mm"] = [float(P_[0]), float(D.ZM - P_[1]), float(B.ZP - D.LAY_C[0])]
    man["joint0_world_mm"] = [float(jx), float(D.ZM - jy), float(B.ZP - 58.0)]
    (BUILD / "manifest.json").write_text(json.dumps(man, indent=1))


def main():
    import time
    t = time.time()
    res = dict(version=VERSION, material="PLA", status="model checks only: nothing printed, nothing sliced, nothing powered",
               uses="xy1 (cad/desk/bench/xy1) and the arm drive of desk d14 (cad/desk/versions/d14), both unchanged")
    res["print"] = export()
    res["from_d14"] = dict(FROM_D14)
    res["from_xy1"] = dict(FROM_XY1)
    res["plates"] = plates(res["print"])
    print("plates", round(time.time() - t, 1), [(r["plate"], r["fits"]) for r in res["plates"]])
    plan_svg(RELEASE / "plan_top.svg")
    res["interference_centre_pose"] = D.overlaps(mock_items()[0])
    res["sweep"] = sweep()
    print("sweep", round(time.time() - t, 1), res["sweep"]["colliding_pairs"])
    res["clearance"] = clearances()
    res["assembly_paths"] = assembly_paths()
    res["envelopes"] = envelopes()
    res["must_collide"] = must_collide()
    res["kinematics"] = kinematics()
    res["play"] = play()
    (RELEASE / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    export_scenes()
    print(json.dumps({k: res[k] for k in ("interference_centre_pose", "sweep", "clearance", "assembly_paths", "envelopes", "must_collide",
                                          "kinematics", "play")}, indent=1, default=float, ensure_ascii=False))
    for n, r in res["print"].items():
        print(f"{n:20s} {str(r['size_mm']):22s} {r['volume_cm3']:6.1f} cm3 x{r['qty']:<2d} wt={r['watertight']} b={r['bodies']} "
              f"flat={r['overhang_flat_mm2']} slope={r['overhang_sloped_mm2']} bed={r['bed_contact_mm2']} brim={r['brim']} fit={r['fits_256_bed']}")
    for r in res["plates"]:
        print(r["plate"], r["fits"], r.get("pieces"), r.get("estimate"))
    print("done", round(time.time() - t, 1))


if __name__ == "__main__":
    main()
