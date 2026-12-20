"""Geometry and pose data for the web page docs/sim/desk_d14.html.

    cd cad/desk && ../../.venv/bin/python web_export.py

Every part is exported once, at the reference pose (handle at the workspace centre, yaw 0,
gimbal 0), in the frame it is built in (base, tower, plane or gimbal G frame), together with a
kind that tells the page how it moves:

  B  base, fixed           Y  turns with the yaw angle about the base z axis
  T  tower frame (pedestal) P  plane frame, fixed to the tower
  J0 J1  turn with joint i about JOINTS[i]
  D0 D1  distal link i: turns with its link angle psi and moves with elbow i
  E0 E1  moves with elbow i      H  moves with the handle point
  G0 GA GB GC  gimbal G frame: fixed to the handle, or turned by A, A+B, A+B+C

The page does the same matrix sums as pose_matrix() below. main() checks them against
desk.assembly() at a second pose, part by part (bounding boxes), before it writes anything.
Circles are drawn with 48 segments instead of 96 to keep the page light.
"""
from __future__ import annotations

import base64
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import parts as P  # noqa: E402

P.SEG = 48
P.cyl.__defaults__ = (0.0, 0.0, 48)

import desk as D  # noqa: E402
from manifold3d import Manifold  # noqa: E402

OUT = D.HERE.parent.parent / "docs" / "sim" / "desk_d14_model.js"
Q = 0.02                                   # mm per step of the int16 vertex grid


# ---------------------------------------------------------------- matrices (desk frames, mm, deg)
def T(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def R(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.eye(4)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


MIRROR_Z = np.diag([1.0, 1.0, -1.0, 1.0])


def apply(m: Manifold, M) -> Manifold:
    return m.transform(M[:3, :4].tolist())


def state(xy, theta, gim):
    q, A, B, P_, phi, psi = D.pose(xy)
    return dict(xy=np.array(xy, float), B=B, phi=phi, psi=psi, theta=theta, gim=gim)


def pose_matrix(kind, s, ref):
    W = R("z", s["theta"] + D.MOUNT) @ T(0, D.Y0, 0) @ R("x", 90)
    if kind == "B":
        return np.eye(4)
    if kind == "Y":
        return R("z", s["theta"])
    if kind == "T":
        return R("z", s["theta"] + D.MOUNT)
    if kind == "P":
        return W
    i = int(kind[1]) if kind[1:].isdigit() else None
    if kind[0] == "J":
        jx, jy = D.JOINTS[i]
        return W @ T(jx, jy) @ R("z", s["phi"][i] - ref["phi"][i]) @ T(-jx, -jy)
    if kind[0] == "D":
        b, b0 = s["B"][i], ref["B"][i]
        return W @ T(*b) @ R("z", s["psi"][i] - ref["psi"][i]) @ T(-b0[0], -b0[1])
    if kind[0] == "E":
        return W @ T(*(s["B"][i] - ref["B"][i]))
    if kind == "H":
        return W @ T(*(s["xy"] - ref["xy"]))
    if kind[0] == "G":
        a, b, c = s["gim"]
        G = W @ T(s["xy"][0], s["xy"][1], D.GC_DEPTH) @ R("z", s["psi"][0] - D.PSI_REF)
        rot = {"G0": np.eye(4), "GA": R("z", a), "GB": R("z", a) @ R("y", b), "GC": R("z", a) @ R("y", b) @ R("x", c)}[kind]
        return G @ rot
    raise ValueError(kind)


# ---------------------------------------------------------------- which part moves how
ARM_KIND = {"proximal_lower": "J0", "proximal_upper": "J1", "clamp_bolt_0": "J0", "clamp_bolt_1": "J1",
            "distal_lower": "D0", "distal_upper": "D1", "elbow_spacer": "E1",
            "pin_washer_lower": "E0", "pin_washer_upper": "E1", "thin_washer_elbow_0": "E0", "thin_washer_elbow_1": "E1",
            "bolt_elbow_lower": "E0", "bolt_elbow_upper": "E1", "pin_washer_handle": "H", "thin_washer_handle": "H"}


def arm_kind(n):
    if n in ARM_KIND:
        return ARM_KIND[n]
    if n.startswith("bearing_elbow_"):
        return "E" + n.split("_")[2]
    if n.startswith("bearing_handle"):
        return "H"
    raise KeyError(n)


def gimbal_kind(n):
    if n == "a_yoke":
        return "GA"
    if n == "inner_yoke":
        return "GB"
    if n in ("stylus", "stylus_plug"):
        return "GC"
    base, ax = n.rsplit("_g", 1)
    if base in ("bearing_a", "bearing_b", "enc_cap", "encoder", "cap_screw"):        # stack_moving turns with the hub
        return {"A": "GA", "B": "GA", "C": "GB"}[ax]
    return {"A": "G0", "B": "GB", "C": "GC"}[ax]                                       # stack_fixed and the washer turn with the pin


def tower_kind(n):
    for i in range(2):
        if n in (f"sector_{i}", f"shaft_{i}", f"cable_sector_{i}", f"bal_lever_{i}", f"bal_pin_{i}"):
            return f"J{i}"
    return "P"


def cable_sector_rigid(i, phi):
    """cable_on_sector() without the 4 deg gap at the drum, so it can turn with the sector."""
    a0, a1 = D.arc_limits(i)
    zc = sum(D.track(i)) / 2
    r = D.SEC_R + D.CABLE_D / 2
    m = P.pie(r + 0.6, a0, a1, zc - 0.6, zc + 0.6, r_in=r - 0.6)
    z0 = D.S1 if i == 0 else D.S2
    zw = z0 + D.SEC_T + 2.0
    for a_end, (px, py) in zip((a0, a1), D.anchor_points(i)):
        ex, ey = P.polar(r, a_end)
        ang = math.atan2(ey - py, ex - px)
        tx, ty = px + 5.6 * math.cos(ang), py + 5.6 * math.sin(ang)
        m += Manifold.hull(Manifold.sphere(0.6, 12).translate([ex, ey, zc]) + Manifold.sphere(0.6, 12).translate([tx, ty, zw]))
        for k in range(3):
            z = zw + k * 1.3
            m += P.cyl(6.2, z - 0.6, z + 0.6, px, py) - P.cyl(5.0, z - 1, z + 1, px, py)
    jx, jy = D.JOINTS[i]
    return m.rotate([0, 0, phi]).translate([jx, jy, 0])


def yaw_cable_rigid():
    a0, a1 = D.yaw_arc_limits()
    zc = D.YS_Z0 + D.SEC_T - D.RIM_H / 2
    r = D.YAW_R + D.CABLE_D / 2
    return P.pie(r + 0.6, a0, a1, zc - 0.6, zc + 0.6, r_in=r - 0.6)


def collect(xy, theta, gim, rigid_cables=True):
    """(name, material, kind, mesh in its own frame) for the pose."""
    s = state(xy, theta, gim)
    out = []
    for n, mat, m in D.tower_items(s["phi"]):
        if n.startswith(("cable_bal_", "bal_spring_")):
            continue                                                      # the page draws the balance line and spring
        if rigid_cables and n.startswith("cable_sector_"):
            m = cable_sector_rigid(int(n[-1]), s["phi"][int(n[-1])])
        out.append((n, mat, tower_kind(n), m))
    arms, _ = D.arm_items(xy, gim)
    gnames = {n for n, _, _ in D.gimbal_items()}
    for n, mat, m in arms:
        if n not in gnames:
            out.append((n, mat, arm_kind(n), m))
    for n, mat, m in D.gimbal_items(*gim):
        out.append((n, mat, gimbal_kind(n), m))
    out.append(("pedestal", "shell", "T", D.pedestal()))
    for n, mat, m in D.base_items(theta, True):
        if rigid_cables and n == "cable_yaw":
            m = yaw_cable_rigid().rotate([0, 0, theta])
        k = "Y" if n in ("yaw_sector", "yaw_shaft", "yaw_collar", "cable_yaw") else "B"
        out.append((n, mat, k, m))
    return out, s


# ---------------------------------------------------------------- stops (d14 blocks) and where they are met
def first_contact(f, lo, hi, n=24):
    """Smallest overtravel in [lo, hi] at which f(over) > 0.01 mm3 (bisection)."""
    if f(hi) <= 0.01:
        return None
    for _ in range(n):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if f(m) > 0.01 else (m, hi)
    return hi


def fk(phi0, phi1):
    b = [np.array(D.JOINTS[i]) + D.L1 * np.array([math.cos(math.radians(p)), math.sin(math.radians(p))])
         for i, p in enumerate((phi0, phi1))]
    d = np.linalg.norm(b[1] - b[0])
    a = d / 2
    h = math.sqrt(D.L2 ** 2 - a * a)
    mid = (b[0] + b[1]) / 2
    u = (b[1] - b[0]) / d
    c = [mid + h * np.array([-u[1], u[0]]), mid - h * np.array([-u[1], u[0]])]
    return max(c, key=lambda p: p[0])


def stops():
    out = {}
    front, rear, lid = D.chassis_front(), D.chassis_rear(), D.base_lid()
    grid = D.workspace_grid(41)
    for i, host in ((0, front), (1, rear)):
        lo, hi = D.PHI[i]
        jx, jy = D.JOINTS[i]
        sec = D.sector(i)
        for end, sgn, edge in (("lo", -1, lo), ("hi", 1, hi)):
            over = first_contact(lambda o: (sec.rotate([0, 0, edge + sgn * o]).translate([jx, jy, 0]) ^ host).volume(), 0.0, 8.0)
            ph = [D.pose(p)[4] for p in grid]
            at = min(ph, key=lambda v: sgn * -v[i])                      # the pose at that end of the travel
            q = list(at)
            q[i] = edge + sgn * over
            xy = fk(*q)
            back = D.pose(xy)[4]
            assert abs(back[i] - q[i]) < 1e-6 and abs(back[1 - i] - q[1 - i]) < 1e-6, (i, end, back, q)
            out[f"M{i + 1}_{end}"] = dict(over=round(over, 2), phi=round(q[i], 2), xy=[round(float(v), 2) for v in xy])
    ys = D.yaw_sector()
    for end, sgn in (("lo", -1), ("hi", 1)):
        over = first_contact(lambda o: (ys.rotate([0, 0, sgn * (D.YAW[1] + o)]) ^ lid).volume(), 0.0, 8.0)
        out[f"M3_{end}"] = dict(over=round(over, 2), theta=round(sgn * (D.YAW[1] + over), 2))
    xy = (D.XJ + D.WS_C, D.ZM)
    _, _, Bq, P_, _, psi = D.pose(xy)
    du, ay, iy = D.distal_low(Bq[0], P_, psi[0]), D.a_yoke(), D.inner_yoke()
    for end, sgn in (("lo", -1), ("hi", 1)):
        over = first_contact(lambda o: (D.to_plane_g(ay.rotate([0, 0, sgn * (110.0 + o)]), P_) ^ du).volume(), 0.0, 8.0)
        out[f"A_{end}"] = dict(over=round(over, 2), angle=round(sgn * (110.0 + over), 2))
        over = first_contact(lambda o: (iy.rotate([0, sgn * (70.0 + o), 0]) ^ ay).volume(), 0.0, 8.0)
        out[f"B_{end}"] = dict(over=round(over, 2), angle=round(sgn * (70.0 + over), 2))
    return out


def stop_overlays():
    """The d14 stop blocks as separate meshes, so the page can show them in colour."""
    _, _, Bq, P_, _, psi = D.pose((D.XJ + D.WS_C, D.ZM))
    a = Manifold()
    for blk in D.a_stop_blocks():
        a += blk.translate([P_[0], P_[1], 0])
    return [("stop_m1", "stop", "P", D.stop_blocks(0, D.FRONT_T - 0.1, D.S1 + D.SEC_T - 0.5)),
            ("stop_m2", "stop", "P", D.stop_blocks(1, D.S2 + 0.5, D.REAR[0] + 0.1)),
            ("stop_m3", "stop", "B", D.stop_blocks_yaw()),
            ("stop_a", "stop", "D0", a),
            ("stop_b", "stop", "GA", sum(D.b_stop_blocks(), Manifold()))]


# ---------------------------------------------------------------- local frames for the assembly steps
def frames():
    """Matrix from a part's local frame to the frame it is exported in, for the parts the page
    animates in their own frame: the motor boards (nest frame) and the gimbal caps."""
    f = {}
    for k in range(2):
        f[f"encoder_m{k}"] = T(*D.MOTORS[k], D.enc_tip(k)) @ MIRROR_Z
    f["encoder_m2"] = T(*D.YAW_MOTOR, D.enc_tip(2)) @ R("z", 90)
    tg = {"A": T(0, 0, -D.GC_DEPTH) @ R("z", 180) @ R("z", 180), "B": R("x", -90), "C": R("y", -90)}
    h0 = {"A": D.GA_H0, "B": D.GB_H0, "C": D.GC_H0}
    for ax in "ABC":
        F = tg[ax] @ T(0, 0, h0[ax] + D.HUB_L)                         # origin on the hub face, hook at -y, screw at +y
        for n in ("enc_cap", "encoder", "cap_screw"):
            f[f"{n}_g{ax}"] = F
    return f


# ---------------------------------------------------------------- check, pack, write
def bbox(m):
    return np.array(m.bounding_box())


def built_frame(kind, s):
    """Matrix that takes a part as desk.py builds it at pose s (in its own frame) to the world."""
    W = R("z", s["theta"] + D.MOUNT) @ T(0, D.Y0, 0) @ R("x", 90)
    if kind in ("B", "Y"):
        return np.eye(4)
    if kind == "T":
        return R("z", s["theta"] + D.MOUNT)
    if kind[0] == "G":
        return W @ T(s["xy"][0], s["xy"][1], D.GC_DEPTH) @ R("z", s["psi"][0] - D.PSI_REF)
    return W


def check(ref):
    """The page's sums at a second pose against desk.py building every part at that pose."""
    items, r = ref
    xy, th, gim = (372.0, 330.0), 27.0, (35.0, -48.0, 62.0)
    assert D.in_workspace(xy)
    parts_t, s = collect(xy, th, gim, rigid_cables=False)
    by = {n: (k, m) for n, _, k, m in items}
    worst, n_ok = 0.0, 0
    for n, _, k, m in parts_t:
        if n.startswith("cable_"):
            continue                                       # drawn without the gap at the drum, so they turn as one piece
        k0, m0 = by[n]
        assert k0 == k, n
        got = bbox(apply(m0, pose_matrix(k, s, r)))
        want = bbox(apply(m, built_frame(k, s)))
        err = float(np.abs(got - want).max())
        worst = max(worst, err)
        assert err < 0.05, (n, k, err, got, want)
        n_ok += 1
    print(f"pose check: {n_ok} parts, worst bounding-box error {worst:.4f} mm")


def pack(items, fr):
    meta, blobs = [], []
    for n, mat, k, m in items:
        mesh = m.to_mesh()
        v = np.asarray(mesh.vert_properties)[:, :3]
        t = np.asarray(mesh.tri_verts).astype(np.int64)
        if len(t) == 0:
            continue
        used = np.unique(t)
        remap = np.full(len(v), -1)
        remap[used] = np.arange(len(used))
        v, t = v[used], remap[t]
        assert len(v) < 65536, n
        c = (v.max(0) + v.min(0)) / 2
        qv = np.round((v - c) / Q).astype(np.int64)
        assert np.abs(qv).max() < 32767, n
        e = dict(n=n, m=mat, k=k, v=len(v), t=len(t), c=[round(float(x), 3) for x in c])
        if n in fr:
            e["f"] = [round(float(x), 5) for x in fr[n].T.ravel()]            # column-major, as three.js reads it
        meta.append(e)
        blobs += [qv.astype("<i2").tobytes(), t.astype("<u2").tobytes()]
    raw = b"".join(blobs)
    return meta, raw


def main():
    xy0 = (D.XJ + D.WS_C, D.ZM)
    items, s0 = collect(xy0, 0.0, (0.0, 0.0, 0.0))
    check((items, s0))
    items += stop_overlays()
    meta, raw = pack(items, frames())
    st = stops()
    z = gzip.compress(raw, 9)
    data = dict(
        version=D.VERSION, q=Q, parts=meta,
        ref=dict(xy=list(xy0), phi=[float(v) for v in s0["phi"]], psi=[float(v) for v in s0["psi"]],
                 B=[[float(c) for c in b] for b in s0["B"]]),
        k=dict(L1=D.L1, L2=D.L2, XJ=D.XJ, ZL=D.ZL, ZU=D.ZU, Y0=D.Y0, MOUNT=D.MOUNT, GC=D.GC_DEPTH, PSI_REF=float(D.PSI_REF),
               PHI=[[float(a), float(b)] for a, b in D.PHI], YAW=list(D.YAW), GIMBAL=dict(A=D.GIMBAL["A"], B=D.GIMBAL["B"]),
               PHI_LOW_MIN=D.PHI_LOW_MIN, ANG_MIN=D.ANG_MIN, WS_X=list(D.WS_X), WS_Y=list(D.WS_Y), HB=D.HB,
               COVER_SLIDE=D.COVER_SLIDE, ENC_H=D.ENC_SIDE / 2, ENC_BACK=D.ENC_BACK, HOOK_Y=-D.HOOK["tip"] - 0.5, HOOK_Z=-D.HOOK["z"][1],
               CAP_SCREW_R=D.CAP_SCREW_R, CH_Y=list(D.CH_Y), JOINTS=[list(j) for j in D.JOINTS]),
        bal=dict(PULLEY=[list(p) for p in D.BAL_PULLEY], R=D.BAL_R, EXIT=list(D.BAL_EXIT), DIR=[list(d) for d in D.BAL_DIR],
                 ALPHA=list(D.BAL_ALPHA), a=list(D.BAL_NOM["a"]), L0=list(D.BAL_NOM["L0"]), free=list(D.BAL_NOM["free"]),
                 head=[round(D.bal_head_at(i), 4) for i in range(2)], CORD_Z=D.CORD_Z),
        ws=[[round(x, 2), round(y, 2)] for x, y in D.workspace_profile(24)],
        stops=st,
    )
    js = ("// generated by cad/desk/web_export.py from desk.py " + D.VERSION + ", do not edit\n"
          "window.DESK = " + json.dumps(data, separators=(",", ":")) + ";\n"
          "window.DESK.gz = \"" + base64.b64encode(z).decode() + "\";\n")
    OUT.write_text(js)
    tris = sum(p["t"] for p in meta)
    print(f"{len(meta)} meshes, {tris} triangles, raw {len(raw) / 1e6:.2f} MB, gzip {len(z) / 1e6:.2f} MB, file {len(js) / 1e6:.2f} MB")
    print(json.dumps(st))


if __name__ == "__main__":
    sys.exit(main())
