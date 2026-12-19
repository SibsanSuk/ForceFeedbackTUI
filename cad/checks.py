"""Checks that go with every release of the STL files. All of them run on the model only:
nothing here replaces a test print.

  print_report      per part, in print orientation: closed mesh, one body, overhang area,
                    bed contact area, stability on the bed
  sweep_workspace   shared volume between every pair of parts, handle moved over the workspace
  sweep_base_joint  sector + link against the fixed base over the whole joint range
  must_collide      things that have to be blocked: a shifted lap, a shifted spigot, over-travel
  stress_report     rough bending stress of the loaded printed features against PLA strength
"""
from __future__ import annotations

import math

import numpy as np

import parts as P

COS45 = math.cos(math.radians(45))
PLA_ALONG, PLA_ACROSS = 50.0, 20.0        # MPa: along the strands / between layers (typical PLA)
TAU = 4.54e3                              # N*mm, worst joint torque for 10 N at the handle


# ------------------------------------------------------------------ printability
def print_report(name: str, tm) -> dict:
    """tm: trimesh in print orientation, lowest point on z = 0."""
    n, a, c = tm.face_normals, tm.area_faces, tm.triangles_center
    off_bed = c[:, 2] > 0.05
    flat = (n[:, 2] < -0.999) & off_bed                       # ceilings: bridge or support
    sloped = (n[:, 2] < -COS45 - 1e-6) & ~(n[:, 2] < -0.999) & off_bed
    on_bed = (n[:, 2] < -0.999) & ~off_bed
    contact = float(a[on_bed].sum())
    v = tm.vertices[np.unique(tm.faces[on_bed])] if on_bed.any() else tm.vertices[:1]
    lo, hi = v[:, :2].min(axis=0), v[:, :2].max(axis=0)
    cg = tm.center_mass
    stable = bool(np.all(cg[:2] > lo) and np.all(cg[:2] < hi))
    slender = float(tm.extents[2] / max(1e-6, min(hi - lo)))
    return dict(
        size_mm=[round(float(x), 1) for x in tm.extents],
        volume_cm3=round(float(tm.volume) / 1000, 1),
        watertight=bool(tm.is_watertight),
        bodies=int(tm.body_count),
        overhang_flat_mm2=round(float(a[flat].sum())),
        overhang_sloped_mm2=round(float(a[sloped].sum())),
        bed_contact_mm2=round(contact),
        cg_over_contact=stable,
        height_over_footprint=round(slender, 1),
        brim=bool(slender > 3.0 or contact < 300.0),
    )


# ------------------------------------------------------------------ interference
SKIP = ("cable", "bearing", "bts7960", "esp32", "e_stop")


def shared_volumes(items, limit=2.0) -> list:
    solids = [(n, m, m.bounding_box()) for n, _, m in items if not n.startswith(SKIP)]
    bad = []
    for i, (na, ma, ba) in enumerate(solids):
        for nb, mb, bb in solids[i + 1:]:
            if any(ba[k] > bb[k + 3] or bb[k] > ba[k + 3] for k in range(3)):
                continue
            v = (ma ^ mb).volume()
            if v > limit:
                bad.append((round(v, 1), na, nb))
    return bad


def sweep_workspace(assembly, n=7, side=600.0, centre=(0.0, 600.0)) -> dict:
    """Move the handle over an n x n grid that includes the edges and corners."""
    worst, poses = {}, 0
    for y in np.linspace(centre[1] - side / 2, centre[1] + side / 2, n):
        for x in np.linspace(centre[0] - side / 2, centre[0] + side / 2, n):
            items, _ = assembly((x, y))
            poses += 1
            for v, na, nb in shared_volumes(items):
                key = f"{na} x {nb}"
                if v > worst.get(key, (0,))[0]:
                    worst[key] = (v, [round(x), round(y)])
    return dict(poses=poses, collisions={k: dict(mm3=v, handle_mm=p) for k, (v, p) in worst.items()})


def base_joint_parts(q_deg: float, extra=()):
    """Right base joint with the sector and the first link segment at joint angle q."""
    m = (0.0, -P.CAPSTAN_C)
    rot = lambda s: s.rotate([0, 0, q_deg])
    fixed = [("joint_base", P.joint_base()), ("drum", P.drum().translate([m[0], m[1], 0])),
             ("motor", P.motor_775().translate([m[0], m[1], 0])), ("shaft_spacer", P.shaft_spacer()),
             ("motor_screws", P.motor_screws().translate([m[0], m[1], 0])),
             ("drum_guard", P.drum_guard().translate([m[0], m[1], 0])),
             ("ebox_tray", P.ebox_tray().translate([-P.BASE_D / 2, 0, 0])),
             ("ebox_lid", P.ebox_lid().translate([-P.BASE_D / 2, 0, 0]))]
    moving = [("sector", rot(P.sector("right"))), ("link_proximal_a", rot(P.link_proximal()[0])),
              ("stop_screw", rot(P.stop_screw("right")))]
    return fixed, moving


def sweep_base_joint(step=2.5) -> dict:
    """Sector and link against the fixed parts over the whole joint range (right side; the
    left side is its mirror image)."""
    worst, n = {}, 0
    for q in np.arange(P.Q_RIGHT[0], P.Q_RIGHT[1] + 1e-6, step):
        fixed, moving = base_joint_parts(float(q))
        n += 1
        for nf, mf in fixed:
            for nm, mm in moving:
                v = (mf ^ mm).volume()
                if v > 2.0 and v > worst.get(f"{nm} x {nf}", (0,))[0]:
                    worst[f"{nm} x {nf}"] = (round(v, 1), round(float(q), 1))
    return dict(poses=n, range_deg=list(P.Q_RIGHT),
                collisions={k: dict(mm3=v, q_deg=q) for k, (v, q) in worst.items()})


# ------------------------------------------------------------------ things that must be blocked
def must_collide() -> list:
    out = []

    def add(name, blocked, note):
        out.append(dict(test=name, blocked=bool(blocked), note=note))

    a, b = P.link_proximal()
    for dx, dy in ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)):
        v = (a ^ b.translate([dx, dy, 0])).volume()
        add(f"lap joint shifted {dx:+.1f}, {dy:+.1f} mm", v > 0.05, f"shared volume {v:.2f} mm3 (dowels)")
    sec = P.sector("right")
    for dy in (0.5, -0.5):
        v = (sec ^ a.translate([0, dy, 0])).volume()
        add(f"link end shifted {dy:+.1f} mm sideways in its socket", v > 0.05, f"shared volume {v:.2f} mm3")
    # over-travel: the stop nut has to meet a block on the tower
    for over in (5.0, 15.0, 25.0):
        hit = 0.0
        for q in (P.Q_RIGHT[0] - over, P.Q_RIGHT[1] + over):
            fixed, moving = base_joint_parts(q)
            hit = max(hit, max((mf ^ mm).volume() for _, mf in fixed for _, mm in moving))
        add(f"joint turned {over:.0f} deg past its range", hit > 2.0,
            f"shared volume {hit:.1f} mm3 (stop nut against the block)" if hit > 2.0
            else "NOT blocked: there is no mechanical end stop")
    # r5: the keys, the lid and the guard have to hold in the directions they are meant to
    base = P.joint_base()
    tray = P.ebox_tray().translate([-P.BASE_D / 2, 0, 0])      # in the right joint frame
    for dx, dy in ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)):
        v = (base ^ tray.translate([dx, dy, 0])).volume()
        add(f"tray shifted {dx:+.1f}, {dy:+.1f} mm against a joint base", v > 0.05,
            f"shared volume {v:.2f} mm3 (dovetail keys)")
    tray0, lid = P.ebox_tray(), P.ebox_lid()
    for name, d in (("lifted 1 mm", (0, 0, 1.0)), ("pulled 1 mm to the front", (0, 1.0, 0)),
                    ("pushed 1 mm further in", (0, -1.0, 0)), ("shifted 1 mm sideways", (1.0, 0, 0))):
        v = (tray0 ^ lid.translate(list(d))).volume()
        add(f"lid {name}", v > 0.05, f"shared volume {v:.2f} mm3 (rails and latch)")
    m = [0.0, -P.CAPSTAN_C, 0.0]
    fixed = base + P.motor_screws().translate(m)
    guard = P.drum_guard().translate(m)
    for name, d in (("lifted 2 mm", (0, 0, 2.0)), ("shifted 1.5 mm sideways", (1.5, 0, 0)),
                    ("pushed 1.5 mm to the front", (0, 1.5, 0)), ("pushed 1.5 mm to the back", (0, -1.5, 0))):
        v = (fixed ^ guard.translate(list(d))).volume()
        add(f"drum guard {name}", v > 0.05, f"shared volume {v:.2f} mm3 (snap leg and screw heads)")
    return out


# ------------------------------------------------------------------ stress
def stress_report() -> list:
    rows = []

    def add(what, load, stress, allow, direction):
        rows.append(dict(feature=what, load=load, stress_MPa=round(stress, 1), allowable_MPa=allow,
                         direction=direction, safety_factor=round(allow / stress, 1)))

    t = P.TUBE
    # link end at the socket mouth, bending in the plane of motion; 0.8 = walls + infill vs solid
    add("proximal link end 20 x 20 at the socket mouth", "full joint torque 4.54 N*m",
        6 * TAU / (t * t ** 2) / 0.8, PLA_ALONG, "along the strands (link printed flat)")
    w_lap = P._link_width(P.link_lap_centres(P.L1)[0], P.L1, P.LINK_W_PROX)
    m_lap = TAU * (1 - P.link_lap_centres(P.L1)[0] / P.L1)
    add("proximal link, one half of the lap joint", f"{m_lap / 1000:.2f} N*m at the lap",
        6 * m_lap / (t / 2 * w_lap ** 2) / 0.8, PLA_ALONG, "along the strands")
    B, b, H = P.SLEEVE_IN + 2 * P.SLEEVE_WALL, P.SLEEVE_IN, P.LEV_A["top"] - P.LEV_A["floor"]
    add("socket side walls on the sector", "full joint torque 4.54 N*m",
        TAU * (B / 2) / (H * (B ** 3 - b ** 3) / 12), PLA_ALONG, "along the strands")
    tension = TAU / P.SECTOR_R + 15.0
    d = 12.0
    add("cable anchor post, 12 mm", f"cable {tension:.0f} N (working + 15 N preload), 10 mm lever",
        32 * tension * 10 / (math.pi * d ** 3), PLA_ACROSS, "between layers (post printed upright)")
    f_stop = TAU / P.STOP_R                    # full joint torque held by the stop
    h = P.STOP_Z[1] - P.STOP_Z[0]
    wt = math.radians(24) * P.STOP_R           # tangential thickness of the block
    add("end stop block on the bearing tower", f"{f_stop:.0f} N on the stop (full joint torque, no impact)",
        6 * f_stop * (h - 1.6) / (12.0 * wt ** 2), PLA_ACROSS, "between layers (block printed upright)")
    do, di = P.HANDLE_D, P.HANDLE_D - 8.0
    I = math.pi * (do ** 4 - di ** 4) / 64
    lever = P.HANDLE_LEN - P.HANDLE_SOCKET_DEPTH
    for f in (10.0, 100.0):
        add("handle grip tube at the socket rim", f"{f:.0f} N sideways at the top of the grip",
            f * lever * (do / 2) / I, PLA_ACROSS, "between layers (grip printed upright)")
    # r5 snap features: strain of a cantilever, 1.5 * t * d / L^2, turned into stress with E
    E = 3300.0
    def snap(what, t, d, L, allow, direction):
        add(what, f"bent {d:.1f} mm while it snaps in, {L:.0f} mm long, {t:.1f} mm thick",
            E * 1.5 * t * d / L ** 2, allow, direction)
    snap("board snap blade in the tray", P.SNAP_T, P.SNAP_BARB, P.BOARD_Z + P.PCB_T + 0.3 - P.BAY_FLOOR,
         PLA_ACROSS, "between layers (blade printed upright)")
    snap("latch finger of the lid", P.LID_T, 1.3, P.BAY_Y[1] - P.BAY_WALL - 0.3 - P.LATCH_ROOT_Y,
         PLA_ALONG, "along the strands (lid printed flat)")
    snap("snap leg of the drum guard", P.GUARD_LEG_T, P.GUARD_BARB, 97.0 - (P.TOWER_H - 14.0),
         PLA_ALONG, "along the strands (guard printed on its back)")
    return rows
