"""Sections through the turning axes of the desk unit (d13; d14: flat 1 mm deep, printed yaw collar), as one SVG.

    .venv/bin/python cad/desk/bearing_section.py [out.svg]

Four panels, all cut from the model itself:
  1  yaw axis, cut through the shaft and the pedestal screw on the flat (tower frame, x = 0)
  2  lower arm shaft, cut through the shaft along the link (the D flat is on that side)
  3  lower elbow pin, cut through the bolt
  4  proximal hub clamp, seen along the shaft, cut through the front clamp bolt
The set screws are not parts of the assembly; they are drawn here from the same numbers.
"""
import math
import sys
from pathlib import Path

import desk as D
from desk import Manifold, P, box, cyl, hcyl

COL = dict(fixed="#cfd3d8", turn="#e8a33d", turn2="#d9c15a", bearing="#6f8fb3", shaft="#8a9099", screw="#4b5158",
           washer="#b23a48", collar="#3f7f6b", steel="#a9aeb6")
YZX = [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]          # (u, v, normal) = (y, z, x)
ZXY = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]]          # (u, v, normal) = (z, x, y)


def cut(m: Manifold, mat) -> list:
    return [[(float(p[0]), float(p[1])) for p in poly] for poly in m.transform(mat).slice(0.0).to_polygons()]


def m3(r_tip, length, z, head=True) -> Manifold:
    """M3 screw along +x with its tip at r_tip, and the captive nut it runs in."""
    s = hcyl(1.5, length, "x", (r_tip + length / 2, 0, z))
    if head:
        s += hcyl(2.75, 3.0, "x", (r_tip + length + 1.5, 0, z))
    return s


class Panel:
    def __init__(self, o, idx, x0, y0, scale, U, V, title):
        self.o, self.idx, self.x0, self.y0, self.s, self.U, self.V = o, idx, x0, y0, scale, U, V
        self.w, self.h = (U[1] - U[0]) * scale, (V[1] - V[0]) * scale
        o.append(f'<clipPath id="c{idx}"><rect x="{x0:.1f}" y="{y0:.1f}" width="{self.w:.1f}" height="{self.h:.1f}"/></clipPath>')
        o.append(f'<text x="{x0:.1f}" y="{y0 - 12:.1f}" font-size="15" font-weight="bold">{title}</text>')
        o.append(f'<g clip-path="url(#c{idx})">')

    def px(self, u, v):
        return self.x0 + (u - self.U[0]) * self.s, self.y0 + (self.V[1] - v) * self.s

    def fill(self, polys, colour):
        d = ""
        for poly in polys:
            d += "M" + " L".join("{:.1f},{:.1f}".format(*self.px(u, v)) for u, v in poly) + " Z "
        if d:
            self.o.append(f'<path d="{d}" fill="{COL[colour]}" fill-rule="evenodd" stroke="#20242a" stroke-width="0.7"/>')

    def bearing(self, along, across_axis):
        """Show the races and one ball on each side of a 608 whose first face is at `along`."""
        for sgn in (1, -1):
            a0, a1 = along + 0.8, along + P.BRG_W - 0.8
            r0, r1 = sgn * 6.3, sgn * 9.3
            if across_axis == "u":                      # the bearing axis runs along v
                (xa, ya), (xb, yb) = self.px(min(r0, r1), a1), self.px(max(r0, r1), a0)
                cx, cy = self.px(sgn * 7.8, along + P.BRG_W / 2)
            else:                                       # the bearing axis runs along u
                (xa, ya), (xb, yb) = self.px(a0, max(r0, r1)), self.px(a1, min(r0, r1))
                cx, cy = self.px(along + P.BRG_W / 2, sgn * 7.8)
            self.o.append(f'<rect x="{xa:.1f}" y="{ya:.1f}" width="{xb - xa:.1f}" height="{yb - ya:.1f}" fill="#f4f6f8" stroke="#20242a" stroke-width="0.5"/>')
            self.o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{1.95 * self.s:.1f}" fill="#39485c"/>')

    def axis(self, along_v=True):
        a, b = (self.px(0, self.V[0]), self.px(0, self.V[1])) if along_v else (self.px(self.U[0], 0), self.px(self.U[1], 0))
        self.o.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="#20242a" stroke-width="0.6" stroke-dasharray="9 3 2 3"/>')

    def close(self, marks, legend_at, wrap=52):
        """marks: (text, (u, v), (du, dv) offset of the number in mm)."""
        o = self.o
        o.append('</g>')
        o.append(f'<rect x="{self.x0:.1f}" y="{self.y0:.1f}" width="{self.w:.1f}" height="{self.h:.1f}" fill="none" stroke="#9aa0a8"/>')
        lx, ly = legend_at
        for j, (text, (u, v), (du, dv)) in enumerate(marks):
            ax, ay = self.px(u, v)
            bx, by = self.px(u + du, v + dv)
            o.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#c0392b" stroke-width="1"/>')
            o.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="2" fill="#c0392b"/>')
            o.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="9" fill="#ffffff" stroke="#c0392b" stroke-width="1.2"/>')
            o.append(f'<text x="{bx:.1f}" y="{by + 4.5:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="#c0392b">{j + 1}</text>')
            words, lines, cur = text.split(), [], ""
            for w in words:
                if len(cur) + len(w) + 1 > wrap:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            lines.append(cur)
            o.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-weight="bold" fill="#c0392b">{j + 1}</text>')
            for line in lines:
                o.append(f'<text x="{lx + 20:.1f}" y="{ly:.1f}">{line}</text>')
                ly += 17
            ly += 5


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else D.HERE.parent.parent / "docs" / "img" / "desk_bearing_section.svg"
    W, H = 1560, 1215
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    centre = (D.XJ + D.WS_C, D.ZM)
    q, A, B, P_, phi, psi = D.pose(centre)
    kind = dict(base_tray="fixed", base_lid="fixed", ballast_plate="steel", yaw_shaft="shaft", yaw_sector="turn2",
                pin_washer_base_0="washer", yaw_collar="collar", chassis_front="fixed", chassis_rear="fixed", sector_0="turn2",
                shaft_0="shaft", bal_lever_0="turn2", proximal_lower="turn", clamp_bolt_0="screw", distal_lower="turn2",
                bolt_elbow_lower="shaft", pin_washer_lower="washer", thin_washer_elbow_0="washer")

    # ---- 1 yaw axis, tower frame
    p = Panel(o, 1, 20, 60, 5.6, (-42.0, 30.0), (-13.0, 146.0), "1  Yaw axis (the tower turns on it)")
    base = {n: m.rotate([0, 0, -D.MOUNT]) for n, _, m in D.base_items(0.0)}
    for n in ("ballast_plate", "base_tray", "base_lid", "yaw_sector", "yaw_shaft", "yaw_collar"):
        p.fill(cut(base[n], YZX), kind[n])
    p.fill(cut(D.pedestal(), YZX), "turn")
    for n in base:
        if n.startswith("bearing_yaw"):
            p.fill(cut(base[n], YZX), "bearing")
    for z0 in D.YAW_BRG:
        p.bearing(z0, "u")
    screws = Manifold()
    FL = 4.0 - D.D_FLAT                                  # where a set screw meets the flat
    for dz in D.PED_SCREW_Z:
        z = D.PED_Z[0] + dz
        screws += (m3(FL, 14.5, z) + box(7.8, 10.2, -2.75, 2.75, z - 2.75, z + 2.75)).rotate([0, 0, -90])
    zs = D.YS_HUB[0] + 6
    screws += (m3(FL, 8.0, zs, head=False) + box(6.8, 9.2, -2.75, 2.75, zs - 2.75, zs + 2.75)).rotate([0, 0, -90])
    zk = D.YAW_BRG[0] - 1.0 - D.COLLAR["w"] + 4.2
    rn = D.COLLAR["nut"]
    screws += (m3(FL, 6.0, zk, head=False) + box(rn - 1.2, rn + 1.2, -2.75, 2.75, zk - 2.75, zk + 2.75)).rotate([0, 0, -90])
    p.fill(cut(screws, YZX), "screw")
    p.axis(True)
    zl, zu = D.YAW_BRG
    p.close([("Pedestal: it carries the tower and turns with the shaft.", (18.0, 126.0), (6.0, 12.0)),
             ("M3 screw in a captive nut, pressing on the flat of the shaft. A second one sits 90 deg round, and both "
              "are repeated at a second height: four screws seat the shaft in the bore with no gap. The key comes in "
              "through the 6 mm channel.", (-14.0, D.PED_Z[0] + D.PED_SCREW_Z[0]), (-18.0, -4.0)),
             ("Pedestal hub stands on the inner race. The tower weight goes down through this bearing.", (5.0, zu + 7.3), (16.0, 6.0)),
             (f"Upper 608 in the lid, pushed in from the top. A 1 mm ring under the outer ring is the shoulder. "
              f"Bearing centres are {zu - zl:.0f} mm apart.", (10.4, zu + 1.2), (14.0, -10.0)),
             ("Yaw sector hub, set screw on the flat.", (-10.0, zs), (-22.0, 0.0)),
             (f"8 mm D-shaft, flat {D.D_FLAT:.0f} mm deep (d13: 0.5).", (0.0, 50.0), (-20.0, 0.0)),
             ("Lower 608 in the tray boss, pushed in from below. Its shoulder is above it.", (10.4, zl + 5.5), (14.0, 12.0)),
             ("Printed collar (d14, it was a bought steel one and a washer). Two M3 set screws in captive nuts, one "
              "on the flat. Its boss is on the inner race only. Collar and pedestal press the two inner races toward "
              "each other, so neither bearing has play.", (8.5, zl - 6.5), (16.0, -2.0)),
             ("Steel plate, 12 mm hole: the shaft end can be pushed up through it when the play is set.", (-20.0, -5.0), (-12.0, 12.0))],
            (20 + p.w + 22, 76), wrap=38)

    # ---- 2 lower arm shaft, link along +x
    jx, jy = D.JOINTS[0]
    turn = lambda m, c, a: m.translate([-c[0], -c[1], 0]).rotate([0, 0, -a])     # noqa: E731
    tw = {n: turn(m, (jx, jy), phi[0]) for n, _, m in D.tower_items(phi)
          if n in ("chassis_front", "chassis_rear", "sector_0", "shaft_0", "bal_lever_0", "pin_washer_base_0") or n.startswith("bearing_base_0")}
    arm = {n: m for n, _, m in D.arm_items(centre)[0]}
    X2 = 780
    p = Panel(o, 2, X2, 60, 7.4, (-30.0, 66.0), (-24.0, 26.0), "2  Arm shaft at the tower (lower; the upper one is the same)")
    for n in ("chassis_front", "chassis_rear", "sector_0", "bal_lever_0", "shaft_0", "pin_washer_base_0"):
        p.fill(cut(tw[n], ZXY), kind[n])
    for n in ("proximal_lower", "clamp_bolt_0"):
        p.fill(cut(turn(arm[n], (jx, jy), phi[0]), ZXY), kind[n])
    for n in tw:
        if n.startswith("bearing"):
            p.fill(cut(tw[n], ZXY), "bearing")
    for z0 in D.ARM_BRG:
        p.bearing(z0, "v")
    zsec = (D.S1 + 25.4) / 2
    FL = 4.0 - D.D_FLAT
    screws = m3(FL, 8.0, zsec, head=False) + box(6.3, 8.7, -2.75, 2.75, zsec - 2.75, zsec + 2.75) + m3(FL, 6.0, 58.0, head=False)
    p.fill(cut(screws, ZXY), "screw")
    p.axis(False)
    zf, zr = D.ARM_BRG
    p.close([("Proximal link hub. A slit and two M3 bolts clamp it on the shaft (panel 4).", (-18.0, 12.0), (-4.0, 9.0)),
             ("Hub shoulder on the inner race of the front bearing.", (-5.0, 5.2), (0.0, 13.0)),
             ("Front 608 in the front plate, pushed in from the front. Shoulder behind it.", (zf + 5.0, 10.4), (3.0, 10.0)),
             ("Sector hub, M3 set screw in a captive nut on the flat (d12 had it 90 deg off the flat).", (zsec, 7.5), (4.0, 12.0)),
             (f"Rear 608 in the rear plate, pushed in from the back. Bearing centres are {zr - zf:.0f} mm apart.", (zr + 2.0, 10.4), (-4.0, 10.0)),
             ("Printed washer 1 mm, then the balance lever hub. Push the hub forward and tighten its set screw: "
              "the two hubs hold both inner races, no play is left.", (zr + 7.5, 4.9), (6.0, 14.0)),
             (f"8 mm D-shaft, the flat is toward the link, {D.D_FLAT:.0f} mm deep.", (32.0, 3.2), (0.0, -14.0))],
            (X2, 60 + p.h + 26), wrap=100)

    # ---- 3 lower elbow pin
    b0 = (float(B[0][0]), float(B[0][1]))
    Y3 = 60 + p.h + 262
    p = Panel(o, 3, X2, Y3, 7.4, (-46.0, 0.0), (-19.0, 19.0), "3  Elbow pin (handle joint and gimbal axes: same stack)")
    for n in ("proximal_lower", "distal_lower", "bolt_elbow_lower", "pin_washer_lower", "thin_washer_elbow_0"):
        p.fill(cut(turn(arm[n], b0, phi[0]), ZXY), kind[n])
    for n in arm:
        if n.startswith("bearing_elbow_0"):
            p.fill(cut(turn(arm[n], b0, phi[0]), ZXY), "bearing")
    for z0 in (D.LAY_A[0], D.LAY_A[1] - P.BRG_W):
        p.bearing(z0, "v")
    p.axis(False)
    p.close([("M8 bolt, head sunk in the distal link.", (-40.0, 0.0), (0.0, 12.0)),
             ("Printed washer 1 mm on the inner race.", (-26.5, 4.9), (-4.0, 10.0)),
             ("Two 608 in the end of the proximal link. Between the outer rings a 1 mm ring (d12: a 2 mm wall "
              "that also touched the inner races).", (-18.0, 10.4), (0.0, 6.5)),
             ("Washer 0.8 mm, then the M8 nut. The nut sets the play of the pair; hold it with thread locker.", (-6.0, 5.5), (2.0, 10.0))],
            (X2, Y3 + p.h + 26), wrap=50)

    # ---- 4 proximal hub clamp, link frame, seen along the shaft
    zc = D.LAY_A[0] + 4.5
    FLAT = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -zc]]
    X4 = X2 + p.w + 60
    p = Panel(o, 4, X4, Y3, 7.4, (-20.0, 26.0), (-19.0, 19.0), "4  Proximal hub clamp, seen along the shaft")
    p.fill(cut(D.proximal(0, 0.0).translate([-jx, -jy, 0]), FLAT), "turn")
    p.fill(cut(D.d_shaft(D.LAY_A[0] - 5, 5.0), FLAT), "shaft")
    p.fill(cut(D.prox_clamp_bolts(*D.LAY_A), FLAT), "screw")
    wm = math.radians(sum(D.CLAMP_WIN) / 2)
    rm = (D.CLAMP_RING + 4.1) / 2
    p.close([("Slit 1.2 mm.", (-13.0, 0.0), (-4.0, -13.0)),
             ("M3 x 20 with a nut in a slot; a second one behind it.", (D.CLAMP_X, 5.0), (-7.0, 10.0)),
             ("Window. Only a 3.5 mm ring is left here, so the jaw can bend and close on the shaft.",
              (rm * math.cos(wm), rm * math.sin(wm)), (6.0, 11.0)),
             (f"D flat {D.D_FLAT:.0f} mm deep, toward the link. The clamp pulls the shaft onto it.", (4.1 - D.D_FLAT, 0.0), (9.0, -12.0))],
            (X4, Y3 + p.h + 26), wrap=50)

    o.append(f'<text x="20" y="{H - 36}">desk {D.VERSION}: sections cut from the model, mm. Blue: 608 bearings (8 x 22 x 7), with the two races '
             f'and one ball drawn in. Orange and yellow: printed parts that turn. Grey: printed parts that stand still. Red: printed washers. Green: the printed collar.</text>')
    o.append(f'<text x="20" y="{H - 14}">Model only: nothing printed. Print fit_gauge first: the pocket must hold the bearing by a light push, '
             f'or the outer ring can shift in it whatever the axial setting.</text>')
    o.append('</svg>')
    out.write_text("\n".join(o), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
