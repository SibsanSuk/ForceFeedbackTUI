"""Section through the three motor encoders of the desk unit (d12, snap nests since d14), as one SVG.

    .venv/bin/python cad/desk/encoder_section.py [out.svg]

Each panel is cut through the motor axis, the fixed lip and the latch, drawn in the local frame of
the encoder: the drum tip is at 0, the board is above it. For the two arm motors "above" is
toward the front plate; for the yaw motor it is toward the base lid.
"""
import sys
from pathlib import Path

import desk as D
from desk import Manifold

S = 9.0                      # px per mm
U, V = (-15.0, 15.0), (-11.0, 13.5)
PW, PH = (U[1] - U[0]) * S, (V[1] - V[0]) * S
GAP, TOP, LEFT = 150.0, 46.0, 14.0
COL = dict(fixed="#cfd3d8", drum="#e8a33d", magnet="#b23a48", shaft="#7d838c", board="#1b7a3d", screw="#4b5158")


def local(m: Manifold, k) -> Manifold:
    """Inverse of desk.enc_place."""
    if k < 2:
        return m.translate([-D.MOTORS[k][0], -D.MOTORS[k][1], -D.enc_tip(k)]).mirror([0, 0, 1])
    return m.translate([-D.YAW_MOTOR[0], -D.YAW_MOTOR[1], -D.enc_tip(k)]).rotate([0, 0, -90])


def parts(k) -> list:
    if k < 2:
        f = D.F_LOW if k == 0 else D.F_UP
        mx, my = D.MOTORS[k]
        fixed, drum = D.chassis_front(), D.drum(f, D.track(k)).translate([mx, my, 0])
        shaft = D.motor(f).translate([mx, my, 0])
    else:
        fixed, drum = D.base_lid(), D.yaw_drum()
        shaft = D.motor(D.F_YAW, toward=-1).translate([*D.YAW_MOTOR, 0])
    board = D.enc_items(k)[0][2]
    return [("fixed", fixed), ("shaft", shaft), ("drum", drum), ("magnet", D.enc_magnet(k)), ("board", board)]


def section(m: Manifold, k) -> list:
    """Contours of the cut x = 0 in the local frame, as lists of (u, v) = (y, z)."""
    t = local(m, k).transform([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]])
    return [[(float(p[0]), float(p[1])) for p in poly] for poly in t.slice(0.0).to_polygons()]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else D.HERE.parent.parent / "docs" / "img" / "desk_encoder_section.svg"
    W = LEFT + 3 * PW + 3 * GAP
    H = TOP + PH + 84
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" font-family="sans-serif" font-size="13">',
         f'<rect width="{W:.0f}" height="{H:.0f}" fill="#ffffff"/>']
    titles = ("lower arm motor: board in the front plate", "upper arm motor: board on a post of the front plate",
              "yaw motor: board on a pad under the base lid")
    fixed_name = ("front plate", "post on the front plate", "base lid and pad")
    for k in range(3):
        x0 = LEFT + k * (PW + GAP)

        def px(u, v):
            return x0 + (u - U[0]) * S, TOP + (V[1] - v) * S

        o.append(f'<clipPath id="c{k}"><rect x="{x0:.1f}" y="{TOP:.1f}" width="{PW:.1f}" height="{PH:.1f}"/></clipPath>')
        o.append(f'<text x="{x0:.1f}" y="{TOP - 16:.1f}" font-size="15" font-weight="bold">{titles[k]}</text>')
        o.append(f'<g clip-path="url(#c{k})">')
        for name, m in parts(k):
            d = ""
            for poly in section(m, k):
                d += "M" + " L".join(f"{px(u, v)[0]:.1f},{px(u, v)[1]:.1f}" for u, v in poly) + " Z "
            o.append(f'<path d="{d}" fill="{COL[name]}" fill-rule="evenodd" stroke="#20242a" stroke-width="0.7"/>')
        cx, cy = px(-1.5, D.ENC_AIR + D.ENC_CHIP)
        o.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{3 * S:.1f}" height="{D.ENC_CHIP * S:.1f}" fill="#16181c"/>')
        ax0, ax1 = px(0, V[0]), px(0, V[1])
        o.append(f'<line x1="{ax0[0]:.1f}" y1="{ax0[1]:.1f}" x2="{ax1[0]:.1f}" y2="{ax1[1]:.1f}" stroke="#20242a" '
                 f'stroke-width="0.6" stroke-dasharray="9 3 2 3"/>')
        o.append('</g>')
        o.append(f'<rect x="{x0:.1f}" y="{TOP:.1f}" width="{PW:.1f}" height="{PH:.1f}" fill="none" stroke="#9aa0a8"/>')
        e = D.DRUM_TIP
        labels = [(fixed_name[k], (11.5, D.ENC_BACK + 1.0)), ("MT6701 board", (7.6, D.ENC_BACK - 0.8)),
                  ("chip", (1.3, D.ENC_AIR + 0.5)), ("fixed lip", (D.ENC_SIDE / 2 - 0.3, D.ENC_BACK - 2.2)),
                  ("latch (bridge beam)", (-D.ENC_SIDE / 2 - 0.4, D.ENC_BACK - 0.6)),
                  (f"magnet {D.MAG_D:.0f} x {D.MAG_H} mm", (2.6, -1.4)), ("drum (printed)", (7.0, -3.4)),
                  ("motor shaft, 5 mm", (1.8, -8.0))]
        for j, (t, (u, v)) in enumerate(labels):
            ax, ay = px(u, v)
            tx, ty = x0 + PW + 12, TOP + 20 + j * 30
            o.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{tx - 3:.1f}" y2="{ty - 4:.1f}" stroke="#20242a" stroke-width="0.6"/>')
            o.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="1.8" fill="#20242a"/>')
            o.append(f'<text x="{tx:.1f}" y="{ty:.1f}">{t}</text>')
        dims = [(-12.8, -D.MAG_REC, D.ENC_AIR, 3.0, f"{D.ENC_AIR + D.MAG_REC:.1f}", 0.5),
                (-11.0, -e, -D.MAG_REC - D.MAG_H, 2.6, f"{e - D.MAG_REC - D.MAG_H:.1f}", -1.5)]
        for u, v0, v1, u_to, t, dv in dims:
            (ax, ay), (bx, by) = px(u, v0), px(u, v1)
            o.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#c0392b" stroke-width="1.6"/>')
            for yy in (ay, by):
                o.append(f'<line x1="{ax - 4:.1f}" y1="{yy:.1f}" x2="{px(-u_to, 0)[0]:.1f}" y2="{yy:.1f}" stroke="#c0392b" '
                         f'stroke-width="0.6" stroke-dasharray="3 2"/>')
            tx, ty = px(u + 0.5, (v1 if dv > 0 else v0) + dv)
            o.append(f'<text x="{tx:.1f}" y="{ty:.1f}" fill="#c0392b" font-size="13" font-weight="bold">{t}</text>')
    notes = (f"desk {D.VERSION}: section through the motor axis, the fixed lip and the latch, mm. No screws: the board goes under "
             f"the fixed lip, then down past the latch, which springs back over it.",
             f"Red: magnet face to chip {D.ENC_AIR + D.MAG_REC:.1f}, end of the steel shaft to the magnet "
             f"{D.DRUM_TIP - D.MAG_REC - D.MAG_H:.1f}. Drum tip to the lips {D.ENC_BACK - D.NEST['rise']:.2f}.",
             f"Model only: nothing printed, the board size ({D.ENC_SIDE:.0f} mm square, {D.ENC_PCB} mm thick) and the shaft length "
             f"must be checked on the parts bought.")
    for j, t in enumerate(notes):
        o.append(f'<text x="{LEFT:.1f}" y="{TOP + PH + 26 + 20 * j:.1f}">{t}</text>')
    o.append('</svg>')
    out.write_text("\n".join(o), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
