"""Sections through the screwless joints of the desk unit (d14), as one SVG.

    .venv/bin/python cad/desk/snap_section.py [out.svg]

Four panels, all cut from the model itself:
  1  gimbal cap on its hub: hook on one side, one M3 on the other, board in its snap nest
  2  tower cover, seen from the side: its ribs under the lugs of the chassis, and the ridges
  3  the two ridges that keep the cover forward, cut across the side wall
  4  lower pitch sector at the end of its travel, against the printed stop block
The board nests at the three motors are in encoder_section.py.
"""
import math
import sys
from pathlib import Path

import desk as D
from bearing_section import COL, Panel, cut

COL.update(cover="#e8a33d", rear="#b4bac2", board="#1b7a3d")


def dashed(p: Panel, polys, colour="#c0392b"):
    d = ""
    for poly in polys:
        d += "M" + " L".join("{:.1f},{:.1f}".format(*p.px(u, v)) for u, v in poly) + " Z "
    if d:
        p.o.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="1.1" stroke-dasharray="5 3"/>')


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else D.HERE.parent.parent / "docs" / "img" / "desk_snap_section.svg"
    W, H = 1560, 1080
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    front, rear, cover = D.chassis_front(), D.chassis_rear(), D.tower_cover()

    # ---- 1 gimbal cap, hub frame, cut x = 0
    YZX = [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]
    p = Panel(o, 1, 20, 60, 9.0, (-27.0, 27.0), (4.0, 37.0), "1  Gimbal cap on its hub (axis C; A and B are the same)")
    hub = D.inner_yoke().rotate([0, 90, 0]).translate([0, 0, -D.GC_H0])     # the C hub of the inner yoke, in the hub frame
    stack = [m for _, _, m, *_ in D.stack_fixed(0.0, -10.0)]
    p.fill(cut(hub, YZX), "fixed")
    for m in stack[:2]:
        p.fill(cut(m, YZX), "shaft")
    for m in stack[2:]:
        p.fill(cut(m, YZX), "washer")
    p.fill(cut(D.enc_cap(0.0), YZX), "cover")
    p.fill(cut(D.enc_board(0.0), YZX), "board")
    p.fill(cut(D.cap_screw(0.0), YZX), "screw")
    p.axis(True)
    zb = D.HUB_L + D.CAP_L - 2.4
    hk = D.HOOK
    p.close([("Cap, printed. No M2 screws (d13 had two here and two in the board).", (-14.2, 27.0), (-7.0, 3.0)),
             (f"Rigid hook: it goes under a notch in the hub ring first, with {0.3:.1f} mm of play.",
              (-(hk['r'][0] + hk['r'][1]) / 2, D.HUB_L - 3.0), (-6.0, -3.5)),
             ("One M3 x 10 through the ear into the web of the hub, thread cut in the print.", (D.CAP_SCREW_R, D.HUB_L + 4.5), (5.0, 6.0)),
             ("MT6701 board, chip toward the magnet. One edge goes under the fixed lip.", (5.0, zb - 0.8), (9.0, -9.0)),
             (f"Latch: a beam across the cup, fixed at both ends, with a {D.NEST['lip']} mm lip. The other edge of the "
              f"board pushes it aside and it springs back.", (-D.ENC_SIDE / 2 - 0.5, zb - 1.6), (-3.0, -8.0)),
             ("Magnet holder on the end of the M8 bolt.", (4.5, 26.5), (4.0, -8.0))],
            (20 + p.w + 22, 76), wrap=44)
    x_next = 20 + p.w + 22 + 330

    # ---- 4 lower stop, seen along the shaft
    jx, jy = D.JOINTS[0]
    zc = D.S1 + 3.0
    FLAT = [[1, 0, 0, -jx], [0, 1, 0, -jy], [0, 0, 1, -zc]]
    p = Panel(o, 4, x_next, 60, 3.3, (-62.0, 62.0), (-62.0, 62.0), "4  Printed end stop (lower pitch axis; upper and yaw are the same)")
    p.fill(cut(front, FLAT), "fixed")
    sec = D.sector(0)
    at = lambda a: sec.rotate([0, 0, a]).translate([jx, jy, 0])      # noqa: E731
    p.fill(cut(at(D.PHI[0][1]), FLAT), "turn2")
    dashed(p, cut(at(D.PHI[0][1] + D.STOP_OVER), FLAT))
    f0, f1 = D.stop_faces(0)
    rm = sum(D.STOP_BLK["r"]) / 2
    blk = lambda a, da: (rm * math.cos(math.radians(a + da)), rm * math.sin(math.radians(a + da)))      # noqa: E731
    p.close([("Sector at the end of its travel.", (-30.0, -20.0), (-14.0, 30.0)),
             (f"Dashed: {D.STOP_OVER:.0f} deg further, its straight edge is flat on the block.", blk(f0, -1.0), (-6.0, -16.0)),
             (f"Block on the front plate, {D.STOP_BLK['w']:.0f} mm wide at the root. It replaces an M4 screw and its nut.",
              blk(f0, 12.0), (16.0, -6.0)),
             ("Block for the other end of the travel.", blk(f1, -12.0), (16.0, 8.0))],
            (x_next + p.w + 20, 76), wrap=38)

    # ---- 2 cover, seen from the side, cut 2.5 mm outside the chassis wall
    Y2 = 60 + 410 + 70
    xs = D.CH_X[0] - 2.5
    SIDE = [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, -xs]]
    p = Panel(o, 2, 20, Y2, 6.0, (-4.0, 62.0), (140.0, 215.0), "2  Tower cover from the side, cut just outside the chassis wall")
    p.fill(cut(front, SIDE), "fixed")
    p.fill(cut(rear, SIDE), "rear")
    p.fill(cut(cover, SIDE), "cover")
    dashed(p, cut(cover.translate([0, 0, D.COVER_SLIDE]), SIDE))
    (za, zb_), (zc_, zd) = D.LUG["z"]
    yl = D.LUG["y"]
    p.close([("Lug on the side wall of the front half of the chassis.", ((za + zb_) / 2, yl + 2.5), (-5.0, 7.0)),
             ("Lug on the rear half.", ((zc_ + zd) / 2, yl + 2.5), (6.0, 7.0)),
             (f"Ribs inside the cover (orange), {D.LUG['gap']} mm under the lugs: the cover cannot lift.", ((zc_ + zd) / 2 + 1, yl - 2.5), (10.0, -8.0)),
             (f"Dashed: the cover on its way down, {D.COVER_SLIDE:.0f} mm back. Its ribs pass behind the lugs. Then push it forward.",
              ((za + zb_) / 2 + D.COVER_SLIDE, yl - 2.5), (12.0, -14.0)),
             ("Ridges on the chassis and on the cover, panel 3.", (D.DETENT["z"] + D.G0 - 2.0, sum(D.DETENT["y"]) / 2), (14.0, -6.0)),
             ("Front plate of the chassis.", (3.0, 185.0), (8.0, 4.0))],
            (20 + p.w + 22, Y2 + 16), wrap=44)

    # ---- 3 the ridges, cut across the side wall
    X3 = 20 + p.w + 22 + 330
    ym = sum(D.DETENT["y"]) / 2
    ACROSS = [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, -ym]]
    x0 = D.CH_X[0]
    p = Panel(o, 3, X3, Y2, 12.0, (x0 - 11.0, x0 + 9.0), (-2.0, 32.0), "3  Ridges that keep the cover forward")
    p.fill(cut(front, ACROSS), "fixed")
    p.fill(cut(rear, ACROSS), "rear")
    p.fill(cut(cover, ACROSS), "cover")
    dashed(p, cut(cover.translate([0, 0, D.COVER_SLIDE]), ACROSS))
    h = D.DETENT["h"]
    p.close([("Side wall of the chassis, front half.", (x0 + 1.5, 22.0), (5.0, 2.0)),
             ("Side wall of the cover. The front of the unit is down in this view.", (x0 - D.G0 - 1.0, 28.0), (-3.2, 1.5)),
             (f"Ridge on the chassis, {h} mm high. The steep face looks forward.", (x0 - 1.5, D.DETENT['z'] + 5.0), (8.0, -3.0)),
             (f"Ridge inside the cover. On the way forward the two long slopes meet and each cover wall gives "
              f"{2 * h - D.G0:.1f} mm; then the steep faces sit behind each other.", (x0 - D.G0 + 1.3, D.DETENT['z'] - 1.0), (-5.5, -2.5)),
             ("To take the cover off: spread the two side walls by hand and pull it back.", (x0 - D.G0 - 1.0, 2.0), (-3.2, -2.5))],
            (X3 + p.w + 22, Y2 + 16), wrap=52)

    o.append(f'<text x="20" y="{H - 36}">desk {D.VERSION}: sections cut from the model, mm. Orange: the part that snaps on. '
             f'Grey: the part it holds on to. Dashed red: the same part in a second position.</text>')
    o.append(f'<text x="20" y="{H - 14}">Model only: nothing printed. Snap fits depend on the printer: print one cap and one board nest first '
             f'and try them with a real board before printing the plates.</text>')
    o.append('</svg>')
    out.write_text("\n".join(o), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
