"""Search five-bar link lengths that cover a 60 x 60 cm workspace with good conditioning,
then report the brake torque each base joint needs.

Run:  ../.venv/bin/python size_mechanism.py
Writes design.json (chosen geometry) and workspace.png.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fivebar import FiveBar

HERE = Path(__file__).parent

# ---- requirements -------------------------------------------------------------
SQUARE = 0.60            # workspace side [m]
F_TARGET = 10.0          # wall force the device must hold at the handle, any direction [N]
MIN_INV_COND = 0.25      # 1/cond(J): keeps force/motion roughly isotropic (avoid singularities)
DISTAL_RANGE = np.radians([40, 140])   # angle between distal links at the handle
ELBOW_RANGE = np.radians([25, 155])    # angle at each elbow
GRID = 13                # samples per side of the square

L_VALUES = np.arange(0.30, 0.801, 0.025)
D_VALUES = np.arange(0.0, 0.401, 0.05)
YC_VALUES = np.arange(0.40, 1.301, 0.025)


def evaluate(m: FiveBar, yc: float):
    xs = np.linspace(-SQUARE / 2, SQUARE / 2, GRID)
    ys = np.linspace(yc - SQUARE / 2, yc + SQUARE / 2, GRID)
    worst_sigma, worst_inv = 0.0, 1.0
    qs = []
    for x in xs:
        for y in ys:
            p = np.array([x, y])
            q = m.ik(p)
            if q is None:
                return None
            p_fk = m.fk(q)  # must be the same assembly mode (handle above the elbows)
            if p_fk is None or np.hypot(*(p_fk - p)) > 1e-6:
                return None
            da = m.distal_angle(q)
            ea = m.elbow_angles(q)
            if not (DISTAL_RANGE[0] <= da <= DISTAL_RANGE[1]):
                return None
            if np.any(ea < ELBOW_RANGE[0]) or np.any(ea > ELBOW_RANGE[1]):
                return None
            s = np.linalg.svd(m.jacobian(q), compute_uv=False)
            inv = s[-1] / s[0]
            if inv < MIN_INV_COND:
                return None
            worst_sigma = max(worst_sigma, s[0])
            worst_inv = min(worst_inv, inv)
            qs.append(q)
    qs = np.array(qs)
    return dict(
        max_torque=worst_sigma * F_TARGET,
        min_inv_cond=worst_inv,
        q_range_deg=np.degrees([qs.min(0), qs.max(0)]).T.tolist(),
    )


def main():
    results = []
    for L1, L2, d in itertools.product(L_VALUES, L_VALUES, D_VALUES):
        m = FiveBar(round(L1, 3), round(L2, 3), round(d, 3))
        for yc in YC_VALUES:
            r = evaluate(m, yc)
            if r:
                results.append((m, round(float(yc), 3), r))
    if not results:
        raise SystemExit("no geometry meets the requirements")

    # Within 3 % of the lowest worst-case torque, prefer better conditioning, then the smaller machine.
    best_torque = min(r["max_torque"] for _, _, r in results)
    near = [t for t in results if t[2]["max_torque"] <= 1.03 * best_torque]
    near.sort(key=lambda t: (-round(t[2]["min_inv_cond"], 2), t[0].L1 + t[0].L2 + t[0].d))
    results = near + sorted((t for t in results if t not in near), key=lambda t: t[2]["max_torque"])
    print(f"{len(results)} feasible (L1, L2, d, yc) combinations. Best 8:")
    print(f" L1    L2    d     yc    torque@{F_TARGET:.0f}N  1/cond  q1 range      q2 range")
    for m, yc, r in results[:8]:
        q1, q2 = r["q_range_deg"]
        print(f"{m.L1:.3f} {m.L2:.3f} {m.d:.3f} {yc:.3f}  {r['max_torque']:6.2f} Nm   {r['min_inv_cond']:.2f}"
              f"   {q1[0]:5.0f}..{q1[1]:4.0f}  {q2[0]:5.0f}..{q2[1]:4.0f}")

    m, yc, r = results[0]
    design = dict(
        L1=m.L1, L2=m.L2, d=m.d,
        workspace=dict(center=[0.0, yc], side=SQUARE),
        force_target_N=F_TARGET,
        max_joint_torque_Nm=round(r["max_torque"], 2),
        min_inverse_condition=round(r["min_inv_cond"], 3),
        joint_range_deg=[[round(a, 1) for a in pair] for pair in r["q_range_deg"]],
    )
    (HERE / "design.json").write_text(json.dumps(design, indent=2))
    print("\nchosen:", json.dumps(design, indent=2))
    plot(m, yc)


def plot(m: FiveBar, yc: float):
    fig, ax = plt.subplots(figsize=(7, 7))
    # condition map over a wide area
    xs = np.linspace(-1.2, 1.2, 241)
    ys = np.linspace(-0.2, 1.6, 181)
    img = np.full((len(ys), len(xs)), np.nan)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            q = m.ik(np.array([x, y]))
            if q is None:
                continue
            try:
                s = np.linalg.svd(m.jacobian(q), compute_uv=False)
            except np.linalg.LinAlgError:
                continue
            img[j, i] = s[-1] / s[0]
    im = ax.imshow(img, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="1 / cond(J)  (1 = isotropic, 0 = singular)")
    h = SQUARE / 2
    ax.add_patch(plt.Rectangle((-h, yc - h), SQUARE, SQUARE, fill=False, ec="w", lw=2, label="60x60 cm workspace"))
    for p in ([0, yc], [-h, yc - h], [h, yc + h]):
        q = m.ik(np.array(p, float))
        B = m.elbows(q)
        P = m.fk(q)
        for i in range(2):
            ax.plot(*np.array([m.A[i], B[i], P]).T, "-o", color="tab:red", lw=2, ms=4)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Five-bar L1={m.L1} L2={m.L2} d={m.d} m")
    ax.legend(loc="upper right")
    fig.savefig(HERE / "workspace.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
