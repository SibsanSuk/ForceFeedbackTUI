"""Size a low-cost capstan-drive option: one motor + cable capstan per base joint.

Compares a brushed RS-775 and a GM5208-24 gimbal BLDC (FOC) on the five-bar geometry in
design.json. Motor numbers come from retailer listings and several are ESTIMATES (marked);
measure your own motor's resistance, no-load current and torque before trusting them.
"""
import json
import numpy as np
from fivebar import FiveBar

# ---- motors ----
# Each entry: Kt [N*m/A], R_loss [ohm] so that copper loss = I^2 * R_loss,
# tau_f [N*m] drag inside the motor, J [kg*m^2] rotor inertia, I_cont [A], I_max [A].
V_SUPPLY = 24.0
_kt775 = 0.72 / (24.5 - 0.45)          # RS-775 24 V retailer data: stall 0.72 N*m @ 24.5 A, no-load 0.45 A
MOTORS = {
    "RS-775 24V brushed": dict(
        Kt=_kt775, R_loss=24.0 / 24.5, tau_f=_kt775 * 0.45,
        J=2e-5,                      # ESTIMATE
        I_cont=0.25 * 24.5, I_max=24.5),
    # iPower GM5208-24 gimbal BLDC with FOC (SimpleFOC Mini, 2.5 A).
    # Listing: 0.39 N*m, line-line R ~15 ohm. Kt chosen so that 0.39 N*m is reached at the
    # largest phase current 24 V can push (Vbus/sqrt3 / R_phase ~ 1.85 A) -> conservative.
    "GM5208-24 gimbal BLDC": dict(
        Kt=0.39 / ((24.0 / 3 ** 0.5) / 7.5), R_loss=1.5 * 7.5, tau_f=0.003,   # tau_f ESTIMATE
        J=3.7e-5,                    # ESTIMATE (outer rotor ~70 g at r ~23 mm)
        I_cont=(10.0 / (1.5 * 7.5)) ** 0.5,   # ~10 W continuous copper loss, ESTIMATE
        I_max=(24.0 / 3 ** 0.5) / 7.5),
}

# ---- capstan ----
DRUM_R = 0.006           # m, drum radius on the motor shaft (12 mm drum)
ETA = 0.90               # capstan efficiency, conservative
SECTOR_R = [0.090, 0.120, 0.150]  # m, candidate sector radii on the joint

F_TARGET = 10.0          # N at the handle
J_LINK = 0.025           # kg*m^2, arm inertia per joint used in wall_sim.py


def workspace_stats(fb, center, side, n=25):
    cx, cy = center
    h = side / 2
    tau_need = []
    gains = []   # handle force per N*m of joint torque, worst and best direction
    col_norms = []
    for y in np.linspace(cy - h, cy + h, n):
        for x in np.linspace(cx - h, cx + h, n):
            q = fb.ik(np.array([x, y]))
            J = fb.jacobian(q)
            cn = np.linalg.norm(J, axis=0)       # m/rad per joint
            col_norms.append(cn)
            tau_need.append(cn.max() * F_TARGET)  # worst direction, worse joint
    return np.array(tau_need), np.array(col_norms)


def main():
    d = json.load(open("design.json"))
    fb = FiveBar(d["L1"], d["L2"], d["d"])
    tau, cn = workspace_stats(fb, d["workspace"]["center"], d["workspace"]["side"])
    tau_max, tau_med = tau.max(), np.median(tau)
    print(f"joint torque for {F_TARGET:.0f} N: median {tau_med:.2f}  worst {tau_max:.2f} N*m")
    out = dict(tau_joint=dict(median=tau_med, worst=tau_max), motors={})
    for name, m in MOTORS.items():
        print(f"\n== {name}: Kt={m['Kt']*1000:.0f} mNm/A  R_loss={m['R_loss']:.2f} ohm  "
              f"drag={m['tau_f']*1000:.1f} mNm  I_cont={m['I_cont']:.2f} A  I_max={m['I_max']:.2f} A")
        print("sector R | ratio | I@worst | loss@worst | peak force worst | cont. force worst/best | "
              "drag at handle | reflected J (x arm) | cable tension")
        rows = []
        for Rs in SECTOR_R:
            N = Rs / DRUM_R
            i_w = tau_max / (N * ETA) / m["Kt"] + (m["tau_f"] / m["Kt"])
            p_w = i_w ** 2 * m["R_loss"]
            t_peak = (m["I_max"] * m["Kt"] - m["tau_f"]) * N * ETA
            t_cont = (m["I_cont"] * m["Kt"] - m["tau_f"]) * N * ETA
            worst_cn, best_cn = cn.max(axis=1).max(), cn.max(axis=1).min()
            f_peak = t_peak / worst_cn
            f_cont_w, f_cont_b = t_cont / worst_cn, t_cont / best_cn
            drag = m["tau_f"] * N
            drag_lo, drag_hi = drag / cn.max(), drag / cn.min()
            j_ref = m["J"] * N ** 2
            tension = (tau_max / N / ETA) / DRUM_R
            ok = "" if i_w <= m["I_max"] else "  <-- exceeds I_max"
            rows.append(dict(sector_R_mm=Rs * 1000, ratio=N, I_worst=i_w, loss_worst=p_w,
                             F_peak_worst=f_peak, F_cont=[f_cont_w, f_cont_b],
                             drag_N=[drag_lo, drag_hi], J_reflected=j_ref, tension_N=tension))
            print(f"{Rs*1000:5.0f} mm | {N:4.1f} | {i_w:5.2f} A | {p_w:5.1f} W | {f_peak:5.1f} N | "
                  f"{f_cont_w:4.1f} / {f_cont_b:4.1f} N | {drag_lo:.2f}-{drag_hi:.2f} N | "
                  f"{j_ref*1000:.1f} g*m^2 ({j_ref/J_LINK:.0%}) | {tension:.0f} N{ok}")
        out["motors"][name] = dict(params=m, options=rows)
    json.dump(out, open("capstan_sizing.json", "w"), indent=2)


if __name__ == "__main__":
    main()
