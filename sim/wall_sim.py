"""Does a brake-only five-bar render a slippery virtual wall, or does it feel sticky?

A simulated hand presses the handle 2 cm into a horizontal virtual wall and slides along it.
Two brake controllers are compared:

  lock       both brakes tighten in proportion to penetration (the obvious approach)
  project    choose brake torques so the force at the handle points along the wall normal and
             has as little tangential (sticky) component as possible.  Inspired by the idea in
             Lacki & Rossa (2020), not a copy of their controller (only the abstract was read).

Model: two joint inertias + handle mass, brakes with a first-order lag and residual drag,
Coulomb stick/slip per joint (Karnopp-style), 10 kHz physics, 1 kHz controller.

Run:  ../.venv/bin/python wall_sim.py      writes wall_sim.png and prints the numbers.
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
D = json.loads((HERE / "design.json").read_text())
DEV = FiveBar(D["L1"], D["L2"], D["d"])
YC = D["workspace"]["center"][1]

# ---- physical parameters (assumptions; replace with measured values) ----------
C_MAX = 7.5           # brake torque at the joint, after any belt reduction [Nm] (15 N target)
C_RES = 0.02 * C_MAX  # residual drag with the brake off (about 2 % for particle brakes)
TAU_BRAKE = 0.020     # brake torque time constant [s]
I_JOINT = 0.025       # proximal link + reflected brake rotor inertia [kg m^2]
M_HANDLE = 0.4        # handle + distal links lumped at the end-effector [kg]
DT = 1e-4             # physics step [s]
CTRL_EVERY = 10       # controller at 1 kHz
V_STICK = 1e-3        # joint speed treated as stopped [rad/s]

# ---- virtual wall: allowed region is y <= Y_WALL ------------------------------
Y_WALL = YC + 0.15
N_FREE = np.array([0.0, -1.0])   # wall normal, pointing into free space
T_WALL = np.array([1.0, 0.0])
K_WALL = 5000.0                  # desired wall stiffness [N/m]

# ---- simulated hand ----------------------------------------------------------
K_HAND, B_HAND = 400.0, 15.0     # hand impedance
T_END = 3.0


def hand_target(t: float) -> np.ndarray:
    """Approach the wall, then try to slide 40 cm along it while pressing 2 cm in."""
    if t < 0.6:
        s = t / 0.6
        return np.array([-0.2, YC + s * (0.17)])
    s = min((t - 0.6) / 2.0, 1.0)
    return np.array([-0.2 + 0.4 * s, Y_WALL + 0.02])


def ctrl_lock(p, pdot, q, qdot, J, F_hand=None):
    pen = p[1] - Y_WALL
    if pen <= 0:
        return np.zeros(2)
    return np.full(2, C_MAX * min(pen / 0.002, 1.0))


def nonneg_lsq(A, b):
    """min ||A c - b||, c >= 0, for at most 4 columns: try every active set of 1-2 columns.
    (scipy's nnls fails on the parallel +/- columns a stopped joint produces.)"""
    best, best_c = np.linalg.norm(b), np.zeros(A.shape[1])
    for k in (1, 2):
        for S in itertools.combinations(range(A.shape[1]), k):
            S = list(S)
            cs, *_ = np.linalg.lstsq(A[:, S], b, rcond=None)
            if np.any(cs < 0):
                continue
            r = np.linalg.norm(A[:, S] @ cs - b)
            if r < best - 1e-12:
                best, best_c = r, np.zeros(A.shape[1])
                best_c[S] = cs
    return best_c


def ctrl_project(p, pdot, q, qdot, J, F_hand=None, w_tan=4.0, v_th=0.01):
    pen = p[1] - Y_WALL
    if pen <= 0:
        return np.zeros(2)
    into = max(0.0, -pdot @ N_FREE)
    F_d = (K_WALL * pen + 30.0 * into) * N_FREE
    JinvT = np.linalg.inv(J.T)            # F = J^-T tau
    if F_hand is not None:
        # handle force sensor: the hand wants to slide along the wall; which way will each joint turn?
        intent = np.sign(np.linalg.solve(J, (F_hand @ T_WALL) * T_WALL))
    cols, owner = [], []
    for i in range(2):
        if abs(qdot[i]) > v_th:
            signs = [np.sign(qdot[i])]
        elif F_hand is not None and intent[i] != 0:
            signs = [intent[i]]
        else:
            signs = [1.0, -1.0]
        for s in signs:                   # a brake only resists motion: tau_i = -s * c_i
            cols.append(-s * JinvT[:, i])
            owner.append(i)
    G = np.array(cols).T
    R = np.array([N_FREE, T_WALL])        # express in (normal, tangential)
    W = np.diag([1.0, w_tan])
    c = nonneg_lsq(W @ R @ G, W @ R @ F_d)
    out = np.zeros(2)
    for ci, i in zip(c, owner):
        out[i] += ci
    return np.minimum(out, C_MAX)


def step_dynamics(q, qdot, Q, c, M):
    """One Karnopp stick/slip step. Returns qddot, brake torque vector, new qdot mask of locked joints."""
    moving = np.abs(qdot) > V_STICK
    static = [i for i in range(2) if not moving[i]]
    tau_mov = np.where(moving, -c * np.sign(qdot), 0.0)
    # try to lock as many stopped joints as possible
    for k in range(len(static), -1, -1):
        for L in itertools.combinations(static, k):
            L = list(L)
            F = [i for i in range(2) if i not in L]
            tau = tau_mov.copy()
            free_static = [i for i in F if not moving[i]]
            for _ in range(2):            # set breakaway brake direction from the trial accel
                qdd = np.zeros(2)
                if F:
                    qdd[F] = np.linalg.solve(M[np.ix_(F, F)], (Q + tau)[F])
                for i in free_static:
                    tau[i] = -c[i] * np.sign(qdd[i]) if qdd[i] != 0 else 0.0
            qdd = np.zeros(2)
            if F:
                qdd[F] = np.linalg.solve(M[np.ix_(F, F)], (Q + tau)[F])
            if L:
                react = M[np.ix_(L, range(2))] @ qdd - Q[L]
                if np.any(np.abs(react) > c[L] + 1e-12):
                    continue
                tau[L] = react
            if any(np.sign(qdd[i]) != -np.sign(tau[i]) and tau[i] != 0 for i in free_static):
                continue                  # brake would drive motion: not a valid breakaway
            return qdd, tau, L
    raise RuntimeError("no consistent stick/slip state")


def run(controller, use_sensor=False):
    p0 = hand_target(0.0)
    q = DEV.ik(p0)
    qdot = np.zeros(2)
    c_cmd = np.zeros(2)
    c = np.full(2, C_RES)
    log = {k: [] for k in ("t", "p", "target", "F_dev", "c")}
    n_steps = int(T_END / DT)
    for k in range(n_steps):
        t = k * DT
        J = DEV.jacobian(q)
        p = DEV.fk(q)
        pdot = J @ qdot
        target = hand_target(t)
        F_hand = K_HAND * (target - p) - B_HAND * pdot
        if k % CTRL_EVERY == 0:
            c_cmd = controller(p, pdot, q, qdot, J, F_hand if use_sensor else None)
        c += (np.clip(c_cmd, C_RES, C_MAX) - c) * DT / TAU_BRAKE
        M = J.T @ (M_HANDLE * np.eye(2)) @ J + I_JOINT * np.eye(2)
        Q = J.T @ F_hand
        qdd, tau, locked = step_dynamics(q, qdot, Q, c, M)
        new_qdot = qdot + qdd * DT
        flip = (np.sign(new_qdot) != np.sign(qdot)) & (np.abs(qdot) > V_STICK)
        new_qdot[flip] = 0.0
        new_qdot[locked] = 0.0
        qdot = new_qdot
        q = q + qdot * DT
        if k % 10 == 0:
            log["t"].append(t)
            log["p"].append(p)
            log["target"].append(target)
            log["F_dev"].append(np.linalg.solve(J.T, tau))
            log["c"].append(c.copy())
    return {k: np.array(v) for k, v in log.items()}


def summarize(name, L):
    t = L["t"]
    win = (t > 0.9) & (t < 2.6)
    pen = np.clip(L["p"][win, 1] - Y_WALL, 0, None) * 1000
    Fn = L["F_dev"][win] @ N_FREE
    Ft = np.abs(L["F_dev"][win] @ T_WALL)
    slid = (L["p"][t < 2.6][-1, 0] - L["p"][t > 0.6][0, 0]) * 100
    x = L["p"][:, 0]
    start = t[(t > 0.6) & (x > x[0] + 0.005)][0]
    peak = np.abs(L["F_dev"][(t > 0.6) & (t < 1.0)] @ T_WALL).max()
    print(f"{name:8s} breakaway: starts sliding {1000 * (start - 0.6):3.0f} ms after the hand does, "
          f"peak sticky force {peak:4.1f} N")
    print(f"{name:8s} slid {slid:5.1f} cm of 40 cm asked | penetration mean {pen.mean():4.1f} mm, "
          f"max {pen.max():4.1f} mm | wall push {Fn.mean():5.1f} N | sticky tangential {Ft.mean():5.1f} N "
          f"({100 * Ft.mean() / max(Fn.mean(), 1e-9):3.0f} % of push)")


def main():
    runs = {"lock": run(ctrl_lock), "project": run(ctrl_project),
            "proj+FS": run(ctrl_project, use_sensor=True)}
    for name, L in runs.items():
        summarize(name, L)

    fig, axs = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for name, L in runs.items():
        axs[0].plot(L["t"], L["p"][:, 0] * 100, label=name)
        axs[1].plot(L["t"], (L["p"][:, 1] - Y_WALL) * 1000, label=name)
        axs[2].plot(L["t"], np.abs(L["F_dev"] @ T_WALL), label=f"{name}: tangential (sticky)")
        axs[2].plot(L["t"], L["F_dev"] @ N_FREE, "--", label=f"{name}: normal (wall)")
    axs[0].plot(runs["lock"]["t"], runs["lock"]["target"][:, 0] * 100, "k:", label="hand wants")
    axs[0].set_ylabel("x along wall [cm]")
    axs[1].axhline(0, color="k", lw=0.5)
    axs[1].set_ylabel("penetration [mm]")
    axs[2].set_ylabel("device force [N]")
    axs[2].set_xlabel("time [s]")
    for a in axs:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle("Brake-only five-bar: hand presses into a virtual wall and slides along it")
    fig.savefig(HERE / "wall_sim.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
