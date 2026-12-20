"""Planar five-bar (2-DoF parallel) kinematics for a passive, brake-actuated haptic device.

Layout (top view, metres, radians):

            P (end-effector / handle)
           / \
      L2  /   \  L2         distal links
         /     \
       B1       B2          elbows (passive joints)
        \       /
     L1  \     /  L1        proximal links, each driven by one brake + encoder
          A1---A2           base joints, A1 = (-d/2, 0), A2 = (+d/2, 0)

Working mode: P above the elbows, left elbow out to the left, right elbow out to the right.
Like the parallel devices it was compared with (for example Lacki & Rossa 2020), every actuator
sits on the fixed base, so the moving parts stay light.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FiveBar:
    L1: float  # proximal link length [m]
    L2: float  # distal link length [m]
    d: float   # distance between the two base joints [m]

    @property
    def A(self) -> np.ndarray:
        return np.array([[-self.d / 2, 0.0], [self.d / 2, 0.0]])

    def elbows(self, q: np.ndarray) -> np.ndarray:
        A = self.A
        return A + self.L1 * np.column_stack([np.cos(q), np.sin(q)])

    def ik(self, p: np.ndarray) -> np.ndarray | None:
        """Joint angles for end-effector p, or None if p is out of reach."""
        q = np.empty(2)
        for i, sgn in ((0, +1.0), (1, -1.0)):
            v = p - self.A[i]
            r = float(np.hypot(*v))
            c = (self.L1**2 + r**2 - self.L2**2) / (2 * self.L1 * r) if r > 0 else 2.0
            if abs(c) > 1.0:
                return None
            q[i] = np.arctan2(v[1], v[0]) + sgn * np.arccos(c)
        return q

    def fk(self, q: np.ndarray) -> np.ndarray | None:
        """End-effector position for joint angles q (same working mode as ik)."""
        B1, B2 = self.elbows(q)
        m = (B1 + B2) / 2
        h_vec = B2 - B1
        dist = float(np.hypot(*h_vec))
        if dist == 0 or dist > 2 * self.L2:
            return None
        h = np.sqrt(self.L2**2 - (dist / 2) ** 2)
        perp = np.array([-h_vec[1], h_vec[0]]) / dist  # left normal of B1->B2 (points "up")
        return m + h * perp

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """J with p_dot = J q_dot.  Statics: tau = J^T F."""
        p = self.fk(q)
        B = self.elbows(q)
        e = p - B                                           # distal link vectors
        t = self.L1 * np.column_stack([-np.sin(q), np.cos(q)])  # elbow velocity per unit q_dot
        Amat = e                                            # rows e_i^T
        Bmat = np.diag(np.einsum("ij,ij->i", e, t))
        return np.linalg.solve(Amat, Bmat)

    def distal_angle(self, q: np.ndarray) -> float:
        """Angle between the two distal links at P [rad]; near 0 or pi means parallel singularity."""
        p = self.fk(q)
        B = self.elbows(q)
        u, v = B[0] - p, B[1] - p
        return float(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))

    def elbow_angles(self, q: np.ndarray) -> np.ndarray:
        """Angle between proximal and distal link at each elbow [rad]; near 0 or pi means serial singularity."""
        p = self.fk(q)
        B = self.elbows(q)
        out = np.empty(2)
        for i in range(2):
            a = self.A[i] - B[i]
            b = p - B[i]
            out[i] = np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
        return out
