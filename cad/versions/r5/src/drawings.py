"""Drawing sheets of every printed part, straight from the STL files of the current release.

    cd cad && ../.venv/bin/python drawings.py

Writes versions/<VERSION>/drawings_<VERSION>.pdf: one A4 page per part with the view from
above and from the front, in print orientation, and the overall sizes. Edges are the sharp
edges of the mesh, hidden ones included.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection

import parts as P

REL = Path(__file__).parent / "versions" / P.VERSION


def sharp_edges(tm, deg=25.0):
    keep = tm.face_adjacency_angles > np.radians(deg)
    return tm.vertices[tm.face_adjacency_edges[keep]]          # (n, 2, 3)


def view(ax, seg, i, j, ext, labels):
    ax.add_collection(LineCollection(seg[:, :, [i, j]], colors="black", linewidths=0.35))
    a, b = ext[i], ext[j]
    lo_i, lo_j = seg[:, :, i].min(), seg[:, :, j].min()
    pad = 0.12 * max(a, b) + 4
    ax.set_xlim(lo_i - pad, lo_i + a + pad)
    ax.set_ylim(lo_j - pad, lo_j + b + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    y = lo_j - pad * 0.55
    ax.annotate("", (lo_i, y), (lo_i + a, y), arrowprops=dict(arrowstyle="<->", lw=0.6, color="tab:blue"))
    ax.text(lo_i + a / 2, y - pad * 0.1, f"{a:.1f}", ha="center", va="top", fontsize=8, color="tab:blue")
    x = lo_i - pad * 0.55
    ax.annotate("", (x, lo_j), (x, lo_j + b), arrowprops=dict(arrowstyle="<->", lw=0.6, color="tab:blue"))
    ax.text(x - pad * 0.1, lo_j + b / 2, f"{b:.1f}", ha="right", va="center", fontsize=8, color="tab:blue", rotation=90)
    ax.set_title(labels, fontsize=8, loc="left")


def main():
    out = REL / f"drawings_{P.VERSION}.pdf"
    with PdfPages(out) as pdf:
        for name, (_, qty, flip) in P.PRINTED.items():
            tm = trimesh.load(REL / "stl" / f"{name}.stl")
            seg, ext = sharp_edges(tm), tm.extents
            fig, axes = plt.subplots(2, 1, figsize=(8.27, 11.69), gridspec_kw=dict(height_ratios=[max(ext[1], 20), max(ext[2], 20)]))
            view(axes[0], seg, 0, 1, ext, "from above (x right, y up), as it lies on the bed")
            view(axes[1], seg, 0, 2, ext, "from the front (x right, z up), bed at the bottom")
            fig.suptitle(f"ForceFeedbackTUI {P.VERSION}   {name}.stl   x{qty}   {P.MATERIAL}   "
                         f"{ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm"
                         f"{'   (printed upside down from its working pose)' if flip is True else '   (turned onto its back for printing)' if flip else ''}", fontsize=10)
            fig.text(0.5, 0.02, "Sizes in mm, from the model. Not a test print. Hidden edges are drawn too.",
                     ha="center", fontsize=7)
            pdf.savefig(fig)
            plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
