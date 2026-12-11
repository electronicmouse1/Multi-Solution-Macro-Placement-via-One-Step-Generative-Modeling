"""Shared instance loading, unit conversion, legality and metrics for the LP_heuristic legalizer.

All projection code works in physical microns on lower-left macro corners.
The model's normalized centre coordinates c in [-1,1] map to microns via
ll = (c + 1) * canvas / 2 - size / 2 (same convention as the PPA DEF export).
"""
import math
import re

import numpy as np

GAP_UM = 1.0  # spacing enforced by the existing PPA repair


def save_instance_npz(inst, path):
    np.savez_compressed(path, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in inst.items()})


def load_instance_npz(path):
    z = np.load(path, allow_pickle=False)
    inst = {k: z[k] for k in z.files}
    inst["design"] = str(inst["design"]); inst["seed"] = int(inst["seed"]); inst["tag"] = str(inst.get("tag", f"seed_{inst['seed']:02d}"))
    inst["names"] = [str(s) for s in inst["names"]]; inst["node_ids"] = [str(s) for s in inst["node_ids"]]
    return inst


def norm_to_ll(c, size, canvas):
    return (np.asarray(c) + 1) * canvas / 2 - size / 2


def ll_to_norm(ll, size, canvas):
    return 2 * (np.asarray(ll) + size / 2) / canvas - 1


def domain(inst):
    """Usable placement box = model canvas (origin 0) intersected with the ORFS core."""
    c = inst["canvas"]; k = inst["core"]
    return np.array([max(0.0, k[0]), max(0.0, k[1]), min(c[0], k[2]), min(c[1], k[3])])


def legality(ll, size, dom, gap=GAP_UM, tol=1e-6):
    """Pairwise overlap (with gap) and boundary (with gap/2 margin) check in microns."""
    lo, hi = ll, ll + size
    tx, ty = np.broadcast_to(tol, (2,))
    bnd = ((lo[:, 0] < dom[0] + gap / 2 - tx) | (lo[:, 1] < dom[1] + gap / 2 - ty) |
           (hi[:, 0] > dom[2] - gap / 2 + tx) | (hi[:, 1] > dom[3] - gap / 2 + ty))
    ox = np.minimum(hi[:, None, 0], hi[None, :, 0]) - np.maximum(lo[:, None, 0], lo[None, :, 0]) + gap
    oy = np.minimum(hi[:, None, 1], hi[None, :, 1]) - np.maximum(lo[:, None, 1], lo[None, :, 1]) + gap
    ov = (ox > tx) & (oy > ty)
    np.fill_diagonal(ov, False)
    return dict(legal=bool(not bnd.any() and not ov.any()), boundary=int(bnd.sum()), overlap_pairs=int(ov.sum() // 2))


def relations(ll, size):
    """For each pair i<j: (axis, sign) of the larger separation, as used by the LP repair."""
    c = ll + size / 2
    n = len(ll)
    rel = {}
    for i in range(n):
        for j in range(i + 1, n):
            sx = abs(c[i, 0] - c[j, 0]) - (size[i, 0] + size[j, 0]) / 2
            sy = abs(c[i, 1] - c[j, 1]) - (size[i, 1] + size[j, 1]) / 2
            ax = 0 if sx >= sy else 1
            rel[(i, j)] = (ax, 1 if c[j, ax] >= c[i, ax] else -1)
    return rel


def hierarchy_key(name):
    parent = re.sub(r"[/.][^/.]*$", "", name)
    return re.sub(r"\d+", "#", parent)


def metrics(inst, ll, raw_rel=None, *, bounds=None, gap=GAP_UM, tol=1e-6):
    size = inst["size"]
    dom = domain(inst) if bounds is None else bounds
    raw = inst["raw_ll"]
    d = np.linalg.norm(ll - raw, axis=1)
    scale = math.sqrt((dom[2] - dom[0]) * (dom[3] - dom[1]))
    mean = float(d.mean()) if d.size else 0.0
    maximum = float(d.max()) if d.size else 0.0
    out = dict(legality(ll, size, dom, gap=gap, tol=tol), disp_mean_um=mean, disp_max_um=maximum,
               disp_mean_rel=mean / scale, disp_max_rel=maximum / scale)
    raw_rel = raw_rel if raw_rel is not None else relations(raw, size)
    c = ll + size / 2
    keep = 0
    for (i, j), (ax, sg) in raw_rel.items():
        gapv = sg * (c[j, ax] - c[i, ax]) - (size[i, ax] + size[j, ax]) / 2
        keep += gapv >= -1e-6
    out["relation_preserved"] = keep / max(len(raw_rel), 1)
    return out
