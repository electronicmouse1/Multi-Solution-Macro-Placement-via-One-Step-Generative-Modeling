"""Hard-projection variants for one-step iMF endpoints (all in microns, lower-left corners).

A  : adjusted V0 grid legalizer (non-squared distance, area order, conditional edge term, no corner term)
B0 : constraint-graph LP, displacement only (raw -> nearest topology-preserving legal layout)
B  : constraint-graph LP + same-shape cohort alignment/packing + inter-cluster channels + conditional edge snap
C  : cluster -> array (Hungarian slot assignment) -> block-level constraint-graph LP
V0 is the untouched FlowPlace legalizer and is run separately from flow_matching.
"""
import math

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment, linprog

from lp_common import GAP_UM, domain, hierarchy_key

DEFAULTS = dict(
    gap=GAP_UM,          # minimum macro spacing (matches PPA repair)
    gap_in=2.0,          # spacing inside a same-shape cluster / array
    channel=12.0,        # spacing between facing macros of different clusters
    w_align=0.5,         # L1 alignment weight (relative to displacement)
    w_pack=0.2,          # pull adjacent cluster members together
    w_edge=1.5,          # conditional edge snap weight (> displacement weight => snap)
    edge_tau=0.10,       # snap only if raw distance to that side < tau * min(domain W,H)
    big_area_frac=0.005, # "large" macro/block: area >= this fraction of the domain
    knn=3,               # alignment/packing neighbours inside a cluster
    link_frac=1.0,       # cluster link: raw rect gap < link_frac * min(w,h)
    max_cluster=16,      # split larger clusters along their major axis
    a_reg=0.1,           # A: edge-term weight
    a_grid=128,          # A: grid resolution
)


# ----------------------------------------------------------------------------- clusters
def clusters(inst, ll, p):
    size, names = inst["size"], inst["names"]
    n = len(ll)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    keys = [(round(size[i, 0], 2), round(size[i, 1], 2), hierarchy_key(names[i])) for i in range(n)]
    c = ll + size / 2
    for i in range(n):
        for j in range(i + 1, n):
            if keys[i] != keys[j] or inst["fixed"][i] or inst["fixed"][j]:
                continue
            sx = abs(c[i, 0] - c[j, 0]) - size[i, 0]
            sy = abs(c[i, 1] - c[j, 1]) - size[i, 1]
            if max(sx, sy) < p["link_frac"] * min(size[i]):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        if len(g) <= p["max_cluster"]:
            out.append(sorted(g))
            continue
        pts = c[g]
        ax = int(np.ptp(pts[:, 0]) < np.ptp(pts[:, 1]))
        order = [g[k] for k in np.argsort(pts[:, ax], kind="stable")]
        k = math.ceil(len(g) / p["max_cluster"])
        for chunk in np.array_split(order, k):
            out.append(sorted(int(v) for v in chunk))
    lab = np.empty(n, int)
    for k, g in enumerate(out):
        lab[g] = k
    return out, lab


# ----------------------------------------------------------------------------- constraint-graph LP
def _pair_relations(ll, size):
    c = ll + size / 2
    n = len(ll)
    rel, alt = {}, {}
    for i in range(n):
        for j in range(i + 1, n):
            sx = abs(c[i, 0] - c[j, 0]) - (size[i, 0] + size[j, 0]) / 2
            sy = abs(c[i, 1] - c[j, 1]) - (size[i, 1] + size[j, 1]) / 2
            ax = 0 if sx >= sy else 1
            rel[(i, j)] = ax
            alt[(i, j)] = (sx, sy)
    return rel, alt


def _order(c, i, j, ax):
    """(first, second) along ax by centre, ties by index."""
    return (i, j) if (c[i, ax], i) <= (c[j, ax], j) else (j, i)


def _fit_axes(ll, size, dom, rel, alt, gap_fn, max_iter=None, locked=None):
    """Flip pair relations until both constraint DAGs fit inside the domain."""
    n = len(ll)
    c = ll + size / 2
    max_iter = max_iter or 4 * n * n
    flipped = 0
    locked = set(locked or ())
    for _ in range(max_iter):
        worst = None
        for ax in (0, 1):
            order = sorted(range(n), key=lambda k: (c[k, ax], k))
            pos = {k: dom[ax] + gap_fn(k, None, ax) for k in order}
            pred = {k: None for k in order}
            succ = {k: [] for k in order}
            for (i, j), a in rel.items():
                if a == ax:
                    f, s = _order(c, i, j, ax)
                    succ[f].append(s)
            for k in order:
                for s in succ[k]:
                    v = pos[k] + size[k, ax] + gap_fn(k, s, ax)
                    if v > pos[s]:
                        pos[s], pred[s] = v, k
            end = max(order, key=lambda k: pos[k] + size[k, ax])
            over = pos[end] + size[end, ax] + gap_fn(end, None, ax) - dom[ax + 2]
            if over > 1e-6 and (worst is None or over > worst[0]):
                worst = (over, ax, end, pred)
        if worst is None:
            return rel, flipped
        _, ax, k, pred = worst
        path = []
        while pred[k] is not None:
            path.append((min(k, pred[k]), max(k, pred[k])))
            k = pred[k]
        if not path:
            raise RuntimeError("single macro does not fit the domain")
        # flip the critical-path pair whose alternative-axis separation is largest;
        # a pair is flipped at most once so the repair cannot oscillate
        free = [e for e in path if e not in locked]
        if not free:
            raise RuntimeError("constraint graph cannot fit: all critical pairs already flipped")
        e = max(free, key=lambda e: alt[e][1 - ax])
        rel[e] = 1 - ax
        locked.add(e)
        flipped += 1
    raise RuntimeError("could not fit constraint graph into domain")


def solve_lp(ll0, size, dom, fixed, w_disp, gap_fn, align=(), pack=(), edge=(), rel=None, ref_ll=None, anchor=(), box=None,
             lines=(), locked=None, fit=True):
    """min sum w_disp|p-p0| + sum w|p_i-p_j| (align) + pack/edge linear terms, s.t. pair separation.

    ll0 is the displacement target; ref_ll (default ll0) defines the pair relations / ordering.
    gap_fn(i, j, ax) -> required spacing between i and j along ax; j=None -> boundary margin.
    align: (i, j, ax, w)   pack: (i, j, ax, w)   edge: (i, side, w) side in {0:L,1:R,2:B,3:T}
    anchor: (i, ax, target, w, offset) adds w*|p_i + offset - target| (closed-loop logic attraction)
    lines: (members, ax, w) adds one free line coordinate L and w*|p_i - L| for every member (shared alignment line)
    locked: pairs whose relation must not be flipped while fitting; fit=False uses `rel` as given
    """
    n = len(ll0)
    ref = ll0 if ref_ll is None else ref_ll
    c0 = ref + size / 2
    if rel is None:
        rel, alt = _pair_relations(ref, size)
        rel, flipped = _fit_axes(ref, size, dom, rel, alt, gap_fn, locked=locked)
    elif fit:
        _, alt = _pair_relations(ref, size)
        rel, flipped = _fit_axes(ref, size, dom, dict(rel), alt, gap_fn, locked=locked)
    else:
        flipped = 0
    align, anchor, lines = list(align), list(anchor), list(lines)
    m = len(align)
    na = len(anchor)
    nl = len(lines)
    nlm = sum(len(L[0]) for L in lines)
    base_l = 4 * n + m + na          # line coordinate variables
    base_lm = base_l + nl            # per-member |p_i - L| auxiliaries
    nv = 4 * n + m + na + nl + nlm
    X = lambda i, ax: i + ax * n
    rows, cols, vals, b = [], [], [], []
    r = 0

    def add(terms, rhs):
        nonlocal r
        for col, v in terms:
            rows.append(r); cols.append(col); vals.append(v)
        b.append(rhs); r += 1

    for i in range(n):
        for ax in (0, 1):
            add([(X(i, ax), 1), (2 * n + X(i, ax), -1)], ll0[i, ax])
            add([(X(i, ax), -1), (2 * n + X(i, ax), -1)], -ll0[i, ax])
    for (i, j), ax in rel.items():
        f, s = _order(c0, i, j, ax)
        add([(X(f, ax), 1), (X(s, ax), -1)], -size[f, ax] - gap_fn(f, s, ax))
    cost = np.zeros(nv)
    cost[2 * n:4 * n] = np.r_[w_disp, w_disp]
    for k, (i, j, ax, w) in enumerate(align):
        add([(X(i, ax), 1), (X(j, ax), -1), (4 * n + k, -1)], 0.0)
        add([(X(i, ax), -1), (X(j, ax), 1), (4 * n + k, -1)], 0.0)
        cost[4 * n + k] = w
    for k, (i, ax, target, w, off) in enumerate(anchor):
        col = 4 * n + m + k
        add([(X(i, ax), 1), (col, -1)], target - off)
        add([(X(i, ax), -1), (col, -1)], off - target)
        cost[col] = w
    col = base_lm
    for li, (members, ax, w) in enumerate(lines):
        for i in members:
            add([(X(i, ax), 1), (base_l + li, -1), (col, -1)], 0.0)
            add([(X(i, ax), -1), (base_l + li, 1), (col, -1)], 0.0)
            cost[col] = w
            col += 1
    for i, j, ax, w in pack:
        f, s = _order(c0, i, j, ax)
        cost[X(s, ax)] += w
        cost[X(f, ax)] -= w
    for i, side, w in edge:
        ax = 0 if side < 2 else 1
        cost[X(i, ax)] += w if side in (0, 2) else -w
    bounds = []
    for ax in (0, 1):
        for i in range(n):
            if fixed[i]:
                bounds.append((ll0[i, ax], ll0[i, ax]))
            else:
                lo = dom[ax] + gap_fn(i, None, ax)
                hi = max(lo, dom[ax + 2] - gap_fn(i, None, ax) - size[i, ax])
                if box is not None:  # trust region (closed loop), never tighter than the domain allows
                    lo, hi = max(lo, min(box[i, ax, 0], hi)), min(hi, max(box[i, ax, 1], lo))
                bounds.append((lo, hi))
    bounds += [(0, None)] * (2 * n + m + na)
    bounds += [(dom[ax], dom[ax + 2]) for _, ax, _ in lines]
    bounds += [(0, None)] * nlm
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    res = linprog(cost, A_ub=A, b_ub=np.array(b), bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError("LP failed: " + res.message)
    ll = np.stack([res.x[:n], res.x[n:2 * n]], 1)
    return ll, dict(flipped=flipped, lp_rows=r, lp_vars=nv, objective=float(res.fun), rel=rel)


# ----------------------------------------------------------------------------- helpers
def _disp_weights(size):
    s = np.sqrt(size.prod(1))
    return s / s.mean()


def _edge_terms(ll0, size, dom, idx, w_base, p):
    """Large items whose raw position is within tau of a side get a linear pull to that side."""
    W, H = dom[2] - dom[0], dom[3] - dom[1]
    tau = p["edge_tau"] * min(W, H)
    big_area = p["big_area_frac"] * W * H
    out = []
    for i in idx:
        if size[i].prod() < big_area:
            continue
        d = [ll0[i, 0] - dom[0], dom[2] - ll0[i, 0] - size[i, 0], ll0[i, 1] - dom[1], dom[3] - ll0[i, 1] - size[i, 1]]
        for side, dist in enumerate(d):
            if dist < tau:
                out.append((i, side, p["w_edge"] * w_base[i]))
    return out


def _facing(ll0, size, i, j, ax):
    o = 1 - ax
    return min(ll0[i, o] + size[i, o], ll0[j, o] + size[j, o]) - max(ll0[i, o], ll0[j, o]) > 0


# ----------------------------------------------------------------------------- variants
def project_b0(inst, p=DEFAULTS):
    dom, size, ll0 = domain(inst), inst["size"], inst["raw_ll"]
    g = p["gap"]
    gap_fn = lambda i, j, ax: g / 2 if j is None else g
    ll, info = solve_lp(ll0, size, dom, inst["fixed"], _disp_weights(size), gap_fn)
    info.pop("rel", None)
    return ll, info


def project_b(inst, p=DEFAULTS, anchors=None, ref_ll=None, box=None):
    """Topology from A's legal layout (or ref_ll), displacement to raw; facing neighbours either abut
    (gap_in, pulled together) or keep a routable channel; same-shape neighbours align.
    anchors: optional closed-loop terms (i, ax, target_um, w, offset) in this instance's frame."""
    dom, size, ll0 = domain(inst), inst["size"], inst["raw_ll"]
    names = inst["names"]
    llA = project_a(inst, p)[0] if ref_ll is None else ref_ll
    wd = _disp_weights(size)
    rel, alt = _pair_relations(llA, size)
    cA = llA + size / 2
    req, align, pack = {}, [], []
    split = 0.5 * (p["channel"] + p["gap_in"])
    n_abut = n_chan = 0
    for (i, j), ax in rel.items():
        f, s = _order(cA, i, j, ax)
        g = llA[s, ax] - llA[f, ax] - size[f, ax]
        if not _facing(llA, size, i, j, ax) or g > 2 * p["channel"]:
            continue
        w = 0.5 * (wd[i] + wd[j])
        if g < split:
            req[(i, j)] = p["gap_in"]
            pack.append((i, j, ax, p["w_pack"] * w))
            n_abut += 1
        else:
            req[(i, j)] = p["channel"]
            n_chan += 1
        if np.allclose(size[i], size[j], atol=0.5):
            same_h = hierarchy_key(names[i]) == hierarchy_key(names[j])
            align.append((i, j, 1 - ax, p["w_align"] * w * (2.0 if same_h else 1.0)))

    def gap_fn(i, j, ax, use_req=True):
        if j is None:
            return p["gap"] / 2
        return req.get((min(i, j), max(i, j)), p["gap"]) if use_req else p["gap"]

    edge = _edge_terms(ll0, size, dom, range(len(ll0)), wd, p)
    anchors = list(anchors or [])
    info = dict(init="A" if ref_ll is None else "ref", n_abut=n_abut, n_channel=n_chan, n_align=len(align),
                n_edge=len(edge), n_anchor=len(anchors))
    try:
        ll, lp = solve_lp(ll0, size, dom, inst["fixed"], wd, gap_fn, align, pack, edge, ref_ll=llA, anchor=anchors, box=box)
    except RuntimeError as e:  # channels made it infeasible -> retry with plain spacing
        info["channel_fallback"] = str(e)
        ll, lp = solve_lp(ll0, size, dom, inst["fixed"], wd, lambda i, j, ax: gap_fn(i, j, ax, False),
                          align, pack, edge, ref_ll=llA, anchor=anchors, box=box)
    lp.pop("rel", None)
    info.update(lp)
    return ll, info


def _array_layout(members, raw_c, w, h, gin):
    """Pick an r x c array matching the raw cluster aspect; assign macros to slots preserving order."""
    n = len(members)
    pts = raw_c[members]
    span = np.ptp(pts, 0) + [w, h]
    target = math.log(span[0] / span[1])
    best = None
    for r in range(1, n + 1):
        cc = math.ceil(n / r)
        if r * cc - n >= max(r, cc):
            continue
        Wa, Ha = cc * w + (cc - 1) * gin, r * h + (r - 1) * gin
        score = abs(math.log(Wa / Ha) - target) + 0.05 * (r * cc - n)
        if best is None or score < best[0]:
            best = (score, r, cc, Wa, Ha)
    _, r, cc, Wa, Ha = best
    slots = np.array([[l * (w + gin), k * (h + gin)] for k in range(r) for l in range(cc)])
    sc = (slots + [w / 2, h / 2]) / [Wa, Ha]
    lo, sp_ = pts.min(0), np.maximum(np.ptp(pts, 0), 1e-9)
    pc = (pts - lo) / sp_
    cost = ((pc[:, None, :] - sc[None, :, :]) ** 2).sum(-1)
    ri, ci = linear_sum_assignment(cost)
    offs = np.zeros((n, 2))
    offs[ri] = slots[ci]
    return offs, (Wa, Ha), (r, cc)


def project_c(inst, p=DEFAULTS):
    """Retry with smaller arrays if the block-level graph cannot fit; finally fall back to B."""
    q = dict(p)
    errors = []
    while q["max_cluster"] >= 2:
        try:
            ll, info = _project_c_once(inst, q)
            info.update(max_cluster_used=q["max_cluster"], retries=errors)
            return ll, info
        except RuntimeError as e:
            errors.append(f"max_cluster={q['max_cluster']}: {e}")
            q["max_cluster"] //= 2
    ll, info = project_b(inst, p)
    info.update(fallback="B", retries=errors)
    return ll, info


def _project_c_once(inst, p):
    dom, size, ll0 = domain(inst), inst["size"], inst["raw_ll"]
    cl, lab = clusters(inst, ll0, p)
    raw_c = ll0 + size / 2
    blocks, bsize, bll0, offs, shapes = [], [], [], {}, []
    for g in cl:
        w, h = size[g[0]]
        if len(g) == 1:
            o, dims, shp = np.zeros((1, 2)), (w, h), (1, 1)
        else:
            o, dims, shp = _array_layout(g, raw_c, w, h, p["gap_in"])
        for k, i in enumerate(g):
            offs[i] = o[k]
        blocks.append(g)
        bsize.append(dims)
        bll0.append(raw_c[g].mean(0) - np.array(dims) / 2)
        shapes.append(shp)
    bsize, bll0 = np.array(bsize, float), np.array(bll0, float)
    multi = np.array([len(g) > 1 for g in blocks])
    wd = _disp_weights(bsize) * np.sqrt([len(g) for g in blocks])

    def gap_fn(i, j, ax, channel=p["channel"]):
        if j is None:
            return p["gap"] / 2
        return channel if (multi[i] or multi[j]) and _facing(bll0, bsize, i, j, ax) else p["gap"]

    edge = _edge_terms(bll0, bsize, dom, range(len(blocks)), wd, p)
    fixed = np.array([bool(inst["fixed"][g].any()) for g in blocks])
    info = dict(n_blocks=len(blocks), arrays=[f"{len(g)}:{r}x{cc}" for g, (r, cc) in zip(blocks, shapes) if len(g) > 1][:16],
                n_edge=len(edge))
    try:
        bll, lp = solve_lp(bll0, bsize, dom, fixed, wd, gap_fn, edge=edge)
    except RuntimeError as e:
        info["channel_fallback"] = str(e)
        bll, lp = solve_lp(bll0, bsize, dom, fixed, wd, lambda i, j, ax: gap_fn(i, j, ax, p["gap"]), edge=edge)
    lp.pop("rel", None)
    info.update(lp)
    ll = np.zeros_like(ll0)
    for b, g in enumerate(blocks):
        for i in g:
            ll[i] = bll[b] + offs[i]
    return ll, info


def project_a(inst, p=DEFAULTS):
    """Adjusted V0: same greedy grid search, but non-squared distance, area-descending order,
    and an edge (not corner) term only for large macros the generator already put near a side."""
    dom, size, ll0 = domain(inst), inst["size"], inst["raw_ll"]
    n, g = len(ll0), p["gap"]
    G = p["a_grid"]
    gx = np.linspace(dom[0], dom[2], G)
    gy = np.linspace(dom[1], dom[3], G)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    grid = np.stack([X.ravel(), Y.ravel()], 1)  # candidate centres
    raw_c = ll0 + size / 2
    W, H = dom[2] - dom[0], dom[3] - dom[1]
    edge = {}
    for i, side, _ in _edge_terms(ll0, size, dom, range(n), np.ones(n), p):
        edge.setdefault(i, []).append(side)
    area = size.prod(1)
    order = sorted(range(n), key=lambda i: (-area[i], i))
    placed = []  # inflated rects
    out = ll0.copy()
    failed = 0
    for i in order:
        w, h = size[i]
        if inst["fixed"][i]:
            cpos = raw_c[i]
        else:
            ok = ((grid[:, 0] - w / 2 >= dom[0] + g / 2) & (grid[:, 0] + w / 2 <= dom[2] - g / 2) &
                  (grid[:, 1] - h / 2 >= dom[1] + g / 2) & (grid[:, 1] + h / 2 <= dom[3] - g / 2))
            if placed:
                P = np.array(placed)
                lo = grid - [w / 2, h / 2]
                hi = grid + [w / 2, h / 2]
                ov = ((lo[:, None, 0] < P[None, :, 2] + g) & (hi[:, None, 0] > P[None, :, 0] - g) &
                      (lo[:, None, 1] < P[None, :, 3] + g) & (hi[:, None, 1] > P[None, :, 1] - g)).any(1)
                ok &= ~ov
            if not ok.any():
                failed += 1
                cpos = raw_c[i]
            else:
                cand = grid[ok]
                dist = np.linalg.norm(cand - raw_c[i], axis=1)
                score = _mm(dist)
                if i in edge:
                    ed = np.min([[cand[:, 0] - w / 2 - dom[0], dom[2] - cand[:, 0] - w / 2,
                                  cand[:, 1] - h / 2 - dom[1], dom[3] - cand[:, 1] - h / 2][s] for s in edge[i]], 0)
                    score = score + p["a_reg"] * _mm(ed)
                cpos = cand[np.lexsort((dist, score))[0]]
        out[i] = cpos - [w / 2, h / 2]
        placed.append([out[i, 0], out[i, 1], out[i, 0] + w, out[i, 1] + h])
    return out, dict(failed=failed, edge_macros=len(edge))


def _mm(v):
    lo, hi = v.min(), v.max()
    return np.zeros_like(v) if hi - lo < 1e-12 else (v - lo) / (hi - lo)


def project_v0_numpy(inst):
    """Exact numpy replica of the FlowPlace V0 legalizer (normalized canvas), for torch-free checks."""
    size_n, raw = inst["size_norm"], inst["raw_norm"]
    ax_ = np.linspace(-1, 1, 128, dtype=np.float32)
    X, Y = np.meshgrid(ax_, ax_, indexing="ij")
    grid = np.stack([X, Y], -1).reshape(-1, 2).astype(np.float64)
    pad = 0.001
    x = raw.copy()
    placed = []
    for i in range(len(raw)):
        w, h = size_n[i]
        we, he = w + 2 * pad, h + 2 * pad
        d2 = ((grid - raw[i]) ** 2).sum(1) / 8.0
        cs = np.array([[-1 + w / 2, -1 + h / 2], [-1 + w / 2, 1 - h / 2], [1 - w / 2, -1 + h / 2], [1 - w / 2, 1 - h / 2]])
        rg = np.abs(grid[:, None, :] - cs[None]).sum(2).min(1) / 4.0
        ok = (grid[:, 0] >= -1 + we / 2) & (grid[:, 0] <= 1 - we / 2) & (grid[:, 1] >= -1 + he / 2) & (grid[:, 1] <= 1 - he / 2)
        if placed:
            P = np.array(placed)
            cb = np.stack([grid[:, 0] - we / 2, grid[:, 1] - he / 2, grid[:, 0] + we / 2, grid[:, 1] + he / 2], -1)
            ok &= ~((cb[:, None, 0] < P[None, :, 2]) & (cb[:, None, 2] > P[None, :, 0]) & (cb[:, None, 1] < P[None, :, 3]) & (cb[:, None, 3] > P[None, :, 1])).any(1)
        if ok.any():
            idx = np.nonzero(ok)[0]
            s = _mm(d2[idx]) + 0.1 * _mm(rg[idx])
            x[i] = grid[idx[np.lexsort((d2[idx], s))[0]]]
        q = x[i]
        placed.append([q[0] - we / 2, q[1] - he / 2, q[0] + we / 2, q[1] + he / 2])
    return (x + 1) * inst["canvas"] / 2 - inst["size"] / 2


def project_bcl(inst, p, feedback):
    """Closed-loop B (one step). Displacement is measured from the first-pass B layout, each macro may
    move at most `cl_trust` x min(core W,H) (trust region), and its pin edge (left edge, orientations
    R0/MX) is pulled toward the centroid of the cells/IOs on its signal nets, measured on ORFS placement
    of the first pass. Pull weight = w_attract + crit_gain * criticality, criticality = pin slack /
    worst macro-pin slack in the design (0 when non-negative). Pulls above the displacement weight
    move a macro to its trust boundary unless neighbours / alignment / edges hold it.

    feedback = dict(base_ll=(n,2) physical first-pass corners, macros=[dict(ax, ay, slack, npins) | None])
    """
    k = p.get("pin_keepout", 0.0)
    base = np.asarray(feedback["base_ll"], float)
    eff = dict(inst)
    eff["size"] = inst["size"] + [k, 0.0]
    eff["raw_ll"] = base - [k, 0.0]          # displacement now relative to the first pass
    dom = domain(inst)
    R = p["cl_trust"] * min(dom[2] - dom[0], dom[3] - dom[1])
    box = np.stack([eff["raw_ll"] - R, eff["raw_ll"] + R], -1)  # (n, 2, [lo, hi])
    wd = _disp_weights(eff["size"])
    slacks = np.array([np.nan if (f is None or f.get("slack") is None) else f["slack"] for f in feedback["macros"]], float)
    ref_s = np.nanmin(slacks) if np.isfinite(slacks).any() else np.nan
    anchors, crits = [], []
    for i, f in enumerate(feedback["macros"]):
        if f is None or not f.get("npins"):
            continue
        crit = 0.0
        if np.isfinite(ref_s) and ref_s < 0 and np.isfinite(slacks[i]) and slacks[i] < 0:
            crit = float(slacks[i] / ref_s)
        crits.append(crit)
        w = wd[i] * (p["w_attract"] + p["crit_gain"] * crit)
        anchors.append((i, 0, f["ax"], w, k))                      # effective ll + k = physical pin edge
        anchors.append((i, 1, f["ay"], w, inst["size"][i, 1] / 2))  # vertical: macro centre
    ll, info = project_b(eff, p, anchors=anchors, ref_ll=eff["raw_ll"], box=box)
    phys = ll + [k, 0.0]
    mv = np.linalg.norm(phys - base, axis=1)
    info.update(pin_keepout_um=k, cl_trust_um=R, cl_ref_slack=None if not np.isfinite(ref_s) else float(ref_s),
                n_critical=int(np.sum(np.array(crits) > 0)), cl_move_mean_um=float(mv.mean()), cl_move_max_um=float(mv.max()))
    return phys, info


def with_pin_keepout(fn):
    """All fakeram45 signal pins sit on the macro's left edge (orientation N). Legalize an
    effective footprint extended left by `pin_keepout` so pins always face a routable channel:
    horizontal neighbours keep the channel, vertical stacks may still abut, and macros on the
    left boundary keep a margin. Physical footprints are restored afterwards."""
    def run(inst, p=DEFAULTS):
        k = p.get("pin_keepout", 0.0)
        if k <= 0:
            return fn(inst, p)
        eff = dict(inst)
        eff["size"] = inst["size"] + [k, 0.0]
        eff["raw_ll"] = inst["raw_ll"] - [k, 0.0]
        ll, info = fn(eff, p)
        info["pin_keepout_um"] = k
        return ll + [k, 0.0], info
    run.__name__ = fn.__name__
    return run


DEFAULTS["pin_keepout"] = 10.0
DEFAULTS["w_attract"] = 0.6   # closed loop: base logic-attraction weight (relative to displacement from pass 1)
DEFAULTS["crit_gain"] = 2.0   # closed loop: extra weight for the most timing-critical macro
DEFAULTS["cl_trust"] = 0.05   # closed loop: max move per macro, fraction of min(core W,H)
VARIANTS = dict(A=with_pin_keepout(project_a), B0=with_pin_keepout(project_b0),
                B=with_pin_keepout(project_b), C=with_pin_keepout(project_c))
