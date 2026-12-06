"""D: structure-aware hard projection (local SRAM banks), a refinement of the raw one-step endpoint.

Pipeline (all in microns; run inside the pin-keepout frame like A/B/C):
  1. Groups from the RAW endpoint: atomic groups = same size + same parent hierarchy (one split SRAM), split
     spatially where the generator separated them; banks = atomic groups of the same size that are adjacent in
     the raw placement and hierarchy-near (digit-normalised parent) or strongly connected.
  2. Local lattice per bank from a legal near-raw reference (A): 1-D span-limited clustering of centres gives
     row / column membership. Each row / column gets ONE shared line variable (no global grid); members are
     pulled onto it with an L1 term, the line position itself is set by displacement-to-raw.
  3. Consistent intra-bank spacing: consecutive members of a row / column keep the bank's local target gap
     (abut if the local median gap is small, otherwise one full channel) and are pulled to it.
  4. Inter-bank channels: facing macros of different banks keep >= d_channel (relaxed only if infeasible).
  5. Free-space repair: small enclosed free pockets and macro-boundary notches are closed by pulling their
     bounding macro pairs together (or the macro to the side), then the LP is re-solved (<= d_close_rounds).
Topology: pair relations come from the reference; intra-bank lattice relations are locked while fitting.
"""
import re

import numpy as np
from scipy import ndimage

from lp_common import domain, hierarchy_key
from projections import (DEFAULTS, _array_layout, _disp_weights, _facing, _order, _pair_relations, project_a, solve_lp,
                         with_pin_keepout)

D_DEFAULTS = dict(DEFAULTS,
                  d_channel=24.0,        # usable corridor between banks (effective frame)
                  d_stack=False,         # atomic groups (one split SRAM) become tight vertical stacks (ablation)
                  d_mode="array",        # "array": soft local r x c array per bank; "flat": raw-clustered rows/cols
                  d_max_bank=16,         # split larger raw clusters by recursive spatial bisection
                  d_hier_depth=2,        # hierarchy-near = same first N path components
                  w_stack=2.0,           # intra-stack abutment pull
                  d_link_atomic=1.5,     # split an atomic group where raw members are > this x min(w,h) apart
                  d_link_bank=0.75,      # link same-size related macros into a bank if raw rect gap < this x min(w,h)
                  d_row_tol=0.6,         # max span of one row/column cluster, x macro height/width
                  w_line=1.5,            # shared-line alignment weight (> displacement weight => exact lines)
                  w_dpack=1.2,           # intra-bank spacing-consistency pull
                  w_close=1.5,           # pocket / notch closing pull
                  d_close_rounds=3,      # free-space repair rounds
                  d_pocket_max_frac=0.004,  # close enclosed pockets smaller than this fraction of the domain area
                  d_raster=2.0,          # free-space raster resolution (um)
                  d_use_conn=True, d_conn_q=0.9,  # strong-connectivity linking for banks (quantile of pair counts)
                  d_lines=True, d_close=True)


def parent_path(name):
    return re.sub(r"[/.][^/.]*$", "", name)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)

    def groups(self):
        out = {}
        for i in range(len(self.p)):
            out.setdefault(self.find(i), []).append(i)
        return sorted((sorted(g) for g in out.values()), key=lambda g: g[0])


def _rect_gap(ll, size, i, j):
    """Chebyshev rectangle gap: max of the two axis separations (negative when overlapping)."""
    gx = max(ll[i, 0], ll[j, 0]) - min(ll[i, 0] + size[i, 0], ll[j, 0] + size[j, 0])
    gy = max(ll[i, 1], ll[j, 1]) - min(ll[i, 1] + size[i, 1], ll[j, 1] + size[j, 1])
    return max(gx, gy)


def _conn_counts(inst):
    ei = inst.get("edge_index")
    n = len(inst["size"])
    C = np.zeros((n, n))
    if ei is None or len(np.asarray(ei).shape) != 2 or np.asarray(ei).shape[1] == 0:
        return C
    ei = np.asarray(ei)
    np.add.at(C, (ei[0], ei[1]), 1.0)
    return C + C.T


def d_groups(inst, ll, p=D_DEFAULTS):
    """Atomic groups and banks from a layout (normally the raw endpoint). Returns (atomic_label, bank_label)."""
    size, names = inst["size"], inst["names"]
    n = len(size)
    skey = [(round(size[i, 0] * 2) / 2, round(size[i, 1] * 2) / 2) for i in range(n)]
    par = [parent_path(nm) for nm in names]
    fam = [hierarchy_key(nm) for nm in names]
    fixed = inst["fixed"]
    uf = _UF(n)
    for i in range(n):
        for j in range(i + 1, n):
            if fixed[i] or fixed[j] or skey[i] != skey[j] or par[i] != par[j]:
                continue
            if _rect_gap(ll, size, i, j) < p["d_link_atomic"] * min(size[i]):
                uf.union(i, j)
    atomic = uf.groups()
    a_lab = np.empty(n, int)
    for k, g in enumerate(atomic):
        a_lab[g] = k
    C = _conn_counts(inst) if p.get("d_use_conn", True) else np.zeros((n, n))
    pos = C[C > 0]
    strong = np.quantile(pos, p.get("d_conn_q", 0.9)) if pos.size else np.inf
    depth = p.get("d_hier_depth", 2)
    near = ["/".join(re.split(r"[/.]", nm)[:depth]) for nm in names]
    ub = _UF(n)
    for i in range(n):
        for j in range(i + 1, n):
            if fixed[i] or fixed[j] or skey[i] != skey[j]:
                continue
            if not (near[i] == near[j] or fam[i] == fam[j] or C[i, j] >= strong or a_lab[i] == a_lab[j]):
                continue
            if _rect_gap(ll, size, i, j) < p["d_link_bank"] * min(size[i]):
                ub.union(i, j)
    banks = []
    c = ll + size / 2

    def split(g):
        if len(g) <= p.get("d_max_bank", 16):
            banks.append(g); return
        pts = c[g]
        ax = int(np.ptp(pts[:, 1]) > np.ptp(pts[:, 0]))
        order = [g[k] for k in np.argsort(pts[:, ax], kind="stable")]
        h = len(order) // 2
        split(sorted(order[:h])); split(sorted(order[h:]))

    for g in ub.groups():
        split(g)
    b_lab = np.empty(n, int)
    for k, g in enumerate(banks):
        b_lab[g] = k
    return a_lab, b_lab


def _span_clusters(vals, tol):
    """Greedy span-limited 1-D clustering of values (a cluster never spans more than tol)."""
    order = np.argsort(vals, kind="stable")
    lab = np.empty(len(vals), int)
    k, start = -1, None
    for idx in order:
        if start is None or vals[idx] - start > tol:
            k += 1
            start = vals[idx]
        lab[idx] = k
    return lab


def _bank_lattice(members, ref, size, p):
    """Row / column membership of bank members in the reference layout; resolves cell conflicts."""
    m = np.asarray(members)
    c = ref[m] + size[m] / 2
    w, h = size[m[0]]
    rows = _span_clusters(c[:, 1], p["d_row_tol"] * h)
    cols = _span_clusters(c[:, 0], p["d_row_tol"] * w)
    cells = {}
    for k, (r, q) in enumerate(zip(rows, cols)):
        cells.setdefault((r, q), []).append(k)
    row_of, col_of, conflicts = {}, {}, 0
    for (r, q), ks in cells.items():
        if len(ks) > 1:  # keep the member nearest the cell centre on both lines; others stay free
            conflicts += len(ks) - 1
            cc = c[ks].mean(0)
            ks = [min(ks, key=lambda k: np.abs(c[k] - cc).sum())]
        for k in ks:
            row_of[int(m[k])] = int(r)
            col_of[int(m[k])] = int(q)
    return row_of, col_of, conflicts


def _free_raster(ll, size, dom, res):
    nx = max(8, int(np.ceil((dom[2] - dom[0]) / res)))
    ny = max(8, int(np.ceil((dom[3] - dom[1]) / res)))
    gx, gy = (dom[2] - dom[0]) / nx, (dom[3] - dom[1]) / ny
    lab = np.zeros((nx, ny), np.int32)  # 0 free, i+1 macro i
    for i, ((x0, y0), (w, h)) in enumerate(zip(ll, size)):
        i0, i1 = int(np.floor((x0 - dom[0]) / gx + 1e-9)), int(np.ceil((x0 + w - dom[0]) / gx - 1e-9))
        j0, j1 = int(np.floor((y0 - dom[1]) / gy + 1e-9)), int(np.ceil((y0 + h - dom[1]) / gy - 1e-9))
        lab[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)] = i + 1
    return lab, gx, gy


def _closable(ll_phys, size_phys, dom, rel, p):
    """Small enclosed free pockets -> bounding macro pairs (axis-consistent with rel) and macro-boundary notches."""
    lab, gx, gy = _free_raster(ll_phys, size_phys, dom, p["d_raster"])
    free = lab == 0
    comp, k = ndimage.label(free)
    if k <= 1:
        return [], [], dict(pockets=max(k - 1, 0))
    areas = np.bincount(comp.ravel())[1:] * gx * gy
    main = int(np.argmax(areas)) + 1
    limit = p["d_pocket_max_frac"] * (dom[2] - dom[0]) * (dom[3] - dom[1])
    pairs, notches = {}, {}
    small = [c + 1 for c in range(k) if c + 1 != main and areas[c] < limit]
    nx, ny = lab.shape
    for cid in small:
        xs, ys = np.nonzero(comp == cid)
        for axis in (0, 1):
            lines = {}
            for x, y in zip(xs, ys):
                lines.setdefault(y if axis == 0 else x, []).append(x if axis == 0 else y)
            for line, vals in lines.items():
                vals = np.sort(vals)
                splits = np.nonzero(np.diff(vals) > 1)[0]
                for run in np.split(vals, splits + 1):
                    a, b = run[0] - 1, run[-1] + 1
                    get = (lambda t: lab[t, line]) if axis == 0 else (lambda t: lab[line, t])
                    lim = nx if axis == 0 else ny
                    la = get(a) - 1 if a >= 0 else -2   # -2 = domain boundary
                    lb = get(b) - 1 if b < lim else -2
                    if la >= 0 and lb >= 0 and la != lb:
                        key = (min(la, lb), max(la, lb), axis)
                        pairs[key] = pairs.get(key, 0) + 1
                    elif (la == -2) != (lb == -2) and max(la, lb) >= 0:
                        side = (0 if la == -2 else 1) if axis == 0 else (2 if la == -2 else 3)
                        key = (max(la, lb), side)
                        notches[key] = notches.get(key, 0) + 1
    good = [(i, j, ax) for (i, j, ax) in pairs if rel.get((i, j)) == ax]
    return good, list(notches), dict(pockets=len(small), pocket_area=float(sum(areas[c - 1] for c in small)))


def _stacked_bank(bank_atoms, ref, size, cR, p, wd, add_pair, lines):
    """Bank = atomic groups as vertical stacks, stacks arranged in local rows / columns taken from the reference.
    Returns (n_stack_rows, n_stack_cols, t_h, t_v)."""
    gin, chan = p["gap_in"], p["d_channel"]
    split = 0.5 * (chan + gin)
    stacks = [sorted(g, key=lambda i: cR[i, 1]) for g in bank_atoms]
    # intra-stack: tight vertical chain
    for st in stacks:
        for a in range(len(st)):
            for b in range(a + 1, len(st)):
                i, j = st[a], st[b]
                if b == a + 1:
                    add_pair(i, j, 1, gin, p["w_stack"] * 0.5 * (wd[i] + wd[j]))
                else:
                    add_pair(i, j, 1)
    w = size[stacks[0][0], 0]
    H = np.array([sum(size[i, 1] for i in st) + gin * (len(st) - 1) for st in stacks])
    sx = np.array([ref[st, 0].mean() for st in stacks])              # stack x (left)
    sy = np.array([ref[st[0], 1] for st in stacks])                 # stack bottom
    srow = _span_clusters(sy, p["d_row_tol"] * float(np.median(H)))
    scol = _span_clusters(sx, p["d_row_tol"] * w)
    rows, cols = {}, {}
    for s_, (r, c) in enumerate(zip(srow, scol)):
        rows.setdefault(int(r), []).append(s_)
        cols.setdefault(int(c), []).append(s_)
    # local target gaps from the reference
    hg, vg = [], []
    for ss in rows.values():
        ss = sorted(ss, key=lambda s_: sx[s_])
        hg += [sx[t] - sx[s_] - w for s_, t in zip(ss, ss[1:])]
    for ss in cols.values():
        ss = sorted(ss, key=lambda s_: sy[s_])
        vg += [sy[t] - sy[s_] - H[s_] for s_, t in zip(ss, ss[1:])]
    t_h = gin if (not hg or np.median(hg) < split) else chan
    t_v = gin if (not vg or np.median(vg) < split) else chan
    for ss in rows.values():           # stacks side by side, bottoms aligned, consistent pin-channel spacing
        ss = sorted(ss, key=lambda s_: sx[s_])
        for a, s_ in enumerate(ss):
            for t in ss[a + 1:]:
                consecutive = t == ss[a + 1] if a + 1 < len(ss) else False
                for k1, i in enumerate(stacks[s_]):
                    for k2, j in enumerate(stacks[t]):
                        if consecutive and k1 == k2:
                            add_pair(i, j, 0, t_h, p["w_dpack"] * 0.5 * (wd[i] + wd[j]))
                        else:
                            add_pair(i, j, 0)
        if len(ss) >= 2 and p.get("d_lines", True):
            bottoms = [stacks[s_][0] for s_ in ss]
            lines.append((bottoms, 1, p["w_line"] * float(np.mean(wd[bottoms]))))
    for ss in cols.values():           # stacks above each other share one x line
        ss = sorted(ss, key=lambda s_: sy[s_])
        for a, s_ in enumerate(ss):
            for t in ss[a + 1:]:
                consecutive = t == ss[a + 1]
                for i in stacks[s_]:
                    for j in stacks[t]:
                        if consecutive and i == stacks[s_][-1] and j == stacks[t][0]:
                            add_pair(i, j, 1, t_v, p["w_dpack"] * 0.5 * (wd[i] + wd[j]))
                        else:
                            add_pair(i, j, 1)
        mem = [i for s_ in ss for i in stacks[s_]]
        if len(mem) >= 2 and p.get("d_lines", True):
            lines.append((mem, 0, p["w_line"] * float(np.mean(wd[mem]))))
    return len(rows), len(cols), t_h, t_v


def _soft_array(mem, ref, size, raw_c, p):
    """r x c array for a bank (aspect from the raw spread, Hungarian slot assignment preserving order).
    Returns ({i: (row, col)}, {i: lower-left in a structured reference centred on the bank's reference centroid})."""
    w, h = size[mem[0]]
    gin = p["gap_in"]
    offs, (Wa, Ha), (r, c) = _array_layout(list(mem), raw_c, w, h, gin)
    cen = (ref[mem] + size[mem] / 2).mean(0)
    cell, off = {}, {}
    for k, i in enumerate(mem):
        cell[i] = (int(round(offs[k, 1] / (h + gin))), int(round(offs[k, 0] / (w + gin))))
        off[i] = offs[k]
    return dict(cell=cell, off=off, dims=np.array([Wa, Ha]), cen=cen, shape=(r, c))


def project_d(inst, p=D_DEFAULTS):
    """Robust wrapper: on an infeasible constraint graph retry with smaller banks, finally fall back to B."""
    q = dict(p)
    errors = []
    while q.get("d_max_bank", 16) >= 2:
        try:
            ll, info = _project_d_core(inst, q)
            if errors:
                info.update(max_bank_used=q["d_max_bank"], retries=errors)
            return ll, info
        except RuntimeError as e:
            errors.append(f"d_max_bank={q.get('d_max_bank')}: {e}")
            q["d_max_bank"] = q.get("d_max_bank", 16) // 2
    from projections import project_b
    ll, binfo = project_b(inst, p)
    binfo.pop("rel", None)
    return ll, dict(fallback="B", retries=errors, b_info=binfo)


def _project_d_core(inst, p=D_DEFAULTS):
    dom, size, ll0 = domain(inst), inst["size"], inst["raw_ll"]
    n = len(ll0)
    k = p.get("pin_keepout", 0.0)
    names = inst["names"]
    wd = _disp_weights(size)
    raw_phys = ll0 + [k, 0.0]
    phys_size = size - [k, 0.0]
    # 1. groups from the raw endpoint (physical footprints)
    a_lab, b_lab = d_groups(dict(inst, size=phys_size), raw_phys, p)
    banks = {}
    for i in range(n):
        banks.setdefault(int(b_lab[i]), []).append(i)
    # 2. legal near-raw reference and its relations
    ref, _ = project_a(inst, p)
    rel, alt = _pair_relations(ref, size)
    cR = ref + size / 2
    row_of, col_of, n_conf, lines, locked = {}, {}, 0, [], set()
    req, pack = {}, []
    gin, chan = p["gap_in"], p["d_channel"]
    split = 0.5 * (chan + gin)
    bank_info = []
    def add_pair(i, j, ax, gap_req=None, pack_w=0.0, lock=True):
        e = (min(i, j), max(i, j))
        rel[e] = ax
        if lock:
            locked.add(e)
        if gap_req is not None:
            req[e] = gap_req
        if pack_w > 0:
            pack.append((e[0], e[1], ax, pack_w))

    arrays = {}
    raw_c = ll0 + size / 2
    atoms_of_bank = {}
    for i in range(n):
        atoms_of_bank.setdefault(int(b_lab[i]), {}).setdefault(int(a_lab[i]), []).append(i)
    for b, mem in banks.items():
        if len(mem) < 2:
            continue
        if p.get("d_mode", "array") == "array" and not p.get("d_stack", False):
            arrays[b] = _soft_array(mem, ref, size, raw_c, p)
            continue
        if p.get("d_stack", True):
            nr, nc, t_h, t_v = _stacked_bank(list(atoms_of_bank[b].values()), ref, size, cR, p, wd, add_pair, lines)
            bank_info.append(dict(n=len(mem), stacks=len(atoms_of_bank[b]), stack_rows=nr, stack_cols=nc, t_h=t_h, t_v=t_v))
            continue
        r_of, c_of, conf = _bank_lattice(mem, ref, size, p)
        n_conf += conf
        for i, r in r_of.items():
            row_of[i] = (b, r)
        for i, c in c_of.items():
            col_of[i] = (b, c)
        by_row, by_col = {}, {}
        for i in mem:
            if i in r_of:
                by_row.setdefault(r_of[i], []).append(i)
                by_col.setdefault(c_of[i], []).append(i)
        targets = {}
        for ax, groups, idx in ((0, by_row, c_of), (1, by_col, r_of)):
            seqs = [sorted(g, key=lambda i: cR[i, ax]) for g in groups.values()]
            gaps = [ref[j, ax] - ref[i, ax] - size[i, ax] for g in seqs for i, j in zip(g, g[1:]) if idx[j] == idx[i] + 1]
            # compact inside a bank; keep a full corridor only if the bank was clearly loose in the reference
            t = chan if (gaps and np.median(gaps) >= 2 * chan) else gin
            targets[ax] = t
            for g in seqs:
                for a_ in range(len(g)):
                    for b_ in range(a_ + 1, len(g)):
                        i, j = g[a_], g[b_]
                        if b_ == a_ + 1 and idx[j] == idx[i] + 1:
                            add_pair(i, j, ax, t, p["w_dpack"] * 0.5 * (wd[i] + wd[j]))
                        else:
                            add_pair(i, j, ax)
            if p.get("d_lines", True):
                for g in groups.values():
                    if len(g) >= 2:  # rows align y (ax 1), columns align x (ax 0)
                        lines.append((sorted(g), 1 - ax, p["w_line"] * float(np.mean(wd[g]))))
        bank_info.append(dict(n=len(mem), rows=len(by_row), cols=len(by_col), t_h=targets[0], t_v=targets[1]))
    if arrays:
        # structured reference: rigid bank arrays + single macros legalised at block level (channels between banks),
        # targets = bank centroid / macro position in the A reference
        in_arr = {i for A_ in arrays.values() for i in A_["cell"]}
        blocks = [("bank", b) for b in arrays] + [("one", i) for i in range(n) if i not in in_arr]
        bsize = np.array([arrays[x]["dims"] if t == "bank" else size[x] for t, x in blocks], float)
        bll0 = np.array([arrays[x]["cen"] - arrays[x]["dims"] / 2 if t == "bank" else ref[x] for t, x in blocks], float)
        multi = np.array([t == "bank" for t, _ in blocks])
        bw = _disp_weights(bsize) * np.sqrt([len(arrays[x]["cell"]) if t == "bank" else 1 for t, x in blocks])
        bfix = np.array([False if t == "bank" else bool(inst["fixed"][x]) for t, x in blocks])

        def bgap(i, j, ax, channel=chan):
            if j is None:
                return p["gap"] / 2
            return channel if (multi[i] and multi[j]) and _facing(bll0, bsize, i, j, ax) else p["gap"]
        try:
            bll, _bi = solve_lp(bll0, bsize, dom, bfix, bw, bgap)
        except RuntimeError as e:
            info_pre = str(e)
            bll, _bi = solve_lp(bll0, bsize, dom, bfix, bw, lambda i, j, ax: bgap(i, j, ax, p["gap"]))
        ref = ref.copy()
        for k_, (t, x) in enumerate(blocks):
            if t == "bank":
                for i, o in arrays[x]["off"].items():
                    ref[i] = bll[k_] + o
            else:
                ref[x] = bll[k_]
        rel_s, _ = _pair_relations(ref, size)
        for e, ax in rel_s.items():
            if e not in locked:
                rel[e] = ax
        cR = ref + size / 2
        for b, A_ in arrays.items():
            cell, shape = A_["cell"], A_["shape"]
            mem = sorted(cell)
            rows, cols = {}, {}
            for i in mem:
                rows.setdefault(cell[i][0], []).append(i)
                cols.setdefault(cell[i][1], []).append(i)
            for a_ in range(len(mem)):
                for b_ in range(a_ + 1, len(mem)):
                    i, j = mem[a_], mem[b_]
                    (ri, ci), (rj, cj) = cell[i], cell[j]
                    if ri == rj:
                        ax = 0
                    elif ci == cj:
                        ax = 1
                    else:
                        ax = 0 if abs(ci - cj) * size[i, 0] >= abs(ri - rj) * size[i, 1] else 1
                    adjacent = (ri == rj and abs(ci - cj) == 1) or (ci == cj and abs(ri - rj) == 1)
                    if adjacent:
                        add_pair(i, j, ax, gin, p["w_dpack"] * 0.5 * (wd[i] + wd[j]))
                    else:
                        add_pair(i, j, ax)
            if p.get("d_lines", True):
                for g in rows.values():
                    if len(g) >= 2:
                        lines.append((sorted(g), 1, p["w_line"] * float(np.mean(wd[g]))))
                for g in cols.values():
                    if len(g) >= 2:
                        lines.append((sorted(g), 0, p["w_line"] * float(np.mean(wd[g]))))
            bank_info.append(dict(n=len(mem), shape=f"{shape[0]}x{shape[1]}"))
    # 4. inter-bank channels / singleton abut-or-channel
    for (i, j), ax in rel.items():
        if (i, j) in req:
            continue
        f, s = _order(cR, i, j, ax)
        g = ref[s, ax] - ref[f, ax] - size[f, ax]
        if not _facing(ref, size, i, j, ax) or g > 3 * chan:
            continue
        if b_lab[i] != b_lab[j] and len(banks[int(b_lab[i])]) > 1 and len(banks[int(b_lab[j])]) > 1:
            req[(i, j)] = chan
        elif g < split:
            req[(i, j)] = gin
            pack.append((i, j, ax, p["w_pack"] * 0.5 * (wd[i] + wd[j])))
        else:
            req[(i, j)] = chan

    def make_gap(relax=False):
        def gap_fn(i, j, ax):
            if j is None:
                return p["gap"] / 2
            v = req.get((min(i, j), max(i, j)), p["gap"])
            return min(v, p["gap"]) if relax and v >= chan else v
        return gap_fn

    info = dict(n_banks=sum(1 for m in banks.values() if len(m) > 1), bank_sizes=sorted((len(m) for m in banks.values()), reverse=True)[:10],
                n_lines=len(lines), lattice_conflicts=n_conf, n_req_channel=sum(v >= chan for v in req.values()))
    gap_fn = make_gap()
    lp = None
    # fallback chain: full -> relaxed inter-bank channels -> lattice relations unlocked -> plain B
    for stage, relax, lock in (("full", False, locked), ("relax_channels", True, locked), ("unlock_lattice", True, None)):
        gap_fn = make_gap(relax=relax)
        try:
            ll, lp = solve_lp(ll0, size, dom, inst["fixed"], wd, gap_fn, pack=pack, rel=rel, ref_ll=ref, lines=lines,
                              locked=lock, fit=True)
            if stage != "full":
                info["fallback_stage"] = stage
            break
        except RuntimeError as e:
            info.setdefault("fallback_errors", []).append(f"{stage}: {e}")
    if lp is None:
        from projections import project_b
        ll, binfo = project_b(inst, p)
        info.update(fallback="B", b_info={k: v for k, v in binfo.items() if k != "rel"})
        return ll, info
    rel_used = lp.pop("rel")
    # 5. free-space repair: close small enclosed pockets / boundary notches, re-solve with the same relations
    edges = []
    closed = []
    if p.get("d_close", True):
        for rnd in range(p["d_close_rounds"]):
            pairs, notches, st = _closable(ll + [k, 0.0], phys_size, dom, rel_used, p)
            pairs = [(i, j, ax) for i, j, ax in pairs if req.get((i, j), p["gap"]) > gin or (i, j, ax) not in closed]
            new_pairs = [t for t in pairs if t not in closed]
            new_notch = [t for t in notches if t not in edges]
            if not new_pairs and not new_notch:
                break
            for i, j, ax in new_pairs:
                req[(i, j)] = min(req.get((i, j), p["gap"]), gin)
                pack.append((i, j, ax, p["w_close"] * 0.5 * (wd[i] + wd[j])))
                closed.append((i, j, ax))
            for i, side in new_notch:
                edges.append((i, side))
            edge_terms = [(i, side, p["w_close"] * wd[i]) for i, side in edges]
            try:
                ll, lp2 = solve_lp(ll0, size, dom, inst["fixed"], wd, gap_fn, pack=pack, edge=edge_terms, rel=rel_used,
                                   ref_ll=ref, lines=lines, fit=False)
                lp2.pop("rel")
            except RuntimeError as e:
                info.setdefault("close_errors", []).append(str(e))
                break
            info[f"close_round{rnd}"] = dict(st, pairs=len(new_pairs), notches=len(new_notch))
    info.update(lp, banks=bank_info[:12])
    return ll, info


VARIANTS_D = dict(D=with_pin_keepout(project_d))
