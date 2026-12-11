"""D+: structure-aware banks (method D) placed toward the periphery so the core stays free for standard cells.

Phase 0 (routed 15k/16.5k layouts): all LP projections shorten macro-pin nets vs V0 (about -1% of HPWL) but lengthen
standard-cell nets; D most (+2.4%), because its bank arrays sit in the centre or form walls across the die. Macro
area kept out of the centre goes with better timing and shorter std-cell nets; macros touching the boundary with
lower power; macros in front of IO pins with longer WL. Changes w.r.t. D (projections_d._project_d_core):

  1. Outward targets (dp_kappa): each bank / single-macro block gets its nearest die edge in the reference (a second,
     perpendicular edge only when dp_corner and already close to it). Its block-level target moves toward that edge
     by size_weight * min(distance, dp_kappa * min(W, H)). Blocks that reach the edge snap to it (no boundary slivers).
  2. Edge bands (dp_band): a bank that reaches an edge is re-laid out as a band along it (fewest layers keeping the
     band length <= dp_band_frac of the edge; raw order kept by the slot assignment) instead of a block that
     reaches into the core.
  3. IO clearance (dp_io_gap): blocks facing an IO-pin boundary segment stop dp_io_gap short of it and do not snap.
  4. Inter-bank channel 12 um (D_ch12 beat 24 um on 15k).
Macro-level displacement targets follow the structured block solution (bank members) or raw + intended outward shift
(single macros), so the outward move is not undone by the displacement term. Everything else is D unchanged.
"""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from lp_common import domain
from projections import BoundAnchor, _disp_weights, _facing, _order, _pair_relations, project_a, solve_lp, with_pin_keepout
from projections_d import D_DEFAULTS, _closable, _soft_array, d_groups

# IO pin regions = complement of the place_pins -exclude ranges in the ORFS configs (microns along each die edge)
IO_BANDS = {"ariane133": [("L", 500, 1000)], "ariane136": [("L", 500, 1000)],
            "swerv_wrapper": [("B", 200, 1000)], "bp": [("B", 100, 1200)],
            "bp_be": [("L", 0, 500), ("L", 800, None), ("R", 0, 500), ("R", 800, None), ("B", 0, None)],
            "bp_fe": [("L", 0, 400), ("L", 700, None), ("R", 0, 400), ("R", 700, None), ("B", 0, None)]}

DP_DEFAULTS = dict(D_DEFAULTS,
                   d_channel=12.0,
                   dp_kappa=0.10,       # max outward move per block, fraction of min(W, H)
                   dp_big_frac=0.5,     # size weight = min(1, member macro area / (dp_big_frac * largest macro area))
                   dp_corner=False,     # also move toward the perpendicular edge when within dp_corner_tau of it
                   dp_corner_tau=0.15,
                   dp_band=True,        # banks that reach an edge become bands along it
                   dp_band_frac=0.9,    # max band length as a fraction of the edge length (fewest layers that fit)
                   dp_io_gap=30.0,      # clearance kept in front of IO-pin boundary segments (um)
                   dp_snap_tol=0.02,    # reaching within this fraction of min(W, H) of an edge counts as reaching it
                   w_snap=1.5,          # edge pull for snapped blocks (x displacement weight)
                   dp_bank_area=0.0,    # >0: split banks whose macro area exceeds this fraction of the die (bisection)
                   dp_io_penalty=0.0)   # >0: IO-facing edges count as this fraction of min(W, H) farther when choosing the edge


def _io_segments(design, dom):
    x0, y0, x1, y1 = dom
    out = []
    for e, a, b in IO_BANDS.get(design, []):
        side = "LRBT".index(e)
        lo_c, hi_c = (y0, y1) if side < 2 else (x0, x1)
        a, b = max(a, lo_c), min(hi_c if b is None else b, hi_c)
        if b > a:
            out.append((side, a, b))
    return out


def _side_dist(ll, sz, dom):
    x0, y0, x1, y1 = dom
    return np.array([ll[0] - x0, x1 - ll[0] - sz[0], ll[1] - y0, y1 - ll[1] - sz[1]])


def _project_block_target(target, size, dom, reached):
    """Project the proposed lower-left corner onto the selected face of its box."""
    limits = np.stack((dom[:2], np.maximum(dom[:2], dom[2:] - size)))
    lo, hi = limits.copy()
    for side in reached:
        axis, endpoint = divmod(side, 2)
        lo[axis] = hi[axis] = limits[endpoint, axis]
    return np.clip(target, lo, hi)


def _faces_io(side, ll, sz, io):
    a, b = (ll[1], ll[1] + sz[1]) if side < 2 else (ll[0], ll[0] + sz[0])
    return any(s == side and min(b, hi) > max(a, lo) for s, lo, hi in io)


def _band(mem, raw_c, w, h, gin, side, edge_len, frac):
    """Band of identical macros along `side` (0:L 1:R 2:B 3:T): fewest layers keeping its length <= frac*edge_len.
    Slots of the layer touching the edge are filled first; members keep their raw order (Hungarian assignment)."""
    n = len(mem)
    along = h if side < 2 else w
    layers = n
    for k in range(1, n + 1):
        cnt = math.ceil(n / k)
        if cnt * along + (cnt - 1) * gin <= frac * edge_len:
            layers = k
            break
    cnt = math.ceil(n / layers)
    r, c = (cnt, layers) if side < 2 else (layers, cnt)
    Wa, Ha = c * w + (c - 1) * gin, r * h + (r - 1) * gin
    slots, rank = [], []
    for k in range(r):
        for l in range(c):
            slots.append([l * (w + gin), k * (h + gin)])
            layer = {0: l, 1: c - 1 - l, 2: k, 3: r - 1 - k}[side]   # 0 = touching the edge
            pos = k if side < 2 else l
            rank.append((layer, abs(pos - (cnt - 1) / 2)))         # partial inner layer is centred along the edge
    order = sorted(range(len(slots)), key=lambda q: rank[q])[:n]
    slots = np.array(slots, float)[order]
    sc = (slots + [w / 2, h / 2]) / [Wa, Ha]
    pts = raw_c[mem]
    pc = (pts - pts.min(0)) / np.maximum(np.ptp(pts, 0), 1e-9)
    ri, ci = linear_sum_assignment(((pc[:, None, :] - sc[None, :, :]) ** 2).sum(-1))
    off = {mem[a]: slots[b] for a, b in zip(ri, ci)}
    cell = {i: (int(round(o[1] / (h + gin))), int(round(o[0] / (w + gin)))) for i, o in off.items()}
    outer = [i for i, o in off.items() if {0: o[0] < 1e-6, 1: o[0] > Wa - w - 1e-6,
                                            2: o[1] < 1e-6, 3: o[1] > Ha - h - 1e-6}[side]]
    return dict(cell=cell, off=off, dims=np.array([Wa, Ha]), shape=(r, c), outer=outer)


def _reference_targets(target, anchors, fixed):
    """Fold the unit target and fixed anchors into one lower weighted median."""
    reference = target.copy()
    samples = {}
    for i, axis, value, weight, offset in anchors:
        if not fixed[i] and weight > 0.0:
            samples.setdefault((i, axis), [(target[i, axis], 1.0)]).append((value - offset, weight))
    for (i, axis), points in samples.items():
        points.sort()
        halfway = math.fsum(weight for _, weight in points) / 2.0
        cumulative = 0.0
        for value, weight in points:
            cumulative += weight
            if cumulative >= halfway:
                reference[i, axis] = value
                break
    return reference


def project_dp(inst, p=DP_DEFAULTS, *, guided=False, reference_l1=False, band=_band, bank_array=_soft_array):
    """Robust wrapper (as D): smaller banks on an infeasible constraint graph, finally B."""
    q = dict(p)
    errors = []
    while q.get("d_max_bank", 16) >= 2:
        try:
            ll, info = _project_dp_core(inst, q, guided=guided, reference_l1=reference_l1, band=band, bank_array=bank_array)
            if errors:
                info.update(max_bank_used=q["d_max_bank"], retries=errors)
            return ll, info
        except RuntimeError as e:
            errors.append(f"d_max_bank={q.get('d_max_bank')}: {e}")
            q["d_max_bank"] = q.get("d_max_bank", 16) // 2
    if guided:
        raise RuntimeError("guided bank projection did not fit: " + "; ".join(errors))
    from projections import project_b
    ll, binfo = project_b(inst, p)
    binfo.pop("rel", None)
    return ll, dict(fallback="B", retries=errors, b_info=binfo)


def _project_dp_core(inst, p=DP_DEFAULTS, *, guided=False, reference_l1=False, band=_band, bank_array=_soft_array):
    dom, size, ll0 = domain(inst), inst["size"], inst["raw_ll"]
    n = len(ll0)
    k = p.get("pin_keepout", 0.0)
    wd = _disp_weights(size)
    phys_size = size - [k, 0.0]
    a_lab, b_lab = d_groups(dict(inst, size=phys_size), ll0 + [k, 0.0], p)
    banks = {}
    for i in range(n):
        banks.setdefault(int(b_lab[i]), []).append(i)
    if p.get("dp_bank_area", 0.0) > 0:   # area cap: big macros stay separate blocks that can reach different edges
        cap = p["dp_bank_area"] * (dom[2] - dom[0]) * (dom[3] - dom[1])
        rc = ll0 + size / 2
        parts = []

        def split_area(g):
            if len(g) < 2 or float(phys_size[g].prod(1).sum()) <= cap:
                parts.append(g); return
            pts = rc[g]
            ax = int(np.ptp(pts[:, 1]) > np.ptp(pts[:, 0]))
            o = [g[q] for q in np.argsort(pts[:, ax], kind="stable")]
            split_area(sorted(o[:len(o) // 2])); split_area(sorted(o[len(o) // 2:]))
        for g in banks.values():
            split_area(sorted(g))
        banks = {q: g for q, g in enumerate(parts)}
        for q, g in banks.items():
            b_lab[g] = q
    ref, _ = project_a(inst, p)
    rel, _ = _pair_relations(ref, size)
    locked, req, pack, lines = set(), {}, [], []
    gin, chan = p["gap_in"], p["d_channel"]
    split = 0.5 * (chan + gin)
    W, H = dom[2] - dom[0], dom[3] - dom[1]
    Lmin = min(W, H)
    io = _io_segments(inst["design"], dom)
    amax = float((size - [k, 0.0]).prod(1).max())

    def add_pair(i, j, ax, gap_req=None, pack_w=0.0):
        e = (min(i, j), max(i, j))
        rel[e] = ax
        locked.add(e)
        if gap_req is not None:
            req[e] = gap_req
        if pack_w > 0:
            pack.append((e[0], e[1], ax, pack_w))

    raw_c = ll0 + size / 2
    arrays = {b: bank_array(mem, ref, size, raw_c, p) for b, mem in banks.items() if len(mem) >= 2}
    in_arr = {i for A_ in arrays.values() for i in A_["cell"]}
    blocks = [("bank", b) for b in arrays] + [("one", i) for i in range(n) if i not in in_arr]
    bsize = np.array([arrays[x]["dims"] if t == "bank" else size[x] for t, x in blocks], float)
    bll0 = np.array([arrays[x]["cen"] - arrays[x]["dims"] / 2 if t == "bank" else ref[x] for t, x in blocks], float)
    multi = np.array([t == "bank" for t, _ in blocks])
    bw = _disp_weights(bsize) * np.sqrt([len(arrays[x]["cell"]) if t == "bank" else 1 for t, x in blocks])
    bfix = np.array([False if t == "bank" else bool(inst["fixed"][x]) for t, x in blocks])
    # 1-3. outward targets, snapping, edge bands, IO clearance
    tgt = bll0.copy()
    snap, n_band, moves = [], 0, []
    for kb, (t, x) in enumerate(blocks):
        if bfix[kb]:
            continue
        unit = size[x] if t == "one" else size[banks[x][0]]
        sw = min(1.0, float((unit - [k, 0.0]).prod()) / (p["dp_big_frac"] * amax))
        d = _side_dist(bll0[kb], bsize[kb], dom)
        eff = d + np.array([p.get("dp_io_penalty", 0.0) * Lmin if _faces_io(s_, bll0[kb], bsize[kb], io) else 0.0 for s_ in range(4)])
        sides = [int(np.argmin(eff))]
        if p.get("dp_corner", False):
            perp = [2, 3] if sides[0] < 2 else [0, 1]
            s2 = perp[int(np.argmin(d[perp]))]
            if d[s2] < p["dp_corner_tau"] * Lmin:
                sides.append(s2)
        reached = []
        for s in sides:
            facing_io = _faces_io(s, bll0[kb], bsize[kb], io)
            reach = max(0.0, d[s] - (p["dp_io_gap"] if facing_io else 0.0))
            mv = sw * min(reach, p["dp_kappa"] * Lmin)
            ax, sign = (0 if s < 2 else 1), (-1.0 if s in (0, 2) else 1.0)
            tgt[kb, ax] += sign * mv
            moves.append(mv)
            if not facing_io and reach - mv <= p["dp_snap_tol"] * Lmin:
                reached.append(s)
        if reached and t == "bank" and p.get("dp_band", True) and len(banks[x]) >= 3:
            s = reached[0]
            w_, h_ = size[banks[x][0]]
            B_ = band(banks[x], raw_c, w_, h_, gin, s, H if s < 2 else W, p["dp_band_frac"])
            cen = tgt[kb] + bsize[kb] / 2
            arrays[x].update(cell=B_["cell"], off=B_["off"], dims=B_["dims"], shape=B_["shape"], outer=B_["outer"])
            bsize[kb] = B_["dims"]
            tgt[kb] = cen - bsize[kb] / 2
            n_band += 1
        tgt[kb] = _project_block_target(tgt[kb], bsize[kb], dom, reached)
        snap.extend((kb, side) for side in reached)

    def bgap(i, j, ax, channel=chan):
        if j is None:
            return p["gap"] / 2
        return channel if (multi[i] and multi[j]) and _facing(tgt, bsize, i, j, ax) else p["gap"]
    block_anchors = [BoundAnchor.from_side(kb, s, p["w_snap"] * bw[kb]) for kb, s in snap]
    try:
        bll, _ = solve_lp(tgt, bsize, dom, bfix, bw, bgap, anchor=block_anchors)
    except RuntimeError:
        bll, _ = solve_lp(tgt, bsize, dom, bfix, bw, lambda i, j, ax: bgap(i, j, ax, p["gap"]), anchor=block_anchors)
    ref = ref.copy()
    target = ll0.copy()
    for kb, (t, x) in enumerate(blocks):
        if t == "bank":
            for i, o in arrays[x]["off"].items():
                ref[i] = bll[kb] + o
                target[i] = ref[i]
        else:
            ref[x] = bll[kb]
            target[x] = ll0[x] + (tgt[kb] - bll0[kb])
    target = np.clip(target, dom[:2], np.maximum(dom[:2], dom[2:] - size))
    if guided:
        target[inst["fixed"]] = ll0[inst["fixed"]]
    macro_anchors = []
    for kb, s in snap:
        t, x = blocks[kb]
        members = arrays[x].get("outer") or list(arrays[x]["off"]) if t == "bank" else [x]
        macro_anchors.extend(BoundAnchor.from_side(i, s, p["w_snap"] * wd[i]) for i in members)
    rel_s, _ = _pair_relations(ref, size)
    for e, ax in rel_s.items():
        rel[e] = ax
    cR = ref + size / 2
    bank_info = []
    for b, A_ in arrays.items():
        cell = A_["cell"]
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
                add_pair(i, j, ax, gin if adjacent else None, p["w_dpack"] * 0.5 * (wd[i] + wd[j]) if adjacent else 0.0)
        if p.get("d_lines", True):
            for g in list(rows.values()):
                if len(g) >= 2:
                    lines.append((sorted(g), 1, p["w_line"] * float(np.mean(wd[g]))))
            for g in list(cols.values()):
                if len(g) >= 2:
                    lines.append((sorted(g), 0, p["w_line"] * float(np.mean(wd[g]))))
        bank_info.append(dict(n=len(mem), shape=f"{A_['shape'][0]}x{A_['shape'][1]}", band="outer" in A_))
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

    if guided:
        weights = np.ones(n)
        bank_anchors = []
        for members, axis, weight in lines:
            position = float(np.median(ref[members, axis]))
            bank_anchors.extend((i, axis, position, weight, 0.0) for i in members)

    def solve_macros(gap_fn, relations, *, locked=None, fit=True, box=None, close_edges=()):
        endpoints = macro_anchors + [
            BoundAnchor.from_side(i, side, p["w_close"] * wd[i]) for i, side in close_edges
        ]
        options = dict(rel=relations, ref_ll=ref, locked=locked, fit=fit, box=box)
        if guided:
            # All macro terms are absolute deviations from fixed targets. The
            # bank reference supplies the alignment targets and edge pulls
            # become distances to a feasible footprint boundary.
            pull = np.zeros_like(target)
            for endpoint in endpoints:
                pull[endpoint.node, endpoint.axis] += -endpoint.weight if endpoint.upper else endpoint.weight
            boundary_anchors = [
                (i, axis, dom[axis] if pull[i, axis] > 0 else dom[axis + 2] - size[i, axis],
                 abs(pull[i, axis]), 0.0)
                for i, axis in zip(*np.nonzero(pull))
            ]
            anchors = bank_anchors + boundary_anchors
            if reference_l1:
                reference = _reference_targets(target, anchors, inst["fixed"])
                # With fixed pair axes, the x and y objectives are independent.
                # Normalizing either axis only rescales that axis's objective.
                ll, result = solve_lp(reference, size, dom, inst["fixed"], weights, gap_fn, **options)
                delta = np.abs(ll - reference)
                result["reference_l1_um"] = float(delta.sum())
                result["reference_l1_norm"] = float((delta * (2.0 / inst["canvas"])).sum())
                return ll, result
            return solve_lp(target, size, dom, inst["fixed"], weights, gap_fn, anchor=anchors, **options)
        return solve_lp(target, size, dom, inst["fixed"], wd, gap_fn,
                        pack=pack, anchor=endpoints, lines=lines, **options)

    info = dict(n_banks=len(arrays), n_bands=n_band, n_snapped=len(snap), outward_move_mean_um=float(np.mean(moves)) if moves else 0.0,
                n_lines=len(lines), n_req_channel=sum(v >= chan for v in req.values()))
    lp = None
    for stage, relax, lock in (("full", False, locked), ("relax_channels", True, locked), ("unlock_lattice", True, None)):
        gap_fn = make_gap(relax=relax)
        try:
            ll, lp = solve_macros(gap_fn, rel, locked=lock)
            if stage != "full":
                info["fallback_stage"] = stage
            break
        except RuntimeError as e:
            info.setdefault("fallback_errors", []).append(f"{stage}: {e}")
    if lp is None:
        if guided:
            raise RuntimeError("; ".join(info["fallback_errors"]))
        from projections import project_b
        ll, binfo = project_b(inst, p)
        info.update(fallback="B", b_info={kk: v for kk, v in binfo.items() if kk != "rel"})
        return ll, info
    rel_used = lp.pop("rel")
    final_lp = lp
    initial_flips = lp["flipped"]
    edges, closed = [], []
    if p.get("d_close", True):
        for rnd in range(p["d_close_rounds"]):
            pairs, notches, st = _closable(ll + [k, 0.0], phys_size, dom, rel_used, p)
            new_pairs = [t for t in pairs if t not in closed]
            new_notch = [t for t in notches if t not in edges]
            if not new_pairs and not new_notch:
                break
            for i, j, ax in new_pairs:
                req[(i, j)] = min(req.get((i, j), p["gap"]), gin)
                pack.append((i, j, ax, p["w_close"] * 0.5 * (wd[i] + wd[j])))
                closed.append((i, j, ax))
            edges += new_notch
            try:
                ll, lp2 = solve_macros(gap_fn, rel_used, fit=False, close_edges=edges)
                lp2.pop("rel")
                final_lp = lp2
            except RuntimeError as e:
                info.setdefault("close_errors", []).append(str(e))
                break
            info[f"close_round{rnd}"] = dict(st, pairs=len(new_pairs), notches=len(new_notch))
    # IO clearance guard: macros that ended inside the clearance zone of an IO-pin segment get a hard bound, re-solve
    if io and p["dp_io_gap"] > 0:
        for rnd in range(2):
            box = np.stack([np.full((n, 2), -np.inf), np.full((n, 2), np.inf)], -1)
            bad = 0
            for i in range(n):
                if inst["fixed"][i]:
                    continue
                d = _side_dist(ll[i], size[i], dom)
                for s in range(4):
                    if d[s] < p["dp_io_gap"] - 1e-6 and _faces_io(s, ll[i], size[i], io):
                        ax = 0 if s < 2 else 1
                        if s in (0, 2):
                            box[i, ax, 0] = dom[ax] + p["dp_io_gap"]
                        else:
                            box[i, ax, 1] = dom[ax + 2] - p["dp_io_gap"] - size[i, ax]
                        bad += 1
            if not bad:
                break
            try:
                ll, lp3 = solve_macros(gap_fn, rel_used, fit=False, box=box, close_edges=edges)
                lp3.pop("rel")
                final_lp = lp3
                info[f"io_guard_round{rnd}"] = bad
            except RuntimeError as e:
                info.setdefault("io_guard_errors", []).append(str(e))
                break
    if reference_l1:
        lp = final_lp
        lp["flipped"] = initial_flips
    info.update(lp, l1_objective=final_lp["l1_objective"], banks=bank_info[:12])
    if guided and not reference_l1:
        info["target_l1_um"] = float(np.abs(ll - target).sum())
    return ll, info


VARIANTS_DP = dict(DP=with_pin_keepout(project_dp))
