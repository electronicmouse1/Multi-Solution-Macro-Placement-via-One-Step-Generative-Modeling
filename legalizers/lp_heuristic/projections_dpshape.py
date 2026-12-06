"""D+ bank-shape variants (ariane study, 2026-10-10). projections_dplus is not modified: the bank-shaping helpers it calls
(_band for banks that reach an edge, _soft_array for every bank) are swapped only for the duration of one call.
Big-macro logic (size-weighted outward targets, dp_bank_area split, IO clearance) is untouched.

dps_mode
  "band"  D+ unchanged (fewest layers with band length <= dp_band_frac * edge)
  "keep"  no edge bands: every bank keeps its raw-aspect soft r x c array and only moves outward (= dp_band False)
  "ref"   no edge bands; a bank keeps the row / column arrangement of the legal near-raw reference (A) instead of the
          soft array: offsets = reference positions, lattice cells = span-clustered reference rows / columns
  "cand"  banks that reach an edge choose from a limited set of 2-D shapes: the raw-aspect soft array, or a band with
          L = 1..dps_max_layers layers along the edge. Feasible = depth into the core <= dps_tau * min(W, H) and length
          <= dp_band_frac * edge. Among feasible shapes take the one closest to the raw aspect (|log aspect ratio|);
          none feasible -> D+'s band.
  "elong" elongation cap (the rule kept for ariane): a SMALL-macro bank (unit macro area <= dps_small_frac of the die)
          that reaches an edge takes the THINNEST shape among {raw-aspect soft array, bands of L = 1..dps_max_layers
          layers} whose elongation along the edge relative to the raw bank, (len/depth) / (raw_len/raw_depth), is
          <= dps_rho and whose length <= dp_band_frac * edge. Raw-elongated banks may still become strips, compact
          ones stay thick arrays (D-like), outward targets are unchanged. Larger macros (bp's 1 % macros) keep D+'s
          band, so designs without small-macro bands get bit-identical layouts.
"""
import math
from contextlib import contextmanager

import numpy as np
from scipy.optimize import linear_sum_assignment

import projections_dplus as dpm
from projections import _array_layout, with_pin_keepout
from projections_d import _span_clusters

DPS_DEFAULTS = dict(dpm.DP_DEFAULTS, dps_mode="band", dps_tau=0.15, dps_max_layers=4, dps_rho=2.0, dps_small_frac=0.005,
                    dps_min_layers=2)


def _band_layers(mem, raw_c, w, h, gin, side, layers):
    """Band of identical macros along `side` (0:L 1:R 2:B 3:T) with a fixed number of layers (as dpm._band)."""
    n = len(mem)
    layers = max(1, min(layers, n))
    cnt = math.ceil(n / layers)
    r, c = (cnt, layers) if side < 2 else (layers, cnt)
    Wa, Ha = c * w + (c - 1) * gin, r * h + (r - 1) * gin
    slots, rank = [], []
    for k in range(r):
        for l_ in range(c):
            slots.append([l_ * (w + gin), k * (h + gin)])
            layer = {0: l_, 1: c - 1 - l_, 2: k, 3: r - 1 - k}[side]
            pos = k if side < 2 else l_
            rank.append((layer, abs(pos - (cnt - 1) / 2)))
    order = sorted(range(len(slots)), key=lambda q: rank[q])[:n]
    slots = np.array(slots, float)[order]
    return _assign(mem, raw_c, slots, w, h, gin, Wa, Ha, (r, c), side)


def _assign(mem, raw_c, slots, w, h, gin, Wa, Ha, shape, side):
    sc = (slots + [w / 2, h / 2]) / [Wa, Ha]
    pts = raw_c[mem]
    pc = (pts - pts.min(0)) / np.maximum(np.ptp(pts, 0), 1e-9)
    ri, ci = linear_sum_assignment(((pc[:, None, :] - sc[None, :, :]) ** 2).sum(-1))
    off = {mem[a]: slots[b] for a, b in zip(ri, ci)}
    cell = {i: (int(round(o[1] / (h + gin))), int(round(o[0] / (w + gin)))) for i, o in off.items()}
    outer = [i for i, o in off.items() if {0: o[0] < 1e-6, 1: o[0] > Wa - w - 1e-6,
                                            2: o[1] < 1e-6, 3: o[1] > Ha - h - 1e-6}[side]]
    return dict(cell=cell, off=off, dims=np.array([Wa, Ha]), shape=shape, outer=outer)


def _cand_band_fn(p, dom, log):
    W, H = dom[2] - dom[0], dom[3] - dom[1]
    budget = p["dps_tau"] * min(W, H)

    die = (dom[2] - dom[0]) * (dom[3] - dom[1])

    def band(mem, raw_c, w, h, gin, side, edge_len, frac):
        if w * h > p["dps_small_frac"] * die:          # large macros: D+ unchanged
            return _ORIG_BAND(mem, raw_c, w, h, gin, side, edge_len, frac)
        span = np.ptp(raw_c[mem], 0) + [w, h]
        target = math.log(span[0] / span[1])
        cands = []
        offs, (Wa, Ha), (r, c) = _array_layout(list(mem), raw_c, w, h, gin)   # the soft array D+ already uses
        off = {i: offs[k] for k, i in enumerate(mem)}
        cands.append(("array", dict(
            cell={i: (int(round(o[1] / (h + gin))), int(round(o[0] / (w + gin)))) for i, o in off.items()}, off=off,
            dims=np.array([Wa, Ha]), shape=(r, c),
            outer=[i for i, o in off.items() if {0: o[0] < 1e-6, 1: o[0] > Wa - w - 1e-6, 2: o[1] < 1e-6, 3: o[1] > Ha - h - 1e-6}[side]])))
        for L in range(1, p["dps_max_layers"] + 1):
            if L <= len(mem):
                cands.append((f"L{L}", _band_layers(mem, raw_c, w, h, gin, side, L)))
        ok = []
        for name, B in cands:
            depth, length = (B["dims"][0], B["dims"][1]) if side < 2 else (B["dims"][1], B["dims"][0])
            if depth <= budget + 1e-6 and length <= frac * edge_len + 1e-6:
                ok.append((abs(math.log(B["dims"][0] / B["dims"][1]) - target), name, B))
        if ok:
            _, name, B = min(ok, key=lambda t: t[0])
        else:
            name, B = "dplus_band", _ORIG_BAND(mem, raw_c, w, h, gin, side, edge_len, frac)
        log.append(dict(n=len(mem), side=side, pick=name, shape=f"{B['shape'][0]}x{B['shape'][1]}"))
        return B
    return band


def _elong_band_fn(p, dom, log):
    die = (dom[2] - dom[0]) * (dom[3] - dom[1])

    def band(mem, raw_c, w, h, gin, side, edge_len, frac):
        if w * h > p["dps_small_frac"] * die:          # large macros: D+ unchanged
            return _ORIG_BAND(mem, raw_c, w, h, gin, side, edge_len, frac)
        span = np.ptp(raw_c[mem], 0) + [w, h]
        ax_len = 1 if side < 2 else 0                    # along-edge axis
        raw_el = span[ax_len] / span[1 - ax_len]
        offs, (Wa, Ha), (r, c) = _array_layout(list(mem), raw_c, w, h, gin)
        off = {i: offs[k] for k, i in enumerate(mem)}
        cands = [("array", dict(
            cell={i: (int(round(o[1] / (h + gin))), int(round(o[0] / (w + gin)))) for i, o in off.items()}, off=off,
            dims=np.array([Wa, Ha]), shape=(r, c),
            outer=[i for i, o in off.items() if {0: o[0] < 1e-6, 1: o[0] > Wa - w - 1e-6, 2: o[1] < 1e-6, 3: o[1] > Ha - h - 1e-6}[side]]))]
        cands += [(f"L{L}", _band_layers(mem, raw_c, w, h, gin, side, L)) for L in range(1, min(p["dps_max_layers"], len(mem)) + 1)]
        ok = []
        for name, B in cands:
            length, depth = B["dims"][ax_len], B["dims"][1 - ax_len]
            el = (length / depth) / raw_el
            if el <= p["dps_rho"] + 1e-9 and length <= frac * edge_len + 1e-6:
                ok.append((depth, abs(math.log(el)), name, B))
        if ok:
            _, _, name, B = min(ok, key=lambda t: (t[0], t[1]))
        else:
            name, B = "dplus_band", _ORIG_BAND(mem, raw_c, w, h, gin, side, edge_len, frac)
        log.append(dict(n=len(mem), side=side, pick=name, shape=f"{B['shape'][0]}x{B['shape'][1]}", raw_el=round(float(raw_el), 2)))
        return B
    return band


def _minl_band_fn(p, dom, log):
    """D+ band with at least dps_min_layers layers for small-macro banks (no single-layer strips)."""
    die = (dom[2] - dom[0]) * (dom[3] - dom[1])

    def band(mem, raw_c, w, h, gin, side, edge_len, frac):
        B = _ORIG_BAND(mem, raw_c, w, h, gin, side, edge_len, frac)
        if w * h > p["dps_small_frac"] * die:
            return B
        layers = B["shape"][1] if side < 2 else B["shape"][0]
        if layers < p["dps_min_layers"] and len(mem) >= 2 * p["dps_min_layers"]:
            B = _band_layers(mem, raw_c, w, h, gin, side, p["dps_min_layers"])
        log.append(dict(n=len(mem), side=side, pick=f"L{max(layers, p['dps_min_layers'])}", shape=f"{B['shape'][0]}x{B['shape'][1]}"))
        return B
    return band


def _ref_soft_array(mem, ref, size, raw_c, p):
    """Bank keeps the reference (legal near-raw A) arrangement: offsets from the reference, cells from its rows/cols."""
    m = list(mem)
    w, h = size[m[0]]
    lo = ref[m].min(0)
    c = ref[m] + size[m] / 2
    rows = _span_clusters(c[:, 1], 0.6 * h)
    cols = _span_clusters(c[:, 0], 0.6 * w)
    cell = {i: (int(rows[k]), int(cols[k])) for k, i in enumerate(m)}
    off = {i: ref[i] - lo for i in m}
    dims = (ref[m] + size[m]).max(0) - lo
    return dict(cell=cell, off=off, dims=dims, cen=lo + dims / 2, shape=(len(set(rows)), len(set(cols))))


_ORIG_BAND, _ORIG_SOFT = dpm._band, dpm._soft_array


@contextmanager
def _patched(band=None, soft=None):
    try:
        if band is not None:
            dpm._band = band
        if soft is not None:
            dpm._soft_array = soft
        yield
    finally:
        dpm._band, dpm._soft_array = _ORIG_BAND, _ORIG_SOFT


def project_dps(inst, p=DPS_DEFAULTS):
    mode = p.get("dps_mode", "band")
    q = dict(p)
    log = []
    if mode == "band":
        ll, info = dpm.project_dp(inst, q)
    elif mode == "keep":
        q["dp_band"] = False
        ll, info = dpm.project_dp(inst, q)
    elif mode == "ref":
        q["dp_band"] = False
        with _patched(soft=_ref_soft_array):
            ll, info = dpm.project_dp(inst, q)
    elif mode == "cand":
        q["dp_band"] = True
        from lp_common import domain
        with _patched(band=_cand_band_fn(q, domain(inst), log)):
            ll, info = dpm.project_dp(inst, q)
    elif mode == "minl":
        q["dp_band"] = True
        from lp_common import domain
        with _patched(band=_minl_band_fn(q, domain(inst), log)):
            ll, info = dpm.project_dp(inst, q)
    elif mode == "elong":
        q["dp_band"] = True
        from lp_common import domain
        with _patched(band=_elong_band_fn(q, domain(inst), log)):
            ll, info = dpm.project_dp(inst, q)
    else:
        raise ValueError(f"unknown dps_mode {mode}")
    info["dps_mode"] = mode
    if log:
        info["dps_shapes"] = log
    return ll, info


VARIANTS_DPS = dict(DPS=with_pin_keepout(project_dps))
