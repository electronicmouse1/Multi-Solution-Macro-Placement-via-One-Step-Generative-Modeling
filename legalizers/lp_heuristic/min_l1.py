"""Order-constrained, minimum L1 displacement macro legalization (variant min_l1)."""

import numpy as np

from projections import _order, _pair_relations, solve_lp


# Coordinates and sizes in this module are scaled to a canvas of width and height 2.
TOL = 2e-7


def _zero_gap(*_):
    return 0.0


def _overlaps(ll, size):
    hi = ll + size
    dx = np.minimum(hi[:, None, 0], hi[None, :, 0]) - np.maximum(ll[:, None, 0], ll[None, :, 0])
    dy = np.minimum(hi[:, None, 1], hi[None, :, 1]) - np.maximum(ll[:, None, 1], ll[None, :, 1])
    return [tuple(pair) for pair in np.argwhere(np.triu((dx > TOL) & (dy > TOL), k=1))]


def _axes_fit(rel, centres, size, lower, upper, order, axes=(0, 1)):
    """Check the precedence DAGs against the canvas and prescribed fixed coordinates."""
    for axis in axes:
        successors = [[] for _ in centres]
        for (i, j), a in rel.items():
            if a == axis:
                first, second = _order(centres, i, j, axis)
                successors[first].append(second)
        earliest = lower[:, axis].copy()
        for i in order[:, axis]:
            if earliest[i] > upper[i, axis] + TOL / 2:
                return False
            edge = earliest[i] + size[i, axis]
            for j in successors[i]:
                earliest[j] = max(earliest[j], edge)
    return True


def _fit_conflicts(locked, preferred, rel, clearance, centres, size, lower, upper, order):
    # Pairs already separated in the raw layout retain their selected nearby relation.
    # Flexible pairs can use the other axis, with direction still read from raw centres.
    if _axes_fit(rel, centres, size, lower, upper, order):
        return rel
    if not _axes_fit(locked, centres, size, lower, upper, order):
        raise RuntimeError("min_l1 LP cannot fit the prescribed nearby relations in the canvas")

    flexible = [pair for pair in rel if pair not in locked]
    flexible.sort(key=lambda pair: -abs(clearance[pair][0] - clearance[pair][1]))

    if len(flexible) <= 12:
        trial = locked.copy()

        def search(k):
            if k == len(flexible):
                return True
            pair = flexible[k]
            for axis in (preferred[pair], 1 - preferred[pair]):
                trial[pair] = axis
                if _axes_fit(trial, centres, size, lower, upper, order, (axis,)) and search(k + 1):
                    return True
            del trial[pair]
            return False

        if search(0):
            return trial
        raise RuntimeError("min_l1 LP has no feasible separation axes in the generated order")

    # Try two deterministic greedy assignments for larger conflict graphs.
    for pairs in (flexible, reversed(flexible)):
        trial = locked.copy()
        for pair in pairs:
            axis = preferred[pair]
            trial[pair] = axis
            if _axes_fit(trial, centres, size, lower, upper, order, (axis,)):
                continue
            trial[pair] = 1 - axis
            if not _axes_fit(trial, centres, size, lower, upper, order, (1 - axis,)):
                break
        else:
            return trial
    raise RuntimeError("min_l1 LP could not find feasible separation axes in the generated order")


def project_min_l1(inst, legacy_target=None):
    """Minimize normalized L1 displacement, with optional preference among L1-optimal layouts."""
    raw_um = np.asarray(inst["raw_ll"], dtype=float)
    size_um = np.asarray(inst["size"], dtype=float)
    canvas = np.asarray(inst["canvas"], dtype=float)
    fixed_all = np.asarray(inst["fixed"], dtype=bool)
    if (
        raw_um.shape != size_um.shape
        or raw_um.ndim != 2
        or raw_um.shape[1] != 2
        or fixed_all.shape != (len(raw_um),)
        or canvas.shape != (2,)
        or not np.isfinite(raw_um).all()
        or not np.isfinite(size_um).all()
        or not np.isfinite(canvas).all()
        or np.any(canvas <= 0)
        or np.any(size_um < 0)
    ):
        raise ValueError("min_l1 LP requires finite macro coordinates, sizes, a fixed mask and a positive canvas")

    # Point terminals carry no rectangle area. Preserve their coordinates.
    macro = (size_um > 0).all(axis=1)
    scale = 2.0 / canvas
    raw = raw_um[macro] * scale
    size = size_um[macro] * scale
    fixed = fixed_all[macro]
    upper = 2.0 - size
    if (upper < 0).any():
        raise RuntimeError("min_l1 LP has a macro larger than the canvas")
    if np.any(raw[fixed] < -TOL / 2) or np.any(raw[fixed] > upper[fixed] + TOL / 2):
        raise RuntimeError("min_l1 LP has a fixed macro outside the canvas")

    conflicts = _overlaps(raw, size)
    if not conflicts and np.all((raw >= -TOL / 2) & (raw <= upper + TOL / 2)):
        return raw_um.copy(), dict(
            primary_l1_norm=0.0, l1_norm=0.0, axes_changed=0, added_pairs=0, legacy_tiebreak="unused"
        )

    preferred, clearance = _pair_relations(raw, size)
    centres = raw + size / 2
    order = np.argsort(centres, axis=0, kind="stable")
    lower = np.zeros_like(size)
    lower[fixed] = raw[fixed]
    upper[fixed] = raw[fixed]

    # Keep the sample's relation for disjoint neighbours whose edge gaps on both
    # axes are within a quarter of the smaller macro's corresponding dimension.
    locked = {
        (i, j): axis
        for (i, j), axis in preferred.items()
        if clearance[i, j][axis] >= -TOL
        and np.all(np.asarray(clearance[i, j]) <= 0.25 * np.minimum(size[i], size[j]))
    }
    rel = locked.copy()
    rel.update((pair, preferred[pair]) for pair in conflicts)
    added_pairs = 0
    weights = np.ones(len(size))
    dom = np.array([0.0, 0.0, 2.0, 2.0])
    while True:
        rel = _fit_conflicts(locked, preferred, rel, clearance, centres, size, lower, upper, order)
        ll, info = solve_lp(raw, size, dom, fixed, weights, _zero_gap, rel=rel, fit=False)
        conflicts = _overlaps(ll, size)
        if not conflicts:
            break
        new_pairs = [pair for pair in conflicts if pair not in rel]
        if not new_pairs:
            raise RuntimeError("min_l1 LP result violates a solved separation constraint")
        rel.update((pair, preferred[pair]) for pair in new_pairs)
        added_pairs += len(new_pairs)

    ll[fixed] = raw[fixed]
    optimum = float(np.abs(ll - raw).sum())
    tiebreak = "unused"
    if legacy_target is not None and optimum > TOL:
        tiebreak = "unavailable"
        try:
            target = np.asarray(legacy_target(), dtype=float)[macro] * scale
            if not np.isfinite(target).all():
                raise ValueError("nonfinite historical layout")
            anchors = [
                (i, axis, target[i, axis], 1.0, 0.0)
                for i in np.flatnonzero(~fixed)
                for axis in (0, 1)
            ]
            # Guard the primary objective. The second solve can only choose
            # among layouts with the same L1 value up to the solver tolerance.
            biased, _ = solve_lp(
                raw, size, dom, fixed, weights, _zero_gap, rel=rel, fit=False,
                anchor=anchors, displacement_cap=optimum + TOL / 2,
            )
            biased[fixed] = raw[fixed]
            if (
                np.abs(biased - raw).sum() <= optimum + TOL
                and np.all(biased >= lower - TOL)
                and np.all(biased <= upper + TOL)
                and not _overlaps(biased, size)
            ):
                ll = biased
                tiebreak = "applied"
        except (KeyError, RuntimeError, ValueError):
            # Historical layout is an optional preference. The primary result is legal.
            pass

    if np.any(ll < lower - TOL) or np.any(ll > upper + TOL):
        raise RuntimeError("min_l1 LP result violates the canvas bounds")
    out = raw_um.copy()
    out[macro] = ll / scale
    out[fixed_all] = raw_um[fixed_all]
    info.pop("rel")
    info.pop("flipped")
    info.update(
        primary_l1_norm=optimum,
        l1_norm=float(np.abs(ll - raw).sum()),
        axes_changed=sum(axis != preferred[pair] for pair, axis in rel.items()),
        added_pairs=added_pairs,
        legacy_tiebreak=tiebreak,
    )
    return out, info
