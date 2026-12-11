"""WidePlace macro legalization.

The default guided variant uses bank and outward targets, then minimizes L1
deviations with fixed bank and edge anchors. The reference_l1 variant folds
these anchors into a single target per axis. The paper variant solves Eq. (6)
against the raw sample. The dp_s20 (legacy) variant runs the historical DPa_s20 settings.
The evaluation flow applies a separate 1-um spacing repair on DEF export before
OpenROAD.

Single instance: python legalizers/lp_heuristic/legalize.py instance.npz out_ll_um.npy
The graph entry takes normalized centres and physical metadata: canvas_um, an
optional core_um, and instance names in graph node order.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lp_common import domain, legality, load_instance_npz, metrics  # noqa: E402
from paper_lp import TOL, project_paper  # noqa: E402
from projections_dpshape import DPS_DEFAULTS, VARIANTS_DPS  # noqa: E402

LP_HEURISTIC = dict(DPS_DEFAULTS, dp_kappa=0.20, dp_bank_area=0.06, dps_mode="cand", dps_tau=0.20)


def _paper_metrics(inst, ll):
    size = np.asarray(inst["size"])
    macro = (size > 0).all(axis=1)
    canvas = np.asarray(inst["canvas"])
    scale = 2.0 / canvas
    bounds = np.array([0.0, 0.0, *canvas])
    active = dict(size=size[macro], raw_ll=np.asarray(inst["raw_ll"])[macro])
    return metrics(active, ll[macro], bounds=bounds, gap=0.0, tol=TOL / scale)


def _guided_legalize(inst, p, *, reference_l1=False):
    raw = np.asarray(inst["raw_ll"], dtype=float)
    size = np.asarray(inst["size"], dtype=float)
    fixed = np.asarray(inst["fixed"], dtype=bool)
    canvas = np.asarray(inst["canvas"], dtype=float)
    active = (size > 0).all(axis=1)
    if not active.any() or np.any(size < 0) or not np.isfinite(size).all() or not np.isfinite(raw).all():
        ll, info = project_paper(inst)
        if reference_l1 and not active.any():
            info.update(reference_l1_um=0.0, reference_l1_norm=0.0)
        return ll, info

    working = dict(
        inst,
        design=str(inst.get("design", "")),
        canvas=canvas,
        core=np.asarray(inst.get("core", [0.0, 0.0, *canvas]), dtype=float),
        raw_ll=raw[active],
        size=size[active],
        fixed=fixed[active],
        names=np.asarray(inst.get("names", [str(i) for i in range(len(raw))]))[active],
    )
    if not active.all() and inst.get("edge_index") is not None:
        edges = np.asarray(inst["edge_index"], dtype=int)
        included = active[edges].all(axis=0)
        remap = np.cumsum(active) - 1
        working["edge_index"] = remap[edges[:, included]]
        if inst.get("edge_attr") is not None:
            working["edge_attr"] = np.asarray(inst["edge_attr"])[included]

    try:
        mode = "REFERENCE_L1" if reference_l1 else "GUIDED"
        ll, info = VARIANTS_DPS[mode](working, p)
        ll[working["fixed"]] = working["raw_ll"][working["fixed"]]
        if not legality(ll, working["size"], domain(working), gap=p["gap"])["legal"]:
            raise RuntimeError("guided layout misses the requested core or spacing")
    except RuntimeError as exc:
        ll, info = project_paper(inst)
        info["guided_fallback"] = str(exc)
        if reference_l1:
            info["reference_l1_fallback"] = str(exc)
        return ll, info

    out = raw.copy()
    out[active] = ll
    info["l1_norm"] = float((np.abs(out - raw) * (2.0 / canvas)).sum())
    info["axes_changed"] = info.get("flipped", 0)
    return out, info


def legalize(inst, params=None, *, variant="guided", prefer_legacy=True):
    """Return lower-left corners in microns and diagnostics for one instance."""
    p = dict(LP_HEURISTIC, **(params or {}))
    t = time.time()
    if variant in ("dp_s20", "legacy"):
        ll, info = VARIANTS_DPS["DPS"](inst, p)
        info["metrics"] = metrics(inst, ll)
    elif variant in ("guided", "reference_l1"):
        ll, info = _guided_legalize(inst, p, reference_l1=variant == "reference_l1")
        info["metrics"] = _paper_metrics(inst, ll)
    elif variant == "paper":
        target = (lambda: VARIANTS_DPS["DPS"](inst, p)[0]) if prefer_legacy else None
        ll, info = project_paper(inst, target)
        info["metrics"] = _paper_metrics(inst, ll)
    else:
        raise ValueError(f"unknown lp_heuristic variant: {variant!r}")
    info["runtime_s"] = time.time() - t
    return ll, info


def _graph_metadata(cond, metadata=None, metadata_dir=None):
    import json
    import os
    if metadata is None and metadata_dir is not None:
        metadata = os.path.join(metadata_dir, f"{getattr(cond, 'benchmark_name', 'design')}.json")
    if isinstance(metadata, (str, os.PathLike)):
        with open(metadata, encoding="utf-8") as f:
            metadata = json.load(f)
    if not metadata or "canvas_um" not in metadata:
        raise ValueError("lp_heuristic needs physical metadata with canvas_um (set legalization.metadata or metadata_dir)")
    return metadata


def legalize_graph(x, cond, metadata=None, metadata_dir=None, params=None, *,
                   variant="guided", prefer_legacy=True, **unused_config):
    """Legalize normalized samples x (B, N, 2 or N, 2) of graph cond; returns (x_legal, metrics, metrics_special)."""
    import torch
    from lp_common import ll_to_norm, norm_to_ll
    meta = _graph_metadata(cond, metadata, metadata_dir)
    canvas = np.asarray(meta["canvas_um"], dtype=np.float64)
    core = np.asarray(meta.get("core_um", [0.0, 0.0, canvas[0], canvas[1]]), dtype=np.float64)
    size_norm = cond.x.detach().cpu().numpy().astype(np.float64)
    size = size_norm * canvas / 2
    n = size.shape[0]
    names = [str(v) for v in meta.get("names", range(n))]
    fixed = getattr(cond, "is_ports", None)
    fixed = (fixed.detach().cpu().numpy().reshape(-1).astype(bool) if fixed is not None else np.zeros(n, dtype=bool))
    batch = x.unsqueeze(0) if x.ndim == 2 else x
    macro = (size > 0).all(axis=1)
    bounds = np.array([0.0, 0.0, *canvas])
    out, legal, disp, l1, changed, fallback, reference_l1 = [], [], [], [], [], [], []
    for k in range(batch.shape[0]):
        raw_c = batch[k].detach().cpu().numpy().astype(np.float64)
        inst = dict(design=str(getattr(cond, "benchmark_name", "design")), seed=k, tag=f"sample_{k}", names=names,
                    node_ids=[str(i) for i in range(n)], canvas=canvas, core=core, size=size, size_norm=size_norm,
                    raw_ll=norm_to_ll(raw_c, size, canvas), raw_norm=raw_c, fixed=fixed,
                    edge_index=cond.edge_index.detach().cpu().numpy(),
                    edge_attr=cond.edge_attr.detach().cpu().numpy().astype(np.float64))
        ll, info = legalize(inst, params, variant=variant, prefer_legacy=prefer_legacy)
        placed = torch.as_tensor(ll_to_norm(ll, size, canvas), dtype=x.dtype)
        if variant in ("paper", "guided", "reference_l1"):
            frozen = fixed | ~macro
            placed[frozen] = batch[k].detach().cpu()[frozen]
            returned_centres = placed.to(torch.float64).numpy()
            restored = norm_to_ll(returned_centres, size, canvas)
            rounded = legality(restored[macro], size[macro], bounds, gap=0.0, tol=TOL * canvas / 2)
            if not rounded["legal"]:
                raise RuntimeError(f"{variant} LP layout became illegal after conversion to {x.dtype}")
            l1.append(float(np.abs(returned_centres - raw_c).sum()))
            changed.append(info["axes_changed"])
        if variant in ("guided", "reference_l1"):
            fallback.append("guided_fallback" in info)
        if "reference_l1_norm" in info:
            reference_l1.append(info["reference_l1_norm"])
        out.append(placed)
        legal.append(float(info["metrics"]["legal"]))
        disp.append(info["metrics"]["disp_mean_um"])
    x_legal = torch.stack(out).reshape(x.shape).to(x.device)
    summary = {"lp_heuristic_legal": float(np.mean(legal)), "lp_heuristic_disp_um": float(np.mean(disp))}
    if l1:
        summary.update(lp_heuristic_l1_norm=float(np.mean(l1)), lp_heuristic_axes_changed=float(np.mean(changed)))
    if fallback:
        summary[f"lp_heuristic_{variant}_fallback"] = float(np.mean(fallback))
    if reference_l1:
        summary["lp_heuristic_reference_l1_norm"] = float(np.mean(reference_l1))
    return x_legal, summary, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instance", help="input NPZ")
    parser.add_argument("output", help="output NPY of lower-left corners in microns")
    parser.add_argument("--variant", choices=("guided", "dp_s20", "reference_l1", "paper", "legacy"), default="guided")
    parser.add_argument("--no-legacy-tiebreak", action="store_false", dest="prefer_legacy")
    args = parser.parse_args()
    inst = load_instance_npz(args.instance)
    ll, info = legalize(inst, variant=args.variant, prefer_legacy=args.prefer_legacy)
    m = info["metrics"]
    if not m["legal"]:
        sys.exit(f"illegal result: {m}")
    np.save(args.output, ll)
    print(f"{inst['design']}: legal, mean displacement {m['disp_mean_um']:.1f} um, {info['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
