"""LP_heuristic macro legalization.

variant dp_s20 (default): LP legalization with bank shaping and outward targets (DPa_s20 settings).
variant min_l1: minimum L1 displacement from the raw sample that keeps the order of nearby macros (min_l1.py).
The evaluation flow applies a separate 1-um spacing repair on DEF export before OpenROAD.

Single instance: python legalizers/lp_heuristic/legalize.py instance.npz out_ll_um.npy [--variant min_l1]
The graph entry takes normalized centres and physical metadata: canvas_um, an optional core_um, and instance names in
graph node order.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lp_common import legality, load_instance_npz, metrics  # noqa: E402
from min_l1 import TOL, project_min_l1  # noqa: E402
from projections_dpshape import DPS_DEFAULTS, VARIANTS_DPS  # noqa: E402

LP_HEURISTIC = dict(DPS_DEFAULTS, dp_kappa=0.20, dp_bank_area=0.06, dps_mode="cand", dps_tau=0.20)
VARIANTS = ("dp_s20", "min_l1")


def _min_l1_metrics(inst, ll):
    size = np.asarray(inst["size"])
    macro = (size > 0).all(axis=1)
    canvas = np.asarray(inst["canvas"])
    scale = 2.0 / canvas
    bounds = np.array([0.0, 0.0, *canvas])
    active = dict(size=size[macro], raw_ll=np.asarray(inst["raw_ll"])[macro])
    return metrics(active, ll[macro], bounds=bounds, gap=0.0, tol=TOL / scale)


def legalize(inst, params=None, *, variant="dp_s20"):
    """Return lower-left corners in microns and diagnostics for one instance."""
    p = dict(LP_HEURISTIC, **(params or {}))
    t = time.time()
    if variant == "dp_s20":
        ll, info = VARIANTS_DPS["DPS"](inst, p)
        info["metrics"] = metrics(inst, ll)
    elif variant == "min_l1":
        # Among layouts with the same L1 displacement, prefer the one closest to dp_s20.
        ll, info = project_min_l1(inst, lambda: VARIANTS_DPS["DPS"](inst, p)[0])
        info["metrics"] = _min_l1_metrics(inst, ll)
    else:
        raise ValueError(f"unknown lp_heuristic variant {variant!r}; choose one of {', '.join(VARIANTS)}")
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


def legalize_graph(x, cond, metadata=None, metadata_dir=None, params=None, *, variant="dp_s20", **unused_config):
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
    out, legal, disp = [], [], []
    for k in range(batch.shape[0]):
        raw_c = batch[k].detach().cpu().numpy().astype(np.float64)
        inst = dict(design=str(getattr(cond, "benchmark_name", "design")), seed=k, tag=f"sample_{k}", names=names,
                    node_ids=[str(i) for i in range(n)], canvas=canvas, core=core, size=size, size_norm=size_norm,
                    raw_ll=norm_to_ll(raw_c, size, canvas), raw_norm=raw_c, fixed=fixed,
                    edge_index=cond.edge_index.detach().cpu().numpy(),
                    edge_attr=cond.edge_attr.detach().cpu().numpy().astype(np.float64))
        ll, info = legalize(inst, params, variant=variant)
        placed = torch.as_tensor(ll_to_norm(ll, size, canvas), dtype=x.dtype)
        if variant == "min_l1":
            frozen = fixed | ~macro
            placed[frozen] = batch[k].detach().cpu()[frozen]
            restored = norm_to_ll(placed.to(torch.float64).numpy(), size, canvas)
            if not legality(restored[macro], size[macro], bounds, gap=0.0, tol=TOL * canvas / 2)["legal"]:
                raise RuntimeError(f"min_l1 LP layout became illegal after conversion to {x.dtype}")
        out.append(placed)
        legal.append(float(info["metrics"]["legal"]))
        disp.append(info["metrics"]["disp_mean_um"])
    x_legal = torch.stack(out).reshape(x.shape).to(x.device)
    return x_legal, {"lp_heuristic_legal": float(np.mean(legal)), "lp_heuristic_disp_um": float(np.mean(disp))}, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instance", help="input NPZ")
    parser.add_argument("output", help="output NPY of lower-left corners in microns")
    parser.add_argument("--variant", choices=VARIANTS, default="dp_s20")
    args = parser.parse_args()
    inst = load_instance_npz(args.instance)
    ll, info = legalize(inst, variant=args.variant)
    m = info["metrics"]
    if not m["legal"]:
        sys.exit(f"illegal result: {m}")
    np.save(args.output, ll)
    print(f"{inst['design']}: legal, mean displacement {m['disp_mean_um']:.1f} um, {info['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
