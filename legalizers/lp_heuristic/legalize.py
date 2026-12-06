"""LP_heuristic macro legalizer: the legalizer used for the results of the paper.

LP_heuristic is a constraint-graph linear program (projections.py: overlap removal with minimal L1 displacement and the
relative order of nearby macros taken from the raw sample) extended with layout heuristics:
  * macros of the same type and hierarchy are grouped into banks, each laid out as a soft r x c array (projections_d.py);
  * large macros and banks get size-weighted outward targets toward the die edges, with IO clearance (projections_dplus.py);
  * a bank that reaches an edge picks its shape from the soft array or an edge band of 1..L layers whose depth into the
    core is at most 0.20 x min(W, H) (projections_dpshape.py, mode "cand").
The parameter set is LP_HEURISTIC below. In the evaluation flow, its output is then exported to DEF and passed through
the 1-um spacing repair before OpenROAD.

Usage (one instance):  python legalizers/lp_heuristic/legalize.py instance.npz out_ll_um.npy
In the generation pipeline (flow_matching/eval.py, legalization.mode = lp_heuristic) legalize_graph() is called on each
normalized sample with the graph and a per-design metadata JSON: {"canvas_um": [W, H], "core_um": [x0, y0, x1, y1],
"names": [macro instance names in graph node order]} (names drive the bank grouping; core defaults to the canvas).
An instance (.npz, see common.load_instance_npz) holds: design, seed, names, node_ids, canvas (um), core (um), size (um),
size_norm, raw_ll (raw lower-left corners, um), raw_norm, fixed, edge_index, edge_attr.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lp_common import load_instance_npz, metrics, relations  # noqa: E402
from projections_dpshape import DPS_DEFAULTS, VARIANTS_DPS  # noqa: E402

LP_HEURISTIC = dict(DPS_DEFAULTS, dp_kappa=0.20, dp_bank_area=0.06, dps_mode="cand", dps_tau=0.20)


def legalize(inst, params=None):
    """Legalize one instance; returns (ll_um (N, 2) lower-left corners in microns, info dict)."""
    p = dict(LP_HEURISTIC, **(params or {}))
    t = time.time()
    ll, info = VARIANTS_DPS["DPS"](inst, p)
    info["runtime_s"] = time.time() - t
    info["metrics"] = metrics(inst, ll, relations(inst["raw_ll"], inst["size"]))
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


def legalize_graph(x, cond, metadata=None, metadata_dir=None, params=None, **unused_config):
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
    batch = x.reshape(-1, n, 2)
    out, legal, disp = [], [], []
    for k in range(batch.shape[0]):
        raw_c = batch[k].detach().cpu().numpy().astype(np.float64)
        inst = dict(design=str(getattr(cond, "benchmark_name", "design")), seed=k, tag=f"sample_{k}", names=names,
                    node_ids=[str(i) for i in range(n)], canvas=canvas, core=core, size=size, size_norm=size_norm,
                    raw_ll=norm_to_ll(raw_c, size, canvas), raw_norm=raw_c, fixed=fixed,
                    edge_index=cond.edge_index.detach().cpu().numpy(),
                    edge_attr=cond.edge_attr.detach().cpu().numpy().astype(np.float64))
        ll, info = legalize(inst, params)
        out.append(torch.as_tensor(ll_to_norm(ll, size, canvas), dtype=x.dtype))
        legal.append(float(info["metrics"]["legal"]))
        disp.append(info["metrics"]["disp_mean_um"])
    x_legal = torch.stack(out).reshape(x.shape).to(x.device)
    return x_legal, {"lp_heuristic_legal": float(np.mean(legal)), "lp_heuristic_disp_um": float(np.mean(disp))}, {}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    inst = load_instance_npz(sys.argv[1])
    ll, info = legalize(inst)
    m = info["metrics"]
    if not m["legal"]:
        sys.exit(f"illegal result: {m}")
    np.save(sys.argv[2], ll)
    print(f"{inst['design']}: legal, mean displacement {m['disp_mean_um']:.1f} um, {info['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
