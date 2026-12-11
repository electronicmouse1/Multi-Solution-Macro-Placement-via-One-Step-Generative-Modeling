"""Build the legalization step from the `legalization` config (selected with `legalizer@_global_=<name>`).

legalization.mode    legalizer
  lp_heuristic       LP_heuristic (legalizers/lp_heuristic), the default
  flowplace_v0       FlowPlace hard projection (legalizers/flowplace_v0), applied once to each sample
  flowplace_soft     FlowPlace soft legalizer (legalizers/flowplace_soft)
  chipdiffusion      ChipDiffusion legalizer (legalizers/chipdiffusion)
  lp_v0, lp_v1       placeholders, not released yet
  none               no legalization

Each returned function maps (x, cond) to (x_legal, metrics, metrics_special), with x of shape (B, V, 2) or (V, 2) in
normalized centre coordinates.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FLOW_MATCHING = os.path.join(HERE, "..", "flow_matching")

MODES = ("lp_heuristic", "flowplace_v0", "flowplace_soft", "chipdiffusion", "lp_v0", "lp_v1", "none")
PLACEHOLDERS = ("lp_v0", "lp_v1")


def _flow_matching_import(name):
    # The FlowPlace and ChipDiffusion legalizers share legalization.py/guidance.py/utils.py with flow_matching
    # (legalizers/flowplace_soft and legalizers/chipdiffusion hold the same legalization and guidance code).
    if FLOW_MATCHING not in sys.path:
        sys.path.append(FLOW_MATCHING)
    return __import__(name)


def build_legalize_fn(cfg):
    """cfg: the `legalization` config as a dict. Returns None for mode none."""
    cfg = dict(cfg)
    mode = cfg.pop("mode", None)
    if mode in (None, "none", "None", ""):
        return None
    if mode in PLACEHOLDERS:
        raise NotImplementedError(f"legalizer '{mode}' is a placeholder and is not released yet")

    if mode == "lp_heuristic":
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from lp_heuristic import legalize_graph

        def legalize_fn(x, cond):
            return legalize_graph(x, cond, **cfg)
        return legalize_fn

    if mode in ("flowplace_soft", "scheduled"):
        legalization = _flow_matching_import("legalization")

        def legalize_fn(x, cond):
            return legalization.legalize(x, cond, **cfg)
        return legalize_fn

    if mode in ("chipdiffusion", "opt"):
        legalization = _flow_matching_import("legalization")

        def legalize_fn(x, cond):
            return legalization.legalize_opt(x, cond, **cfg)
        return legalize_fn

    if mode == "flowplace_v0":
        Legalizer = _flow_matching_import("hard_constraint_legalizer").Legalizer
        scores = {"w_reg": cfg.get("w_reg", 0.1), "w_dist": cfg.get("w_dist", 1.0)}

        def legalize_fn(x, cond):
            legalizer = Legalizer(cond=cond, grid_res=cfg.get("grid_res", 128), scores=scores, device=x.device,
                                  dtype=x.dtype, padding=cfg.get("padding", 0.001))
            batch = x.unsqueeze(0) if x.dim() == 2 else x
            out = batch.clone()
            for k in range(batch.shape[0]):  # Legalizer.run projects one sample at a time
                out[k] = legalizer.run(batch[k])[0]
            return out.reshape(x.shape), {}, {}
        return legalize_fn

    raise ValueError(f"unknown legalization.mode {mode!r}; choose one of {', '.join(MODES)}")
