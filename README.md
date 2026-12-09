# WIDEPlace: Searching Wider with One-Step Generation for PPA-Aware Macro Placement

Anonymous implementation of the DAC'27 submission "WIDEPlace: Searching Wider with One-Step Generation for PPA-Aware
Macro Placement". The paper with its appendix is in [`paper/WIDEPlace_with_appendix.pdf`](paper/WIDEPlace_with_appendix.pdf)
(pages 1–7 are the submission, the appendix starts on page 8).

## Introduction

<p align="center">
    <img src="assets/overview.png" width="95%">
</p>

> Instead of refining one placement deeper, generate thousands of placements in one step each and spend accurate
> evaluation only on the promising ones.

A graph-conditioned one-step generator (improved MeanFlow, iMF) produces 1,024 legal placements per design in
0.4–1.9 minutes, each sample being legalized after generation. Budget-aware multi-stage screening, from
a learned PPA predictor to standard-cell placement and global routing, then picks the final placement. Under a common
one-hour generation limit, WIDEPlace achieves the best post-route WNS and TNS on seven of eight designs against five
placers, and screening recovers over 95% of the gain of routing every candidate at 4% of the cost.

<p align="center">
    <img src="assets/onestep.png" width="60%">
</p>

> One-step generation. (a) Flow matching follows the instantaneous velocity v over T steps, whereas iMF learns the
> average velocity u over an interval [r, t]. (b) A placement is then generated in a single forward pass.

## Directory Structure

* [flow_matching](flow_matching) contains the generator: model (`models.py`, `IMFPlacementModel`), graph networks,
  training and evaluation loops, legalization utilities and Hydra configs.
* [ppa_surrogate](ppa_surrogate) contains the PPA predictor used for the first screening stage: model, std-cell cluster
  proxy, training and prediction.
* [scripts](scripts) contains the entry points: generator training (`phase2/imf_continue_gp.py`, with the config
  composition in `phase1/remote_validation.py`) and candidate scoring with the predictor (`predictor/score_cands.py`).
* [checkpoints](checkpoints) stores the trained generator and the six checkpoints of the frozen predictor ensemble.
* [data](data) stores the released candidate pools, the DEF files of our placements in Table I and the training data
  of the PPA predictor.
* [legalizers](legalizers) contains the macro legalizers: LP_heuristic (`legalizers/lp_heuristic`), used for our
  results and the default legalization step of the pipeline, and unmodified copies of the baseline legalizers
  (FlowPlace V0 and soft, ChipDiffusion) for reference.
* [common](common) contains checkpointing, logging and metric helpers.

## Installation

Run the following commands to create and activate the conda environment (tested with Python 3.10, PyTorch 2.2.1 with
CUDA 11.8, PyTorch Geometric 2.4.0; the predictor additionally needs `scipy`, tested with 1.15.3):
```
conda env create -f environment.yaml
conda activate flowplace
```

## Quick Start

### One-Step Generation

Load the released generator (6.29M parameters, step 15,000):
```python
import sys, torch
from omegaconf import OmegaConf
sys.path[:0] = [".", "flow_matching"]
import models

cfg = OmegaConf.load("checkpoints/imf_g4p4_step15000_config.yaml")
cfg.model.device = "cuda" if torch.cuda.is_available() else "cpu"
model = models.get_model_class(cfg.family)(**cfg.model).to(cfg.model.device)
ckpt = torch.load("checkpoints/imf_g4p4_step15000.pt", map_location=cfg.model.device, weights_only=True)
model.load_state_dict(ckpt["model"], strict=True)
model.eval()
```
Each candidate is one forward pass from its own noise sample (`cfg.model.imf_sampling_steps = 1`, see
`flow_matching/configs/experiment/imf_raw.yaml`); the netlist graphs follow the FlowPlace data format.

### Training the Generator

The generator is trained on 40,000 synthetic placements (see [Training Data](#training-data)). The released weights
were obtained by continuing a 5k-step run to step 15,000 (graph batch 4, path batch 4, learning rate 3e-4, seed 61):
```
python scripts/phase2/imf_continue_gp.py --run-dir <new_run_dir> --resume <step_5000.ckpt> \
    --training-config checkpoints/imf_g4p4_step15000_config.yaml --expected-start-step 5000 \
    --target-step 15000 --graph-batch 4 --path-batch 4 --checkpoint-steps 10000,15000 --seed 61
```
The full resolved configuration of the training run is in `checkpoints/imf_g4p4_step15000_config.yaml`.

### PPA Predictor

The predictor is a frozen ensemble of six models with the same architecture (`model = macro`, `--prior-fixed`,
6,000 steps): `P1_v1_s{0,1,2}` are trained on the first labelled set and `P1_v2_s{0,1,2}` on the extended set of 6,229
GRT-labelled placements of 14 ChiPBench circuits; none of the test designs is used for training. Train one member with:
```
python -m ppa_surrogate.train2 --model macro --prior-fixed --data data/predictor/dataset --static data/predictor/static_v2 \
    --stdcell data/predictor/stdcell --out runs/P1_s0 --seed 0
```
The full resolved arguments of each member are in `checkpoints/predictor/*_config.json`. To score a pool of legal
placements (one `<design>.npz` per design in `IN_DIR`, format in the script's docstring), run:
```
python scripts/predictor/score_cands.py IN_DIR OUT --static-dir data/predictor/static_v2 --stdcell-dir data/predictor/stdcell \
    --names-dir data/predictor/dataset ariane133
```
The script checks the checkpoints against `checkpoints/predictor/SHA256SUMS` and writes the ensemble-averaged costs for
WL, WNS and TNS (lower is better), which screening ranks by their mean.

## Released Data

### Candidate Pools

[`data/candidates`](data/candidates) holds the 16,384 legalized candidates of each scale-up design (bp_fe,
swerv_wrapper, ariane133, bp), one `.npz` per design:

| key | shape | meaning |
|---|---|---|
| `names` | (N,) | macro instance names |
| `ll_dbu` | (16384, N, 2) int32 | lower-left corner of each macro in DBU |
| `dbu_per_um` | () | 2000 |
| `size_um` | (N, 2) | macro width and height |
| `die_um`, `core_um` | (4,) | die and core area (x0, y0, x1, y1) |

```python
import numpy as np
z = np.load("data/candidates/ariane133.npz")
ll_um = z["ll_dbu"] / z["dbu_per_um"]     # (16384, 132, 2)
```

### Placements of Table I

To facilitate reproduction, we provide the DEF files of our placements in Table I for `Ours`
([`data/table1_ours_def`](data/table1_ours_def)) and `Ours w/ multi-stage`
([`data/table1_ours_multistage_def`](data/table1_ours_multistage_def)), one folder per design, compressed with xz
(`xz -dk <file>.xz`). The six OpenROAD designs come as routed `6_final.def`; for mempool_tile and nvdla only the
post-placement `3_4_place_resized.def` was kept. `SHA256SUMS` and `SHA256SUMS_uncompressed` in each folder verify the
files. Macro locations are those produced by the OpenROAD flow, which snaps macros to its grid.

## Evaluation

All placements are evaluated with the same OpenROAD flow (NanGate45, fixed macros) on the six OpenROAD designs of
FlowPlace and on mempool_tile and nvdla from TILOS MacroPlacement; generation runs on one NVIDIA H200 GPU and 12 CPU
cores. Our flow follows the OpenROAD evaluation of FlowPlace.

## Training Data

* **Generator.** The synthetic data generation follows [ChipDiffusion](https://github.com/vint-1/chipdiffusion) and
  [FlowPlace](https://github.com/lamda-bbo/flowplace); please use their data generation scripts. The results of the
  current version are based on the synthetic dataset of FlowPlace, available on the
  [FlowPlace Release page](https://github.com/lamda-bbo/flowplace/releases).
* **PPA predictor.** [`data/predictor`](data/predictor) holds the training data of the predictor:
  * `dataset/`: the 6,229 GRT-labelled placements of the 14 ChiPBench training circuits, one `.pt` per circuit
    (`excluded.tsv` lists the placements dropped because their flow failed or timed out);
  * `static_v2/`: the static netlist features of the 20 designs (training circuits and scored designs);
  * `stdcell/`: the std-cell cluster proxy of the same 20 designs;
  * `v1_ids.json`: the sample ids of the first labelled set (3,511 placements, a subset of `dataset/`) used by
    `P1_v1_s{0,1,2}`;
  * `SHA256SUMS`: checksums of all files.

## Acknowledgement

This codebase builds on [FlowPlace](https://github.com/lamda-bbo/flowplace), and was developed with reference to
[ChipDiffusion](https://github.com/vint-1/chipdiffusion), [DREAMPlace](https://github.com/limbo018/DREAMPlace),
[OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) and MeanFlow / improved MeanFlow.
Files derived from FlowPlace keep their original authorship and license terms. We sincerely thank these works for their
open-source contributions.

## Citation

The citation will be added after the review.
