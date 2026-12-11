# Legalizers

Select the legalizer with `legalizer@_global_=<name>` (configs in `flow_matching/configs/legalizer/`, dispatch in
`select_legalizer.py`):

| name | folder | |
|---|---|---|
| `lp_heuristic` | `lp_heuristic/` | default |
| `flowplace_v0` | `flowplace_v0/` | baseline legalizer (FlowPlace hard projection) |
| `flowplace_soft` | `flowplace_soft/` | baseline legalizer (FlowPlace soft legalizer) |
| `chipdiffusion` | `chipdiffusion/` | baseline legalizer (ChipDiffusion) |
| `lp_v0`, `lp_v1` | | placeholders, to be released |
| `none` | | no legalization |

The baseline legalizers are copies of the code of FlowPlace and ChipDiffusion and keep their authorship and license
terms.
