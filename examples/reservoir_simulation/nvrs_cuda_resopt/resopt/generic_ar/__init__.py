"""Generic autoregressive surrogate for any NVRS-CUDA case (see README section 'Generic surrogate').

eclio    readers for EGRID / INIT / UNRST / SMSPEC / UNSMRY and the deck's COMPDAT
dataset  NVRS runs -> scaled states, control maps, pair lists
model    FlowMap (grid-agnostic FNO increment map, no absolute time) and WellHead
train    python -m generic_ar.train --runs ... --deck ...
infer    python -m generic_ar.infer --model ... --run ... --deck ... [--times ...]
"""
