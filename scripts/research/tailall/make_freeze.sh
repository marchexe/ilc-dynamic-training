#!/bin/sh
# Writes configs/prepared/tailall/FREEZE.sha256 (paths relative to the repository root).
set -eu
cd "$(dirname "$0")/../../.."
{
  ls configs/prepared/tailall/protocol.json configs/prepared/tailall/data_config.w_is.yaml \
     configs/prepared/tailall/data-manifest.json configs/prepared/tailall/env-weaver-installed.sha256 \
     configs/prepared/tailall/review/PREDISPATCH_REVIEW.md configs/prepared/tailall/review/PREDISPATCH_REVIEW_REV2.md \
     configs/prepared/tailall/review/RESPONSE.md \
     configs/prepared/tail-800k-stage1/MARGIN.md explore/20261206/tailall/loader_sim.json \
     explore/20261206/tailall/dupcheck/verify_fullpath.json explore/20261206/tailall/dupcheck/recheck.py
  ls configs/prepared/tailselect/protocol.json configs/prepared/tailselect/data-manifest.json \
     scripts/research/tailselect/build.py scripts/research/tailselect/readout.py \
     explore/20261206/tailselect/dupcheck/verify_fullpath.json
  ls configs/prepared/tailall/runs/*.yaml
  ls networks/tailcampaign_part.py networks/pretrained_sgv_particle_transformer.py
  ls checkpoints/pretrained/ilc_nnqq_sgvnew_3cat_cut/data_config.auto.yaml \
     checkpoints/pretrained/ilc_nnqq_sgvnew_3cat_cut/net_epoch-17_state.pt \
     checkpoints/pretrained/ilc_nnqq_sgvnew_3cat_cut/net_epoch-17_optimizer.pt
  ls configs/experiments/sel1m_standard_part.yaml configs/experiments/foundation_fixed_lr_50epochs.yaml \
     configs/experiments/foundation_fixed_lr_20epochs.yaml configs/research/gpu-policy.json
  ls explore/20261204/tail-campaign/withheld/manifest.json explore/20261204/tail-campaign/withheld/verify.json \
     explore/20261205/hardbg/pool/manifest.json explore/20261205/hardbg/pool/verify.json
  ls tests/test_tailall_build.py tests/test_tailall_readout.py tests/helpers.py
  ls scripts/research/tailall/*.py scripts/research/tailall/start.sh scripts/research/tail_campaign/stage.py \
     scripts/research/hardbg/build_enriched.py scripts/research/p3_head/extract.py
  ls scripts/research/measurement/*.py scripts/research/gpu/*.py scripts/research/monitor/withheld.py \
     scripts/research/explore/tailgap_slices.py scripts/research/hygiene/env_fingerprint.py
  find scripts/training -name "*.py" | sort
} | sort -u | xargs sha256sum > configs/prepared/tailall/FREEZE.sha256
wc -l < configs/prepared/tailall/FREEZE.sha256
