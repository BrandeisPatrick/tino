#!/bin/bash
# One repeat of the first 200 steps of the label recipe's seed 2, the start that collapsed on the cloud (log/journal.md,
# December 25). Read the results with scripts/collapse_probe.py. About 20 minutes in bf16, 42 in fp32.
#   bash scripts/collapse_probe.sh collapse-probe-bf16-m1002 dtype=bfloat16 mask_seed=1002
#   bash scripts/collapse_probe.sh collapse-probe-fp32-m1002 mask_seed=1002
# UNFINISHED: masks 3002 and 4002 were never run in fp32. The rule set beforehand was already decided without them.
cd "$(dirname "$0")/.." || exit 1
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 MALLOC_CONF=thp:always,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1,oversize_threshold:0
name=$1; shift
nice -n 5 .venv/bin/python -W ignore scripts/train_torch.py --config configs/tino-adapter.json --no-sync --stop-after 200 \
  --set name="$name" seed=2 eval_token_budget=2048 torch_grad_checkpoint=true mlx_start=true "$@"
echo "[probe] $name exit $?"
unset LD_PRELOAD
rm -rf checkpoints/*-"$name"  # the state after 200 steps is of no further use
