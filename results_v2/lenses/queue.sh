#!/bin/bash
# Sequential lens-fit queue (one job at a time on the 4 cores).
cd /home/user/jspace-chain-of-thought
export HF_HUB_DISABLE_PROGRESS_BARS=1
for spec in "Qwen/Qwen2.5-0.5B qwen2.5-0.5b" "Qwen/Qwen2.5-1.5B qwen2.5-1.5b" "HuggingFaceTB/SmolLM2-1.7B smollm2-1.7b" "allenai/OLMo-2-0425-1B olmo2-1b" "HuggingFaceTB/SmolLM2-360M smollm2-360m"; do
  set -- $spec
  out=results_v2/lenses/$2_r24.pt
  [ -f $out ] && continue
  .venv/bin/python -u -m jcot.fit_restricted --model $1 --n-prompts 24 --n-sketch 16 --batch 8 --vtypes digits,months --out $out > results_v2/lenses/$2_r24.log 2>&1
done
