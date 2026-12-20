#!/bin/bash
cd /home/user/jspace-chain-of-thought
export HF_HUB_DISABLE_PROGRESS_BARS=1
for spec in "Qwen/Qwen2.5-1.5B q15" "Qwen/Qwen2.5-0.5B q05" "HuggingFaceTB/SmolLM2-1.7B s17" "allenai/OLMo-2-0425-1B o1" "HuggingFaceTB/SmolLM2-360M s360"; do
  set -- $spec
  .venv/bin/python -u -m jcot.run_fm2 --model $1 --lens none --n 24 --behaviour-only --out results_v2/pilot_fm2/beh_$2 > results_v2/pilot_fm2/beh_$2.log 2>&1
done
