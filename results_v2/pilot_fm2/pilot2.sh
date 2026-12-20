#!/bin/bash
cd /home/user/jspace-chain-of-thought
export HF_HUB_DISABLE_PROGRESS_BARS=1
while kill -0 4844
4847 2>/dev/null; do sleep 15; done
.venv/bin/python -m jcot.partial_to_lens results_v2/lenses/qwen2.5-1.5b_r24.pt.partial Qwen/Qwen2.5-1.5B digits,months results_v2/pilot_fm2/q15_lens4.pt > results_v2/pilot_fm2/pilot2.log 2>&1
.venv/bin/python -u -m jcot.run_fm2 --model Qwen/Qwen2.5-1.5B --lens results_v2/pilot_fm2/q15_lens4.pt --domains months --outputs EMIT --n 32 --patch --out results_v2/pilot_fm2/read_q15 >> results_v2/pilot_fm2/pilot2.log 2>&1
