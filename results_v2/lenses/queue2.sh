#!/bin/bash
# resume the Qwen2.5-1.5B fit (killed by OOM at prompt 4; resumes from .partial) after queue.sh
while kill -0 4084 2>/dev/null; do sleep 30; done
.venv/bin/python -u -m jcot.fit_restricted --model Qwen/Qwen2.5-1.5B --n-prompts 24 --n-sketch 16 --batch 8 --vtypes digits,months --out results_v2/lenses/qwen2.5-1.5b_r24.pt >> results_v2/lenses/qwen2.5-1.5b_r24.log 2>&1
