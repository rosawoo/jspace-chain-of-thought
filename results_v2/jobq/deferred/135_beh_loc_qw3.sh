.venv/bin/python -u -m jcot.run_fm2 --model Qwen/Qwen3-1.7B-Base --dtype float32 --lens none --behaviour-only --n 64 --d 4 --outputs EMIT --domains months,letters --split test --style bare --out results_v2/bare_beh/qw3
.venv/bin/python -u -m jcot.locate_fm2 --model Qwen/Qwen3-1.7B-Base --dtype float32 --out results_v2/locate/qw3
