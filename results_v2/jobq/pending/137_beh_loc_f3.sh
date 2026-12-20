.venv/bin/python -u -m jcot.run_fm2 --model tiiuae/Falcon3-3B-Base --dtype bfloat16 --lens none --behaviour-only --n 64 --d 4 --outputs EMIT --domains months,letters --split test --style bare --out results_v2/bare_beh/f3
.venv/bin/python -u -m jcot.locate_fm2 --model tiiuae/Falcon3-3B-Base --dtype bfloat16 --out results_v2/locate/f3
