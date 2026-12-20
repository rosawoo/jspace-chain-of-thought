set -e
mkdir -p results_v2/bench
for m in restricted full compare; do .venv/bin/python -u -m jcot.bench_restricted --model Qwen/Qwen2.5-0.5B --mode $m --threads 4 --out results_v2/bench; done
