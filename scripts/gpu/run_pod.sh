#!/usr/bin/env bash
# Runs pre-registered addendum v3.7 (PREREG_v3.md) on one CUDA GPU, e.g. a RunPod pod.
#
# Start it from the pod's terminal (or as the pod's start command):
#   export GITHUB_TOKEN=...      # fine-grained token, contents: read/write on this repository only
#   curl -fsSL https://raw.githubusercontent.com/rosawoo/jspace-chain-of-thought/claude/zen-faraday-05qux7/scripts/gpu/run_pod.sh | bash
#
# What it does, in order (each step's log and results are pushed to branch $OUT_BRANCH as soon
# as the step ends, so nothing is lost if the pod stops):
#   0. environment setup and a GPU smoke test of every experiment script on a tiny model
#      (aborts the whole run if any script fails there);
#   1. GPU reproducibility check on Qwen2.5-1.5B (float32) against the committed CPU run;
#   2. core runs (screen, lens fit, bare cue, identity control, localisation) for each 7B model;
#   3. remaining addenda (v3.4, v3.5, v3.6, question use) for each 7B model;
#   4. CPU-side analyses of the new runs.
# When everything has been pushed, the pod removes itself (RUNPOD_POD_ID is set on RunPod);
# if a push failed it only stops, so /workspace is kept.  MAX_HOURS caps the run (default 30).
#
# Environment overrides (for testing): REPO_DIR (use an existing checkout, skip clone),
# PY (python), SKIP_SETUP=1, SMOKE_ONLY=1, JCOT_DEVICE (default cuda), SMOKE_MODEL, NO_PUSH=1,
# NO_STOP=1.
set -uo pipefail

REPO_URL=https://github.com/rosawoo/jspace-chain-of-thought
CODE_BRANCH=${CODE_BRANCH:-claude/zen-faraday-05qux7}
OUT_BRANCH=${OUT_BRANCH:-claude/zen-faraday-05qux7-gpu}
MAX_HOURS=${MAX_HOURS:-30}
export JCOT_DEVICE=${JCOT_DEVICE:-cuda}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export HF_HOME=${HF_HOME:-/workspace/hf}
export TOKENIZERS_PARALLELISM=false
SMOKE_MODEL=${SMOKE_MODEL:-Qwen/Qwen2.5-0.5B}
T_START=$(date +%s)

# ---------------------------------------------------------------- checkout
if [ -z "${REPO_DIR:-}" ]; then
  mkdir -p /workspace && cd /workspace
  if [ ! -d repo ]; then git clone --branch "$CODE_BRANCH" "$REPO_URL" repo || exit 1; fi
  REPO_DIR=/workspace/repo
fi
cd "$REPO_DIR" || exit 1
git config user.name "gpu-runner"; git config user.email "gpu-runner@users.noreply.github.com"
git checkout -B "$OUT_BRANCH" >/dev/null 2>&1
RUN=results_v2/gpu_run; mkdir -p $RUN
LOG=$RUN/pod.log; STATUS=$RUN/status.tsv; touch $STATUS
exec > >(tee -a $LOG) 2>&1
echo "=== start $(date -u +%FT%TZ) code=$(git rev-parse --short HEAD) device=$JCOT_DEVICE"

PUSH_OK=1
push() {   # commit everything new under results_v2 (*.pt is gitignored) and push
  [ "${NO_PUSH:-0}" = 1 ] && return 0
  git add -A results_v2 >/dev/null 2>&1
  git commit -qm "GPU run (v3.7): $1" >/dev/null 2>&1 || true
  if [ -z "${GITHUB_TOKEN:-}" ]; then echo "!! GITHUB_TOKEN not set: results stay in $REPO_DIR"; PUSH_OK=0; return 0; fi
  local url="https://x-access-token:${GITHUB_TOKEN}@github.com/rosawoo/jspace-chain-of-thought.git"
  for i in 1 2 3 4; do
    if git push -q "$url" "HEAD:refs/heads/$OUT_BRANCH" 2>/dev/null; then return 0; fi
    sleep $((2 ** i))
  done
  echo "!! push failed after 4 tries"; PUSH_OK=0
}

finish() {
  echo "=== end $(date -u +%FT%TZ) after $(( ($(date +%s) - T_START) / 60 )) min"
  push "end"
  if [ "${NO_STOP:-0}" != 1 ] && [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
    if [ "$PUSH_OK" = 1 ]; then runpodctl remove pod "$RUNPOD_POD_ID"; else runpodctl stop pod "$RUNPOD_POD_ID"; fi
  fi
}
trap finish EXIT

# push once at the start, so a missing or wrong token shows up before any GPU time is spent
echo "pod start" > $RUN/started.txt; push "start"
if [ "$PUSH_OK" != 1 ] && [ "${NO_PUSH:-0}" != 1 ]; then echo "!! cannot push results; stopping"; exit 1; fi

over_budget() { [ $(( $(date +%s) - T_START )) -gt $(( MAX_HOURS * 3600 )) ]; }

# step <name> <command...>: runs it, logs to $RUN/<name>.log, records rc, pushes
step() {
  local name=$1; shift
  if grep -qP "^$name\t0$" $STATUS; then echo "--- $name already done"; return 0; fi
  if over_budget; then echo "--- $name skipped: MAX_HOURS reached"; printf '%s\tskipped_budget\n' "$name" >> $STATUS; return 1; fi
  echo "--- $name start $(date -u +%T)"
  local t0=$(date +%s)
  bash -c "$*" > $RUN/$name.log 2>&1; local rc=$?
  printf '%s\t%s\n' "$name" "$rc" >> $STATUS
  echo "--- $name rc=$rc $(( $(date +%s) - t0 ))s"
  [ $rc -ne 0 ] && tail -n 30 $RUN/$name.log
  push "$name rc=$rc"
  return $rc
}

# ---------------------------------------------------------------- setup
if [ "${SKIP_SETUP:-0}" != 1 ]; then
  nvidia-smi || { echo "no GPU"; exit 1; }
  python3 -m venv --system-site-packages /workspace/venv
  PY=/workspace/venv/bin/python
  $PY -m pip install -q --upgrade pip
  $PY -c "import torch, sys; v=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if v>=(2,6) else 1)" \
    || $PY -m pip install -q "torch>=2.6"
  $PY -m pip install -q transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0 huggingface_hub==2.8.0 \
      accelerate==1.16.0 datasets==5.2.0 \
    || $PY -m pip install -q "transformers>=5.0" tokenizers safetensors huggingface_hub accelerate datasets
  $PY -m pip install -q numpy scipy scikit-learn \
      "jlens @ git+https://github.com/anthropics/jacobian-lens@581d398"
fi
PY=${PY:-/workspace/venv/bin/python}
$PY - <<'EOF' || exit 1
import torch, transformers, os
print("torch", torch.__version__, "transformers", transformers.__version__)
if os.environ["JCOT_DEVICE"] != "cpu":
    assert torch.cuda.is_available(); print("gpu", torch.cuda.get_device_name(0))
EOF
P="$PY -u -m"
CPU="env JCOT_DEVICE=cpu PYTHONPATH=. $PY -u"        # analyses run on CPU, as for the CPU runs

# ---------------------------------------------------------------- 0. smoke test (tiny model, tiny n)
S=results_v2/gpu_run/smoke; mkdir -p $S
SM="--model $SMOKE_MODEL --dtype float32"
smoke_ok=1
step smoke_fit   "$P jcot.fit_restricted $SM --n-prompts 2 --batch 4 --max-seq-len 64 --n-sketch 0 --vtypes months,letters --out $S/lens.pt" || smoke_ok=0
step smoke_bare  "$P jcot.run_fm2 $SM --lens $S/lens.pt --n 4 --d 4 --outputs EMIT --patch --patch-n 2 --domains months,letters --split test --style bare --out $S/bare" || smoke_ok=0
step smoke_scr   "$P jcot.run_fm2 $SM --lens none --n 4 --seed 1 --behaviour-only --no-cf --outputs EMIT,COMPOSE,LATE,LOOKUP --out $S/screen" || smoke_ok=0
step smoke_ana   "$CPU jcot/analyze_fm2.py $S/bare && $CPU jcot/defs_tokens.py $S/bare" || smoke_ok=0
step smoke_loc   "$P jcot.locate_fm2 $SM --n 4 --n-use 2 --out $S/locate" || smoke_ok=0
step smoke_rel   "$P jcot.relation_fm2 $SM --n 4 --n-use 2 --out $S/relation" || smoke_ok=0
step smoke_need  "$P jcot.need_fm2 $SM --n 4 --n-use 2 --out $S/need" || smoke_ok=0
step smoke_feas  "$P jcot.opswap_feas $SM --domains months,letters --n 4 --rels before,two_after,two_before --out $S/feas.json" || smoke_ok=0
step smoke_ctrl  "$P jcot.controls_fm2 $SM --n 4 --n-use 2 --rel before --rel-domains months --out $S/controls" || smoke_ok=0
step smoke_qu    "$P jcot.question_use $SM --n 4 --out $S/qu" || smoke_ok=0
if [ $smoke_ok != 1 ]; then echo "!! smoke test failed; stopping before any real run"; exit 1; fi
[ "${SMOKE_ONLY:-0}" = 1 ] && exit 0

# ---------------------------------------------------------------- 1. reproducibility check
G=results_v2/gpu_check/q15
step check_fit  "$P jcot.fit_restricted --model Qwen/Qwen2.5-1.5B --n-prompts 24 --batch 8 --max-seq-len 128 --n-sketch 0 --vtypes months,letters --out results_v2/lenses/gpu_qwen2.5-1.5b_ml24.pt"
step check_bare "$P jcot.run_fm2 --model Qwen/Qwen2.5-1.5B --dtype float32 --lens results_v2/lenses/gpu_qwen2.5-1.5b_ml24.pt --n 64 --d 4 --outputs EMIT --patch --patch-n 32 --domains months,letters --split test --style bare --out $G"
step check_cmp  "$CPU jcot/analyze_fm2.py $G && $CPU jcot/gpu_check.py results_v2/bare/q15 $G results_v2/gpu_check/q15_check.json"

# ---------------------------------------------------------------- 2. core runs
core() {  # tag model
  local t=$1 m=$2 M="--model $2 --dtype bfloat16"
  step ${t}_screen "$P jcot.run_fm2 $M --lens none --n 24 --seed 1 --behaviour-only --no-cf --outputs EMIT,COMPOSE,LATE,LOOKUP --out results_v2/screen/$t"
  step ${t}_fit    "$P jcot.fit_restricted $M --n-prompts 24 --batch 6 --max-seq-len 128 --n-sketch 0 --vtypes months,letters --out results_v2/lenses/${t}_ml24.pt"
  step ${t}_bare   "$P jcot.run_fm2 $M --lens results_v2/lenses/${t}_ml24.pt --n 64 --d 4 --outputs EMIT --patch --patch-n 32 --domains months,letters --split test --style bare --out results_v2/bare/$t"
  step ${t}_copy   "$P jcot.run_fm2 $M --lens results_v2/lenses/${t}_ml24.pt --n 64 --d 4 --outputs EMIT --domains months,letters --split test --style copy --out results_v2/copy/$t"
  step ${t}_ana    "for r in bare copy; do $CPU jcot/analyze_fm2.py results_v2/\$r/$t > results_v2/\$r/$t/analyze.log 2>&1 && $CPU jcot/defs_tokens.py results_v2/\$r/$t > results_v2/\$r/$t/defs_tokens.log 2>&1 && $CPU jcot/probe_need.py results_v2/\$r/$t > results_v2/\$r/$t/probe.log 2>&1 || exit 1; done"
  step ${t}_loc    "$P jcot.locate_fm2 $M --out results_v2/locate/$t"
}
rest() {  # tag model
  local t=$1 m=$2 M="--model $2 --dtype bfloat16"
  step ${t}_rel  "$P jcot.relation_fm2 $M --out results_v2/relation/$t"
  step ${t}_need "$P jcot.need_fm2 $M --out results_v2/need/$t"
  step ${t}_ctrl "set -e
doms=\$($CPU jcot/eligible_domains.py $t); echo \"eligible: \$doms\"
if [ -z \"\$doms\" ]; then exit 0; fi
$P jcot.opswap_feas $M --domains \$doms --n 16 --rels before,two_after,two_before --out results_v2/opswap_feas/$t.json
sel=\$($CPU jcot/choose_rel.py results_v2/opswap_feas/$t.json); echo \"transplant relation: \$sel\"
if [ \"\$sel\" = none ]; then $P jcot.controls_fm2 $M --domains \$doms --parts A,B --out results_v2/controls/$t
else set -- \$sel; $P jcot.controls_fm2 $M --domains \$doms --rel \$1 --rel-domains \$2 --out results_v2/controls/$t; fi"
  step ${t}_qu   "$P jcot.question_use $M --n 96 --out results_v2/question_use/$t"
}
core q7 Qwen/Qwen2.5-7B
core o7 allenai/OLMo-2-1124-7B
rest q7 Qwen/Qwen2.5-7B
rest o7 allenai/OLMo-2-1124-7B

# ---------------------------------------------------------------- 4. analyses
step review "$CPU jcot/review_analyses.py q7,o7"
step versions "$PY -c \"import torch, transformers, json, huggingface_hub as h; print(json.dumps(dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, revisions={m: h.model_info(m).sha for m in ['Qwen/Qwen2.5-7B','allenai/OLMo-2-1124-7B','Qwen/Qwen2.5-1.5B']})))\" > results_v2/gpu_run/versions.json"
echo "=== all steps done"
