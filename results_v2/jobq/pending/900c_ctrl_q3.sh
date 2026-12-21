set -e
doms=$(.venv/bin/python jcot/eligible_domains.py q3)
echo "eligible: $doms"
if [ -z "$doms" ]; then exit 0; fi
.venv/bin/python -u -m jcot.opswap_feas --model Qwen/Qwen2.5-3B --dtype bfloat16 --domains $doms --n 16 --rels before,two_after,two_before --out results_v2/opswap_feas/q3.json
sel=$(.venv/bin/python jcot/choose_rel.py results_v2/opswap_feas/q3.json)
echo "transplant relation: $sel"
if [ "$sel" = "none" ]; then
  .venv/bin/python -u -m jcot.controls_fm2 --model Qwen/Qwen2.5-3B --dtype bfloat16 --domains $doms --parts A,B --out results_v2/controls/q3
else
  set -- $sel
  .venv/bin/python -u -m jcot.controls_fm2 --model Qwen/Qwen2.5-3B --dtype bfloat16 --domains $doms --rel $1 --rel-domains $2 --out results_v2/controls/q3
fi
