set -e
doms=$(.venv/bin/python jcot/eligible_domains.py q15)
echo "eligible: $doms"
if [ -z "$doms" ]; then exit 0; fi
.venv/bin/python -u -m jcot.opswap_feas --model Qwen/Qwen2.5-1.5B --dtype float32 --domains $doms --n 16 --rels before,two_after,two_before --out results_v2/opswap_feas/q15.json
sel=$(.venv/bin/python jcot/choose_rel.py results_v2/opswap_feas/q15.json)
echo "transplant relation: $sel"
if [ "$sel" = "none" ]; then
  .venv/bin/python -u -m jcot.controls_fm2 --model Qwen/Qwen2.5-1.5B --dtype float32 --domains $doms --parts A,B --out results_v2/controls/q15
else
  set -- $sel
  .venv/bin/python -u -m jcot.controls_fm2 --model Qwen/Qwen2.5-1.5B --dtype float32 --domains $doms --rel $1 --rel-domains $2 --out results_v2/controls/q15
fi
