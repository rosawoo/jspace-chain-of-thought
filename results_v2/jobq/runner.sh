#!/bin/bash
# Sequential job queue: runs results_v2/jobq/pending/*.sh one at a time (name order), only when no
# other heavy jcot python process is running (prevents the OOM kills seen earlier).
cd /home/user/jspace-chain-of-thought
export HF_HUB_DISABLE_PROGRESS_BARS=1
while true; do
  while pgrep -f "python.* -m jcot\." >/dev/null || pgrep -f "pilot_fm2/beh.sh" >/dev/null; do sleep 10; done
  job=$(ls results_v2/jobq/pending/*.sh 2>/dev/null | head -n1)
  if [ -z "$job" ]; then sleep 10; continue; fi
  name=$(basename $job .sh)
  mv $job results_v2/jobq/running_$name.sh
  echo "$(date +%T) start $name" >> results_v2/jobq/runner.log
  bash results_v2/jobq/running_$name.sh > results_v2/jobq/done/$name.log 2>&1
  echo "$(date +%T) end $name rc=$?" >> results_v2/jobq/runner.log
  mv results_v2/jobq/running_$name.sh results_v2/jobq/done/$name.sh
done
