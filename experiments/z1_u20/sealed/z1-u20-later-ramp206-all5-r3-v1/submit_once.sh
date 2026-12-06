#!/bin/bash
# Called from the verified remote stage, once per qualification or production batch.
set -euo pipefail
mode=${1:?preflight or train}
stage=$(pwd -P)
[[ $stage == /ceph/hpc/data/d2026d06-166-users/z1-u20-later-ramp206-all5-r3-v1 && ( $mode == preflight || $mode == train ) ]]
exec 9>.submission.lock
flock -w 15 9
if [[ -s job-$mode.txt ]]; then
  cat "job-$mode.txt"
  exit 0
fi
sha256sum --quiet -c sources.sha256
tag=u20fr206-later-ramp-train
[[ $mode != preflight ]] || tag=u20fr206-later-ramp-pre
existing=$(squeue -h --me -n "$tag" -o %A | sort -u)
if [[ -n $existing ]]; then
  echo "Found running submission $existing for $tag; inspect before recovering receipt" >&2
  exit 1
fi
limits=(--exclude=gn23,gn25,gn57 --account=d2026d06-166-users --partition=gpu --qos=normal --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --mem=32G)
if [[ $mode == preflight ]]; then
  more=(--time=01:40:00 --time-min=00:32:00)
  if [[ -n ${U20_PREFLIGHT_DEPENDENCY:-} ]]; then
    regex='^afterany:[0-9]+(_[0-9]+)?(\?afterany:[0-9]+(_[0-9]+)?)*$'
    [[ $U20_PREFLIGHT_DEPENDENCY =~ $regex ]] || { echo 'Invalid preflight afterany dependency' >&2; exit 1; }
    more+=(--dependency="$U20_PREFLIGHT_DEPENDENCY")
  fi
else
  test -s job-preflight.txt
  preflight=$(cat job-preflight.txt)
  state=$(sacct -nX -P -j "$preflight" -o State | head -1)
  case "$state" in
    COMPLETED) test -s PASS ;;
    PENDING|RUNNING|CONFIGURING|"") ;;
    *) echo "Refusing training dependency on preflight $preflight ($state)" >&2; exit 1 ;;
  esac
  count=$(wc -l < wave.tsv)
  [[ $count == 2 ]]
  more=(--dependency="afterok:$preflight" --kill-on-invalid-dep=yes --time=00:50:00 --time-min=00:22:00 --array=1%1)
fi
job=$(vega-submit "$stage" --parsable --job-name="$tag" "${limits[@]}" "${more[@]}" -- "$stage/run.sbatch" "$mode")
printf '%s\n' "$job" > "job-$mode.tmp"
mv "job-$mode.tmp" "job-$mode.txt"
echo "$job"
