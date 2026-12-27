#!/usr/bin/env bash
# Only the preflight warning. No launch, no change to the limit.
set -eu
cd "$(dirname "$0")/.."
bash -n scripts/cluster_start.sh
check=$(sed -n '/^if .*WORLD_SIZE.* -le 2 \]; then$/,/^fi$/p' scripts/cluster_start.sh)
[[ "$check" == *LOCKED_KIB* ]]
for WORLD_SIZE in 1 2 3 4; do
  for limit in 8192 unlimited; do
    out="$(export WORLD_SIZE limit; bash -c 'ulimit() { echo "$limit"; }
      '"$check")"
    if [[ "$limit" == 8192 && "$WORLD_SIZE" -le 2 ]]; then
      [[ "$out" == "WARN ulimit -l is 8192 KiB."*"--ulimit memlock=-1"*"LimitMEMLOCK=infinity"* ]]
    else
      [[ -z "$out" ]]
    fi
  done
done
echo "Drive memlock warning passed"
