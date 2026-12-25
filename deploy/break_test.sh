#!/usr/bin/env bash
# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# requests go all the time, and we kill one copy of the API and then update all copies
# it fails if one request is lost
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")"
k="docker exec -i k3d-odometer-server-0 kubectl -n odometer"

$k rollout status deploy/api --timeout=120s
# in a new cluster there is one copy first, the autoscaler adds the second one a bit later
for _ in $(seq 1 40); do
  ready=$($k get deploy api -o jsonpath='{.status.readyReplicas}')
  [ "${ready:-0}" -ge 2 ] && break
  sleep 3
done
echo "copies of the API: $ready"
$k exec -i deploy/web -- python - "${1:-75}" 2 < cluster_test.py > test.log 2>&1 &
sleep 5
pod=$($k get pod -l app=api -o jsonpath='{.items[0].metadata.name}')
echo "kill $pod"
$k delete pod "$pod" --force --grace-period=0
sleep 15
echo "update all copies"
$k rollout restart deploy/api
$k rollout status deploy/api --timeout=150s
wait
$k get hpa,pods
cat test.log
grep -q "errors 0," test.log && grep -q "closed for the web pod: ok" test.log
