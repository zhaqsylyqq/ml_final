#!/usr/bin/env bash
# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# image -> k3s cluster in docker -> terraform. works on our laptop (git bash) and in CI
# needs docker and k3d. run: bash deploy/up.sh   delete all: k3d cluster delete odometer
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")"
here=$(pwd -W 2>/dev/null || pwd)
image=ghcr.io/zhaqsylyqq/ml_final
tag=${1:-local}
node=k3d-odometer-server-0

# compose and k3s together dont fit in 6 GB of memory, docker can hang
docker compose -f ../docker-compose.yml stop

k3d cluster list odometer >/dev/null 2>&1 || {
  rm -f terraform/terraform.tfstate*   # state of the old cluster
  k3d cluster create --config k3d.yaml --kubeconfig-update-default=false --kubeconfig-switch-context=false
}
k3d cluster start odometer
docker update --restart=no $node k3d-odometer-serverlb >/dev/null   # it must not start together with docker
docker image inspect "$image:$tag" >/dev/null 2>&1 || docker tag kolesa-app "$image:$tag"
for i in "$image:$tag" postgres:16-alpine; do
  docker image inspect "$i" >/dev/null 2>&1 || docker pull -q "$i"
  docker save "$i" | docker exec -i $node ctr -n k8s.io images import --platform linux/amd64 - >/dev/null
done

# terraform works inside the docker network, so ports of the laptop dont matter
k3d kubeconfig get odometer | sed "s#server: https://.*#server: https://$node:6443#" > kubeconfig-docker
tf="docker run --rm --network k3d-odometer -v $here:/deploy -w /deploy/terraform hashicorp/terraform:1.10.5"
$tf init -input=false -no-color >/dev/null
$tf apply -input=false -no-color -auto-approve -var kubeconfig=/deploy/kubeconfig-docker -var image_tag="$tag"
docker exec $node kubectl -n odometer get pods,hpa,ingress
echo "open http://localhost:8080"
