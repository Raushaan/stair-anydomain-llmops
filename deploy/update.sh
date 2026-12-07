#!/usr/bin/env bash
# Pull the latest code from GitHub and redeploy. Run on the VM from the project folder.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] || { echo "missing .env (copy .env.example and fill it in)"; exit 1; }
git pull --ff-only
docker compose up -d --build
echo "waiting for the app to become healthy..."
for i in $(seq 1 30); do
  status=$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q app)" 2>/dev/null || echo starting)
  [ "$status" = "healthy" ] && { echo "app is healthy"; docker compose ps; exit 0; }
  sleep 5
done
echo "app did not become healthy; recent logs:"; docker compose logs --tail 50 app; exit 1
