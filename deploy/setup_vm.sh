#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 VM: Docker, Compose, git.
# Firewall changes only if you ask for them: ENABLE_UFW=1 bash deploy/setup_vm.sh
set -euo pipefail
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2 git
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
if [ "${ENABLE_UFW:-0}" = "1" ]; then
  sudo ufw allow OpenSSH          # keep SSH open before enabling the firewall
  sudo ufw allow 80/tcp
  sudo ufw allow 443/tcp
  sudo ufw allow 8501/tcp
  sudo ufw --force enable
fi
docker --version && docker compose version
echo "Done. Log out and back in once so 'docker' works without sudo."
