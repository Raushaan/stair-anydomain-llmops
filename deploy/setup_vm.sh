#!/usr/bin/env bash
# One-time setup (needs sudo): Docker Engine + Compose plugin from Docker's official
# repository. Works on Debian (incl. 13 "trixie") and Ubuntu. Falls back to the
# distribution's own packages if Docker's repository is unavailable.
# Firewall changes only if asked: ENABLE_UFW=1 bash deploy/setup_vm.sh
set -euo pipefail
. /etc/os-release                      # ID=debian|ubuntu, VERSION_CODENAME=trixie|noble...
sudo apt-get update
sudo apt-get install -y ca-certificates curl git

install_official() {
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL "https://download.docker.com/linux/${ID}/gpg" -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/${ID} ${VERSION_CODENAME} stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
}
install_distro() {
  sudo rm -f /etc/apt/sources.list.d/docker.list
  sudo apt-get update
  sudo apt-get install -y docker.io docker-compose
}
install_official || { echo "Docker's repository failed; using ${ID}'s packages"; install_distro; }

sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
if [ "${ENABLE_UFW:-0}" = "1" ]; then
  sudo apt-get install -y ufw
  sudo ufw allow OpenSSH && sudo ufw allow 8501/tcp && sudo ufw --force enable
fi
docker --version
docker compose version 2>/dev/null || docker-compose version
echo "Done. Log out and back in once so 'docker' works without sudo."
