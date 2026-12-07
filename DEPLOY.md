# Deploying the app on the course VM

Architecture: `browser → HTTPS (course proxy or Caddy) → Streamlit container → Gemini API`.
Uploaded books and chat history live in the Docker volume `app_data`.

## 0. Northeastern Pextra VM: how access works
The VM (`10.90.43.40`, Debian 13) is on a private network. Connect the **NEU VPN**
(GlobalProtect) first; SSH then hops through the bastion `pextra1.coe.neu.edu`.
`~/.ssh/config` on your Mac:
```
Host neu-bastion
    HostName pextra1.coe.neu.edu
    User bastion
    IdentityFile ~/.ssh/id_ed25519

Host 10.90.43.40
    User raushaan.s
    ProxyJump neu-bastion
    IdentityFile ~/.ssh/id_ed25519
```
Because of the bastion, the internet cannot reach the VM directly, so **Mode B (Caddy
HTTPS) is not possible**. For the `stair` subdomain, the course proxy must forward to a
port on the VM (Mode A, default 8501). Until then, view the app through an SSH tunnel (step 5).

## 1. Check what the VM allows (on the VM)
```bash
groups                                    # "sudo" in the list = admin rights
sudo -n true && echo "passwordless sudo"  # otherwise you need the sudo password
curl -sI https://pypi.org | head -1        # HTTP/2 200 = internet access
curl -sI https://generativelanguage.googleapis.com | head -1   # Gemini reachable
```
- sudo + internet -> **Path A (Docker)**, recommended
- internet but no sudo -> **Path B (no Docker)**
- no internet -> ask the course staff; the app needs PyPI (install) and the Gemini API

## 2. Get the code and configure (on the VM)
```bash
git clone https://github.com/Raushaan/stair-anydomain-llmops.git
cd stair-anydomain-llmops
cp .env.example .env && nano .env && chmod 600 .env   # GEMINI_API_KEY, APP_PASSWORD
```
(`git` missing and no sudo? download the code instead:
`curl -L https://github.com/Raushaan/stair-anydomain-llmops/archive/refs/heads/main.tar.gz | tar xz`
and `cd stair-anydomain-llmops-main`.)

## 3a. Path A: Docker (needs sudo)
```bash
bash deploy/setup_vm.sh    # installs Docker; then log out and back in once
bash deploy/update.sh      # builds, starts, waits for the health check
```
Restarts automatically after reboots (`restart: unless-stopped`).

## 3b. Path B: no Docker, no sudo
```bash
bash deploy/run_no_docker.sh start    # also: stop | status | logs
```
Installs `uv` and a Python environment in your home folder. Run `start` again after a
VM reboot.

## 4. Check it is running (on the VM)
`curl -s localhost:8501/_stcore/health` prints `ok`.

## 5. Open the app from your Mac (SSH tunnel)
With the VPN connected, in a Mac terminal (leave it open):
```bash
ssh -N -L 8501:localhost:8501 raushaan.s@10.90.43.40
```
Then browse to http://localhost:8501 (log in with your APP_PASSWORD).
Once the course proxy is set up for your subdomain, the app is at that address instead.

## 6. Update after code changes
Push from your Mac (`git push`), then on the VM: `git pull` and `bash deploy/update.sh`
(Path A) or `bash deploy/run_no_docker.sh start` (Path B).
Optional automatic deployment after CI passes: see `.github/workflows/deploy.yml`
(needs the VM to be reachable from the internet over SSH, which is not the case behind the
NEU bastion; deploy manually there).

## 7. Operate and monitor
| Task | Command (on the VM, in the project folder) |
|---|---|
| Status + health | `docker compose ps` |
| Live logs | `docker compose logs -f app` |
| Usage, latency, errors | the app's **Monitoring** tab (CSV export available) |
| Back up chat history | `docker compose cp app:/data/history.db ./history-backup.db` |
| Restart | `docker compose restart app` |
| Stop | `docker compose down` (data volumes are kept) |

## Troubleshooting
- `permission denied ... docker.sock`: log out and back in after `setup_vm.sh`.
- Health check never passes: `docker compose logs app` (often a missing `.env` value).
- `Could not resolve hostname pextra1.coe.neu.edu`: the VPN is not connected.
- Path B logs: `bash deploy/run_no_docker.sh logs`.
- "rate limit" messages in the app: the free Gemini quota; answers resume later.
- The app is slow to respond only when the fine-tuned STAIR model is enabled; it is off
  in this deployment (no GPU, and torch is not installed in the image).
