# Deploying the app on the course VM

Architecture: `browser → HTTPS (course proxy or Caddy) → Streamlit container → Gemini API`.
Uploaded books and chat history live in the Docker volume `app_data`.

## 0. What you need from the course
- VM address (IP or hostname) and your username; SSH access with your key
- How the subdomain reaches the VM:
  - **Mode A**: the course proxy gives you `https://<subdomain>...` and forwards to a port
    on your VM (ask which port; default here is 8501)
  - **Mode B**: the subdomain's DNS points straight at the VM and ports 80/443 are open;
    Caddy then serves HTTPS itself with a free Let's Encrypt certificate

## 1. Connect (on your Mac)
Add to `~/.ssh/config` (use the key you registered on the form):
```
Host stair-vm
    HostName <vm-address>
    User <your-username>
    IdentityFile ~/.ssh/id_ed25519_neu
```
Then `ssh stair-vm`.

## 2. One-time setup (on the VM)
```bash
git clone https://github.com/Raushaan/stair-anydomain-llmops.git
cd stair-anydomain-llmops
bash deploy/setup_vm.sh
exit                       # log out and back in so docker works without sudo
```

## 3. Configure (on the VM)
```bash
ssh stair-vm
cd stair-anydomain-llmops
cp .env.example .env
nano .env                  # GEMINI_API_KEY, APP_PASSWORD, and Mode A or Mode B settings
chmod 600 .env
```

## 4. Start
```bash
bash deploy/update.sh      # builds, starts, waits until the health check passes
```
- Mode A: open the URL the course gave you (or test with `curl -s localhost:8501/_stcore/health` → `ok`)
- Mode B: open `https://<your DOMAIN>` (the first visit can take ~30 s while the certificate is issued)

## 5. Update after code changes
Push from your Mac (`git push`), then on the VM: `bash deploy/update.sh`.
Optional automatic deployment after CI passes: see `.github/workflows/deploy.yml`
(needs the VM to be reachable from the internet over SSH).

## 6. Operate and monitor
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
- Mode B certificate errors: check that the DNS points at the VM (`dig +short <domain>`)
  and ports 80/443 are reachable; `docker compose logs caddy`.
- "rate limit" messages in the app: the free Gemini quota; answers resume later.
- The app is slow to respond only when the fine-tuned STAIR model is enabled; it is off
  in this deployment (no GPU, and torch is not installed in the image).
