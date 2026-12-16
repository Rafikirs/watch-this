#!/usr/bin/env bash
# Installs watch-this on a fresh Ubuntu server (made for Oracle Cloud Always Free, ARM or x86).
#   bash setup.sh watchthis.duckdns.org
# Run it again at any time: it only redoes what is missing.
# What it sets up: the code, Python, the site as a service that restarts by itself,
# free HTTPS (Caddy + Let's Encrypt), the open ports and the DuckDNS address update.
set -euo pipefail

DOMAIN="${1:?usage: bash setup.sh <name>.duckdns.org}"
SUBDOMAIN="${DOMAIN%%.duckdns.org}"
APP="$HOME/watch-this"
REPO="https://github.com/Rafikirs/watch-this.git"
USER_NAME="$(id -un)"

echo "==> System packages"
sudo apt-get update -q
sudo apt-get install -y -q git curl python3-venv python3-pip debian-keyring debian-archive-keyring apt-transport-https gnupg

echo "==> Caddy (web server with automatic HTTPS)"
if ! command -v caddy >/dev/null; then
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | sudo gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt | sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
  sudo apt-get update -q
  sudo apt-get install -y -q caddy
fi

echo "==> Open ports 80 and 443 in the server firewall"
# Oracle's Ubuntu images block everything except SSH: allow the web ports before that rule.
for port in 80 443; do
  sudo iptables -C INPUT -p tcp --dport "$port" -m state --state NEW -j ACCEPT 2>/dev/null \
    || sudo iptables -I INPUT 1 -p tcp --dport "$port" -m state --state NEW -j ACCEPT
done
if command -v netfilter-persistent >/dev/null; then sudo netfilter-persistent save; fi

echo "==> Code"
if [ -d "$APP/.git" ]; then git -C "$APP" pull --ff-only; else git clone "$REPO" "$APP"; fi
mkdir -p "$APP/data"

echo "==> Python packages"
[ -d "$APP/.venv" ] || python3 -m venv "$APP/.venv"
"$APP/.venv/bin/pip" install -q --upgrade pip
"$APP/.venv/bin/pip" install -q -r "$APP/deploy/requirements-server.txt"

echo "==> Secrets (.env, stays on the server only)"
if [ ! -f "$APP/.env" ]; then
  read -rsp "TMDB API key (paste it, nothing is shown; Enter to skip): " tmdb; echo
  umask 077
  { [ -n "$tmdb" ] && echo "TMDB_API_KEY=$tmdb"; } > "$APP/.env" || true
  umask 022
fi

echo "==> DuckDNS: keep $DOMAIN pointing at this server"
mkdir -p "$HOME/duckdns"
if [ ! -f "$HOME/duckdns/duck.sh" ]; then
  read -rsp "DuckDNS token (shown on duckdns.org once logged in): " token; echo
  umask 077
  printf '#!/bin/sh\ncurl -fsS "https://www.duckdns.org/update?domains=%s&token=%s&ip=" -o %s/duckdns/duck.log\n' \
    "$SUBDOMAIN" "$token" "$HOME" > "$HOME/duckdns/duck.sh"
  chmod 700 "$HOME/duckdns/duck.sh"
  umask 022
fi
"$HOME/duckdns/duck.sh"
echo "    DuckDNS answer: $(cat "$HOME/duckdns/duck.log") (OK = good)"
( crontab -l 2>/dev/null | grep -v duckdns/duck.sh; echo "*/5 * * * * $HOME/duckdns/duck.sh >/dev/null 2>&1" ) | crontab -

echo "==> Site service (starts at boot, restarts if it stops)"
sudo tee /etc/systemd/system/watchthis.service >/dev/null <<UNIT
[Unit]
Description=watch-this
After=network-online.target
Wants=network-online.target

[Service]
User=$USER_NAME
WorkingDirectory=$APP
Environment=FASTEMBED_CACHE_PATH=$HOME/.cache/fastembed
ExecStart=$APP/.venv/bin/uvicorn watchthis.app:app --host 127.0.0.1 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now watchthis
sudo systemctl restart watchthis

echo "==> HTTPS address"
sudo tee /etc/caddy/Caddyfile >/dev/null <<CADDY
$DOMAIN {
	encode gzip
	reverse_proxy 127.0.0.1:8000
}
CADDY
sudo systemctl enable --now caddy
sudo systemctl reload caddy

echo
if [ -f "$APP/data/model/style.npz" ]; then
  echo "==> Loading the data (the first time also downloads the text model, ~1 minute)"
  for _ in $(seq 1 60); do curl -fs http://127.0.0.1:8000/api/status >/dev/null && break; sleep 3; done
  curl -s http://127.0.0.1:8000/api/status; echo
  echo "Done: https://$DOMAIN"
else
  echo "Installed. The data is still missing: send data.tgz from your computer, then run:"
  echo "    bash ~/watch-this/deploy/load-data.sh"
fi
