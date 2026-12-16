#!/usr/bin/env bash
# Unpacks ~/data.tgz (sent from your computer) into the site and restarts it.
set -euo pipefail
APP="$HOME/watch-this"
tar -xzf "$HOME/data.tgz" -C "$APP"
sudo systemctl restart watchthis
echo "Loading the data (the first time also downloads the text model, ~1 minute)…"
for _ in $(seq 1 60); do curl -fs http://127.0.0.1:8000/api/status >/dev/null && break; sleep 3; done
curl -s http://127.0.0.1:8000/api/status; echo
curl -s http://127.0.0.1:8000/api/series/status; echo
rm -f "$HOME/data.tgz"
echo "Done."
