#!/usr/bin/env bash
# Puts the latest version of the code online.
set -euo pipefail
APP="$HOME/watch-this"
git -C "$APP" pull --ff-only
"$APP/.venv/bin/pip" install -q -r "$APP/deploy/requirements-server.txt"
sudo systemctl restart watchthis
echo "Updated."
