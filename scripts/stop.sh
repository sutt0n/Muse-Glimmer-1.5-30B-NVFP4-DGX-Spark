#!/usr/bin/env bash
# Stop and remove the Muse Glimmer container. Model files, images and the compile cache stay.
set -uo pipefail
NAME=${NAME:-muse-glimmer}
if docker inspect "$NAME" >/dev/null 2>&1; then
  docker stop -t 30 "$NAME" >/dev/null && docker rm "$NAME" >/dev/null && echo "stopped $NAME"
else
  echo "$NAME not running"
fi
