#!/usr/bin/env bash
# Exclusive GPU lease wrapper for 192.168.0.102 (dual RTX 3090).
# Usage: ./scripts/gpu-lock-102.sh "command to run on .102"
set -euo pipefail
CMD="${1:?usage: gpu-lock-102.sh '<remote command>'}"
exec ssh -o BatchMode=yes 192.168.0.102 "flock /tmp/q4x-gpu.lock bash -lc $(printf '%q' "$CMD")"
