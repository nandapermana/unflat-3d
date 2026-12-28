#!/usr/bin/env bash
# Author: nandapermana
# Adds a skeleton to a .glb:  rig.sh input.glb output.glb [more SkinTokens options, e.g. --num_beams 3 (less GPU memory)]
set -e
[ $# -ge 2 ] || { echo "usage: rig.sh input.glb output.glb [options]"; exit 1; }
in=$(realpath "$1"); out=$(realpath -m "$2"); shift 2
[ ! -e "$out" ] || { echo "already exists, not overwriting: $out"; exit 1; }
cd "${SKINTOKENS_DIR:?SKINTOKENS_DIR is not set}"; unset VIRTUAL_ENV
# ask ComfyUI (if it runs) to give the graphics card's memory back
curl -s -m 5 -X POST -H "Content-Type: application/json" -d '{"unload_models":true,"free_memory":true}' "${UNFLAT3D_API:-http://127.0.0.1:8188}/free" >/dev/null || true
sleep 3
limit=()
if command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
  limit=(systemd-run --user --scope -q --unit="unflat3d-rig-$$" -p MemoryMax="${RIG_RAM:-14G}" -p MemorySwapMax=0)
fi
exec "${limit[@]}" .venv/bin/python demo.py --input "$in" --output "$out" --use_transfer --num_beams 10 "$@"
