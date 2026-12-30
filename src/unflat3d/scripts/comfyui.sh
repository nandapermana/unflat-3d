#!/usr/bin/env bash
# Author: nandapermana
# Starts ComfyUI on this computer only, without letting it use up all memory.
#   --cache-ram 8            drops finished models once less than 8 GB is free (COMFY_CACHE_RAM changes it)
#   --disable-pinned-memory  does not lock RAM for GPU transfers
#   COMFY_RAM=18G            changes the memory limit (needs systemd; without it there is no limit)
# Extra arguments go to ComfyUI.
set -e
cd "${COMFYUI_DIR:?COMFYUI_DIR is not set}"
python=.venv/bin/python
[ -x "$python" ] || { echo "No Python environment in $COMFYUI_DIR/.venv. Run: unflat-3d setup"; exit 1; }
port=$(printf '%s' "${UNFLAT3D_API:-http://127.0.0.1:8188}" | grep -oE '[0-9]+$' || echo 8188)

# Python headers for Triton. Without them Direct3D-V3 still works, but is many times slower.
headers=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
[ -f "$headers/Python.h" ] && export CPATH="$headers${CPATH:+:$CPATH}"

echo 1000 2>/dev/null >/proc/self/oom_score_adj || true      # when memory runs out, ComfyUI is stopped and not the notebook; it is started again by itself
limit=()
if command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
  limit=(systemd-run --user --scope -q --unit="unflat3d-comfyui-$$" -p MemoryMax="${COMFY_RAM:-16G}" -p MemorySwapMax=0)
fi
exec "${limit[@]}" "$python" main.py --listen 127.0.0.1 --port "$port" --disable-pinned-memory --cache-ram "${COMFY_CACHE_RAM:-8}" "$@"
