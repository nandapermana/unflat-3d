# Author: nandapermana
"""Where everything lives. Every place can be changed with an environment variable."""
import os
from pathlib import Path


def _place(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


HOME = _place("UNFLAT3D_HOME", Path.home() / ".local/share/unflat-3d")
COMFY = _place("COMFYUI_DIR", HOME / "ComfyUI")
SKINTOKENS = _place("SKINTOKENS_DIR", HOME / "SkinTokens")
API = (os.environ.get("UNFLAT3D_API") or "http://127.0.0.1:8188").rstrip("/")

OUT, CACHE, LOG = COMFY / "output", HOME / "cache", HOME / "comfyui.log"
LITE = HOME / "lite.json"      # exists after "setup --lite": the models that lite mode downloaded itself, the only ones it may delete
PACKAGE = Path(__file__).resolve().parent
SCRIPTS, PATCHES = PACKAGE / "scripts", PACKAGE / "patches"


def script_env():
    """What the shell scripts need to know."""
    small = {"COMFY_CACHE_RAM": "3"} if LITE.exists() else {}
    return {**small, **os.environ, "COMFYUI_DIR": str(COMFY), "SKINTOKENS_DIR": str(SKINTOKENS), "UNFLAT3D_API": API}
