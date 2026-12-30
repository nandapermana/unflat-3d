# Author: nandapermana
"""Installs ComfyUI, SkinTokens and the models, at the versions this project was made with. Whatever is already there is left alone."""
import os
import shutil
import subprocess

from .config import COMFY, HOME, LITE, PATCHES, SKINTOKENS
from .models import MODELS, download, missing

COMFY_REPO, COMFY_REV = "https://github.com/comfyanonymous/ComfyUI.git", "0044fea85e9e7d1bfadddbcae4140d52c21fbdcc"
GGUF_REPO, GGUF_REV = "https://github.com/city96/ComfyUI-GGUF.git", "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
SKIN_REPO, SKIN_REV = "https://github.com/VAST-AI-Research/SkinTokens.git", "273b691d35989d71cd17ff2895fdc735097b92d1"
CUDA = "https://download.pytorch.org/whl/"


def torch_for_driver():
    """The newest PyTorch that the NVIDIA driver can run."""
    smi = shutil.which("nvidia-smi") or shutil.which("/usr/lib/wsl/lib/nvidia-smi"); out = subprocess.run([smi, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout if smi else ""
    driver = int(out.split(".")[0]) if out.split(".")[0].strip().isdigit() else 999
    return ("2.15.0", "cu132") if driver >= 595 else ("2.14.1", "cu130") if driver >= 580 else ("2.14.1", "cu126")


def steps():
    """Everything that still has to be done, as (what, [commands or functions])."""
    todo, env = [], {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    sh = lambda *a, cwd=None: lambda: subprocess.run([str(x) for x in a], cwd=cwd, env=env, check=True)

    def clone(repo, rev, to, *more):
        """Into a folder next to it first, so an interrupted download is never mistaken for a finished one."""
        new = to.with_name(to.name + ".unflat3d-new")
        return [lambda: shutil.rmtree(new, ignore_errors=True), sh("git", "clone", "--filter=blob:none", "--no-checkout", repo, new), sh("git", "-C", new, "checkout", "--detach", rev), *(m(new) for m in more), lambda: new.rename(to)]

    pip = lambda home, *a: sh("uv", "pip", "install", "--python", home / ".venv/bin/python", *a, cwd=home)
    node = COMFY / "custom_nodes/ComfyUI-GGUF"

    if not COMFY.exists(): todo.append((f"Get ComfyUI -> {COMFY}", clone(COMFY_REPO, COMFY_REV, COMFY)))
    busy = COMFY / ".venv/unflat3d_busy"; fresh = not (COMFY / ".venv/bin/python").exists() or busy.exists()
    if not node.exists(): todo.append(("Get the ComfyUI-GGUF node", clone(GGUF_REPO, GGUF_REV, node) + ([] if fresh else [pip(COMFY, "-r", node / "requirements.txt")])))
    if fresh:
        version, build = torch_for_driver()
        todo.append(("Install the Python packages of ComfyUI", [
            sh("uv", "venv", "--allow-existing", "--python", "3.12", "--managed-python", COMFY / ".venv"), busy.touch,
            pip(COMFY, "torch==" + version, "torchvision", "torchaudio", "--index-url", CUDA + build),
            pip(COMFY, "-r", "requirements.txt", "-r", node / "requirements.txt"), busy.unlink]))
    if not SKINTOKENS.exists():
        todo.append((f"Get SkinTokens -> {SKINTOKENS}", clone(SKIN_REPO, SKIN_REV, SKINTOKENS,
            lambda new: sh("git", "-C", new, "apply", PATCHES / "skintokens.patch"), lambda new: lambda: shutil.copy(PATCHES / "flash_attn_interface.py", new))))
    half = SKINTOKENS / ".venv/unflat3d_busy"
    if not (SKINTOKENS / ".venv/bin/python").exists() or half.exists():
        todo.append(("Install SkinTokens and its model", [
            sh("uv", "venv", "--allow-existing", "--python", "3.11", SKINTOKENS / ".venv"), half.touch,
            pip(SKINTOKENS, "torch==2.7.0", "torchvision==0.22.0", "--index-url", CUDA + "cu128"),
            pip(SKINTOKENS, "-r", "requirements.txt", "scipy", "diffusers==0.35.*", "transformers==4.57.*", "bpy==4.5.*", "--find-links", "https://download.blender.org/pypi/bpy/"),
            sh(SKINTOKENS / ".venv/bin/python", "download.py", "--model", cwd=SKINTOKENS), half.unlink]))
    return todo


def setup(models=True, dry=False, lite=False):
    """lite = for a small computer or free Google Colab: models are downloaded when they are needed, see models.ensure()"""
    absent = [t for t in ("git", "uv", "curl") if not shutil.which(t)]
    if absent: raise RuntimeError(f"Install these first: {', '.join(absent)}")
    todo, files = steps(), missing() if models and not lite else []; size = sum(m[2] for m in files)
    for what, _ in todo: print("-", what)
    if files: print(f"- Download {len(files)} of {len(MODELS)} models, {size / 1e9:.1f} GB")
    if lite: print("- Lite mode: every model is downloaded when it is needed")
    if dry: return
    HOME.mkdir(parents=True, exist_ok=True)
    if lite and not LITE.exists(): LITE.write_text("[]")
    if models and not lite: LITE.unlink(missing_ok=True)
    if not todo and not files: print("Everything is already installed."); return
    place = COMFY if COMFY.exists() else HOME; free = shutil.disk_usage(place).free
    if free < size + (25e9 if todo else 0): raise RuntimeError(f"Not enough disk space at {place}: {free / 1e9:.0f} GB free, about {(size + (25e9 if todo else 0)) / 1e9:.0f} GB needed")
    for what, commands in todo:
        print(f"\n== {what}", flush=True)
        for c in commands: c()
    for m in files: print(f"\n== {m[0]} ({m[2] / 1e9:.1f} GB)", flush=True); download(*m)
    print("\nDone. Check it with: unflat-3d doctor")
