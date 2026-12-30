# Author: nandapermana
"""The unflat-3d command."""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__, config


def character_name(text):
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    if not name: raise RuntimeError("Give the character a name with --name, using letters or numbers.")
    return name


def existing(path, what="File"):
    p = Path(path).expanduser()
    if not p.is_file(): raise RuntimeError(f"{what} not found: {p}")
    return p.resolve()


def bring_in(image, name):
    """Puts the drawing where ComfyUI can read it: upright, on white, at most 1600 pixels."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(existing(image, "Picture"))).convert("RGBA")
    if min(im.size) < 256: raise RuntimeError("The picture must be at least 256 pixels wide and high.")
    im.thumbnail((1600, 1600)); clean = Image.new("RGB", im.size, "white"); clean.paste(im, mask=im.getchannel("A"))
    f = config.COMFY / "input/unflat3d" / f"{name}.png"; f.parent.mkdir(parents=True, exist_ok=True); clean.save(f); return f"unflat3d/{name}.png"


def ready():
    if not (config.COMFY / "main.py").exists(): raise RuntimeError(f"ComfyUI is not in {config.COMFY}. Run: unflat-3d setup")


def draw(a):
    from . import pipeline
    ready(); name = character_name(a.name or Path(a.image).stem); image = bring_in(a.image, name)
    figs, lacks, half = pipeline.figurines(image, name, a.seeds, a.style); print("\nFigurines:")
    for i, f in enumerate(figs): print(f"  {i + 1}. {f}" + (f"   (missing: {', '.join(lacks[i])})" if lacks and lacks[i] else ""))
    if half: print("The drawing shows only the upper body. Add --half to leave the legs out.")
    return image, figs, name


def finish(image, figurine, name, a):
    from . import pipeline
    page = pipeline.character(image, str(figurine), name, lambda s: print(f"== {s}", flush=True), a.half); out = Path(a.output or f"{name}.html").expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True); shutil.copy(page, out); print(f"\nAvatar: {out}\n3D files: {page.parent}")


def cmd_setup(a):
    from .setup import setup
    setup(models=not a.no_models, dry=a.dry_run, lite=a.lite)


def cmd_doctor(a):
    from .models import MODELS, missing
    smi = shutil.which("nvidia-smi") or shutil.which("/usr/lib/wsl/lib/nvidia-smi")      # WSL2 does not always have it on the PATH
    gpu = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() if smi else ""
    lite = config.LITE.exists(); lacks = [] if lite else missing(); C, S = config.COMFY, config.SKINTOKENS
    checks = [("NVIDIA GPU", bool(gpu), gpu or "none found"), *((t, bool(shutil.which(t)), shutil.which(t) or "not installed") for t in ("git", "uv", "curl")),
              ("ComfyUI", (C / "main.py").exists() and (C / ".venv/bin/python").exists(), C), ("ComfyUI-GGUF", (C / "custom_nodes/ComfyUI-GGUF").exists(), C / "custom_nodes/ComfyUI-GGUF"),
              ("SkinTokens", (S / "demo.py").exists() and (S / ".venv/bin/python").exists(), S), ("Models", not lacks, "lite mode, downloaded when needed" if lite else f"{len(MODELS) - len(lacks)} of {len(MODELS)}")]
    for what, ok, text in checks: print(f"{'ok     ' if ok else 'MISSING'}  {what:13} {text}")
    for m in lacks: print(f"           - {m[0]} ({m[2] / 1e9:.1f} GB)")
    return 0 if all(ok for _, ok, _ in checks) else 1


def cmd_figurines(a):
    image, figs, name = draw(a); print(f"\nNext: unflat-3d build {a.image} --name {name} --figurine <one of the files above>")


def cmd_build(a):
    ready(); fig = existing(a.figurine, "Figurine"); name = character_name(a.name or Path(a.image).stem); finish(bring_in(a.image, name), fig, name, a)


def cmd_create(a):
    image, figs, name = draw(a); n = a.pick
    if n is None:
        if not sys.stdin.isatty(): raise RuntimeError("Nobody is here to choose a figurine. Add --pick NUMBER, or use: unflat-3d build")
        while not ((t := input(f"\nLook at the files above. Which one? [1-{len(figs)}] ").strip()).isdigit() and 1 <= int(t) <= len(figs)): pass
        n = int(t)
    if not 1 <= n <= len(figs): raise RuntimeError(f"--pick must be 1 to {len(figs)}")
    finish(image, figs[n - 1], name, a)


def cmd_pack(a):
    from .viewer.offline import make_offline
    glb = existing(a.character, "Character"); out = Path(a.output or glb.stem + ".html").expanduser().resolve(); out.parent.mkdir(parents=True, exist_ok=True); print(make_offline(glb, out))


def cmd_preview(a):
    from .viewer.serve import make_server
    if a.character: glb = existing(a.character, "Character")
    else:
        found = sorted((config.OUT / "3d").glob("*_anim_*.glb"), key=lambda p: p.stat().st_mtime)
        if not found: raise RuntimeError("No finished character found. Make one with: unflat-3d create PICTURE")
        glb = found[-1]
    server = make_server(glb, a.port); print(f"{glb.name}: http://localhost:{server.server_port}   (Ctrl+C stops it)", flush=True); server.serve_forever()


def parser():
    p = argparse.ArgumentParser(prog="unflat-3d", description="Turn one anime picture into a rigged 3D avatar that follows your face through the webcam."); p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, run, text): c = s.add_parser(name, help=text, description=text); c.set_defaults(run=run); return c

    def picture(c): c.add_argument("image", help="PNG, JPG or WebP with one character"); c.add_argument("--name", help="name of the result (default: name of the picture)")

    def seeds(c): c.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], metavar="N", help="one figurine per number (default: 1 2 3)"); c.add_argument("--style", choices=("original", "chibi"), default="original", help="keep the proportions of the picture, or make it a chibi (default: original)")

    def result(c): c.add_argument("--half", action="store_true", help="upper body only, without legs"); c.add_argument("-o", "--output", help="the finished page (default: NAME.html)")

    c = add("setup", cmd_setup, "install ComfyUI, SkinTokens and the models"); c.add_argument("--no-models", action="store_true", help="skip the model downloads"); c.add_argument("--lite", action="store_true", help="for free Google Colab or a small disk: download every model when it is needed, and skip repainting"); c.add_argument("--dry-run", action="store_true", help="only show what would be done")
    add("doctor", cmd_doctor, "check that everything is installed")
    c = add("create", cmd_create, "picture to finished avatar"); picture(c); seeds(c); c.add_argument("--pick", type=int, metavar="N", help="use figurine N without asking"); result(c)
    c = add("figurines", cmd_figurines, "only draw the figurines to choose from"); picture(c); seeds(c)
    c = add("build", cmd_build, "chosen figurine to finished avatar"); picture(c); c.add_argument("--figurine", required=True, help="the chosen figurine picture"); result(c)
    c = add("pack", cmd_pack, "put an animated .glb into one offline web page"); c.add_argument("character", help="a *_anim_*.glb made by this tool"); c.add_argument("-o", "--output")
    c = add("preview", cmd_preview, "show a character in the browser"); c.add_argument("character", nargs="?", help="a *_anim_*.glb (default: the newest)"); c.add_argument("--port", type=int, default=8790)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try: return a.run(a) or 0
    except KeyboardInterrupt: return 130
    except subprocess.CalledProcessError as e: print(f"unflat-3d: this command failed: {' '.join(map(str, e.cmd))}", file=sys.stderr); return 1
    except (RuntimeError, AssertionError, OSError) as e: print(f"unflat-3d: {e}", file=sys.stderr); return 1
