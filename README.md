# unflat-3D

A command-line tool that turns one 2D anime picture into a rigged 3D avatar. The result is a single `.html` file that follows your face through the webcam and works without a server or internet.

Everything runs on your own computer. No paid AI service is used.

## Examples

### Input example

| | | |
|---|---|---|
| ![Drawing of a girl with ram horns](docs/ram-drawing.jpg) | ![Drawing of a girl with pink twin tails](docs/pink-drawing.jpg) | ![Drawing of a girl with rabbit ears](docs/rabbit-drawing.jpg) |

### Output example

![Six figurines made by the tool: three versions of the girl with rabbit ears, and three versions of the girl with pink twin tails](docs/examples.jpg)

### From drawing to avatar

| Before | Figurine | 3D shape | Skeleton | After |
|---|---|---|---|---|
| ![Drawing of the girl with ram horns](docs/ram-drawing.jpg) | ![T-pose figurine of the girl with ram horns](docs/ram-figurine.jpg) | ![The girl with ram horns as a grey 3D shape](docs/ram-shape.jpg) | ![The bones inside the girl with ram horns](docs/ram-skeleton.jpg) | ![The girl with ram horns looks around, blinks and smiles](docs/ram-avatar.webp) |
| ![Drawing of the girl with pink twin tails](docs/pink-drawing.jpg) | ![T-pose figurine of the girl with pink twin tails](docs/pink-figurine.jpg) | ![The girl with pink twin tails as a grey 3D shape](docs/pink-shape.jpg) | ![The bones inside the girl with pink twin tails](docs/pink-skeleton.jpg) | ![The girl with pink twin tails looks around, blinks and smiles](docs/pink-avatar.webp) |
| ![Drawing of the girl with rabbit ears](docs/rabbit-drawing.jpg) | ![T-pose figurine of the girl with rabbit ears](docs/rabbit-figurine.jpg) | ![The girl with rabbit ears as a grey 3D shape](docs/rabbit-shape.jpg) | ![The bones inside the girl with rabbit ears](docs/rabbit-skeleton.jpg) | ![The girl with rabbit ears looks around, blinks and smiles](docs/rabbit-avatar.webp) |

## Requirements

- Linux, or Windows with WSL2
- NVIDIA GPU with 12 GB of memory
- 24 GB of RAM
- About 100 GB of free disk space: 59 GB for the models, the rest for Python packages and working space

Developed on an RTX 5070 12 GB with WSL2. `pack` and `preview` also work without a GPU.

## Install

**Homebrew**

```bash
brew tap nandapermana/unflat-3d https://github.com/nandapermana/unflat-3d
brew install --HEAD nandapermana/unflat-3d/unflat-3d
```

**CLI**, with [uv](https://docs.astral.sh/uv/)

```bash
uv tool install git+https://github.com/nandapermana/unflat-3d
```

Then install ComfyUI, SkinTokens and the models:

```bash
unflat-3d setup --dry-run   # show what will be installed
unflat-3d setup             # continues where it stopped if interrupted
unflat-3d doctor            # check the result
```

## Use

```bash
unflat-3d create drawing.png
```

This draws three figurines (about 3 minutes), asks which one you like, and builds the avatar (about 15 minutes). Use a picture of one character, seen from the front, on a plain background.

The avatar keeps the proportions of the picture. For a big head and a short body, add `--style chibi`.

In a script, do it in two steps:

```bash
unflat-3d figurines drawing.png --name mychar
unflat-3d build drawing.png --name mychar --figurine path/to/figurine.png -o mychar.html
```

Open the `.html` in Chrome, click **Start camera**, look straight ahead and press **N**.

| Command | What it does |
|---|---|
| `setup` | installs ComfyUI, SkinTokens and the models |
| `doctor` | checks that everything is installed |
| `create` | picture to finished avatar |
| `figurines` | only draws the figurines to choose from |
| `build` | chosen figurine to finished avatar |
| `pack` | puts an animated `.glb` into one offline page |
| `preview` | shows a character on `localhost:8790` |

`unflat-3d COMMAND --help` lists the options.

## Use it in a Jupyter notebook

Open [examples/quickstart.ipynb](examples/quickstart.ipynb), or put these cells in your own notebook.

Install, only once:

```python
%pip install git+https://github.com/nandapermana/unflat-3d

import sys
!{sys.executable} -m unflat3d setup
```

Draw the figurines and look at them:

```python
from IPython.display import Image, display
from unflat3d import pipeline
from unflat3d.cli import bring_in

image = bring_in("drawing.png", "mychar")
figurines, missing, upper_body_only = pipeline.figurines(image, "mychar")
for file in figurines:
    display(Image(str(file), width=320))
```

Build the avatar from the one you like, here the first:

```python
page = pipeline.character(image, figurines[0], "mychar", tell=print)
print(page)
```

Open the resulting `.html` in Chrome, not inside the notebook, so that it can use the webcam. To use a ComfyUI you already have, set `os.environ["COMFYUI_DIR"]` before the first `import unflat3d`; see [Settings](#settings).

The same calls work in a plain Python script, without the `display` lines.

## Free Google Colab (experimental)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nandapermana/unflat-3d/blob/main/examples/colab.ipynb)

No graphics card of your own? [examples/colab.ipynb](examples/colab.ipynb) runs on the free T4 GPU in *lite mode*:

- Every model is downloaded when it is needed. When the disk is full, older downloads are deleted first.
- The repainting model is left out. The front gets its colours from the figurine picture; the sides and the back are plainer than in the full version.
- It is much slower than on a recent graphics card, and Google can end a free session at any time.

Lite mode also helps on your own computer with little disk space or 16 GB of RAM: `unflat-3d setup --lite`. `unflat-3d setup` switches back to the full version.

## How it works

| Step | Done by | Result |
|---|---|---|
| Read the picture | Qwen3-VL 8B | list of features to keep |
| T-pose figurine | Qwen-Image-Edit 2509 | picture with volume |
| 3D shape | Pixal3D, BiRefNet, MoGe-2 | first shape and colours |
| Sharpen the shape | Direct3D-V3 1.1 | finer details |
| Separate the parts | Qwen3-VL, SAM 3.1, code | hair, ears, skirt, ribbons |
| Repaint | UltraTex (FLUX.2 klein 9B), code | clean texture |
| Skeleton | SkinTokens, code | movable body |
| Faces | Qwen-Image-Edit, code | blink, A I U E O, smile, frown |
| Page | three.js, MediaPipe, code | one offline `.html` |

The drawing becomes a figurine first because flat line art turns into a flat keychain when it goes straight to 3D.

| File | Contents |
|---|---|
| `src/unflat3d/cli.py` | the commands |
| `src/unflat3d/pipeline.py` | every step from picture to avatar |
| `src/unflat3d/setup.py`, `models.py` | installation, pinned versions, model list |
| `src/unflat3d/viewer/` | webcam page and offline packing |

## Settings

| Variable | Default |
|---|---|
| `UNFLAT3D_HOME` | `~/.local/share/unflat-3d` |
| `COMFYUI_DIR` | `$UNFLAT3D_HOME/ComfyUI` |
| `SKINTOKENS_DIR` | `$UNFLAT3D_HOME/SkinTokens` |
| `UNFLAT3D_API` | `http://127.0.0.1:8188` |
| `COMFY_RAM`, `RIG_RAM` | `16G`, `14G` (memory limits, only with systemd) |

Set `COMFYUI_DIR` to use a ComfyUI you already have. `setup` leaves it at its own version and only adds what is missing. It needs version 0.50 or newer and a `.venv` inside its folder.

## Known limits

- The back is guessed, because the picture only shows the front. Hair and skirts can have patches of the wrong colour there.
- On characters with normal proportions the face is a little blurry up close, because a smaller head gets fewer pixels.
- Clothes that look like hair, for example dark fur, can keep the arms from coming all the way down.
- Front hair can cover the face, or pass through the clothes on fast turns.
- A mouth partly behind hair can show a small mark when smiling.

## Licenses

**UltraTex and FLUX.2 klein 9B are for non-commercial use only**, so avatars made with the default pipeline are too. Every model that `setup` downloads has its own license; check it before you use the results.

This repository includes [three.js](https://github.com/mrdoob/three.js) (MIT) and [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0) in `src/unflat3d/viewer/lib/`.

## Author

[nandapermana](https://github.com/nandapermana)
