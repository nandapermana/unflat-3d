# Author: nandapermana
"""Packs the page, the face tracker and one character into a single .html file that works without any server."""
import base64
import gzip
import re
from pathlib import Path

from .lite import light_copy

HERE = Path(__file__).resolve().parent

LIB = HERE / "lib"
LOADER = """<script>
(async () => {
  const text = document.getElementById("status");
  try {
    const parts = {};
    for (const el of document.querySelectorAll("script[data-part]")) {
      const bytes = await (await fetch("data:application/octet-stream;base64," + el.textContent)).blob();
      parts[el.dataset.part] = await new Response(bytes.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); el.remove();
    }
    const url = k => URL.createObjectURL(new Blob([parts[k]], { type: "text/javascript" }));
    window.OFFLINE = { character: parts.character, tracker: parts.tracker, model: parts.model, loader: url("loader") };
    const map = document.createElement("script"); map.type = "importmap";
    map.textContent = JSON.stringify({ imports: Object.fromEntries(Object.keys(parts).filter(k => k.startsWith("js:")).map(k => [k.slice(3), url(k)])) }); document.head.append(map);
    const main = document.createElement("script"); main.type = "module"; main.textContent = document.getElementById("main").textContent; document.body.append(main);
  } catch (e) { text.textContent = "This browser could not open the file. Use a current version of Chrome. (" + e.message + ")"; }
})();
</script>"""


def make_offline(character: Path, out: Path):
    light = light_copy(character)
    pack = lambda b: base64.b64encode(b if b[:2] == b"\x1f\x8b" else gzip.compress(b, 9)).decode()
    js = {"three": "three.module.min.js", "three-core": "three.core.js", "vision": "vision_bundle.mjs"} | {f"three/addons/{p.relative_to(LIB / 'addons')}": f"addons/{p.relative_to(LIB / 'addons')}" for p in (LIB / "addons").rglob("*.js")}
    parts = {"character": light.read_bytes(), "tracker": (LIB / "wasm/vision_wasm_internal.wasm").read_bytes(), "model": (LIB / "face_landmarker.task").read_bytes(), "loader": (LIB / "wasm/vision_wasm_internal.js").read_bytes()}
    for name, f in js.items():      # inside one file there are no folders, so relative imports become names
        t = (LIB / f).read_text(encoding="utf-8").replace('"./three.core.js"', '"three-core"')
        parts["js:" + name] = re.sub(r"from '\.\./(\w+/\w+\.js)'", r"from 'three/addons/\1'", t).encode()
    page = (HERE / "index.html").read_text(encoding="utf-8")
    page = re.sub(r'<script type="importmap">.*?</script>\n', "", page, flags=re.S)
    page = page.replace('<script type="module">', '<script type="text/plain" id="main">')
    data = "\n".join(f'<script type="text/plain" data-part="{k}">{pack(v)}</script>' for k, v in parts.items())
    head, tail = page.rsplit("</body>", 1)
    out.write_text(head + data + "\n" + LOADER + "\n</body>" + tail, encoding="utf-8")
    return out

