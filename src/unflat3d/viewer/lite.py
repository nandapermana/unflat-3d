# Author: nandapermana
"""Makes a light copy of a character for the web: compact numbers and smaller pictures. The original file is not changed."""
import gzip, hashlib, io, json, struct
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import CACHE

TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def make_lite(src: Path, dst: Path, size=1536):
    b = src.read_bytes(); n = struct.unpack("<I", b[12:16])[0]; g, B = json.loads(b[20:20 + n]), b[28 + n:]
    acc = g["accessors"]; data = {}

    def raw(view):
        v = g["bufferViews"][view]; o = v.get("byteOffset", 0); return B[o:o + v["byteLength"]]

    def arr(i):
        a = acc[i]; v = g["bufferViews"][a["bufferView"]]; w = WIDTH[a["type"]]
        assert "byteStride" not in v, "unexpected file layout"
        return np.frombuffer(B, TYPES[a["componentType"]], a["count"] * w, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, w)

    for i in range(len(acc)): data[i] = (arr(i), {})
    body = g["meshes"][0]["primitives"][0]; at = body["attributes"]; pad = lambda x: np.concatenate([x, np.zeros((len(x), 1), x.dtype)], 1)
    P = arr(at["POSITION"]); s = float(np.abs(P).max())

    # neighbours in the file should be neighbours on the body: that compresses far better
    F = arr(body["indices"]).reshape(-1, 3).astype(np.int64); cell = ((P[F].mean(1) / s * .5 + .5) * 63).astype(np.int64); key = np.zeros(len(F), np.int64)
    for bit in range(6):
        for k in range(3): key |= ((cell[:, k] >> bit) & 1) << (3 * bit + k)
    F = F[np.argsort(key, kind="stable")]; _, first = np.unique(F.ravel(), return_index=True); order = F.ravel()[np.sort(first)]; new = np.zeros(len(P), np.int64); new[order] = np.arange(len(order))
    data[body["indices"]] = (new[F].astype(np.uint32).reshape(-1, 1), {})
    at.pop("TANGENT", None); w = arr(at["WEIGHTS_0"])[order]; w = w / (255. if w.dtype == np.uint8 else 65535. if w.dtype == np.uint16 else 1.)
    w = np.round(w / np.maximum(w.sum(1, keepdims=True), 1e-9) * 255); w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1)
    j = arr(at["JOINTS_0"])[order] * (w > 0)
    q = pad(np.round(P[order] / s * 32767).astype(np.int16)); lim = {"min": q[:, :3].min(0).tolist(), "max": q[:, :3].max(0).tolist()}
    data[at["POSITION"]] = (q, {"normalized": True, "type": "VEC3", **lim}); data[at["NORMAL"]] = (pad(np.round(arr(at["NORMAL"])[order] * 127).astype(np.int8)), {"normalized": True, "type": "VEC3"})
    data[at["TEXCOORD_0"]] = (np.round(np.clip(arr(at["TEXCOORD_0"])[order], 0, 1) * 65535).astype(np.uint16), {"normalized": True})
    data[at["JOINTS_0"]] = (j.astype(np.uint8), {}); data[at["WEIGHTS_0"]] = (w.astype(np.uint8), {"normalized": True})
    k = g["skins"][0]["inverseBindMatrices"]; data[k] = ((arr(k).reshape(-1, 4, 4) * np.array([s, s, s, 1], np.float32)[None, :, None]).reshape(-1, 16).astype(np.float32), {})   # undo the scaling in the bones

    # colour picture only; the finish becomes one constant value
    m = g["materials"][body["material"]]; colour = g["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
    for x in ("normalTexture", "occlusionTexture"): m.pop(x, None)
    m["pbrMetallicRoughness"].pop("metallicRoughnessTexture", None); m["pbrMetallicRoughness"].update(metallicFactor=0.0, roughnessFactor=0.6)
    keep = {colour} | {g["textures"][x["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"] for x in g["materials"] if x["name"].startswith("face_")}
    out, views = bytearray(), []

    def put(d, **extra):
        out.extend(b"\0" * (-len(out) % 4)); views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(d), **extra}); out.extend(d); return len(views) - 1

    for i, im in enumerate(g["images"]):
        o = io.BytesIO(); p = Image.open(io.BytesIO(raw(im["bufferView"])))
        if i == colour: p.convert("RGB").resize((size, size), Image.LANCZOS).save(o, "WEBP", quality=84, method=6)
        elif i in keep: p.save(o, "WEBP", quality=90, method=6)
        else: Image.new("RGB", (1, 1)).save(o, "WEBP")
        im["bufferView"], im["mimeType"] = put(o.getvalue()), "image/webp"
    for i, a in enumerate(acc):
        x, more = data[i]; a.pop("byteOffset", None); a.update(count=len(x), componentType=next(c for c, t in TYPES.items() if t == x.dtype), **more)
        a["bufferView"] = put(np.ascontiguousarray(x).tobytes(), **({"byteStride": 8 if x.dtype == np.int16 else 4} if x.dtype in (np.int16, np.int8) else {}))
    out.extend(b"\0" * (-len(out) % 4)); g["bufferViews"], g["buffers"] = views, [{"byteLength": len(out)}]
    g["extensionsUsed"] = sorted({*g.get("extensionsUsed", []), "KHR_mesh_quantization"})
    t = json.dumps(g, separators=(",", ":")).encode(); t += b" " * (-len(t) % 4)
    glb = struct.pack("<4sII", b"glTF", 2, 28 + len(t) + len(out)) + struct.pack("<I4s", len(t), b"JSON") + t + struct.pack("<I4s", len(out), b"BIN\0") + bytes(out)
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(gzip.compress(glb, 9))


def light_copy(src: Path):
    """The small web version of a character, made once and kept in the cache folder."""
    src = src.resolve(); dst = CACHE / f"{src.stem}_{hashlib.sha1(str(src).encode()).hexdigest()[:8]}.glb.gz"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime: make_lite(src, dst)
    return dst
