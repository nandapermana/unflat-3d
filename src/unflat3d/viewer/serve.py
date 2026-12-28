# Author: nandapermana
"""Shows a character on the webcam page, on this computer only."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .lite import light_copy

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".task": "application/octet-stream"}
    character = None

    def do_GET(self):
        if self.path.split("?")[0] != "/character.glb": return super().do_GET()
        data = light_copy(self.character).read_bytes(); self.send_response(200)
        for k, v in (("Content-Type", "model/gltf-binary"), ("Content-Encoding", "gzip"), ("Content-Length", str(len(data)))): self.send_header(k, v)
        self.end_headers(); self.wfile.write(data)

    def end_headers(self): self.send_header("Cache-Control", "no-cache"); super().end_headers()

    def log_message(self, *a): pass


def make_server(character: Path, port=8790):
    light_copy(character); return ThreadingHTTPServer(("127.0.0.1", port), partial(type("H", (Handler,), {"character": character}), directory=str(HERE)))
