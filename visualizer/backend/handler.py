"""HTTP routes of the visualizer: static files and a small JSON API."""
import json
import sys
from http.server import SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from .code_index import CodeIndex
from .utils import STATIC


class Handler(SimpleHTTPRequestHandler):
    session = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC, **kwargs)

    def log_message(self, fmt, *args):
        if "/api/" in self.path:
            sys.stderr.write("[api] " + fmt % args + "\n")

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        s = self.session
        routes = {
            "/api/overview": lambda: s.overview(),
            "/api/tour": lambda: s.build(q.get("cls"), q.get("index", 0)),
            "/api/accuracy": lambda: s.start_accuracy(),
            "/api/code": lambda: CodeIndex().lookup(q.get("ref", "")),
        }
        if url.path == "/":
            self.send_response(302)
            self.send_header("Location", "/tour3d.html")
            self.end_headers()
            return None
        if url.path in routes:
            try:
                return self.send_json(routes[url.path]())
            except (ValueError, KeyError) as e:
                return self.send_json({"error": str(e)}, 400)
        return super().do_GET()
