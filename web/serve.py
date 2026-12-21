import argparse
import asyncio
import gzip
import hashlib
import hmac
import secrets
import signal
from pathlib import Path

import tornado.httpserver
import tornado.web

parser = argparse.ArgumentParser(description="Run the read-only development viewer on loopback.")
parser.add_argument("directory", type=Path)
parser.add_argument("--port", type=int, default=8860)
args = parser.parse_args()
ROOT = args.directory
PUBLIC = ROOT / "web"
TOKEN = secrets.token_urlsafe(27)
KEY = hashlib.sha256(TOKEN.encode()).hexdigest()
assert len(KEY) == 64 and len(list(PUBLIC.glob("p*.gz"))) == 110


class Viewer(tornado.web.RequestHandler):
    def set_default_headers(self):
        for key, val in [
            ("Cache-Control", "private, no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("X-Frame-Options", "DENY"),
            ("Referrer-Policy", "no-referrer"),
            ("X-Robots-Tag", "noindex, nofollow, noarchive"),
            (
                "Content-Security-Policy",
                "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; connect-src 'self'; style-src 'unsafe-inline'; img-src data:; script-src 'unsafe-inline'",
            ),
            ("Cross-Origin-Resource-Policy", "same-origin"),
            ("Vary", "Accept-Encoding, X-Viewer-Key"),
        ]:
            self.set_header(key, val)

    def write_error(self, status_code, **kwargs):
        self.set_header("Content-Type", "text/plain; charset=utf-8")
        self.finish("Access denied" if status_code == 403 else "Unavailable")

    def get(self, index=None):
        path = self.request.path
        if path == "/":
            name = "index"
            mime = "text/html"
        else:
            token = self.request.headers.get("X-Viewer-Key", "")
            if not hmac.compare_digest(hashlib.sha256(token.encode()).hexdigest(), KEY):
                raise tornado.web.HTTPError(403)
            mime = "application/json"
            if path == "/api/records":
                name = "records"
            elif index is not None and 0 <= int(index) < 110:
                name = "p" + str(int(index))
            else:
                raise tornado.web.HTTPError(404)
        src = (PUBLIC / (name + ".gz")).read_bytes()
        self.set_header("Content-Type", mime + "; charset=UTF-8")
        if "gzip" in self.request.headers.get("Accept-Encoding", ""):
            self.set_header("Content-Encoding", "gzip")
        else:
            src = gzip.decompress(src)
        self.set_header("Content-Length", len(src))
        self.finish(src)

    def head(self, index=None):
        self.get(index)


class Missing(Viewer):
    def prepare(self):
        raise tornado.web.HTTPError(404)


async def start():
    app = tornado.web.Application(
        [(r"/", Viewer), (r"/api/records", Viewer), (r"/api/tiles/([0-9]{1,3})", Viewer)],
        default_handler_class=Missing,
        debug=False,
        log_function=lambda _: None,
    )
    server = tornado.httpserver.HTTPServer(
        app, max_header_size=16384, max_body_size=2048, body_timeout=10, idle_connection_timeout=40
    )
    server.listen(args.port, address="127.0.0.1")
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for sig in [signal.SIGTERM, signal.SIGINT]:
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    print(f"http://127.0.0.1:{args.port}/#{TOKEN}", flush=True)
    await stop.wait()
    server.stop()
    await server.close_all_connections()


if __name__ == "__main__":
    asyncio.run(start())
