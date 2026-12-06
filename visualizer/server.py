#!/usr/bin/env python3
"""Serve the 3D tour of the pipeline on http://127.0.0.1:PORT."""
import argparse
import os
import socket
import sys
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))))

from visualizer.backend import Handler, Session  # noqa: E402


def busy(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def main():
    p = argparse.ArgumentParser(
        description="Step-by-step 3D visualizer of Leaffliction.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8042)
    p.add_argument("--learnings", help="learnings .zip (default: "
                   "$LEARNINGS_PATH or ./learnings.zip)")
    args = p.parse_args()
    if args.host != "0.0.0.0" and busy(args.port):
        sys.exit(f"error: port {args.port} is already used (Docker?)\n"
                 f"       start on another one: make visual "
                 f"PORT={args.port + 1}")
    try:
        Handler.session = Session(args.learnings)
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        sys.exit(f"error: cannot listen on {args.host}:{args.port}: {e}")
    # Docker maps host PORT -> container port: print the host-facing one
    port = int(os.environ.get("PUBLIC_PORT", args.port))
    print(f"visualizer running on http://127.0.0.1:{port}/tour3d.html  "
          f"(Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
