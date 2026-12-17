"""Serve a directory over HTTP with the header `Access-Control-Allow-Origin: *`, so that the static viewer served
from another port can read a locally staged copy of the datasets (`python3 -m http.server` sends no such header).

  python3 docs/viewer/serve_local_copy.py outputs/hf_export/post_datasets --port 8771

Standard library only; binds to 127.0.0.1.
"""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory")
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Handler, directory=args.directory))
    print(f"serving {args.directory} at http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
