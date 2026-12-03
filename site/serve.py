"""Serve the results page from this laptop and keep it fed from the judging Orin.

    python3 site/serve.py --orin LabOrinWiFi            # serve on port 8000, pull every 30 s
    python3 site/serve.py --orin LabOrinWiFi --repo PC-SNN-challenge --port 8000
    python3 site/serve.py                               # no --orin: serve site/ as it is

Every --interval seconds the laptop copies <repo>/site/results.json from the
Orin with scp, so the laptop's own SSH key and ~/.ssh/config apply; a failed
copy keeps the last good file. The page itself re-reads results.json every
30 seconds. The Orin serves nothing, so nothing extra runs there while
submissions are timed. The page is open to the whole LAN: the projector and
anyone on the same Wi-Fi can use the address printed at start.
"""
import argparse
import functools
import json
import os
import socket
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SITE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        if self.path.split("?")[0].endswith(".json"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):  # keep the console for pull status
        pass


def pull(host, remote, every):
    target = SITE / "results.json"
    part = SITE / "results.json.part"
    last = None
    while True:
        copied = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                                 f"{host}:{remote}", str(part)], capture_output=True, text=True)
        try:
            if copied.returncode != 0:
                raise RuntimeError(copied.stderr.strip() or f"scp exited with {copied.returncode}")
            data = json.loads(part.read_text(encoding="utf-8"))  # never publish a broken file
            os.replace(part, target)
            state = f"{len(data.get('results', []))} results, generated {data.get('generated_at', '?')}"
        except (RuntimeError, OSError, ValueError) as error:
            state = f"pull failed, keeping the last results: {error}"
        if state != last:
            print(time.strftime("%H:%M:%S"), state, flush=True)
            last = state
        time.sleep(every)


def lan_address():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # no packet is sent; this only picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--orin", help="SSH host of the judging machine, e.g. LabOrinWiFi")
    parser.add_argument("--repo", default="PC-SNN-challenge", help="repo path on the Orin, relative to its home")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=30)
    args = parser.parse_args()

    if args.orin:
        remote = f"{args.repo.rstrip('/')}/site/results.json"
        threading.Thread(target=pull, args=(args.orin, remote, args.interval), daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), functools.partial(Handler, directory=str(SITE)))
    address = lan_address()
    print(f"results page: http://localhost:{args.port}/" + (f"  (LAN: http://{address}:{args.port}/)" if address else ""),
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
