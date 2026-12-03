"""Serve the results page from this laptop and keep it fed from the judging Orin.

    python3 site/serve.py --orin LabOrinWiFi            # serve on port 8000, follow the Orin
    python3 site/serve.py --orin LabOrinWiFi --repo PC-SNN-challenge --port 8000
    python3 site/serve.py                               # no --orin: serve site/ as it is

The laptop keeps one SSH connection to the Orin open (its own key and
~/.ssh/config apply). Over it a small Python loop on the Orin stats
<repo>/site/results.json every --interval seconds and sends the file only when
it changes, which is after a judge finishes. No new login is made while
submissions are timed: an SSH login on the Orin costs about half a second of
CPU, and one per poll (scp every 30 s, as this script first did) slowed the
6-thread timed run it overlapped by about 0.15 s. A dropped connection is
retried every --retry seconds; meanwhile the page keeps the last good file.
The page itself re-reads results.json every 30 seconds. It is open to the whole
LAN: the projector and anyone on the same Wi-Fi can use the address printed at
start.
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


# Runs on the Orin as `python3 - <path> <interval>`, read from stdin. One stat()
# per interval and no child processes; each new version of the file is sent as
# "<length>\n<bytes>". collect.py replaces the file atomically, so the inode
# changes with every write.
WATCH = r"""
import os, sys, time
path, every = sys.argv[1], float(sys.argv[2])
out, last = sys.stdout.buffer, None
while True:
    try:
        st = os.stat(path)
        key = (st.st_ino, st.st_mtime_ns, st.st_size)
        if key != last:
            with open(path, "rb") as f:
                data = f.read()
            out.write(b"%d\n" % len(data) + data)
            out.flush()
            last = key
    except FileNotFoundError:
        pass
    time.sleep(every)
"""


def follow(host, remote, every, retry):
    target = SITE / "results.json"
    part = SITE / "results.json.part"
    last = None

    def report(state):
        nonlocal last
        if state != last:
            print(time.strftime("%H:%M:%S"), state, flush=True)
            last = state

    while True:
        ssh = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                                host, "python3", "-", remote, str(every)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ssh.stdin.write(WATCH.encode())
        ssh.stdin.close()
        problem = None
        try:
            while header := ssh.stdout.readline():
                data = ssh.stdout.read(int(header))
                try:
                    results = json.loads(data)  # never publish a broken file
                    part.write_bytes(data)
                    os.replace(part, target)
                    report(f"{len(results.get('results', []))} results, generated {results.get('generated_at', '?')}")
                except (OSError, ValueError) as error:
                    report(f"bad copy, keeping the last results: {error}")
        except ValueError as error:  # a header that is not a length
            problem = f"unexpected output: {error}"
        finally:
            ssh.kill()
            ssh.wait()
        problem = problem or ssh.stderr.read().decode(errors="replace").strip() or f"ssh exited with {ssh.returncode}"
        report(f"connection lost, keeping the last results, retrying every {retry:g} s: {problem}")
        time.sleep(retry)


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
    parser.add_argument("--interval", type=float, default=2, help="seconds between checks on the Orin")
    parser.add_argument("--retry", type=float, default=30, help="seconds between reconnects after a dropped connection")
    args = parser.parse_args()

    if args.orin:
        remote = f"{args.repo.rstrip('/')}/site/results.json"
        threading.Thread(target=follow, args=(args.orin, remote, args.interval, args.retry), daemon=True).start()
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
