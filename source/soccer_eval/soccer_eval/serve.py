"""Serve rerun's web viewer behind one short, stable, cache-friendly address.

rerun's own web server sends the ~40 MB viewer uncompressed and without cache headers, on a
new port each run, so browsers download it every time. This server sits on a fixed port,
proxies the viewer files once, gzips them and lets the browser keep them (ETag = rerun version).
The short URL points the viewer at the Rerun data server, whose datasets fill the Sources panel.
A small script in the page opens all episodes of an evaluation when one clicks it there.
"""

import gzip
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import urllib.request
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from urllib.parse import quote, urlsplit

import rerun as rr

# Clicking a dataset (an evaluation) in Sources shows its table and puts `.../entry/<id>` into the
# page URL. The script then opens every episode of it, so they are listed below it, and shows the first.
OPEN_EPISODES = r"""
(() => {
  const opened = new Set();
  let seen = "";
  setInterval(async () => {
    const target = new URLSearchParams(location.search).get("url") || "";
    if (!window._viewer || target === seen) return;
    seen = target;
    const match = target.match(/^(rerun\+https?:\/\/[^/]+)\/entry\/([0-9a-f]+)$/i);
    if (!match) return;
    const [, server, id] = match;
    const response = await fetch(`/episodes/${id}`);
    const segments = response.ok ? await response.json() : [];
    for (const segment of segments) {
      const url = `${server}/dataset/${id}?segment_id=${encodeURIComponent(segment)}`;
      if (!opened.has(url)) window._viewer.add_receiver(url);
      opened.add(url);
    }
    // Each recording that finishes loading becomes the shown one; once all have, show the first.
    for (let wait = 0; wait < 120 && segments.length; wait++) {
      if (segments.every(s => window._viewer.get_timeline_time_range(s, "time"))) break;
      await new Promise(done => setTimeout(done, 250));
    }
    if (segments.length) window._viewer.set_active_recording_id(segments[0]);
  }, 250);
})();
"""
# Changes with the rerun version and with the script above.
ETAG = f'"rerun-{rr.__version__}-{hashlib.sha1(OPEN_EPISODES.encode()).hexdigest()[:8]}"'


def serve(host: str, data_port: int, episodes=lambda dataset_id: [], port: int = 9877):
    """Block until Ctrl-C, serving the viewer at http://<host>:<port>/, connected to the data server.
    `episodes(dataset_id)` lists the segments the page opens when that dataset is clicked."""
    with ThreadingHTTPServer(("", free_port(port)), _Viewer) as server:
        server.data, server.episodes = data_port, episodes
        server.web = free_port(0)
        server.files, server.lock = {}, Lock()
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            print(f"Open http://{host}:{server.server_port}/", flush=True)
            # With a server URL, rerun hosts only the web viewer files (no gRPC proxy of its own).
            args = [sys.executable, "-m", "rerun", "--serve-web", "--web-viewer-port", str(server.web),
                    f"rerun+http://127.0.0.1:{data_port}"]
            with child(args) as web:
                if web.wait():
                    raise subprocess.CalledProcessError(web.returncode, args)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            thread.join()


class _Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path)
        if path.path == "/" and "url=" not in path.query:
            self._redirect()
            return
        if path.path.startswith("/episodes/"):  # Segment ids of one dataset, in episode order.
            body = json.dumps(self.server.episodes(path.path.removeprefix("/episodes/"))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.headers.get("If-None-Match") == ETAG:
            self.send_response(304)
            self.send_header("ETag", ETAG)
            self.end_headers()
            return
        try:
            kind, size, body = self._fetch(path.path)
        except OSError:
            self.send_error(502, "rerun web viewer not ready")
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Encoding", "gzip")
        self.send_header("rerun-final-length", size)  # Uncompressed size, for the loading bar.
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", ETAG)
        self.send_header("Cache-Control", "no-cache")  # Revalidate; an unchanged ETag costs one 304.
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    do_HEAD = do_GET

    def _fetch(self, path):
        """Viewer file from rerun's web server, gzipped once per process."""
        with self.server.lock:
            if path not in self.server.files:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.server.web}{path}", timeout=30) as r:
                    kind = r.headers.get("Content-Type", "application/octet-stream")
                    body = r.read()
                    if kind.startswith("text/html"):  # The page's start-up code keeps no usable handle.
                        handle = b"let handle = new wasm_bindgen.WebHandle(options);"
                        body = body.replace(handle, handle + b" window._viewer = handle;", 1)
                        body = body.replace(b"</body>", f"<script>{OPEN_EPISODES}</script></body>".encode(), 1)
                    self.server.files[path] = kind, str(len(body)), gzip.compress(body, compresslevel=6)
            return self.server.files[path]

    def _redirect(self):
        """Point the viewer at the data server, using the host name the browser used."""
        try:
            host = urlsplit("//" + self.headers.get("Host", "")).hostname
            if not host or any(c.isspace() for c in host):
                raise ValueError
        except ValueError:
            self.send_error(400, "Invalid Host")
            return
        if ":" in host:
            host = f"[{host}]"
        data = quote(f"rerun+http://{host}:{self.server.data}", safe="")
        self.send_response(302)
        self.send_header("Location", f"/?url={data}")
        self.send_header("Cache-Control", "no-store")  # The data port can differ between runs.
        self.end_headers()

    def log_message(self, *args):
        pass


@contextmanager
def child(args, **kwargs):
    """A subprocess in its own process group, stopped together with what it started
    (`python -m rerun` runs the rerun binary as a child of its own)."""
    process = subprocess.Popen(args, start_new_session=True, **kwargs)
    try:
        yield process
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        process.wait()


def tailscale_name() -> str | None:
    """This machine's Tailscale DNS name (e.g. host.tailnet.ts.net), or None without Tailscale."""
    try:
        status = subprocess.run(["tailscale", "status", "--json"], check=True, capture_output=True, text=True, timeout=5)
        return json.loads(status.stdout)["Self"]["DNSName"].rstrip(".") or None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return None


def free_port(preferred: int) -> int:
    """The preferred port if it is free, otherwise any free one."""
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("No free port")
