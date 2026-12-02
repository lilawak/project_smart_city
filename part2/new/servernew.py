"""
Part 2 (Task 2.3) - runs on the Azure VM.

Receives frames from one or more clients over TCP, counts people with YOLOv8,
sends the count back, and logs everything in one folder per run, ~/results/<run_id>/:

  people_count.csv   timestamp,people                      (task 2.3)
  requests.csv       one row per frame (sizes, timings)    (task 2.4)
  metrics.csv        CPU / RAM of the VM, once per second  (task 2.4)
  frames/raw, frames/annotated    (stay on the VM)

Protocol (every message = 4-byte big-endian length + payload):
  client -> server, once per connection : JSON {"run_id": "..."}
  client -> server, per frame           : JPEG image
  server -> client, per frame           : JSON, e.g.
      {"ok": true, "people": 3, "proc_ms": 412.5, "cpu_pct": 48.0, "ram_pct": 21.3}

Usage:
  python server.py
"""
import argparse
import csv
import json
import re
import socket
import struct
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
from ultralytics import YOLO

import config

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
HOST = "0.0.0.0"          # accept connections from outside (needed on the VM)
PORT = 5000
MODEL = "yolov8n.pt"
CONF = 0.5                # confidence threshold (same as part 1)
SAVE_FRAMES = True        # raw + annotated frames, to check detection by eye
METRICS_INTERVAL = 1.0    # seconds
IDLE_TIMEOUT = 120        # close a client silent for this many seconds
RESULTS_ROOT = Path.home() / config.REMOTE_DIR

PERSON_CLASS_ID = 0  # COCO class 0 = person
MAX_FRAME_BYTES = 10 * 1024 * 1024  # refuse anything bigger (protects the VM)
RUN_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")  # run_id becomes a folder name: no paths allowed


def recv_exact(conn, n):
    """Read exactly n bytes, or return None if the peer closed the connection."""
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_block(conn, max_bytes):
    """Read one length-prefixed message. None = connection closed. ValueError = bad size."""
    header = recv_exact(conn, 4)
    if header is None:
        return None
    (n,) = struct.unpack("!I", header)
    if n == 0 or n > max_bytes:
        raise ValueError(f"bad message size {n}")
    return recv_exact(conn, n)


def pack_json(obj):
    body = json.dumps(obj).encode("utf-8")
    return struct.pack("!I", len(body)) + body


def append_row(path, header, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


class Runs:
    """Per-run folders and CSV writing (thread-safe), plus the list of connected runs."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = {}  # run_id -> number of open connections

    def open(self, run_id):
        folder = RESULTS_ROOT / run_id
        folder.mkdir(parents=True, exist_ok=True)
        if SAVE_FRAMES:
            (folder / "frames" / "raw").mkdir(parents=True, exist_ok=True)
            (folder / "frames" / "annotated").mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.active[run_id] = self.active.get(run_id, 0) + 1
        return folder

    def close(self, run_id):
        with self.lock:
            self.active[run_id] -= 1
            if not self.active[run_id]:
                del self.active[run_id]

    def log_frame(self, run_id, now, client, bytes_in, bytes_out, people, proc_ms):
        folder = RESULTS_ROOT / run_id
        with self.lock:
            append_row(folder / "people_count.csv", ["timestamp", "people"],
                       [now.strftime("%Y-%m-%d %H:%M:%S"), people])
            append_row(folder / "requests.csv",
                       ["timestamp", "client", "bytes_in", "bytes_out", "people", "proc_ms"],
                       [f"{now:%Y-%m-%d %H:%M:%S.%f}"[:-3], client, bytes_in, bytes_out, people, f"{proc_ms:.1f}"])

    def log_metrics(self, row):
        with self.lock:
            for run_id in self.active:
                append_row(RESULTS_ROOT / run_id / "metrics.csv",
                           ["timestamp", "cpu_system_pct", "cpu_process_pct", "ram_system_used_mb",
                            "ram_system_pct", "ram_process_mb"], row)


# Last CPU/RAM sample, sent back with each answer (only metrics_loop calls cpu_percent)
latest = {"cpu_pct": 0.0, "ram_pct": psutil.virtual_memory().percent}


def metrics_loop(runs):
    """Sample VM CPU/RAM every METRICS_INTERVAL seconds (task 2.4)."""
    proc = psutil.Process()
    proc.cpu_percent(None)  # first call only primes the counter
    psutil.cpu_percent(None)
    while True:
        time.sleep(METRICS_INTERVAL)
        vm = psutil.virtual_memory()
        cpu = psutil.cpu_percent(None)
        latest.update(cpu_pct=cpu, ram_pct=vm.percent)
        try:
            runs.log_metrics([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                cpu,
                proc.cpu_percent(None),  # can exceed 100 on multi-core (100 = one full core)
                round((vm.total - vm.available) / 1e6, 1),
                vm.percent,
                round(proc.memory_info().rss / 1e6, 1),
            ])
        except OSError as e:
            print(f"[WARN] metrics: {e}")


def handle_client(conn, addr, model, model_lock, runs):
    client = f"{addr[0]}:{addr[1]}"
    run_id = None
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(IDLE_TIMEOUT)

        hello = recv_block(conn, 1024)
        if hello is None:
            return
        requested = str(json.loads(hello.decode("utf-8"))["run_id"])
        if not RUN_ID_RE.fullmatch(requested):
            raise ValueError("invalid run_id")
        folder = runs.open(requested)
        run_id = requested
        print(f"[INFO] {client} connected  -> {folder}")

        while True:
            data = recv_block(conn, MAX_FRAME_BYTES)
            if data is None:
                break
            n = len(data)
            now = datetime.now()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                answer = pack_json({"ok": False, "error": "could not decode image"})
                runs.log_frame(run_id, now, client, 4 + n, len(answer), -1, 0.0)
                conn.sendall(answer)
                continue

            t0 = time.perf_counter()
            with model_lock:  # one inference at a time
                res = model.predict(img, classes=[PERSON_CLASS_ID], conf=CONF, verbose=False)[0]
            proc_ms = (time.perf_counter() - t0) * 1000
            people = len(res.boxes)

            answer = pack_json({"ok": True, "people": people, "proc_ms": round(proc_ms, 1), **latest})
            # Log BEFORE answering, so the row is on disk when the client later runs scp
            runs.log_frame(run_id, now, client, 4 + n, len(answer), people, proc_ms)
            conn.sendall(answer)
            print(f"[{now:%H:%M:%S}] {client}  people: {people}  ({proc_ms:.0f} ms, {n / 1024:.0f} KB)")

            if SAVE_FRAMES:
                stamp = f"{now:%Y%m%d_%H%M%S_%f}"[:-3]
                cv2.imwrite(str(folder / "frames" / "raw" / f"{stamp}.jpg"), img)
                cv2.imwrite(str(folder / "frames" / "annotated" / f"{stamp}_{people}p.jpg"), res.plot())
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"[WARN] {client}: {e!r}")
    finally:
        conn.close()
        if run_id is not None:
            runs.close(run_id)
        print(f"[INFO] {client} disconnected")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    runs = Runs()

    print(f"[INFO] Loading {MODEL} ...")
    model = YOLO(MODEL)
    model.predict(np.zeros((64, 64, 3), np.uint8), verbose=False)  # warm-up: first call is slow
    model_lock = threading.Lock()

    threading.Thread(target=metrics_loop, args=(runs,), daemon=True).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(16)
    print(f"[INFO] Server listening on {HOST}:{PORT}  (Ctrl+C to stop)  -> {RESULTS_ROOT}/<run_id>/")

    try:
        while True:
            conn, addr = srv.accept()
            threading.Thread(target=handle_client, args=(conn, addr, model, model_lock, runs), daemon=True).start()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
