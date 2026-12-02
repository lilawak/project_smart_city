"""
Part 2 (Task 2.3) - runs on the Azure VM.

Receives frames from one or more clients over TCP, counts people with YOLOv8,
sends the count back, and logs everything to CSV files:

  <out>/people_count.csv   timestamp,people                      (task 2.3)
  <out>/requests.csv       one row per frame (sizes, timings)    (task 2.4)
  <out>/metrics.csv        CPU / RAM of the VM, once per second  (task 2.4)

Protocol (very small, binary):
  client -> server : 4-byte big-endian length N, then N bytes of JPEG image
  server -> client : 4-byte big-endian length M, then M bytes of JSON,
                     e.g. {"ok": true, "people": 3, "proc_ms": 412.5}

Usage:
  python server.py                       # listens on 0.0.0.0:5000
  python server.py --port 5000 --out results_server --save-frames
"""
import argparse
import csv
import json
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

PERSON_CLASS_ID = 0  # COCO class 0 = person
MAX_FRAME_BYTES = 10 * 1024 * 1024  # refuse anything bigger (protects the 1 GB VM)


def recv_exact(conn, n):
    """Read exactly n bytes, or return None if the peer closed the connection."""
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def send_json(conn, obj):
    body = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("!I", len(body)) + body)
    return 4 + len(body)


class Logger:
    """Thread-safe CSV writers (several clients write at the same time)."""

    def __init__(self, out):
        out.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.f_people = open(out / "people_count.csv", "a", newline="")
        self.f_req = open(out / "requests.csv", "a", newline="")
        self.w_people = csv.writer(self.f_people)
        self.w_req = csv.writer(self.f_req)
        if self.f_people.tell() == 0:
            self.w_people.writerow(["timestamp", "people"])
        if self.f_req.tell() == 0:
            self.w_req.writerow(["timestamp", "client", "bytes_in", "bytes_out", "people", "proc_ms"])

    def log(self, now, client, bytes_in, bytes_out, people, proc_ms):
        ts = now.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            self.w_people.writerow([ts, people])
            self.w_req.writerow([f"{now:%Y-%m-%d %H:%M:%S.%f}"[:-3], client, bytes_in, bytes_out, people, f"{proc_ms:.1f}"])
            self.f_people.flush()
            self.f_req.flush()


def metrics_loop(path, interval):
    """Sample VM CPU/RAM every `interval` seconds (task 2.4)."""
    proc = psutil.Process()
    proc.cpu_percent(None)  # first call only primes the counter
    psutil.cpu_percent(None)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "cpu_system_pct", "cpu_process_pct", "ram_system_used_mb", "ram_system_pct", "ram_process_mb"])
        while True:
            time.sleep(interval)
            vm = psutil.virtual_memory()
            w.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                psutil.cpu_percent(None),
                proc.cpu_percent(None),  # can exceed 100 on multi-core (100 = one full core)
                round((vm.total - vm.available) / 1e6, 1),
                vm.percent,
                round(proc.memory_info().rss / 1e6, 1),
            ])
            f.flush()


def handle_client(conn, addr, model, model_lock, logger, args, frames_dir):
    client = f"{addr[0]}:{addr[1]}"
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.settimeout(args.idle_timeout)
    print(f"[INFO] {client} connected")
    try:
        while True:
            header = recv_exact(conn, 4)
            if header is None:
                break
            (n,) = struct.unpack("!I", header)
            if n == 0 or n > MAX_FRAME_BYTES:
                send_json(conn, {"ok": False, "error": f"bad frame size {n}"})
                break
            data = recv_exact(conn, n)
            if data is None:
                break
            now = datetime.now()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                bytes_out = send_json(conn, {"ok": False, "error": "could not decode image"})
                logger.log(now, client, 4 + n, bytes_out, -1, 0.0)
                continue

            t0 = time.perf_counter()
            with model_lock:  # one inference at a time: the VM has 1 vCPU / 1 GB RAM
                res = model.predict(img, classes=[PERSON_CLASS_ID], conf=args.conf, verbose=False)[0]
            proc_ms = (time.perf_counter() - t0) * 1000
            people = len(res.boxes)

            bytes_out = send_json(conn, {"ok": True, "people": people, "proc_ms": round(proc_ms, 1)})
            logger.log(now, client, 4 + n, bytes_out, people, proc_ms)
            print(f"[{now:%H:%M:%S}] {client}  people: {people}  ({proc_ms:.0f} ms, {n / 1024:.0f} KB)")

            if frames_dir is not None:
                stamp = f"{now:%Y%m%d_%H%M%S_%f}"[:-3]
                cv2.imwrite(str(frames_dir / "raw" / f"{stamp}.jpg"), img)
                cv2.imwrite(str(frames_dir / "annotated" / f"{stamp}_{people}p.jpg"), res.plot())
    except (socket.timeout, ConnectionError) as e:
        print(f"[WARN] {client}: {e}")
    finally:
        conn.close()
        print(f"[INFO] {client} disconnected")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = accept connections from outside (needed on the VM)")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold (default 0.5, same as part 1)")
    p.add_argument("--out", default="results_server")
    p.add_argument("--save-frames", action="store_true", help="also keep raw + annotated frames (to check detection by eye)")
    p.add_argument("--metrics-interval", type=float, default=1.0)
    p.add_argument("--idle-timeout", type=float, default=120, help="close a client silent for this many seconds")
    args = p.parse_args()

    out = Path(args.out)
    logger = Logger(out)
    frames_dir = None
    if args.save_frames:
        frames_dir = out / "frames"
        (frames_dir / "raw").mkdir(parents=True, exist_ok=True)
        (frames_dir / "annotated").mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading {args.model} ...")
    model = YOLO(args.model)
    model.predict(np.zeros((64, 64, 3), np.uint8), verbose=False)  # warm-up: first call is slow
    model_lock = threading.Lock()

    threading.Thread(target=metrics_loop, args=(out / "metrics.csv", args.metrics_interval), daemon=True).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(16)
    print(f"[INFO] Server listening on {args.host}:{args.port}  (Ctrl+C to stop)  -> {out}/")

    try:
        while True:
            conn, addr = srv.accept()
            threading.Thread(
                target=handle_client,
                args=(conn, addr, model, model_lock, logger, args, frames_dir),
                daemon=True,
            ).start()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
