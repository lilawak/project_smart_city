"""
Part 2 (Task 2.2) - runs on the LOCAL machine.

Sends one frame every N seconds to the VM, which answers with the number of people.
At the end (--duration reached or Ctrl+C): copies the VM CSVs, prints the summary
and saves part2_performance.png in <LOCAL_DIR>/<run_id>/.

  python client.py --url "<stream>" [--duration MINUTES] [--interval SECONDS]
"""
import argparse
import csv
import json
import os
import secrets
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

import analysis
import config

PORT = 5000
TIMEOUT = 60       # network timeout, seconds
JPEG_QUALITY = 85  # 1-100
MAX_WIDTH = 0      # downscale wider frames (0 = keep original size)
MAX_FRAMES = 0     # stop after N frames (0 = no limit)
REFERER = os.getenv("STREAM_REFERER", "")  # only if a stream refuses to open without it
CSV_HEADER = ["timestamp", "people", "frame_w", "frame_h", "raw_bytes", "jpeg_bytes",
              "bytes_sent", "bytes_received", "response_ms", "server_proc_ms", "cpu_pct", "ram_pct"]


# --- Capture ----------------------------------------------------------------
def resolve_url(url):
    """YouTube links are converted to a direct stream URL with yt-dlp."""
    if "youtube.com" not in url and "youtu.be" not in url:
        return url
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "-g", "-f", "bv*[height<=1080]/bv*/b", url],
                         capture_output=True, text=True, check=True, timeout=90)
    return out.stdout.splitlines()[0]


def grab_frame(source):
    """Return the CURRENT frame (the stream is re-opened each time), or None."""
    if source.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        return cv2.imread(source)
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# --- Network: every message is a 4-byte length followed by the payload -------
def send_block(sock, data):
    sock.sendall(struct.pack("!I", len(data)) + data)


def connect(run_id):
    sock = socket.create_connection((config.SSH_HOST, PORT), timeout=TIMEOUT)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send_block(sock, json.dumps({"run_id": run_id}).encode())
    return sock, sock.makefile("rb")


def read_answer(reader):
    """Return (answer_dict, bytes_received)."""
    header = reader.read(4)
    if len(header) < 4:
        raise ConnectionError("server closed the connection")
    body = reader.read(struct.unpack("!I", header)[0])
    return json.loads(body), 4 + len(body)


# --- End of run -------------------------------------------------------------
def fetch_csvs(run_id, dest):
    """Copy the 3 CSV files of this run from the VM. Returns True on success."""
    dest.mkdir(exist_ok=True)
    remote = f"{config.SSH_USER}@{config.SSH_HOST}:{config.REMOTE_DIR}/{run_id}"
    files = [f"{remote}/{name}.csv" for name in ("people_count", "requests", "metrics")]
    print(f"[INFO] Copying CSV files from the VM -> {dest}")
    try:
        subprocess.run(["scp", "-i", config.SSH_KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                        "-o", "StrictHostKeyChecking=accept-new", *files, str(dest)],
                       check=True, timeout=300)
        return True
    except (OSError, subprocess.SubprocessError) as e:
        print(f"[WARN] scp failed: {e}")
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="stream link, YouTube link, or image/video file")
    p.add_argument("--duration", type=float, default=0, help="minutes to run; 0 = until Ctrl+C")
    p.add_argument("--interval", type=float, default=5.0, help="seconds between frames (default 5)")
    args = p.parse_args()

    if REFERER:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"headers;Referer: {REFERER}\r\nUser-Agent: Mozilla/5.0\r\n"
    try:
        source = resolve_url(args.url)
    except (subprocess.SubprocessError, IndexError) as e:
        p.error(f"could not resolve the YouTube link (is yt-dlp installed?): {e}")

    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
    run_dir = Path(config.LOCAL_DIR) / run_id
    run_dir.mkdir(parents=True)
    window = analysis.LiveWindow()

    # Ctrl+C only raises a flag: the current frame finishes, then the end-of-run steps run once
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    end = time.monotonic() + args.duration * 60 if args.duration else float("inf")
    next_t = time.monotonic()
    rows, fails, sock, reader = [], 0, None, None

    def running():
        return not stop.is_set() and time.monotonic() < end and not (MAX_FRAMES and len(rows) >= MAX_FRAMES)

    print(f"Run {run_id}: one frame every {args.interval}s to {config.SSH_HOST}:{PORT}  (Ctrl+C to stop)")
    with open(run_dir / "client_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, CSV_HEADER)
        writer.writeheader()

        while running():
            frame = grab_frame(source)
            now = datetime.now()
            if frame is None:
                print("[WARN] could not read a frame")
                fails += 1
                if fails % 3 == 0:  # YouTube stream links expire after a few hours
                    try:
                        source = resolve_url(args.url)
                    except (subprocess.SubprocessError, IndexError) as e:
                        print(f"[WARN] {e}")
            else:
                fails = 0
                if MAX_WIDTH and frame.shape[1] > MAX_WIDTH:
                    scale = MAX_WIDTH / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()
                try:
                    if sock is None:
                        sock, reader = connect(run_id)
                    t0 = time.perf_counter()
                    send_block(sock, jpeg)
                    ans, received = read_answer(reader)
                    response_ms = round((time.perf_counter() - t0) * 1000)
                    if ans["ok"]:
                        row = {
                            "timestamp": f"{now:%Y-%m-%d %H:%M:%S}",
                            "people": ans["people"],
                            "frame_w": frame.shape[1],
                            "frame_h": frame.shape[0],
                            "raw_bytes": frame.nbytes,
                            "jpeg_bytes": len(jpeg),
                            "bytes_sent": 4 + len(jpeg),
                            "bytes_received": received,
                            "response_ms": response_ms,
                            "server_proc_ms": ans["proc_ms"],
                            "cpu_pct": ans["cpu_pct"],
                            "ram_pct": ans["ram_pct"],
                        }
                        writer.writerow(row)
                        f.flush()
                        rows.append(row)
                        print(f"[{now:%H:%M:%S}] people: {ans['people']} | response {response_ms} ms "
                              f"(YOLO {ans['proc_ms']:.0f} ms) | {len(jpeg) / 1024:.0f} KB | "
                              f"VM CPU {ans['cpu_pct']:.0f}% RAM {ans['ram_pct']:.0f}%")
                        window.update(rows)
                    else:
                        print(f"[WARN] server error: {ans.get('error')}")
                except (OSError, ValueError, KeyError) as e:
                    print(f"[WARN] {e!r} -> reconnecting next cycle")
                    if sock:
                        reader.close()
                        sock.close()
                    sock = None

            next_t += args.interval
            while running() and time.monotonic() < next_t:
                window.pump()  # keeps the window responsive
                time.sleep(0.1)

    if sock:
        reader.close()
        sock.close()
    window.close()
    if rows:
        analysis.run_analysis(run_dir, use_server=fetch_csvs(run_id, run_dir / "server"))
    else:
        print("[WARN] No frame was processed: no transfer, no summary.")


if __name__ == "__main__":
    main()
