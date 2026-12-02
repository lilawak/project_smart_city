"""
Part 2 (Task 2.2) - runs on the LOCAL machine.

Same frame capture as part 1 (one frame every N seconds from a stream / YouTube
live / image file), but instead of running YOLO locally the frame is JPEG-encoded
and sent to the server on the Azure VM, which sends back the number of people.

Writes <out>/client_log.csv (one row per frame) with the numbers needed for task 2.4:
  timestamp, people, frame_w, frame_h, raw_bytes, jpeg_bytes,
  bytes_sent, bytes_received, response_ms, server_proc_ms

Examples:
  python client.py --host 20.1.2.3 --url "https://www.youtube.com/watch?v=XXXX" --duration 15
  python client.py --host localhost --url ../material/image.png --max-frames 5
"""
import argparse
import csv
import json
import os
import socket
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2


# ----------------------------------------------------------------------------
# Frame capture: copied from part1/capture_count.py so this folder is self-contained
# ----------------------------------------------------------------------------
def resolve_url(url):
    """YouTube links are converted to a direct stream URL with yt-dlp."""
    if "youtube.com" in url or "youtu.be" in url:
        try:
            out = subprocess.run(
                [sys.executable, "-m", "yt_dlp", "-g", "-f", "bv*[height<=1080]/bv*/b", url],
                capture_output=True, text=True, check=True, timeout=90,
            )
            direct = out.stdout.strip().splitlines()[0]
            print("[INFO] YouTube link resolved to a direct stream.")
            return direct
        except Exception as e:
            raise RuntimeError(f"Could not resolve the YouTube link (did you run 'pip install yt-dlp'?): {e}")
    return url


def make_grabber(url):
    state = {"url": resolve_url(url), "fails": 0}

    def grab():
        if state["url"].lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            frame = cv2.imread(state["url"])  # plain image file: no video decoder needed
            return frame
        # Re-open each time so we get the CURRENT frame, not a stale buffered one
        cap = cv2.VideoCapture(state["url"])
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if ok:
            state["fails"] = 0
            return frame
        state["fails"] += 1
        if state["fails"] >= 3:  # YouTube stream links expire after a few hours
            state["fails"] = 0
            try:
                state["url"] = resolve_url(url)
            except RuntimeError as e:
                print(f"[WARN] {e}")
        return None

    return grab


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("server closed the connection")
        buf.extend(chunk)
    return bytes(buf)


def connect(host, port, timeout):
    s = socket.create_connection((host, port), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.settimeout(timeout)
    return s


def send_frame(sock, jpeg):
    """Send one JPEG, wait for the JSON answer. Returns (answer_dict, bytes_sent, bytes_received)."""
    sock.sendall(struct.pack("!I", len(jpeg)) + jpeg)
    (m,) = struct.unpack("!I", recv_exact(sock, 4))
    body = recv_exact(sock, m)
    return json.loads(body.decode("utf-8")), 4 + len(jpeg), 4 + m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="stream link, YouTube link, or image/video file (same as part 1)")
    p.add_argument("--referer", help="website address to send as Referer, if the stream refuses to open")
    p.add_argument("--host", default="localhost", help="public IP (or DNS name) of the Azure VM")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--interval", type=float, default=5.0, help="seconds between frames (default 5)")
    p.add_argument("--duration", type=float, default=0, help="minutes to run; 0 = until Ctrl+C")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames; 0 = no limit")
    p.add_argument("--quality", type=int, default=85, help="JPEG quality 1-100 (default 85)")
    p.add_argument("--max-width", type=int, default=0, help="downscale frames wider than this (0 = keep original size)")
    p.add_argument("--timeout", type=float, default=60, help="network timeout in seconds")
    p.add_argument("--out", default="results_client")
    args = p.parse_args()

    if args.referer:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"headers;Referer: {args.referer}\r\nUser-Agent: Mozilla/5.0\r\n"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "client_log.csv"
    new_file = not csv_path.exists()

    try:
        grab = make_grabber(args.url)
    except RuntimeError as e:
        p.error(str(e))

    end = time.monotonic() + args.duration * 60 if args.duration else None
    next_t = time.monotonic()
    sent_frames = 0
    sock = None
    print(f"Sending a frame every {args.interval}s to {args.host}:{args.port} -> {csv_path}  (Ctrl+C to stop)")

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "people", "frame_w", "frame_h", "raw_bytes", "jpeg_bytes",
                             "bytes_sent", "bytes_received", "response_ms", "server_proc_ms"])
        try:
            while (end is None or time.monotonic() < end) and (not args.max_frames or sent_frames < args.max_frames):
                frame = grab()
                now = datetime.now()
                if frame is None:
                    print(f"[{now:%H:%M:%S}] WARN: could not read a frame, retrying next cycle")
                else:
                    if args.max_width and frame.shape[1] > args.max_width:
                        scale = args.max_width / frame.shape[1]
                        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    h, w = frame.shape[:2]
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                    jpeg = buf.tobytes()
                    try:
                        if sock is None:
                            sock = connect(args.host, args.port, args.timeout)
                            print(f"[INFO] Connected to {args.host}:{args.port}")
                        t0 = time.perf_counter()
                        ans, b_sent, b_recv = send_frame(sock, jpeg)
                        resp_ms = (time.perf_counter() - t0) * 1000
                        if ans.get("ok"):
                            writer.writerow([now.strftime("%Y-%m-%d %H:%M:%S"), ans["people"], w, h, frame.nbytes,
                                             len(jpeg), b_sent, b_recv, f"{resp_ms:.0f}", ans["proc_ms"]])
                            f.flush()
                            sent_frames += 1
                            print(f"[{now:%H:%M:%S}] people: {ans['people']}  ({w}x{h}, {len(jpeg)/1024:.0f} KB sent, "
                                  f"response {resp_ms:.0f} ms, server {ans['proc_ms']:.0f} ms)")
                        else:
                            print(f"[{now:%H:%M:%S}] server error: {ans.get('error')}")
                    except (OSError, ConnectionError, json.JSONDecodeError) as e:
                        print(f"[{now:%H:%M:%S}] WARN: {e}  -> will reconnect next cycle")
                        if sock is not None:
                            sock.close()
                        sock = None
                next_t += args.interval
                time.sleep(max(0.0, next_t - time.monotonic()))
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            if sock is not None:
                sock.close()


if __name__ == "__main__":
    main()
