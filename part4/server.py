"""
Partie 4 - serveur (sur la VM). Reçoit les images de plusieurs caméras, les envoie à
Azure AI Vision (Tags + People Detection) et mesure les performances globales de la VM.
Écrit dans ~/part4_results/<caméra>/ : requests.csv, metrics.csv, session.txt (comme la partie 3).
"""
import argparse
import csv
import json
import re
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError

import config
from common import recv_block, send_block


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


class Stats:
    """État global partagé par tous les threads."""

    def __init__(self, root, session, price, ai_price):
        self.lock = threading.Lock()
        self.root, self.session = root, session
        self.price, self.ai_price = price, ai_price
        self.calls = 0
        self.cameras = {}
        self.folders = {}
        self.seen = set()
        self.idle = deque(maxlen=30)
        self.cameras_max = 0
        self.cpu_sum = self.cpu_max = self.ram_sum = self.ram_max = self.ram_proc = 0.0
        self.samples = 0
        self.active_s = 0.0
        self.total_bytes = 0
        self.responses = deque(maxlen=5000)

    def _open(self, folder):
        old = self.folders.pop(folder, None)
        if old:
            old["f_req"].close()
            old["f_met"].close()
        out = self.root / folder
        out.mkdir(parents=True, exist_ok=True)
        (out / "session.txt").write_text(self.session + "\n")
        d = {"f_req": open(out / "requests.csv", "w", newline=""),
             "f_met": open(out / "metrics.csv", "w", newline="")}
        d["req"], d["met"] = csv.writer(d["f_req"]), csv.writer(d["f_met"])
        d["req"].writerow(["timestamp", "camera", "people", "bytes_in", "bytes_out", "queue_ms",
                           "proc_ms", "prev_response_ms", "missed", "interval", "cameras"])
        d["met"].writerow(["timestamp", "cpu_pct", "cpu_process_pct", "ram_used_mb", "ram_pct",
                           "ram_process_mb", "cameras", "price_per_hour"])
        d["met"].writerows(self.idle)
        d["f_req"].flush()
        d["f_met"].flush()
        self.folders[folder] = d

    def join(self, cam_id, conn_no, folder):
        with self.lock:
            busy = any(f == folder for _, f in self.cameras.values())
            if folder not in self.folders or (cam_id not in self.seen and not busy):
                self._open(folder)
            self.seen.add(cam_id)
            self.cameras[cam_id] = (conn_no, folder)
            self.cameras_max = max(self.cameras_max, len(self.cameras))

    def leave(self, cam_id, conn_no):
        with self.lock:
            if self.cameras.get(cam_id, (None,))[0] == conn_no:
                del self.cameras[cam_id]

    def sample(self, dt, proc):
        mem = psutil.virtual_memory()
        cpu = psutil.cpu_percent(None)
        cpu_p = proc.cpu_percent(None)
        used = (mem.total - mem.available) / 1e6
        rss = proc.memory_info().rss / 1e6
        with self.lock:
            n = len(self.cameras)
            self.ram_proc = rss
            if n:
                self.samples += 1
                self.active_s += dt
                self.cpu_sum += cpu
                self.cpu_max = max(self.cpu_max, cpu)
                self.ram_sum += used
                self.ram_max = max(self.ram_max, used)
            row = [stamp(), cpu, cpu_p, round(used, 1), mem.percent, round(rss, 1), n, self.price]
            if not n:
                self.idle.append(row)
            for folder in {f for _, f in self.cameras.values()}:
                self.folders[folder]["met"].writerow(row)
                self.folders[folder]["f_met"].flush()

    def record(self, folder, row, bytes_total, prev_response_ms):
        with self.lock:
            self.total_bytes += bytes_total
            self.calls += 1
            if prev_response_ms:
                self.responses.append(prev_response_ms)
            self.folders[folder]["req"].writerow(row + [len(self.cameras)])
            self.folders[folder]["f_req"].flush()

    def snapshot(self):
        with self.lock:
            k = max(self.samples, 1)
            resp = np.array(self.responses) if self.responses else np.zeros(1)
            return {
                "cameras": len(self.cameras), "cameras_max": self.cameras_max,
                "cpu_mean": self.cpu_sum / k, "cpu_max": self.cpu_max,
                "ram_mean_mb": self.ram_sum / k, "ram_max_mb": self.ram_max, "ram_process_mb": self.ram_proc,
                "total_mb": self.total_bytes / 1e6,
                "kbit_s": self.total_bytes * 8 / 1000 / max(self.active_s, 1.0),
                "resp_mean_ms": float(resp.mean()), "resp_p95_ms": float(np.percentile(resp, 95)),
                "active_s": self.active_s, "price_per_hour": self.price,
                "cost": self.price * self.active_s / 3600 + self.calls * self.ai_price,
            }


def metrics_loop(stats):
    proc = psutil.Process()
    proc.cpu_percent(None)
    psutil.cpu_percent(None)
    last = time.monotonic()
    while True:
        time.sleep(1.0)
        now = time.monotonic()
        stats.sample(now - last, proc)
        last = now


def analyze_frame(azure, jpeg, conf):
    """Un appel Azure : Tags + People. Retourne (boîtes [x1,y1,x2,y2,conf], tags [[nom, conf]])."""
    res = azure.analyze(image_data=jpeg, visual_features=[VisualFeatures.TAGS, VisualFeatures.PEOPLE])
    boxes = []
    if res.people:
        for p in res.people.list:
            if p.confidence >= conf:
                b = p.bounding_box
                boxes.append([b.x, b.y, b.x + b.width, b.y + b.height, round(float(p.confidence), 2)])
    tags = [[t.name, round(float(t.confidence), 2)] for t in (res.tags.list if res.tags else [])][:10]
    return boxes, tags


def handle_client(conn, addr, conn_no, azure, stats, run_id, conf):
    cam_id = name = folder = None
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.settimeout(120)
    try:
        while True:
            head_raw = recv_block(conn, 4096)
            jpeg = recv_block(conn)
            head = json.loads(head_raw.decode("utf-8"))
            if cam_id is None:
                cam_id = str(head["id"])
                name = re.sub(r"[^\w.-]", "_", str(head["camera"]))[:40].strip(".") or "camera"
                folder = "stress" if re.fullmatch(r"sim\d{3}", name) else name
                stats.join(cam_id, conn_no, folder)
                print(f"[INFO] caméra '{name}' connectée depuis {addr[0]}  ({len(stats.cameras)} active(s))")

            t1 = time.perf_counter()
            try:
                boxes, tags = analyze_frame(azure, jpeg, conf)
            except HttpResponseError as e:  # ex. 429 = trop d'appels (limite du palier Azure)
                msg = f"Azure {e.status_code}: {e.message}"[:200]
                print(f"[WARN] {name} : {msg}")
                send_block(conn, json.dumps({"ok": False, "error": msg}).encode())
                continue
            proc_ms = (time.perf_counter() - t1) * 1000  # durée de l'appel Azure
            queue_ms = 0.0                                # pas de file : les appels sont parallèles

            body = json.dumps({"ok": True, "run_id": run_id, "people": len(boxes), "boxes": boxes, "tags": tags,
                               "queue_ms": 0.0, "proc_ms": round(proc_ms, 1),
                               "vm": stats.snapshot()}).encode("utf-8")
            bytes_in, bytes_out = 8 + len(head_raw) + len(jpeg), 4 + len(body)
            prev = float(head.get("prev_response_ms") or 0)
            stats.record(folder, [stamp(), name, len(boxes), bytes_in, bytes_out, f"{queue_ms:.1f}", f"{proc_ms:.1f}",
                                  f"{prev:.0f}", int(head.get("missed", 0)), head.get("interval", config.INTERVAL)],
                         bytes_in + bytes_out, prev)
            send_block(conn, body)
            top = ", ".join(f"{n} {c}" for n, c in tags[:3])
            print(f"{datetime.now():%H:%M:%S} {name:<12} personnes: {len(boxes):<3} "
                  f"Azure {proc_ms:.0f} ms  caméras: {len(stats.cameras)}  tags: {top}")
    except (OSError, ValueError, KeyError) as e:
        if str(e) != "connexion fermée":
            print(f"[WARN] {name or addr[0]} : {e}")
    finally:
        conn.close()
        if cam_id is not None:
            stats.leave(cam_id, conn_no)
            print(f"[INFO] caméra '{name}' déconnectée  ({len(stats.cameras)} active(s))")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=config.VM_PORT)
    p.add_argument("--conf", type=float, default=0.5, help="confiance minimale pour compter une personne")
    p.add_argument("--price-per-hour", type=float, default=config.PRICE_PER_HOUR)
    args = p.parse_args()

    if not config.AZURE_VISION_ENDPOINT or not config.AZURE_VISION_KEY:
        sys.exit("Définir AZURE_VISION_ENDPOINT et AZURE_VISION_KEY (variables d'environnement).")
    azure = ImageAnalysisClient(endpoint=config.AZURE_VISION_ENDPOINT,
                                credential=AzureKeyCredential(config.AZURE_VISION_KEY))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path.home() / config.REMOTE_DIR
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(128)

    root.mkdir(parents=True, exist_ok=True)
    stats = Stats(root, run_id, args.price_per_hour, config.AI_PRICE_PER_CALL)
    threading.Thread(target=metrics_loop, args=(stats,), daemon=True).start()
    print(f"[INFO] Serveur Azure AI Vision prêt sur le port {args.port}  (Ctrl+C pour arrêter)")

    conn_no = 0
    try:
        while True:
            conn, addr = srv.accept()
            conn_no += 1
            threading.Thread(target=handle_client, daemon=True,
                             args=(conn, addr, conn_no, azure, stats, run_id, args.conf)).start()
    except KeyboardInterrupt:
        print("\nArrêt.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()