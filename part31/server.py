"""
Partie 3 - serveur (sur la VM). Reçoit les images de plusieurs caméras, compte
les personnes avec YOLOv8 et mesure les performances globales de la VM.

Écrit dans ~/part3_results/<nom de la caméra>/ (ex. cam1/) :
  requests.csv  une ligne par image (caméra, personnes, tailles, temps)
  metrics.csv   CPU / RAM / nombre de caméras, une ligne par seconde
  session.txt   lancement du serveur pendant lequel ces données ont été écrites

Les caméras virtuelles de stress.py vont toutes dans le dossier stress/.
Relancer une caméra remplace les anciennes données de son dossier.
"""
import argparse
import csv
import json
import re
import socket
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
from ultralytics import YOLO

import config
from common import recv_block, send_block

PERSON_CLASS_ID = 0


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


class Stats:
    """État global partagé par tous les threads."""

    def __init__(self, root, session, price):
        self.lock = threading.Lock()
        self.root, self.session = root, session
        self.price = price
        self.cameras = {}  # identifiant d'instance -> (numéro de connexion, dossier)
        self.folders = {}  # dossier -> fichiers CSV ouverts
        self.seen = set()
        self.idle = deque(maxlen=30)  # mesures à vide, recopiées dans chaque dossier
        self.cameras_max = 0
        self.cpu_sum = self.cpu_max = self.ram_sum = self.ram_max = self.ram_proc = 0.0
        self.samples = 0
        self.active_s = 0.0
        self.total_bytes = 0
        self.responses = deque(maxlen=5000)

    def _open(self, folder):
        """(Re)crée les fichiers d'un dossier de caméra."""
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
            # nouveau lancement de la caméra -> nouvelles données ; reconnexion -> on continue
            if folder not in self.folders or (cam_id not in self.seen and not busy):
                self._open(folder)
            self.seen.add(cam_id)
            self.cameras[cam_id] = (conn_no, folder)
            self.cameras_max = max(self.cameras_max, len(self.cameras))

    def leave(self, cam_id, conn_no):
        with self.lock:
            if self.cameras.get(cam_id, (None,))[0] == conn_no:  # pas déjà remplacée par une reconnexion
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
            if n:  # les moyennes ne comptent que les périodes avec des caméras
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
                "cost": self.price * self.active_s / 3600,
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


def handle_client(conn, addr, conn_no, model, model_lock, stats, run_id, conf):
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

            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                send_block(conn, json.dumps({"ok": False, "error": "image illisible"}).encode())
                continue

            t0 = time.perf_counter()
            with model_lock:  # une inférence à la fois : l'attente = file d'attente
                t1 = time.perf_counter()
                res = model.predict(img, classes=[PERSON_CLASS_ID], conf=conf, verbose=False)[0]
                t2 = time.perf_counter()
            boxes = [[round(float(v)) for v in xyxy] + [round(float(c), 2)]
                     for xyxy, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
            queue_ms, proc_ms = (t1 - t0) * 1000, (t2 - t1) * 1000

            body = json.dumps({"ok": True, "run_id": run_id, "people": len(boxes), "boxes": boxes,
                               "queue_ms": round(queue_ms, 1), "proc_ms": round(proc_ms, 1),
                               "vm": stats.snapshot()}).encode("utf-8")
            bytes_in, bytes_out = 8 + len(head_raw) + len(jpeg), 4 + len(body)
            prev = float(head.get("prev_response_ms") or 0)
            stats.record(folder, [stamp(), name, len(boxes), bytes_in, bytes_out, f"{queue_ms:.1f}", f"{proc_ms:.1f}",
                                  f"{prev:.0f}", int(head.get("missed", 0)), head.get("interval", config.INTERVAL)],
                         bytes_in + bytes_out, prev)
            send_block(conn, body)
            print(f"{datetime.now():%H:%M:%S} {name:<12} personnes: {len(boxes):<3} "
                  f"YOLO {proc_ms:.0f} ms  attente {queue_ms:.0f} ms  caméras: {len(stats.cameras)}")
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
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--price-per-hour", type=float, default=config.PRICE_PER_HOUR)
    args = p.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path.home() / config.REMOTE_DIR

    print(f"[INFO] Chargement de {args.model} ...")
    model = YOLO(args.model)
    model.predict(np.zeros((64, 64, 3), np.uint8), verbose=False)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(128)

    root.mkdir(parents=True, exist_ok=True)
    stats = Stats(root, run_id, args.price_per_hour)
    model_lock = threading.Lock()
    threading.Thread(target=metrics_loop, args=(stats,), daemon=True).start()
    print(f"[INFO] Serveur prêt sur le port {args.port}  (Ctrl+C pour arrêter)")

    conn_no = 0
    try:
        while True:
            conn, addr = srv.accept()
            conn_no += 1
            threading.Thread(target=handle_client, daemon=True,
                             args=(conn, addr, conn_no, model, model_lock, stats, run_id, args.conf)).start()
    except KeyboardInterrupt:
        print("\nArrêt.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
