"""
Partie 3 - client : UNE caméra par terminal (ou par PC).

Affiche le flux de la caméra en direct dans une fenêtre ; toutes les 5 s, envoie
une image à la VM et affiche le résultat dans le terminal. À la fin (touche q, Ctrl+C ou --duration), écrit
dans results_part4/<nom>_<date>/ : camera_log.csv, rapport.txt, graphe.png et
frames_annotated/.

Exemple :  python client.py --name cam1 --url "https://www.youtube.com/watch?v=..."
"""
import argparse
import csv
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from common import connect, send_frame, vm_lines

FIELDS = ["timestamp", "frame", "run_id", "people", "mean_conf", "frame_w", "frame_h", "bytes_sent",
          "bytes_received", "response_ms", "queue_ms", "proc_ms"]


def resolve_url(url):
    if "youtube.com" in url or "youtu.be" in url:
        try:
            out = subprocess.run(
                [sys.executable, "-m", "yt_dlp", "-g", "-f", "bv*[height<=1080]/bv*/b", url],
                capture_output=True, text=True, check=True, timeout=90,
            )
            return out.stdout.strip().splitlines()[0]
        except Exception as e:
            raise RuntimeError(f"Lien YouTube non résolu (pip install -U yt-dlp) : {e}")
    return url


def make_grabber(url):
    state = {"url": resolve_url(url), "fails": 0}

    def grab():
        if state["url"].lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            return cv2.imread(state["url"])
        cap = cv2.VideoCapture(state["url"])  # réouverture = image actuelle du direct
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if ok:
            state["fails"] = 0
            return frame
        state["fails"] += 1
        if state["fails"] >= 3:  # les liens YouTube expirent
            state["fails"] = 0
            try:
                state["url"] = resolve_url(url)
            except RuntimeError as e:
                print(f"[WARN] {e}")
        return None

    return grab


class LiveStream:
    """Lit le flux en continu (thread séparé) et garde la dernière image."""

    def __init__(self, url, stop):
        self.url, self.stop = url, stop
        self.direct = resolve_url(url)
        self.frame, self.stamp = None, 0.0
        self.ready = threading.Event()
        self.static = self.direct.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        if self.static:
            self.frame = cv2.imread(self.direct)
            self.ready.set()
        else:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while not self.stop.is_set():
            cap = cv2.VideoCapture(self.direct)
            fps = cap.get(cv2.CAP_PROP_FPS)
            period = 1 / fps if 1 <= fps <= 60 else 1 / 25
            due = time.monotonic()
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                self.frame, self.stamp = frame, time.monotonic()
                self.ready.set()
                # lecture à la vitesse réelle (les flux HLS arrivent par paquets)
                due = max(due + period, time.monotonic() - 1)
                self.stop.wait(max(0.0, due - time.monotonic()))
            cap.release()
            if self.stop.wait(1):
                break
            try:
                self.direct = resolve_url(self.url)  # lien expiré : on le renouvelle
            except RuntimeError as e:
                print(f"[WARN] {e}")

    def latest(self):
        """Dernière image, ou None si le flux est coupé depuis plus de 15 s."""
        if not self.static and time.monotonic() - self.stamp > 15:
            return None
        return self.frame


def annotate(frame, boxes):
    img = frame.copy()
    for x1, y1, x2, y2, conf in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, f"{conf:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return img


def worker(args, grab, ready, out, shared, stop):
    """Capture + envoi (dans un thread pour que la fenêtre reste réactive)."""
    cam_id = uuid.uuid4().hex
    sock = None
    prev_ms = 0.0
    missed = 0
    end = time.monotonic() + args.duration * 60 if args.duration else None
    if ready is not None:
        ready.wait(60)  # attendre la première image du flux
    next_t = time.monotonic()

    with open(out / "camera_log.csv", "w", newline="") as f:
        log = csv.DictWriter(f, FIELDS)
        log.writeheader()
        while not stop.is_set() and (end is None or time.monotonic() < end):
            response_ms = 0.0
            frame = grab()
            now = datetime.now()
            if frame is None:
                print(f"{now:%H:%M:%S} [{args.name}] image illisible, nouvel essai au prochain cycle")
            else:
                if args.max_width and frame.shape[1] > args.max_width:
                    s = args.max_width / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()
                header = {"camera": args.name, "id": cam_id, "interval": args.interval,
                          "prev_response_ms": prev_ms, "missed": missed}
                try:
                    if sock is None:
                        sock = connect(args.host, args.port)
                    t0 = time.perf_counter()
                    ans, sent, received = send_frame(sock, header, jpeg)
                    response_ms = prev_ms = (time.perf_counter() - t0) * 1000
                    if not ans.get("ok"):
                        raise ValueError(ans.get("error"))
                    people, boxes, vm = ans["people"], ans["boxes"], ans["vm"]
                    h, w = frame.shape[:2]
                    name = f"{now:%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(str(out / "frames_annotated" / name), annotate(frame, boxes))
                    row = dict(zip(FIELDS, [
                        now.strftime("%Y-%m-%d %H:%M:%S"), name, ans["run_id"], people,
                        round(sum(b[4] for b in boxes) / len(boxes), 3) if boxes else "", w, h, sent, received,
                        round(response_ms), ans["queue_ms"], ans["proc_ms"]]))
                    log.writerow(row)
                    f.flush()
                    with shared["lock"]:
                        shared["rows"].append(row)
                        shared["vm"] = vm
                    print(f"{now:%H:%M:%S} [{args.name}] personnes: {people:<3} réponse {response_ms:.0f} ms | "
                          f"VM : CPU {vm['cpu_mean']:.0f} %, RAM {vm['ram_mean_mb']:.0f} Mo, "
                          f"{vm['cameras']} caméra(s), {vm['cost']:.4f} $")
                except (OSError, ValueError) as e:
                    print(f"{now:%H:%M:%S} [{args.name}] erreur : {e} -> reconnexion au prochain cycle")
                    if sock is not None:
                        sock.close()
                    sock = None
            next_t += args.interval
            late = time.monotonic() - next_t
            if late > 0:  # en retard : on saute les créneaux au lieu d'envoyer en rafale
                skipped = int(late // args.interval) + 1
                next_t += skipped * args.interval
                if response_ms > args.interval * 1000:
                    missed += skipped
            stop.wait(max(0.0, next_t - time.monotonic()))
    if sock is not None:
        sock.close()


def write_report(name, out, rows, vm):
    if not rows:
        print("Aucune image traitée : pas de rapport.")
        return
    people = [r["people"] for r in rows]
    resp = [r["response_ms"] for r in rows]
    confs = [r["mean_conf"] for r in rows if r["mean_conf"] != ""]
    lines = [
                f"=== Caméra {name} ===",
                f"  Images traitées ....... {len(rows)}",
                f"  Personnes par image ... moyenne {sum(people) / len(people):.1f} | min {min(people)} | max {max(people)}",
                f"  Confiance Azure moyenne  {sum(confs) / len(confs):.2f}" if confs else "  Confiance Azure moyenne  -",
                "",
            ] + vm_lines(vm)
    text = "\n".join(lines)
    (out / "rapport.txt").write_text(text + "\n", encoding="utf-8")

    x = [datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S") for r in rows]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(x, people, marker="o")
    ax[0].set_title(f"{name} : personnes détectées")
    ax[1].plot(x, resp, marker="o", color="tab:orange")
    ax[1].set_title("Temps de réponse de cette caméra (ms)")
    for a in ax:
        a.set_ylim(bottom=0)
        a.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "graphe.png", dpi=150)
    print(f"\n{text}\n\nRésultats dans : {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="flux, lien YouTube en direct, image ou vidéo")
    p.add_argument("--name", default=f"{socket.gethostname()}-{os.getpid()}", help="nom unique de la caméra")
    p.add_argument("--host", default=config.VM_HOST)
    p.add_argument("--port", type=int, default=config.VM_PORT)
    p.add_argument("--interval", type=float, default=config.INTERVAL)
    p.add_argument("--duration", type=float, default=0, help="minutes ; 0 = jusqu'à q / Ctrl+C")
    p.add_argument("--quality", type=int, default=85)
    p.add_argument("--max-width", type=int, default=0)
    p.add_argument("--referer", help="en-tête Referer si le flux refuse de s'ouvrir")
    p.add_argument("--no-window", action="store_true")
    args = p.parse_args()
    args.name = "".join(c if c.isalnum() or c in "-_." else "_" for c in args.name)[:40]

    if args.referer:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"headers;Referer: {args.referer}\r\nUser-Agent: Mozilla/5.0\r\n"
    stop = threading.Event()
    stream = None
    try:
        if args.no_window:  # sans fenêtre : on n'ouvre le flux qu'au moment de capturer
            grab, ready = make_grabber(args.url), None
        else:
            stream = LiveStream(args.url, stop)
            grab, ready = stream.latest, stream.ready
    except RuntimeError as e:
        p.error(str(e))

    out = Path("results_part4") / f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}"
    (out / "frames_annotated").mkdir(parents=True, exist_ok=True)

    shared = {"lock": threading.Lock(), "rows": [], "vm": None}
    t = threading.Thread(target=worker, args=(args, grab, ready, out, shared, stop), daemon=True)
    t.start()
    print(f"[{args.name}] envoi vers {args.host}:{args.port}  (q dans la fenêtre ou Ctrl+C pour arrêter)")

    shown = False
    try:
        while t.is_alive():
            frame = stream.latest() if stream else None
            if frame is None:
                time.sleep(0.1)
                if shown:
                    cv2.waitKey(1)
                continue
            if not shown:
                cv2.namedWindow(args.name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
                cv2.resizeWindow(args.name, 800, int(800 * frame.shape[0] / frame.shape[1]))
                shown = True
            cv2.imshow(args.name, frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                print("\nArrêt demandé (touche q).")
                break
            if cv2.getWindowProperty(args.name, cv2.WND_PROP_VISIBLE) < 1:
                print("\nArrêt demandé (fenêtre fermée).")
                break
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # un 2e Ctrl+C ne coupe pas le rapport
        print("Écriture du rapport, patienter...")
        stop.set()
        t.join(timeout=15)
        if shown:
            cv2.destroyAllWindows()
        with shared["lock"]:
            rows, vm = list(shared["rows"]), shared["vm"]
        write_report(args.name, out, rows, vm)


if __name__ == "__main__":
    main()
