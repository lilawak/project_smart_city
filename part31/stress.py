"""
Partie 3 (tâche 3.2) - trouver la limite sans ouvrir des dizaines de terminaux.
Simule des caméras virtuelles (même image envoyée par chacune toutes les 5 s),
en ajoutant --step caméras toutes les --step-seconds secondes.

Exemple :  python stress.py --url ../material/image.png --step 5 --max-cameras 60
"""
import argparse
import threading
import time
import uuid

import cv2

import config
from client import make_grabber
from common import connect, send_frame


def virtual_camera(name, jpeg, args, results, stop):
    cam_id = uuid.uuid4().hex
    prev, missed, sock = 0.0, 0, None
    next_t = time.monotonic()
    while not stop.is_set():
        try:
            if sock is None:
                sock = connect(args.host, args.port)
            t0 = time.perf_counter()
            ans, _, _ = send_frame(sock, {"camera": name, "id": cam_id, "interval": args.interval,
                                          "prev_response_ms": prev, "missed": missed}, jpeg)
            prev = (time.perf_counter() - t0) * 1000
            results.append((prev, ans.get("vm", {})))
        except (OSError, ValueError) as e:
            print(f"[{name}] {e}")
            sock = None
        next_t += args.interval
        late = time.monotonic() - next_t
        if late > 0:
            skipped = int(late // args.interval) + 1
            missed += skipped
            next_t += skipped * args.interval
        stop.wait(max(0.0, next_t - time.monotonic()))
    if sock is not None:
        sock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="image ou flux dont on prend UNE image")
    p.add_argument("--host", default=config.VM_HOST)
    p.add_argument("--port", type=int, default=config.VM_PORT)
    p.add_argument("--interval", type=float, default=config.INTERVAL)
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--step-seconds", type=float, default=45)
    p.add_argument("--max-cameras", type=int, default=60)
    p.add_argument("--quality", type=int, default=85)
    args = p.parse_args()

    frame = make_grabber(args.url)()
    if frame is None:
        p.error("impossible de lire une image depuis --url")
    jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()

    stop = threading.Event()
    results = []
    count = 0
    try:
        while count < args.max_cameras:
            new = min(args.step, args.max_cameras - count)
            for i in range(new):
                count += 1
                threading.Thread(target=virtual_camera, daemon=True,
                                 args=(f"sim{count:03d}", jpeg, args, results, stop)).start()
                time.sleep(args.interval / new)  # départs répartis sur un intervalle
            results.clear()
            time.sleep(args.step_seconds)
            sample = list(results)
            if not sample:
                print(f"{count} caméras : aucune réponse -> limite dépassée")
                break
            times = sorted(r[0] for r in sample)
            p95 = times[int(0.95 * (len(times) - 1))]
            vm = sample[-1][1]
            print(f"{count:3d} caméras : réponse moy {sum(times) / len(times):.0f} ms, p95 {p95:.0f} ms, "
                  f"CPU moy {vm.get('cpu_mean', 0):.0f} %")
            if p95 > args.interval * 1000:
                print(f"Limite atteinte : p95 > {args.interval:.0f} s avec {count} caméras.")
                break
    except KeyboardInterrupt:
        print("\nArrêt.")
    finally:
        stop.set()
        time.sleep(1)


if __name__ == "__main__":
    main()
