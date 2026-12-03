"""
PARTIE 4 - analyse (sur le PC). RÃ©cupÃ¨re automatiquement par scp les donnÃ©es de
la VM, puis produit dans results_vm/<nom>/ :
  rapport.txt   analyse des camÃ©ras, informations globales et nombre de
                camÃ©ras que la VM peut gÃ©rer (CPU, mÃ©moire, bande passante)
  global.png    CPU, RAM, bande passante, temps de rÃ©ponse au cours du temps
  cameras.png   personnes dÃ©tectÃ©es par camÃ©ra

Les informations globales couvrent toutes les camÃ©ras du mÃªme lancement du
serveur, mÃªme quand on demande une seule camÃ©ra.

Exemples :  python analyze.py          toutes les camÃ©ras  -> results_vm/tous/
            python analyze.py cam1     la camÃ©ra cam1      -> results_vm/cam1/
            python analyze.py stress   le test de limite   -> results_vm/stress/
"""
import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from common import vm_lines

SSH_OPTS = ["-i", config.SSH_KEY, "-o", "StrictHostKeyChecking=accept-new"]


def run_cmd(cmd):
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    except FileNotFoundError:
        sys.exit(f"Commande introuvable : {cmd[0]} (installer OpenSSH)")
    except subprocess.CalledProcessError as e:
        sys.exit(f"echec de {cmd[0]} : {e.stderr.strip()}")


def choose(sessions, camera):
    """Dossiers du meme lancement du serveur que la camera demandee (sinon le plus recent)."""
    if not sessions:
        sys.exit("Aucune donnee de camera trouvee.")
    if camera and camera not in sessions:
        sys.exit(f"Camera '{camera}' introuvable. Disponibles : {', '.join(sorted(sessions))}")
    session = sessions[camera] if camera else max(sessions.values())
    return sorted(n for n, s in sessions.items() if s == session)


def download(camera, data):
    remote = f"{config.VM_USER}@{config.VM_HOST}"
    listing = run_cmd(["ssh", *SSH_OPTS, remote, f"cd {config.REMOTE_DIR} && grep -H . */session.txt"])
    sessions = {line.split("/")[0]: line.split(":")[-1].strip() for line in listing.splitlines()}
    folders = choose(sessions, camera)
    data.mkdir(parents=True, exist_ok=True)
    print(f"Telechargement : {', '.join(folders)} ...")
    run_cmd(["scp", "-r", *SSH_OPTS, *[f"{remote}:{config.REMOTE_DIR}/{n}" for n in folders], str(data)])
    return folders


def capacity(r, m, max_cpu, max_ram, net_mbps):
    """Estime le nombre de camÃ©ras : (seuil - consommation Ã  vide) / consommation par camÃ©ra."""
    idle, act = m[m["cameras"] == 0], m[m["cameras"] > 0]
    # on Ã©carte les mesures saturÃ©es, qui sous-estiment le coÃ»t d'une camÃ©ra
    free = act[act["cpu_pct"] < max_cpu]
    free = free if len(free) >= 10 else act
    cam_s = free["cameras"].sum()  # une mesure par seconde -> camÃ©ras x secondes
    mean_n = free["cameras"].mean()
    ram_total = (act["ram_used_mb"] * 100 / act["ram_pct"]).median()

    result = []  # (ressource, Ã  vide, par camÃ©ra, seuil, unitÃ©, camÃ©ras max)

    def add(label, base, per_cam, limit, unit):
        n = int(max(limit - base, 0) / per_cam) if per_cam > 0 else None
        result.append((label, base, per_cam, limit, unit, n))

    base = idle["cpu_pct"].median() if len(idle) else 0.0
    add("Processeur", base, (free["cpu_pct"].mean() - base) / mean_n, max_cpu, "%")
    base = idle["ram_used_mb"].median() if len(idle) else act["ram_used_mb"].min()
    add("Memoire", base, (free["ram_used_mb"].mean() - base) / mean_n, ram_total * max_ram / 100, "Mo")
    kbit = (r["bytes_in"] + r["bytes_out"]).sum() * 8 / 1000 / act["cameras"].sum()
    add("Bande passante", 0.0, kbit / 1000, net_mbps, "Mbit/s")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("camera", nargs="?", help="nom de la camera (ex. cam1) ; vide = toutes")
    p.add_argument("--no-download", action="store_true", help="utiliser les fichiers deja copies")
    p.add_argument("--max-cpu", type=float, default=90, help="CPU maximal accepte en %% (defaut 90)")
    p.add_argument("--max-ram", type=float, default=90, help="mÃ©moire maximale acceptee en %% (defaut 90)")
    p.add_argument("--net-mbps", type=float, default=5000,
                   help="bande passante de la VM en Mbit/s (D2s v4 : 5000, a verifier)")
    args = p.parse_args()

    data = Path("results_vm") / "data"
    if args.no_download:
        folders = choose({d.parent.name: d.read_text().strip() for d in data.glob("*/session.txt")}, args.camera)
    else:
        folders = download(args.camera, data)
    out = Path("results_vm") / (args.camera or "tous")
    out.mkdir(parents=True, exist_ok=True)

    def load(folder, name):
        return pd.read_csv(data / folder / name, parse_dates=["timestamp"])

    r = pd.concat([load(n, "requests.csv") for n in folders]).sort_values("timestamp").reset_index(drop=True)
    # les mÃªmes mesures de la VM sont dans chaque dossier : on enlÃ¨ve les doublons
    m = pd.concat([load(n, "metrics.csv") for n in folders]).drop_duplicates("timestamp")
    m = m.sort_values("timestamp").reset_index(drop=True)
    shown = load(args.camera, "requests.csv")["camera"].unique() if args.camera else r["camera"].unique()
    active = m[m["cameras"] > 0]
    if r.empty or active.empty:
        sys.exit("Essai vide : aucune image resue par le serveur.")

    resp = r.loc[r["prev_response_ms"] > 0, "prev_response_ms"]
    if resp.empty:
        resp = pd.Series([0.0])
    total_bytes = (r["bytes_in"] + r["bytes_out"]).sum()
    active_s = float(len(active))  # une mesure par seconde
    price = float(m["price_per_hour"].iloc[0])
    vm = {
        "cameras": r["camera"].nunique(), "cameras_max": int(m["cameras"].max()),
        "cpu_mean": active["cpu_pct"].mean(), "cpu_max": active["cpu_pct"].max(),
        "ram_mean_mb": active["ram_used_mb"].mean(), "ram_max_mb": active["ram_used_mb"].max(),
        "ram_process_mb": active["ram_process_mb"].max(),
        "total_mb": total_bytes / 1e6, "kbit_s": total_bytes * 8 / 1000 / active_s,
        "resp_mean_ms": resp.mean(), "resp_p95_ms": resp.quantile(0.95),
        "active_s": active_s, "price_per_hour": price, "cost": price * active_s / 3600 + len(r) * config.AI_PRICE_PER_CALL,
    }
    # ici "cameras" = nombre total de camÃ©ras diffÃ©rentes de l'essai
    glob_lines = vm_lines(vm)
    glob_lines[1] = f"  Cameras ............... {vm['cameras']} au total | {vm['cameras_max']} simultanees au maximum"

    lines = [f"PARTIE 4 - {args.camera or 'toutes les cameras'}", ""]
    for camera, g in r[r["camera"].isin(shown)].groupby("camera"):
        lines += [f"=== Camera {camera} ===",
                  f"  Images traitees ....... {len(g)}",
                  f"  Personnes par image ... moyenne {g['people'].mean():.1f} | min {g['people'].min()} "
                  f"| max {g['people'].max()}"]
        lines.append("")
    lines += glob_lines + [""]

    # Performances par nombre de camÃ©ras simultanÃ©es
    table = []
    for n, g in r[r["cameras"] > 0].groupby("cameras"):
        a = m[m["cameras"] == n]
        t = g.loc[g["prev_response_ms"] > 0, "prev_response_ms"]
        if a.empty or t.empty:
            continue
        interval = g["interval"].min()
        table.append({
            "n": n, "images": len(g), "cpu": a["cpu_pct"].mean(), "ram": a["ram_used_mb"].mean(),
            "kbit": (g["bytes_in"] + g["bytes_out"]).sum() * 8 / 1000 / len(a),
            "resp": t.mean(), "p95": t.quantile(0.95), "queue": g["queue_ms"].mean(), "proc": g["proc_ms"].mean(),
            "cost_cam": price / n, "ok": t.quantile(0.95) <= interval * 1000,
            "short": len(a) < 30, "interval": interval,
        })
    lines.append("-- Performances selon le nombre de cameras simultanees --")
    lines.append(" cam  images  CPU%  RAM Mo  kbit/s  reponse ms  p95 ms  attente ms  YOLO ms  $/h/cam  Ã©tat")
    for t in table:
        state = ("OK" if t["ok"] else "SATURE") + (" (< 30 s de mesure)" if t["short"] else "")
        lines.append(f"{t['n']:4d}  {t['images']:6d}  {t['cpu']:4.0f}  {t['ram']:6.0f}  {t['kbit']:6.0f}  "
                     f"{t['resp']:10.0f}  {t['p95']:6.0f}  {t['queue']:10.0f}  {t['proc']:7.0f}  "
                     f"{t['cost_cam']:7.4f}  {state}")
    lines.append("")
    lines.append("-- Nombre de cameras que la VM peut gÃ©rer --")
    res = capacity(r, m, args.max_cpu, args.max_ram, args.net_mbps)
    for label, base, per_cam, limit, unit, n in res:
        digits = 3 if unit == "Mbit/s" else 1
        lines.append(f"  {label:<15} a vide {base:.0f} {unit} | par camera {max(per_cam, 0):.{digits}f} {unit} | "
                     f"seuil {limit:.0f} {unit} -> " + (f"{n} cameras" if n is not None else "pas de limite mesurable"))
    interval = r["interval"].min()
    yolo = int(interval * 1000 / r["proc_ms"].mean())
    lines.append(f"  {'Temps YOLO':<15} {r['proc_ms'].mean():.0f} ms par image, une a la fois, toutes les "
                 f"{interval:.0f} s -> {yolo} cameras")
    limits = {label: n for label, *_, n in res if n is not None}
    if limits:
        name = min(limits, key=limits.get)
        lines.append(f"  => Selon CPU, memoire et bande passante : {limits[name]} cameras (limite par : {name.lower()})")
        if yolo < limits[name]:
            lines.append(f"  => Mais le serveur traite une image a la fois : maximum realiste {yolo} cameras")
    bad = [t["n"] for t in table if not t["ok"] and not t["short"]]
    if bad:
        lines.append(f"  Saturation reellement observÃ©e (p95 > intervalle) a partir de {min(bad)} cameras.")
    else:
        lines.append(f"  Aucune saturation observee jusqu'a {vm['cameras_max']} cameras : le chiffre est une estimation.")
    if active_s < 60:
        lines.append("  Attention : moins de 60 s de mesure, estimation peu fiable.")

    text = "\n".join(lines)
    (out / "rapport.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax[0, 0].plot(m["timestamp"], m["cpu_pct"])
    ax[0, 0].set_title("Processeur de la VM (%)")
    ax[0, 1].plot(m["timestamp"], m["ram_used_mb"])
    ax[0, 1].set_title("MÃ©moire utilisee (Mo)")
    bw = r.set_index("timestamp")[["bytes_in", "bytes_out"]].sum(axis=1).resample("10s").sum() * 8 / 10 / 1000
    ax[1, 0].plot(bw.index, bw.values)
    ax[1, 0].set_title("Bande passante totale (kbit/s)")
    ax[1, 1].plot(r.loc[resp.index.intersection(r.index), "timestamp"],
                  r.loc[resp.index.intersection(r.index), "prev_response_ms"], ".")
    ax[1, 1].set_title("Temps de reponse (ms)")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.set_ylim(bottom=0)
        a.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "global.png", dpi=150)

    # au plus 12 camÃ©ras affichÃ©es pour que le graphe reste lisible
    names = sorted(shown, key=lambda c: (c.startswith("sim"), c))[:12]
    fig, ax = plt.subplots(len(names), 1, figsize=(10, 2.2 * len(names)), squeeze=False, sharex=True)
    for a, name in zip(ax[:, 0], names):
        g = r[r["camera"] == name]
        a.plot(g["timestamp"], g["people"], marker="o")
        a.set_title(f"{name} : personnes detectees")
        a.set_ylim(bottom=0)
        a.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "cameras.png", dpi=150)
    print(f"\nRapport et graphes dans : {out}")


if __name__ == "__main__":
    main()
