"""
Code partagé par server.py, client.py, stress.py et analyze.py.

Protocole TCP :
  client -> serveur : [4 octets taille][en-tête JSON] [4 octets taille][JPEG]
  serveur -> client : [4 octets taille][réponse JSON]
"""
import json
import socket
import struct


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError("connexion fermée")
        buf.extend(chunk)
    return bytes(buf)


def send_block(sock, data):
    sock.sendall(struct.pack("!I", len(data)) + data)
    return 4 + len(data)


def recv_block(sock, max_size=10 * 1024 * 1024):
    (n,) = struct.unpack("!I", recv_exact(sock, 4))
    if n == 0 or n > max_size:
        raise ConnectionError(f"taille de bloc invalide : {n}")
    return recv_exact(sock, n)


def connect(host, port, timeout=60):
    s = socket.create_connection((host, port), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


def send_frame(sock, header, jpeg):
    """Envoie une image et attend la réponse. Retourne (réponse, octets envoyés, octets reçus)."""
    sent = send_block(sock, json.dumps(header).encode("utf-8"))
    sent += send_block(sock, jpeg)
    body = recv_block(sock)
    return json.loads(body.decode("utf-8")), sent, 4 + len(body)


def vm_lines(vm):
    """Texte des informations globales de la VM (identiques pour toutes les caméras)."""
    return [
        "-- Informations globales de la VM (communes à toutes les caméras) --",
        f"  Caméras simultanées ... {vm['cameras']} (max {vm['cameras_max']})",
        f"  Processeur ............ moyenne {vm['cpu_mean']:.0f} % | max {vm['cpu_max']:.0f} %",
        f"  Mémoire utilisée ...... moyenne {vm['ram_mean_mb']:.0f} Mo | max {vm['ram_max_mb']:.0f} Mo "
        f"(processus serveur : {vm['ram_process_mb']:.0f} Mo)",
        f"  Bande passante ........ {vm['total_mb']:.2f} Mo au total | {vm['kbit_s']:.0f} kbit/s en moyenne",
        f"  Temps de réponse ...... moyenne {vm['resp_mean_ms']:.0f} ms | p95 {vm['resp_p95_ms']:.0f} ms",
        f"  Coût monétaire ........ {vm['cost']:.4f} $ sur {vm['active_s'] / 60:.1f} min d'activité "
        f"({vm['price_per_hour']:.3f} $/h, {vm['price_per_hour'] * 24 * 30:.0f} $/mois en continu)",
    ]
