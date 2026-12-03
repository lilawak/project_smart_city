# Partie 3 — Gestion multi-caméras

Projet *Architectures and Infrastructures for Artificial Intelligence* — Pratique 1 (Smart Lighting System).

## Principe

```
caméra 1 → client.py (terminal 1) ┐
caméra 2 → client.py (terminal 2) ├─ TCP/JPEG ─→ server.py (VM Azure, YOLOv8)
caméra N → client.py (autre PC)   ┘ ←─ JSON ──   personnes, cadres, infos VM
```

Chaque caméra envoie une image toutes les 5 s et tout le calcul YOLO est fait sur la VM. Les personnes détectées sont propres à chaque caméra ; CPU, mémoire, bande passante, coût et temps de réponse sont communs à toutes.

| Tâche | Description | Réalisée par |
|---|---|---|
| 3.1 | Envoyer les images de plusieurs caméras | `client.py` |
| 3.2 | Mesurer les performances et la limite de la VM | `server.py`, `stress.py`, `analyze.py` |
| 3.3 | Application cloud | le même serveur sur la VM |

## Fichiers

| Fichier | Rôle |
|---|---|
| `server.py` | reçoit les images, compte les personnes, mesure la VM |
| `client.py` | une caméra : capture, envoi, fenêtre, rapport |
| `stress.py` | simule de nombreuses caméras pour trouver la limite |
| `analyze.py` | télécharge l'essai (scp) et produit rapport et graphes |
| `common.py` | protocole réseau et affichage (partagé) |
| `config.py` | IP, port, utilisateur, clé SSH, prix horaire |
| `requirements_client.txt` | dépendances du PC |
| `requirements_server.txt` | dépendances de la VM |

> Avant de commencer, vérifier `config.py` : `VM_HOST`, `SSH_KEY` et `PRICE_PER_HOUR` (prix réel de la D2s v4 dans ta région). Chaque valeur peut aussi être donnée par une variable d'environnement du même nom.

## Installation

**VM** (Standard D2s v4, Ubuntu) : on réutilise `~/venv` de la partie 2. Le port TCP 5000 doit être ouvert dans Azure et le serveur de la partie 2 arrêté.

**PC** (PowerShell, dans `part3\`) :

```powershell
pip install -r requirements_client.txt
$KEY="C:\Users\YASSINE.DESKTOP-6I3STBG\Desktop\yassine.pem"
ssh -i $KEY student@9.160.33.52 "mkdir -p ~/part3"
scp -i $KEY server.py common.py config.py student@9.160.33.52:~/part3/
```

## Utilisation

### 1. Démarrer le serveur (sur la VM)

```powershell
ssh -i $KEY student@9.160.33.52
```

```bash
source ~/venv/bin/activate
cd ~/part3
python server.py
```

Sur la VM, chaque caméra a son dossier à son nom (`~/part3_results/cam1/`). Relancer une caméra remplace ses anciennes données.

### 2. Démarrer les caméras (une par terminal ou par PC)

```powershell
python client.py --name cam1 --url "https://www.youtube.com/watch?v=3nyPER2kzqk"
python client.py --name cam2 --url "URL_2"
```

Chaque caméra doit avoir un nom différent. Arrêt : touche `q`, fermeture de la fenêtre ou `Ctrl+C`. La fenêtre montre le flux brut en direct ; une image est envoyée à la VM toutes les 5 s.

| Option | Rôle |
|---|---|
| `--duration` | durée en minutes |
| `--interval` | secondes entre deux images |
| `--quality` | qualité JPEG (1–100) |
| `--max-width` | réduire la largeur de l'image |
| `--no-window` | ne pas ouvrir la fenêtre |
| `--referer` | en-tête Referer si le flux refuse de s'ouvrir |
| `--host`, `--port` | adresse du serveur |

### 3. Analyser (sur le PC)

```powershell
python analyze.py          # toutes les caméras
python analyze.py cam1     # une caméra
python analyze.py stress   # le test de limite
```

Les informations globales de la VM couvrent toutes les caméras du même lancement du serveur. Ajouter `--no-download` pour réutiliser les fichiers déjà copiés.

### 4. Trouver la limite de la VM

Redémarrer le serveur, puis :

```powershell
python stress.py --url ..\material\image.png --step 5 --max-cameras 60
python analyze.py stress
```

`stress.py` ajoute 5 caméras virtuelles par palier de 45 s et s'arrête quand le p95 du temps de réponse dépasse 5 s. Si la limite n'est pas atteinte, augmenter `--max-cameras`. Avec de vraies caméras, attendre au moins 1 min entre deux ajouts.

## Nombre de caméras gérées

`analyze.py` estime ce nombre pour chaque ressource :

```
caméras max = (seuil − consommation à vide) / consommation par caméra
```

| Ressource | Seuil par défaut | Option |
|---|---|---|
| Processeur | 90 % | `--max-cpu` |
| Mémoire | 90 % de la RAM | `--max-ram` |
| Bande passante | 5000 Mbit/s (à vérifier pour la VM) | `--net-mbps` |

Le résultat retenu est le plus petit des trois. Le rapport donne aussi la limite due au temps YOLO (5 s / temps moyen), car le serveur traite une image à la fois. Pour une estimation fiable, attendre quelques secondes après le démarrage du serveur avant la première caméra (mesure à vide), puis mesurer plus d'une minute.

## Résultats

| Emplacement | Contenu |
|---|---|
| PC : `results_part3\<caméra_date>\` | `camera_log.csv`, `rapport.txt`, `graphe.png`, `frames_annotated\` |
| VM : `~/part3_results/<caméra>/` | `requests.csv` (une ligne par image), `metrics.csv` (une ligne par seconde) |
| PC : `results_vm\<caméra ou tous>\` | `rapport.txt`, `global.png`, `cameras.png` |

## Lecture des mesures

| Mesure | Définition |
|---|---|
| CPU / mémoire | toute la VM, en moyenne quand au moins une caméra est connectée |
| Bande passante | images et réponses (sans les en-têtes TCP/IP) |
| Temps de réponse | de l'envoi de l'image à la réception du résultat, vu par le client |
| Attente | temps passé en file avant YOLO (une inférence à la fois) |
| Coût | prix horaire × durée avec des caméras (calcul de la VM seul) |
| Saturation observée | premier nombre de caméras où p95 > 5 s |
| Limite YOLO | 5 s / temps YOLO moyen |

Les rapports de clients arrêtés à des moments différents peuvent différer : pour le rapport final, utiliser celui d'`analyze.py`.

## Notes pour le rapport

**Choix de conception**

- Un processus client par caméra, un thread serveur par connexion.
- Un seul modèle YOLOv8n partagé, protégé par un verrou (économie de mémoire).
- Un client en retard saute des images au lieu de les accumuler.

**Limites**

- `stress.py` envoie la même image pour toutes les caméras virtuelles, depuis un seul PC : la connexion Internet peut saturer avant la VM (vérifier le CPU).
- Pas d'authentification ni de chiffrement des échanges.
- Coût hors disque, IP publique et trafic sortant.

> Après les essais, désallouer (*Deallocate*) la VM pour arrêter la facturation du calcul.

## Problèmes courants

| Symptôme | Solution |
|---|---|
| Connexion refusée / timeout | serveur non lancé, port 5000 fermé ou mauvaise IP |
| Lien YouTube non résolu | `pip install -U yt-dlp` |
| Échec de `ssh` / `scp` | vérifier `SSH_KEY` et `VM_HOST` dans `config.py` |
| Essai vide | aucune image reçue : relancer le serveur puis le client |
