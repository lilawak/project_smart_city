# Partie 4 — Traitement avec les services d'IA d'Azure

Projet *Architectures and Infrastructures for Artificial Intelligence* — Pratique 1 (Smart Lighting System).

## Principe

```
caméra 1 → client.py (terminal 1) ┐
caméra 2 → client.py (terminal 2) ├─ TCP/JPEG ─→ server.py (VM Azure) ──→ Azure AI Vision
caméra N → client.py (autre PC)   ┘ ←─ JSON ──   personnes, tags, infos VM   (Tags + People)
```

Comme dans la partie 3, chaque caméra envoie une image toutes les 5 s à la VM. La différence : **YOLOv8 est remplacé par Azure AI Vision**. La VM ne fait plus de calcul d'IA, elle transmet l'image à l'API Azure (une seule requête demande `TAGS` et `PEOPLE`) et renvoie le résultat au client. Une personne est comptée si sa confiance est ≥ 0,5 (`--conf`).

| Tâche | Description | Réalisée par |
|---|---|---|
| 4.1 | Créer le service d'IA sur Azure | ressource *Computer Vision* (portail) + `server.py` |
| 4.2 | Déployer l'application sur la VM de la partie 2 | `server.py` sur la VM |
| 4.3 | Mesurer les performances | `server.py`, `stress.py`, `analyze.py` |

## Fichiers

| Fichier | Origine | Rôle |
|---|---|---|
| `server.py` | **nouveau** | reçoit les images, appelle Azure AI Vision, mesure la VM |
| `config.py` | **modifié** | + endpoint et clé Azure, prix par appel, dossier `part4_results` |
| `client.py` | copié de la partie 3 | dossier de sortie `results_part4`, texte « Confiance Azure » |
| `analyze.py` | copié de la partie 3 | titre « PARTIE 4 », coût = VM + appels Azure |
| `stress.py`, `common.py` | copiés sans changement | test de limite, protocole réseau |
| `requirements_client.txt` | copié | dépendances du PC |
| `requirements_server.txt` | **nouveau** | `azure-ai-vision-imageanalysis`, `psutil`, `numpy` (ni torch ni YOLO) |

## Installation

### 1. Créer la ressource Azure AI Vision (une seule fois)

1. Portail Azure → **Create a resource** → **Computer Vision** (service Microsoft, pas « Computer Vision CLI »).
2. Région : *West Europe* ou *East US* (Image Analysis 4.0 avec People Detection).
3. Palier : **S1** pour les mesures. Le palier gratuit **F0** (environ 20 appels/min) ne convient que pour un premier test.
4. Après le déploiement : **Keys and Endpoint** → copier l'**Endpoint** et **KEY 1**.

> Ne jamais mettre la clé dans le code ni dans Git : on utilise des variables d'environnement.

### 2. Préparer `part4\` sur le PC (PowerShell, dans le dossier contenant `part3\`)

```powershell
mkdir part4; Copy-Item part3\client.py,part3\common.py,part3\analyze.py,part3\stress.py,part3\requirements_client.txt part4\
```
```powershell
(Get-Content part4\client.py) -replace 'results_part3','results_part4' -replace 'Confiance YOLO','Confiance Azure' | Set-Content part4\client.py -Encoding utf8
```
```powershell
(Get-Content part4\analyze.py) -replace 'PARTIE 3 - ','PARTIE 4 - ' -replace '"cost": price \* active_s / 3600,','"cost": price * active_s / 3600 + len(r) * config.AI_PRICE_PER_CALL,' | Set-Content part4\analyze.py -Encoding utf8
```

Puis ajouter `server.py`, `config.py` et `requirements_server.txt` de la partie 4 dans `part4\`.

> Vérifier dans `config.py` : `VM_HOST`, `SSH_KEY`, `PRICE_PER_HOUR` et surtout `AI_PRICE_PER_CALL` (prix réel d'un appel Tags + People, à lire sur la page *Pricing* d'Azure ; la valeur par défaut 0,002 $ est une estimation).

### 3. Déployer sur la VM (tâche 4.2)

```powershell
$KEY="C:\Users\YASSINE.DESKTOP-6I3STBG\Desktop\yassine.pem"; ssh -i $KEY student@9.160.33.52 "mkdir -p ~/part4"; scp -i $KEY part4\server.py part4\common.py part4\config.py part4\requirements_server.txt student@9.160.33.52:~/part4/
```
```powershell
ssh -i $KEY student@9.160.33.52
```

Sur la VM (arrêter d'abord le serveur de la partie 3 : le port 5000 est le même) :

```bash
source ~/venv/bin/activate && pip install --no-cache-dir -r ~/part4/requirements_server.txt
```
```bash
export AZURE_VISION_ENDPOINT="https://TON-RESOURCE.cognitiveservices.azure.com/" AZURE_VISION_KEY="TA_CLE"
```
```bash
cd ~/part4 && python server.py
```

## Utilisation

### 1. Lancer les caméras (une par terminal ou par PC, dans `part4\`)

```powershell
pip install -r requirements_client.txt
python client.py --name cam1 --url "https://www.youtube.com/watch?v=3nyPER2kzqk"
python client.py --name cam2 --url "URL_2"
```

Chaque caméra doit avoir un nom différent. Arrêt : touche `q`, fermeture de la fenêtre ou `Ctrl+C`. Les options sont les mêmes que dans la partie 3 (`--duration`, `--interval`, `--quality`, `--max-width`, `--no-window`, `--referer`, `--host`, `--port`).

### 2. Analyser (sur le PC)

```powershell
python analyze.py          # toutes les caméras
python analyze.py cam1     # une caméra
python analyze.py stress   # le test de limite
```

### 3. Trouver la limite (tâche 4.3)

Redémarrer le serveur, puis :

```powershell
python stress.py --url ..\material\image.png --step 5 --max-cameras 60
python analyze.py stress
```

## Résultats

| Emplacement | Contenu |
|---|---|
| PC : `results_part4\<caméra_date>\` | `camera_log.csv`, `rapport.txt`, `graphe.png`, `frames_annotated\` |
| VM : `~/part4_results/<caméra>/` | `requests.csv` (une ligne par image), `metrics.csv` (une ligne par seconde) |
| PC : `results_vm\<caméra ou tous>\` | `rapport.txt`, `global.png`, `cameras.png` |

## Lecture des mesures (différences avec la partie 3)

| Mesure | Partie 4 |
|---|---|
| CPU / mémoire de la VM | faibles : la VM ne fait que transmettre les images |
| `proc_ms` | durée de l'appel à l'API Azure (et non plus de YOLO) |
| `queue_ms` | toujours 0 : les appels Azure sont faits en parallèle, sans verrou |
| Temps de réponse | de l'envoi de l'image par le client au résultat reçu |
| Coût | VM (prix horaire × durée) + nombre d'appels × `AI_PRICE_PER_CALL` |
| Limite | quota de requêtes d'Azure (erreur HTTP 429), pas le CPU de la VM |

> La ligne « Temps YOLO … une à la fois » du rapport d'`analyze.py` ne s'applique plus : l'ignorer dans l'analyse.

## Comparaison avec la partie 3 (pour le rapport)

| Critère | Partie 3 (YOLOv8 sur la VM) | Partie 4 (Azure AI Vision) |
|---|---|---|
| Calcul d'IA | sur la VM (CPU) | chez Azure |
| Dépendances VM | torch, ultralytics | SDK Azure seulement |
| Goulot d'étranglement | CPU, une inférence à la fois | quota de requêtes Azure |
| Coût | prix horaire de la VM | VM + prix par appel |
| Résultat | personnes + cadres | personnes + cadres + tags (ex. « person », « outdoor ») |

Pour l'**efficacité de détection**, envoyer la même image aux deux versions et comparer avec un comptage manuel.

## Notes pour le rapport

**Choix de conception**

- Un seul appel Azure demande `TAGS` et `PEOPLE` ensemble.
- Clé et endpoint dans des variables d'environnement, jamais dans le code.
- Même protocole TCP/JPEG que la partie 3 : seuls `server.py` et `config.py` changent vraiment.
- Dossier `part4/` séparé, la partie 3 reste intacte.

**Problèmes possibles**

| Symptôme | Solution |
|---|---|
| `Définir AZURE_VISION_ENDPOINT et AZURE_VISION_KEY` | refaire les deux `export` sur la VM (ils sont perdus à la déconnexion) |
| `Azure 401` | clé ou endpoint incorrect |
| `Azure 429` | quota atteint (F0 : ~20/min) ; passer en S1 ou réduire le nombre de caméras |
| `Azure 400` / People non disponible | région non compatible Image Analysis 4.0 : recréer la ressource en West Europe ou East US |
| Connexion refusée / timeout | serveur non lancé, port 5000 fermé ou mauvaise IP |
| Échec de `ssh` / `scp` | vérifier `SSH_KEY` et `VM_HOST` dans `config.py` |

**Limites**

- Pas d'authentification ni de chiffrement entre client et VM.
- Les images quittent la VM vers un service externe (confidentialité à mentionner).
- Coût hors disque, IP publique et trafic sortant.

> Après les essais, désallouer (*Deallocate*) la VM et supprimer la ressource Computer Vision pour arrêter la facturation.
